using System.IO;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Optimizers;

/// <summary>
/// D-Adaptation Adam (Defazio and Mishchenko 2023, "Learning-Rate-Free Learning by D-Adaptation"): Adam whose step size
/// d·lr comes from a running lower bound on the distance to the solution, estimated from the iterates.
/// </summary>
/// <remarks>
/// <para>
/// Each step, over all parameters together: <c>m ← β₁m + d·lr(1 − β₁)g</c>, <c>v ← β₂v + (1 − β₂)g²</c>,
/// <c>s ← β₂s + d·lr(1 − β₂)g</c>, and the weighted sums <c>Σ g²/(√v + ε)</c>, <c>Σ s²/(√v + ε)</c> and <c>Σ|s|</c>; then
/// <c>gsq ← β₂·gsq + (d·lr)²(1 − β₂)Σ g²/(√v + ε)</c>, <c>d̂ = (Σ s²/(√v + ε)/(1 − β₂) − gsq)/Σ|s|</c>,
/// <c>d ← max(d, min(d̂, d·growth))</c>; then each parameter takes <c>θ ← θ − wd·d·lr·θ − m/(√v + ε)</c>. The update
/// follows the reference implementation exactly (facebookresearch/dadaptation <c>DAdaptAdam</c>, vendored in
/// audiocraft as <c>audiocraft/optim/dadam.py</c>), including returning without an update while <c>Σ|s|</c> is zero.
/// </para>
/// <para><b>For Beginners:</b> Adam with a step size the optimizer works out for itself.</para>
/// <para><b>Distributed training:</b> under ZeRO-1, ZeRO-2 and FSDP each parameter is stepped whole by the one rank
/// that owns it, and only that rank keeps its state, so the optimizer state stays sharded. The update needs the whole
/// gradient of the parameter, so under ZeRO-2 and FSDP every rank gathers the full reduced gradient: with this
/// optimizer those strategies do not save gradient memory, as they do with element-wise optimizers such as Adam.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
/// <typeparam name="TInput">The model input type.</typeparam>
/// <typeparam name="TOutput">The model output type.</typeparam>
public class DAdaptAdamOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>
{
    private DAdaptAdamOptimizerOptions<T, TInput, TOutput> _options => (DAdaptAdamOptimizerOptions<T, TInput, TOutput>)Options;

    private readonly IndexedTapeState<(double[] S, double[] M, double[] V)> _state;
    private (double[] S, double[] M, double[] V)? _flatState;
    private double _distance;
    private double _gsqWeighted;
    private bool _distanceInitialized;

    /// <summary>Creates the optimizer.</summary>
    public DAdaptAdamOptimizer(IFullModel<T, TInput, TOutput>? model = null, DAdaptAdamOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new DAdaptAdamOptimizerOptions<T, TInput, TOutput>())
    {
        _state = new IndexedTapeState<(double[] S, double[] M, double[] V)>(
            this, state => state.S.Length, WriteOneState, ReadOneState);
    }

    /// <inheritdoc />
    /// <remarks>The distance estimate sums over all parameters: a sharded step adds the ranks' parts of the sums.</remarks>
    internal override bool StepsWholeParameters => true;

    /// <summary>The current distance estimate d.</summary>
    public double Distance => _distanceInitialized ? _distance : _options.InitialDistance;

    /// <inheritdoc />
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions() => _options;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        // Step already applied the clipping options (by norm or by value) before this runs.
        PrepareTapeState(context);
        if (HasAnomalousTapeGradients(context)) return;
        var parameters = new List<Tensor<T>>();
        var groups = new List<(double[] Values, double[] Gradient, (double[] S, double[] M, double[] V) State)>();
        foreach (var parameter in context.Parameters)
        {
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, parameter, Engine, out var gradient)) continue;
            var gradientSpan = gradient.AsSpan();
            var valueSpan = parameter.AsSpan();
            var g = new double[parameter.Length];
            var values = new double[parameter.Length];
            for (int i = 0; i < g.Length; i++)
            {
                g[i] = NumOps.ToDouble(gradientSpan[i]);
                values[i] = NumOps.ToDouble(valueSpan[i]);
            }
            parameters.Add(parameter);
            groups.Add((values, g, _state.GetOrAdd(parameter, () => (new double[g.Length], new double[g.Length], new double[g.Length]))));
        }
        if (!Step(groups, parameters)) return;
        for (int k = 0; k < parameters.Count; k++)
        {
            var span = parameters[k].AsWritableSpan();
            var values = groups[k].Values;
            for (int i = 0; i < span.Length; i++) span[i] = NumOps.FromDouble(values[i]);
        }
    }

    /// <inheritdoc />
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
            throw new ArgumentException($"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).", nameof(gradient));
        if (_flatState is null || _flatState.Value.S.Length != parameters.Length)
            _flatState = (new double[parameters.Length], new double[parameters.Length], new double[parameters.Length]);
        var g = new double[gradient.Length];
        var values = new double[parameters.Length];
        for (int i = 0; i < g.Length; i++)
        {
            g[i] = NumOps.ToDouble(gradient[i]);
            values[i] = NumOps.ToDouble(parameters[i]);
        }
        Step(new List<(double[], double[], (double[], double[], double[]))> { (values, g, _flatState.Value) });
        var updated = new Vector<T>(parameters.Length);
        for (int i = 0; i < parameters.Length; i++) updated[i] = NumOps.FromDouble(values[i]);
        return updated;
    }

    // One D-Adaptation step over parameter groups (values, gradient, state), updating the values in place. Returns
    // false when the step is skipped (Σ|s| = 0), as the reference does before touching the parameters.
    private bool Step(
        List<(double[] Values, double[] Gradient, (double[] S, double[] M, double[] V) State)> groups,
        IReadOnlyList<Tensor<T>>? parameters = null)
    {
        var o = _options;
        if (!_distanceInitialized)
        {
            _distance = o.InitialDistance;
            _distanceInitialized = true;
        }
        double lr = GetCurrentLearningRate();
        double beta1 = o.Beta1, beta2 = o.Beta2, eps = o.Epsilon, decay = o.WeightDecay;
        double dlr = _distance * lr;
        double gSq = 0, skSqWeighted = 0, skL1 = 0;
        // A sharded step sums each parameter's part, then the parts of all ranks in parameter order.
        var shard = WholeShard;
        var parts = shard is null ? null : new double[3 * groups.Count];
        for (int k = 0; k < groups.Count; k++)
        {
            var (values, grad, (s, m, v)) = groups[k];
            double groupGSq = parts is null ? gSq : 0.0;
            double groupSkSq = parts is null ? skSqWeighted : 0.0;
            double groupSkL1 = parts is null ? skL1 : 0.0;
            for (int i = 0; i < grad.Length; i++)
            {
                double g = grad[i];
                // Coupled weight decay enters the gradient (and so the moments) before anything else.
                if (decay != 0 && !o.DecoupleWeightDecay) g += decay * values[i];
                if (lr <= 0) continue;
                m[i] = beta1 * m[i] + dlr * (1 - beta1) * g;
                v[i] = beta2 * v[i] + (1 - beta2) * g * g;
                double denominator = Math.Sqrt(v[i]) + eps;
                groupGSq += g * g / denominator;
                s[i] = beta2 * s[i] + dlr * (1 - beta2) * g;
                groupSkSq += s[i] * s[i] / denominator;
                groupSkL1 += Math.Abs(s[i]);
            }

            if (parts is null)
            {
                gSq = groupGSq;
                skSqWeighted = groupSkSq;
                skL1 = groupSkL1;
            }
            else
            {
                parts[3 * k] = groupGSq;
                parts[(3 * k) + 1] = groupSkSq;
                parts[(3 * k) + 2] = groupSkL1;
            }
        }

        if (shard is not null && parts is not null)
        {
            var sums = SumOverRanks(shard, parameters ?? Array.Empty<Tensor<T>>(), parts, 3);
            gSq = sums[0];
            skSqWeighted = sums[1];
            skL1 = sums[2];
        }
        double gsqWeighted = beta2 * _gsqWeighted + gSq * dlr * dlr * (1 - beta2);
        if (skL1 == 0) return false;
        if (lr > 0)
        {
            double dHat = (skSqWeighted / (1 - beta2) - gsqWeighted) / skL1;
            _distance = Math.Max(_distance, Math.Min(dHat, _distance * o.GrowthRate));
        }
        _gsqWeighted = gsqWeighted;
        foreach (var (values, _, (_, m, v)) in groups)
        {
            for (int i = 0; i < values.Length; i++)
            {
                double denominator = Math.Sqrt(v[i]) + eps;
                if (decay != 0 && o.DecoupleWeightDecay && lr > 0) values[i] += values[i] * (-decay * dlr);
                values[i] -= m[i] / denominator;
            }
        }
        return true;
    }

    private const string StateMarker = "DAdaptAdamState";

    private sealed class SavedState
    {
        public bool DistanceInitialized;
        public double Distance;
        public double GsqWeighted;
        public Dictionary<int, (double[] S, double[] M, double[] V)> States = new();
    }

    /// <inheritdoc />
    private protected override void SerializeExtensionData(BinaryWriter writer)
    {
        base.SerializeExtensionData(writer);
        writer.Write(StateMarker);
        writer.Write(_distanceInitialized);
        writer.Write(_distance);
        writer.Write(_gsqWeighted);
        _state.Write(writer);
    }

    private static void WriteOneState(BinaryWriter output, (double[] S, double[] M, double[] V) state)
    {
        WriteDoubles(output, state.S);
        WriteDoubles(output, state.M);
        WriteDoubles(output, state.V);
    }

    private static (double[] S, double[] M, double[] V) ReadOneState(BinaryReader input)
        => (ReadDoubles(input), ReadDoubles(input), ReadDoubles(input));

    /// <inheritdoc />
    private protected override Action StageExtensionData(BinaryReader reader, out bool hasFallibleCommit)
    {
        var applyBaseState = base.StageExtensionData(reader, out hasFallibleCommit);
        var saved = ReadOwnSection(reader, StateMarker, ReadState) ?? new SavedState();
        return () =>
        {
            applyBaseState();
            _flatState = null;
            _distanceInitialized = saved.DistanceInitialized;
            _distance = saved.Distance;
            _gsqWeighted = saved.GsqWeighted;
            _state.Restore(saved.States);
        };
    }

    private static SavedState ReadState(BinaryReader reader)
    {
        var saved = new SavedState
        {
            DistanceInitialized = reader.ReadBoolean(),
            Distance = reader.ReadDouble(),
            GsqWeighted = reader.ReadDouble(),
            States = IndexedTapeState<(double[] S, double[] M, double[] V)>.Read(reader, ReadOneState),
        };
        if (saved.States.Values.Any(state => state.M.Length != state.S.Length || state.V.Length != state.S.Length))
            throw new InvalidOperationException("The DAdaptAdam checkpoint is inconsistent.");
        return saved;
    }

    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    /// <inheritdoc />
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();
        Reset();
        InitializeAdaptiveParameters();
        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);
            foreach (var (xBatch, yBatch, _) in batcher.GetBatches())
            {
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;
                currentSolution = UpdateSolution(currentSolution, CalculateGradient(currentSolution, xBatch, yBatch));
            }
            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);
            UpdateAdaptiveParameters(currentStepData, previousStepData);
            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
                return CreateOptimizationResult(bestStepData, inputData);
            if (IsConvergedAgainstPreviousEpoch(epoch, currentStepData, previousStepData, _options.Tolerance))
                break;
            previousStepData = currentStepData;
        }
        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        ClearOwnState();
    }

    /// <inheritdoc />
    internal override void RestartJoinedState()
    {
        base.RestartJoinedState();
        ClearOwnState();
    }

    private void ClearOwnState()
    {
        _state.Clear();
        _flatState = null;
        _distanceInitialized = false;
        _gsqWeighted = 0;
    }
}
