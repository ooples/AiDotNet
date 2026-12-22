using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Helpers;
using AiDotNet.Enums;
namespace AiDotNet.Optimizers;

/// <summary>
/// Adafactor (Shazeer and Stern 2018): Adam-style adaptivity with O(n+m) state instead of O(nm).
/// </summary>
/// <remarks>
/// <para>
/// Adam keeps a second-moment estimate per weight. Adafactor keeps, for a matrix, only a per-row
/// and a per-column sum of squared gradients, and reconstructs an approximation of the full matrix
/// as their outer product divided by their total. For an n by m weight that is n+m numbers rather
/// than nm, which is what makes it the optimizer of choice for very large embedding and projection
/// layers. Vectors are not factored — there is nothing to gain — and the paper keeps a full moment
/// for them, as this does.
/// </para>
/// <para>
/// Two further departures from Adam, both load-bearing rather than incidental. There is no first
/// moment by default, which is most of the memory saving. And the step is clipped by its own RMS
/// rather than the gradient being clipped by norm, which is what lets the paper's schedules run
/// without warmup.
/// </para>
/// <para><b>For Beginners:</b> Optimizers that adapt per-weight step sizes have to remember
/// something about every weight, which for a large model can cost as much memory as the model
/// itself. Adafactor remembers a summary per row and per column instead and reconstructs the rest,
/// trading a little precision for the ability to train models that otherwise would not fit.
/// </para>
/// <para>
/// This implementation is deliberately plain: unlike the older optimizers here it has no GPU or
/// sparse-embedding fast path. It is correct and readable rather than tuned, and the factored
/// reduction it needs is not one of the engine's existing tensor operations.
/// </para>
/// <para><b>Distributed training:</b> under ZeRO-1, ZeRO-2 and FSDP each parameter is stepped whole by the one rank
/// that owns it, and only that rank keeps its state, so the optimizer state stays sharded. The update needs the whole
/// gradient of the parameter, so under ZeRO-2 and FSDP every rank gathers the full reduced gradient: with this
/// optimizer those strategies do not save gradient memory, as they do with element-wise optimizers such as Adam.</para>
/// </remarks>
public class AdafactorOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>
{
    private AdafactorOptimizerOptions<T, TInput, TOutput> _options
        => (AdafactorOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>Per-tensor row sums of squared gradients, for parameters that are factored.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeRows = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>Per-tensor column sums of squared gradients, for parameters that are factored.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeColumns = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>Full second moment, for parameters with too few dimensions to factor.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeFull = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>First moment, kept only when the recipe asks for one.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeMomentum = new(TensorReferenceComparer<Tensor<T>>.Instance);

    private int _tapeStep;

    /// <inheritdoc />
    /// <remarks>A factored parameter keeps its row and column sums, not one value per element.</remarks>
    private protected override int[] TapeStateShape(string fieldName, Tensor<T> parameter)
    {
        if (fieldName != nameof(_tapeRows) && fieldName != nameof(_tapeColumns)) return parameter._shape;
        (int rows, int columns) = AsMatrix(parameter._shape);
        return [fieldName == nameof(_tapeRows) ? rows : columns];
    }

    /// <inheritdoc />
    /// <remarks>Row and column means, and the RMS of the update, are taken over the whole parameter.</remarks>
    internal override bool StepsWholeParameters => true;

    /// <summary>Creates an Adafactor optimizer for a model.</summary>
    public AdafactorOptimizer(
        IFullModel<T, TInput, TOutput>? model = null,
        AdafactorOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new AdafactorOptimizerOptions<T, TInput, TOutput>())
    {
    }

    /// <inheritdoc />
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions() => _options;

    /// <summary>The second-moment decay for this step.</summary>
    /// <remarks>
    /// The paper's schedule is 1 - t^-0.8: it forgets quickly at first, when the estimate is built
    /// from almost no data, and settles as evidence accumulates. A recipe that states a fixed beta2
    /// overrides it.
    /// </remarks>
    private double SecondMomentDecay(int step)
        => double.IsNaN(_options.Beta2)
            ? 1.0 - Math.Pow(step, -0.8)
            : _options.Beta2;

    /// <summary>The step size for this step, before the update is scaled by it.</summary>
    /// <remarks>
    /// With the relative rule the size is min(1e-2, 1/sqrt(t)) scaled by the RMS of the parameters,
    /// so the step stays proportional to the weights it moves — a layer whose weights are tiny takes
    /// tiny steps without anyone tuning a rate for it. The floor keeps a zero-initialised layer from
    /// being frozen at a step size of zero.
    /// </remarks>
    private double StepSize(int step, double parameterRms)
    {
        double rate = _options.UseRelativeStepSize
            ? Math.Min(1e-2, 1.0 / Math.Sqrt(step))
            : _options.InitialLearningRate > 0 ? _options.InitialLearningRate : NumOps.ToDouble(CurrentLearningRate);
        bool scaleByParameters = _options.MultiplyByParameterScale is bool explicitScale ? explicitScale : _options.UseRelativeStepSize;
        return scaleByParameters ? rate * Math.Max(_options.ParameterScaleFloor, parameterRms) : rate;
    }

    /// <summary>
    /// Root mean square of every element, from one engine sum-of-squares reduction that cannot overflow a
    /// narrow <typeparamref name="T"/> such as Half (see <c>SparseEmbeddingOptimizerHelpers.SumOfSquares</c>).
    /// </summary>
    private static double Rms(Tensor<T> values)
    {
        if (values.Length == 0) return 0.0;
        return Math.Sqrt(SparseEmbeddingOptimizerHelpers.SumOfSquares(values) / values.Length);
    }

    /// <summary>Whether a parameter has enough structure for the factored estimate to save anything.</summary>
    /// <remarks>
    /// Rank one is a vector, where a row and a column sum together cost as much as the full moment
    /// and approximate it worse. Higher ranks collapse to a matrix of (everything else) by (last
    /// dimension), which is how the reference implementations treat convolution kernels.
    /// </remarks>
    private static bool IsFactorable(int[] shape) => shape.Length >= 2 && shape[shape.Length - 1] > 1;

    private static (int Rows, int Columns) AsMatrix(int[] shape)
    {
        int columns = shape[shape.Length - 1];
        int rows = 1;
        for (int i = 0; i < shape.Length - 1; i++) rows *= shape[i];
        return (rows, columns);
    }

    private static readonly int[] s_rowSumAxis = [1];
    private static readonly int[] s_colSumAxis = [0];
    private static readonly int[] s_scalar2DShape = [1, 1];

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);
        _tapeStep++;

        double beta2 = SecondMomentDecay(_tapeStep);
        double epsilon = _options.Epsilon;
        double clip = _options.UpdateClippingThreshold;
        double decay = _options.WeightDecay;
        bool applyWeightDecay = double.IsNaN(decay) || Math.Abs(decay) > 0.0;
        bool keepMomentum = !double.IsNaN(_options.Beta1);
        double beta1 = keepMomentum ? _options.Beta1 : 0.0;

        bool gpuResident = typeof(T) == typeof(float)
            && AiDotNetEngine.Current is DirectGpuTensorEngine;
        var gpuEngine = gpuResident ? AiDotNetEngine.Current as DirectGpuTensorEngine : null;
        using var gpuOp = gpuEngine?.EnterGpuOp();

        foreach (var param in context.Parameters)
        {
            if (param.Length == 0)
                continue;

            if (SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(
                    context, param, Engine, out var gradient))
            {
                bool factored = _options.Factored && IsFactorable(param._shape);
                Tensor<T>? rowState = null;
                Tensor<T>? columnState = null;
                Tensor<T>? fullState = null;
                if (factored)
                {
                    (int rows, int columns) = AsMatrix(param._shape);
                    rowState = _tapeRows.GetOrAdd(param, _ => CreateOptimizerStateTensor([rows], gpuResident));
                    columnState = _tapeColumns.GetOrAdd(param, _ => CreateOptimizerStateTensor([columns], gpuResident));
                }
                else
                {
                    fullState = _tapeFull.GetOrAdd(param, _ => CreateOptimizerStateTensor(param._shape, gpuResident));
                }

                Tensor<T>? momentState = keepMomentum
                    ? _tapeMomentum.GetOrAdd(param, _ => CreateOptimizerStateTensor(param._shape, gpuResident))
                    : null;

                using var scope = TensorScope.Begin();
                StepParameter(
                    param, gradient, beta2, epsilon, clip, decay, applyWeightDecay,
                    keepMomentum, beta1, factored, rowState, columnState, fullState, momentState);
            }
        }
    }

    private void StepParameter(
        Tensor<T> parameter,
        Tensor<T> gradient,
        double beta2,
        double epsilon,
        double clip,
        double decay,
        bool applyWeightDecay,
        bool keepMomentum,
        double beta1,
        bool factored,
        Tensor<T>? rowState,
        Tensor<T>? columnState,
        Tensor<T>? fullState,
        Tensor<T>? momentState)
    {
        int length = parameter.Length;
        if (length == 0) return;
        if (gradient.Length != length)
        {
            throw new ArgumentException(
                $"Gradient length ({gradient.Length}) must match parameter length ({length}).", nameof(gradient));
        }

        var engine = Engine;
        var g = gradient._shape.SequenceEqual(parameter._shape) ? gradient : engine.Reshape(gradient, parameter._shape);

        // The reconstructed second moment for each element, however it was estimated.
        var estimate = factored && rowState is not null && columnState is not null
            ? UpdateFactoredSecondMoment(parameter, g, rowState, columnState, beta2, epsilon)
            : UpdateFullSecondMoment(g, fullState ?? CreateOptimizerStateTensor(parameter._shape, onDevice: false), beta2, epsilon);

        // U = G / sqrt(V), then scaled down if its RMS exceeds the threshold. Clipping the
        // UPDATE rather than the gradient is what keeps this stable without a warmup.
        var update = engine.TensorDivide(
            g, engine.TensorSqrt(engine.TensorMax(estimate, NumOps.FromDouble(epsilon))));
        if (clip > 0.0)
        {
            // Scale by min(1, clip / rms(update)) = 1 / max(1, rms(update) / clip) on-device.
            var updateRms = OverflowSafeRms(engine, update, length);
            var clipDivisor = engine.TensorMax(engine.TensorDivideScalar(updateRms, NumOps.FromDouble(clip)), NumOps.One);
            update = engine.TensorDivide(update, clipDivisor);
        }

        // The first moment averages the clipped update already multiplied by this step's size, as the reference
        // implementations do (transformers' Adafactor: clip, multiply by lr, then average).
        double rate = _options.UseRelativeStepSize
            ? Math.Min(1e-2, 1.0 / Math.Sqrt(_tapeStep))
            : _options.InitialLearningRate > 0 ? _options.InitialLearningRate : NumOps.ToDouble(CurrentLearningRate);
        bool scaleByParameters = _options.MultiplyByParameterScale is bool explicitScale
            ? explicitScale
            : _options.UseRelativeStepSize;

        Tensor<T>? alphaTensor = null;
        if (scaleByParameters)
        {
            var paramRms = OverflowSafeRms(engine, parameter, length);
            var paramScale = engine.TensorMax(paramRms, NumOps.FromDouble(_options.ParameterScaleFloor));
            alphaTensor = engine.TensorMultiplyScalar(paramScale, NumOps.FromDouble(rate));
            update = engine.TensorMultiply(update, alphaTensor);
        }
        else
        {
            update = engine.TensorMultiplyScalar(update, NumOps.FromDouble(rate));
        }

        if (keepMomentum && momentState is not null)
        {
            var m = engine.TensorAddScaled(momentState, update, NumOps.FromDouble(beta1), NumOps.FromDouble(1 - beta1));
            engine.TensorCopy(m, momentState);
            update = m;
        }

        var next = engine.TensorSubtract(parameter, update);

        // Decoupled: applied to the weight, not folded into the gradient, so it does not
        // enter the second-moment estimate.
        if (applyWeightDecay)
        {
            var decayTerm = alphaTensor is not null
                ? engine.TensorMultiply(parameter, engine.TensorMultiplyScalar(alphaTensor, NumOps.FromDouble(decay)))
                : engine.TensorMultiplyScalar(parameter, NumOps.FromDouble(rate * decay));
            next = engine.TensorSubtract(next, decayTerm);
        }

        engine.TensorCopy(next, parameter);
    }

    private Tensor<T> UpdateFactoredSecondMoment(
        Tensor<T> parameter,
        Tensor<T> gradient,
        Tensor<T> rowState,
        Tensor<T> columnState,
        double beta2,
        double epsilon)
    {
        var engine = Engine;
        (int rows, int columns) = AsMatrix(parameter._shape);

        // Row and column sums of the squared gradient (plus epsilon) over the (rows, columns) view.
        var squared = engine.TensorAddScalar(
            engine.TensorMultiply(gradient, gradient), NumOps.FromDouble(epsilon));
        var asMatrix = engine.Reshape(squared, [rows, columns]);
        var rowSums = engine.ReduceSum(asMatrix, s_rowSumAxis, keepDims: false);
        var columnSums = engine.ReduceSum(asMatrix, s_colSumAxis, keepDims: false);

        T decay = NumOps.FromDouble(beta2);
        T oneMinusDecay = NumOps.FromDouble(1 - beta2);
        engine.TensorCopy(engine.TensorAddScaled(rowState, rowSums, decay, oneMinusDecay), rowState);
        engine.TensorCopy(engine.TensorAddScaled(columnState, columnSums, decay, oneMinusDecay), columnState);

        // V ~= outer(R, C) / sum(R), computed on-device without a host TensorSum sync.
        var total = engine.TensorMax(
            engine.ReduceSum(rowState, GetAllAxes(1), keepDims: true),
            NumOps.FromDouble(epsilon));
        var total2D = engine.Reshape(total, s_scalar2DShape);
        var reconstructed = engine.TensorDivide(engine.TensorOuter(rowState, columnState), total2D);
        return engine.Reshape(reconstructed, parameter._shape);
    }

    private Tensor<T> UpdateFullSecondMoment(
        Tensor<T> gradient,
        Tensor<T> state,
        double beta2,
        double epsilon)
    {
        var engine = Engine;
        var squared = engine.TensorAddScalar(
            engine.TensorMultiply(gradient, gradient), NumOps.FromDouble(epsilon));
        var updated = engine.TensorAddScaled(state, squared, NumOps.FromDouble(beta2), NumOps.FromDouble(1 - beta2));
        engine.TensorCopy(updated, state);
        return updated;
    }

    /// <inheritdoc />
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length "
                + $"({gradient.Length}).",
                nameof(gradient));
        }

        // A flat vector carries no shape, so there is nothing to factor over. That is not a
        // shortcut: the paper keeps a full second moment for parameters it cannot factor, which is
        // exactly this case.
        _tapeStep++;
        double beta2 = SecondMomentDecay(_tapeStep);
        double epsilon = _options.Epsilon;
        double clip = _options.UpdateClippingThreshold;

        if (_flatState.Length != parameters.Length) _flatState = new Vector<T>(parameters.Length);

        var engine = Engine;
        var g = gradient.AsTensor();
        var state = _flatState.AsTensor();
        var squared = engine.TensorAddScalar(engine.TensorMultiply(g, g), NumOps.FromDouble(epsilon));
        var newState = engine.TensorAddScaled(state, squared, NumOps.FromDouble(beta2), NumOps.FromDouble(1 - beta2));
        engine.TensorCopy(newState, state);
        var update = engine.TensorDivide(
            g, engine.TensorSqrt(engine.TensorMax(newState, NumOps.FromDouble(epsilon))));

        double sumSquares = parameters.Length == 0 ? 0.0 : SparseEmbeddingOptimizerHelpers.SumOfSquares(update);
        double updateRms = Math.Sqrt(sumSquares / Math.Max(1, parameters.Length));
        double scale = updateRms > clip && clip > 0 ? clip / updateRms : 1.0;
        double decay = _options.WeightDecay;
        bool applyWeightDecay = double.IsNaN(decay) || Math.Abs(decay) > 0.0;

        var p = parameters.AsTensor();
        double alpha = StepSize(_tapeStep, Rms(p));
        update = engine.TensorMultiplyScalar(update, NumOps.FromDouble(scale * alpha));
        if (!double.IsNaN(_options.Beta1))
        {
            if (_flatMomentum.Length != parameters.Length) _flatMomentum = new Vector<T>(parameters.Length);
            var mState = _flatMomentum.AsTensor();
            var m = engine.TensorAddScaled(
                mState, update, NumOps.FromDouble(_options.Beta1), NumOps.FromDouble(1 - _options.Beta1));
            engine.TensorCopy(m, mState);
            update = m;
        }

        var next = engine.TensorSubtract(p, update);
        if (applyWeightDecay)
            next = engine.TensorSubtract(next, engine.TensorMultiplyScalar(p, NumOps.FromDouble(alpha * decay)));

        return next.AsVector();
    }

    private Vector<T> _flatState = new Vector<T>(0);
    private Vector<T> _flatMomentum = new Vector<T>(0);

    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    /// <inheritdoc />
    public override OptimizationResult<T, TInput, TOutput> Optimize(
        OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();

        // A reused instance must start a fresh run rather than inherit the previous one's moments.
        _tapeRows.Clear();
        _tapeColumns.Clear();
        _tapeFull.Clear();
        _tapeMomentum.Clear();
        _flatState = new Vector<T>(0);
        _flatMomentum = new Vector<T>(0);
        _tapeStep = 0;
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                // Each accepted batch advances per-batch learning-rate schedules exactly once, on both paths, as
                // AdamOptimizer does; OnBatchEnd is the only place the scheduler steps.
                if (TryModelOwnStep(currentSolution, xBatch, yBatch))
                {
                    OnBatchEnd();
                    continue;
                }
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                currentSolution = UpdateSolution(currentSolution, gradient);
                OnBatchEnd();
            }

            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);
            UpdateAdaptiveParameters(currentStepData, previousStepData);

            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                return CreateOptimizationResult(bestStepData, inputData);
            }

            if (IsConvergedAgainstPreviousEpoch(epoch, currentStepData, previousStepData, _options.Tolerance))
            {
                break;
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <inheritdoc />
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(
        IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        var parameterized = InterfaceGuard.Parameterizable(currentSolution);
        var updated = UpdateParameters(parameterized.GetParameters(), gradient);
        return parameterized.WithParameters(updated);
    }

    /// <summary>
    /// The root mean square of <paramref name="tensor"/> on the device. Squaring in <typeparamref name="T"/> overflows
    /// to infinity past sqrt(MaxValue), about 1.8e19 for float, though the RMS itself is finite. Where that happens the
    /// RMS is taken of the tensor scaled by its largest magnitude, max|x| * rms(x / max|x|), which cannot overflow; a
    /// tensor whose squares fit keeps the direct value exactly.
    /// </summary>
    private Tensor<T> OverflowSafeRms(IEngine engine, Tensor<T> tensor, int length)
    {
        var count = NumOps.FromDouble(length);
        var direct = engine.TensorSqrt(engine.TensorDivideScalar(ComputeOnDeviceSumOfSquares(engine, tensor), count));
        var magnitude = engine.TensorAbs(tensor);
        var peak = tensor.Rank == 0 ? magnitude : engine.ReduceMax(magnitude, Enumerable.Range(0, tensor.Rank).ToArray(), keepDims: true);
        // A tensor this small never overflows, so its direct RMS is kept; the floor only avoids 0 / 0 in the unused branch.
        var divisor = engine.TensorMax(peak, NumOps.FromDouble(1e-30));
        var unit = engine.TensorDivide(tensor, divisor);
        var scaled = engine.TensorMultiply(
            engine.TensorSqrt(engine.TensorDivideScalar(ComputeOnDeviceSumOfSquares(engine, unit), count)), peak);
        return engine.TensorWhere(engine.TensorIsFinite(direct), direct, scaled);
    }
}
