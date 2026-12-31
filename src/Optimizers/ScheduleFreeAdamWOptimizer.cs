using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Helpers;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Schedule-Free AdamW (Defazio et al. 2024): no learning-rate schedule, by averaging instead.
/// </summary>
/// <remarks>
/// <para>
/// Three sequences rather than one. <c>z</c> is the fast iterate that takes the AdamW step,
/// <c>x</c> is an equal-weighted running average of it, and gradients are evaluated at
/// <c>y = (1 - beta) z + beta x</c>, which sits between them. The averaging does the work that
/// annealing a learning rate normally does, so nothing needs to know the length of the run in
/// advance — which is the point: a scheduled run stopped early never finished decaying, and one
/// extended past its horizon decayed too soon.
/// </para>
/// <para>
/// From the paper, equations 3 to 5: y_t = (1 - beta) z_t + beta x_t, z_{t+1} = z_t - gamma g_t,
/// and x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1} with c_{t+1} = 1/(t+1). Beta interpolates
/// between Polyak-Ruppert averaging at 0 and primal averaging at 1.
/// </para>
/// <para>
/// The model's parameters always hold <c>y</c>, never <c>z</c> or <c>x</c>. That is not an
/// implementation convenience: the gradient must be taken AT y for the method to be what the paper
/// describes, and the surrounding trainer computes gradients wherever the parameters currently are.
/// Reading the weights mid-run therefore gives y, which is also the point one should evaluate.
/// </para>
/// <para><b>For Beginners:</b> Normal training slows down near the end so it can settle. That
/// requires knowing when the end is. This keeps a running average of where it has been and reports
/// that instead, so it is settled whenever you stop.
/// </para>
/// </remarks>
public class ScheduleFreeAdamWOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>
{
    /// <inheritdoc/>
    /// <remarks>This optimizer's update is not proportional to one learning rate per parameter.</remarks>
    internal override bool SupportsLearningRatePerParameter => false;

    private ScheduleFreeAdamWOptimizerOptions<T, TInput, TOutput> _options
        => (ScheduleFreeAdamWOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>The fast iterate, which takes the AdamW step.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeZ = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>The running average of the fast iterate, and what the method converges on.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeX = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <summary>Second moment for the AdamW step.</summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);

    private int _tapeStep;

    /// <summary>Creates a schedule-free AdamW optimizer for a model.</summary>
    public ScheduleFreeAdamWOptimizer(
        IFullModel<T, TInput, TOutput>? model = null,
        ScheduleFreeAdamWOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new ScheduleFreeAdamWOptimizerOptions<T, TInput, TOutput>())
    {
    }

    /// <inheritdoc />
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions() => _options;

    /// <summary>The step size, ramped during warmup and flat afterwards.</summary>
    /// <remarks>
    /// The only schedule this optimizer keeps, and the paper keeps it too: averaging cannot
    /// stabilise the earliest updates because there is almost nothing yet to average.
    /// </remarks>
    private double StepSize(int step)
    {
        double rate = NumOps.ToDouble(CurrentLearningRate);
        if (_options.WarmupSteps <= 0 || step >= _options.WarmupSteps) return rate;

        // 1-indexed so the first step is not a no-op, for the same reason the recipe path ramps
        // from one step's worth rather than from zero.
        return rate * step / _options.WarmupSteps;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The reference implementation (facebookresearch/schedule_free) keeps one step count per parameter group: the
    /// warmup, the averaging weight and the bias correction all follow it.
    /// </remarks>
    private protected override bool CountsStepsPerParameter => false;

    /// <inheritdoc />
    internal override bool StepNeedsEveryParameter => true;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);
        _tapeStep++;

        double beta = _options.Interpolation;
        double beta2 = _options.Beta2;
        double epsilon = _options.Epsilon;
        double gamma = StepSize(_tapeStep);

        // Equal-weighted averaging: c = 1/t makes x the running mean of every z so far.
        double c = 1.0 / _tapeStep;

        bool gpuResident = typeof(T) == typeof(float)
            && AiDotNetEngine.Current is DirectGpuTensorEngine;
        var gpuEngine = gpuResident ? AiDotNetEngine.Current as DirectGpuTensorEngine : null;
        using var gpuOp = gpuEngine?.EnterGpuOp();

        _lastTapeParameters.Clear();
        foreach (var param in context.Parameters)
        {
            if (SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(
                    context, param, Engine, out var gradient))
            {
                double decay = WeightDecayOf(param, _options.WeightDecay);
                bool applyWeightDecay = double.IsNaN(decay) || Math.Abs(decay) > 0.0;
                StepParameter(
                    param, gradient, beta, beta2, epsilon, decay, applyWeightDecay, gamma, c, gpuResident);
            }

            // A parameter this step gave no gradient keeps its average.
            if (param.Length > 0 && _tapeX.ContainsKey(param)) _lastTapeParameters.Add(param);
        }
    }

    // The most recent tape step's parameter tensors that have an average (an entry in _tapeX), and the model whose
    // parameters they are, so AveragedParameters can express the tape average in that model's flat order.
    private readonly List<Tensor<T>> _lastTapeParameters = new();
    private IFullModel<T, TInput, TOutput>? _tapeModel;

    private void StepParameter(
        Tensor<T> parameter,
        Tensor<T> gradient,
        double beta,
        double beta2,
        double epsilon,
        double decay,
        bool applyWeightDecay,
        double gamma,
        double averagingWeight,
        bool gpuResident)
    {
        int length = parameter.Length;
        if (length == 0) return;
        if (gradient.Length != length)
        {
            throw new ArgumentException(
                $"Gradient length ({gradient.Length}) must match parameter length ({length}).", nameof(gradient));
        }

        var engine = Engine;

        // z and x both start at the initial point, which is what the parameters hold before the
        // first step. Seeding them from y afterwards would fold the interpolation into itself.
        // Allocate persistent state tensors BEFORE entering TensorScope so they are never reclaimed.
        if (!_tapeZ.TryGetValue(parameter, out var z))
        {
            if (gpuResident)
            {
                z = CreateOptimizerStateTensor(parameter._shape, gpuResident);
                engine.TensorCopy(parameter, z);
            }
            else
            {
                z = parameter.Clone();
            }
            _tapeZ[parameter] = z;
        }

        if (!_tapeX.TryGetValue(parameter, out var x))
        {
            if (gpuResident)
            {
                x = CreateOptimizerStateTensor(parameter._shape, gpuResident);
                engine.TensorCopy(parameter, x);
            }
            else
            {
                x = parameter.Clone();
            }
            _tapeX[parameter] = x;
        }

        var v = _tapeV.GetOrAdd(parameter, _ => CreateOptimizerStateTensor(parameter._shape, gpuResident));

        if (TryStepHostSimd(parameter, gradient, z, x, v, _tapeStep, beta, beta2, epsilon, decay, applyWeightDecay, gamma, averagingWeight))
            return;

        using var scope = TensorScope.Begin();
        var g = gradient._shape.SequenceEqual(parameter._shape) ? gradient : engine.Reshape(gradient, parameter._shape);
        var y = ScheduleFreeStep(g, z, x, v, _tapeStep, beta, beta2, epsilon, decay, applyWeightDecay, gamma, averagingWeight);
        engine.TensorCopy(y, parameter);
    }

    /// <summary>
    /// One schedule-free AdamW step on whole tensors: updates the second moment v, the iterate z (decoupled decay
    /// acting on z) and its running average x in place, and returns y = (1 - beta) * z + beta * x, the point the
    /// next gradient is taken at.
    /// </summary>
    private Tensor<T> ScheduleFreeStep(
        Tensor<T> g,
        Tensor<T> z,
        Tensor<T> x,
        Tensor<T> v,
        int step,
        double beta,
        double beta2,
        double epsilon,
        double decay,
        bool applyWeightDecay,
        double gamma,
        double averagingWeight)
    {
        var engine = Engine;
        var second = engine.TensorAddScaled(
            v, engine.TensorMultiply(g, g), NumOps.FromDouble(beta2), NumOps.FromDouble(1 - beta2));
        engine.TensorCopy(second, v);
        var corrected = engine.TensorDivideScalar(second, NumOps.FromDouble(1 - Math.Pow(beta2, step)));

        // z takes the step. Weight decay is decoupled, so it acts on z directly rather
        // than entering the second moment.
        var newZ = engine.TensorSubtract(z, engine.TensorDivide(
            engine.TensorMultiplyScalar(g, NumOps.FromDouble(gamma)),
            engine.TensorAddScalar(engine.TensorSqrt(corrected), NumOps.FromDouble(epsilon))));
        if (applyWeightDecay)
            newZ = engine.TensorSubtract(newZ, engine.TensorMultiplyScalar(newZ, NumOps.FromDouble(gamma * decay)));
        engine.TensorCopy(newZ, z);

        // x is the running average of z, and y is where the next gradient will be taken.
        var newX = engine.TensorAddScaled(x, newZ, NumOps.FromDouble(1 - averagingWeight), NumOps.FromDouble(averagingWeight));
        engine.TensorCopy(newX, x);

        return engine.TensorAddScaled(newZ, newX, NumOps.FromDouble(1 - beta), NumOps.FromDouble(beta));
    }

    private bool TryStepHostSimd(
        Tensor<T> param,
        Tensor<T> grad,
        Tensor<T> z,
        Tensor<T> x,
        Tensor<T> v,
        int step,
        double beta,
        double beta2,
        double epsilon,
        double decay,
        bool applyWeightDecay,
        double gamma,
        double averagingWeight)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || z.Length != length || x.Length != length || v.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !z.IsContiguous || !x.IsContiguous || !v.IsContiguous)
        {
            return false;
        }

        double invBc2 = 1.0 / (1.0 - Math.Pow(beta2, step));
        double oneMinusBeta2 = 1.0 - beta2;
        double oneMinusAvg = 1.0 - averagingWeight;
        double oneMinusBeta = 1.0 - beta;
        double decayFactor = applyWeightDecay ? (1.0 - gamma * decay) : 1.0;

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? zA = ((Tensor<float>)(object)z).GetCpuBackingForContiguousWrite(out int zO);
            float[]? xA = ((Tensor<float>)(object)x).GetCpuBackingForContiguousWrite(out int xO);
            float[]? vA = ((Tensor<float>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            if (pA is null || gA is null || zA is null || xA is null || vA is null
                || pO < 0 || gO < 0 || zO < 0 || xO < 0 || vO < 0
                || pO + length > pA.Length || gO + length > gA.Length || zO + length > zA.Length || xO + length > xA.Length || vO + length > vA.Length)
            {
                return false;
            }

            float b2F = (float)beta2;
            float oneMinusB2F = (float)oneMinusBeta2;
            float invBc2F = (float)invBc2;
            float gammaF = (float)gamma;
            float epsF = (float)epsilon;
            float decayFactorF = (float)decayFactor;
            float oneMinusAvgF = (float)oneMinusAvg;
            float avgF = (float)averagingWeight;
            float oneMinusBetaF = (float)oneMinusBeta;
            float betaF = (float)beta;

            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vB2 = new System.Numerics.Vector<float>(b2F);
                var vOneMinusB2 = new System.Numerics.Vector<float>(oneMinusB2F);
                var vInvBc2 = new System.Numerics.Vector<float>(invBc2F);
                var vGamma = new System.Numerics.Vector<float>(gammaF);
                var vEps = new System.Numerics.Vector<float>(epsF);
                var vDecayFactor = new System.Numerics.Vector<float>(decayFactorF);
                var vOneMinusAvg = new System.Numerics.Vector<float>(oneMinusAvgF);
                var vAvg = new System.Numerics.Vector<float>(avgF);
                var vOneMinusBeta = new System.Numerics.Vector<float>(oneMinusBetaF);
                var vBeta = new System.Numerics.Vector<float>(betaF);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var vNew = vB2 * new System.Numerics.Vector<float>(vA, vO + i) + vOneMinusB2 * (g * g);
                    vNew.CopyTo(vA, vO + i);

                    var denom = System.Numerics.Vector.SquareRoot(vNew * vInvBc2) + vEps;
                    var zNew = new System.Numerics.Vector<float>(zA, zO + i) - (g * vGamma) / denom;
                    if (applyWeightDecay)
                    {
                        zNew *= vDecayFactor;
                    }
                    zNew.CopyTo(zA, zO + i);

                    var xNew = vOneMinusAvg * new System.Numerics.Vector<float>(xA, xO + i) + vAvg * zNew;
                    xNew.CopyTo(xA, xO + i);

                    var y = vOneMinusBeta * zNew + vBeta * xNew;
                    y.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float vNew = b2F * vA[vO + i] + oneMinusB2F * (g * g);
                vA[vO + i] = vNew;

                float denom = (float)Math.Sqrt(vNew * invBc2F) + epsF;
                float zNew = zA[zO + i] - (g * gammaF) / denom;
                if (applyWeightDecay)
                {
                    zNew *= decayFactorF;
                }
                zA[zO + i] = zNew;

                float xNew = oneMinusAvgF * xA[xO + i] + avgF * zNew;
                xA[xO + i] = xNew;

                pA[pO + i] = oneMinusBetaF * zNew + betaF * xNew;
            }

            v.IncrementVersion();
            z.IncrementVersion();
            x.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? zA = ((Tensor<double>)(object)z).GetCpuBackingForContiguousWrite(out int zO);
            double[]? xA = ((Tensor<double>)(object)x).GetCpuBackingForContiguousWrite(out int xO);
            double[]? vA = ((Tensor<double>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            if (pA is null || gA is null || zA is null || xA is null || vA is null
                || pO < 0 || gO < 0 || zO < 0 || xO < 0 || vO < 0
                || pO + length > pA.Length || gO + length > gA.Length || zO + length > zA.Length || xO + length > xA.Length || vO + length > vA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vB2 = new System.Numerics.Vector<double>(beta2);
                var vOneMinusB2 = new System.Numerics.Vector<double>(oneMinusBeta2);
                var vInvBc2 = new System.Numerics.Vector<double>(invBc2);
                var vGamma = new System.Numerics.Vector<double>(gamma);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                var vDecayFactor = new System.Numerics.Vector<double>(decayFactor);
                var vOneMinusAvg = new System.Numerics.Vector<double>(oneMinusAvg);
                var vAvg = new System.Numerics.Vector<double>(averagingWeight);
                var vOneMinusBeta = new System.Numerics.Vector<double>(oneMinusBeta);
                var vBeta = new System.Numerics.Vector<double>(beta);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var vNew = vB2 * new System.Numerics.Vector<double>(vA, vO + i) + vOneMinusB2 * (g * g);
                    vNew.CopyTo(vA, vO + i);

                    var denom = System.Numerics.Vector.SquareRoot(vNew * vInvBc2) + vEps;
                    var zNew = new System.Numerics.Vector<double>(zA, zO + i) - (g * vGamma) / denom;
                    if (applyWeightDecay)
                    {
                        zNew *= vDecayFactor;
                    }
                    zNew.CopyTo(zA, zO + i);

                    var xNew = vOneMinusAvg * new System.Numerics.Vector<double>(xA, xO + i) + vAvg * zNew;
                    xNew.CopyTo(xA, xO + i);

                    var y = vOneMinusBeta * zNew + vBeta * xNew;
                    y.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double vNew = beta2 * vA[vO + i] + oneMinusBeta2 * (g * g);
                vA[vO + i] = vNew;

                double denom = Math.Sqrt(vNew * invBc2) + epsilon;
                double zNew = zA[zO + i] - (g * gamma) / denom;
                if (applyWeightDecay)
                {
                    zNew *= decayFactor;
                }
                zA[zO + i] = zNew;

                double xNew = oneMinusAvg * xA[xO + i] + averagingWeight * zNew;
                xA[xO + i] = xNew;

                pA[pO + i] = oneMinusBeta * zNew + beta * xNew;
            }

            v.IncrementVersion();
            z.IncrementVersion();
            x.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    /// <summary>The running average, which is the point the method converges on.</summary>
    /// <remarks>
    /// <para>
    /// Exposed because it is what a paper means by "the model": the parameters hold y, the point
    /// gradients are taken at, and x is what should be evaluated and saved.
    /// </para>
    /// <para>
    /// A neural network trained through the tape path keeps its average per parameter tensor, and it is
    /// returned in the model's own <c>GetParameters()</c> order: each updated tensor temporarily
    /// holds its average while the model's flat vector is read, then gets its value back. Entries the optimizer does not update (normalization buffers, frozen parameters) keep their current values.
    /// </para>
    /// </remarks>
    public Vector<T> AveragedParameters()
    {
        if (_lastTapeParameters.Count == 1
            && JoinedParameterStep<T>.Current(this) is { Count: 1 } joined
            && ReferenceEquals(joined[0], _lastTapeParameters[0])
            && _tapeX.TryGetValue(joined[0], out var joinedAverage))
        {
            return new Vector<T>(joinedAverage.ToArray());
        }

        if (_lastTapeParameters.Any(_tapeX.ContainsKey) && (_tapeModel ?? Model) is { } model)
        {
            var engine = Engine;
            var saved = new Tensor<T>?[_lastTapeParameters.Count];
            try
            {
                for (int i = 0; i < _lastTapeParameters.Count; i++)
                {
                    var parameter = _lastTapeParameters[i];
                    if (!_tapeX.TryGetValue(parameter, out var average)) continue;
                    saved[i] = parameter.Clone();
                    engine.TensorCopy(average, parameter);
                }

                return model.GetParameters().Clone();
            }
            finally
            {
                for (int i = 0; i < saved.Length; i++)
                {
                    if (saved[i] is { } original)
                        engine.TensorCopy(original, _lastTapeParameters[i]);
                }
            }
        }

        if (HasRestoredTapeTensorState)
        {
            throw new InvalidOperationException(
                "The averaged parameters were restored from a checkpoint and are bound to the model's parameters by the " +
                "next training step; run one before reading them.");
        }

        return new Vector<T>(0);
    }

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

        _tapeZ.Clear();
        _tapeX.Clear();
        _tapeV.Clear();
        _lastTapeParameters.Clear();
        _tapeModel = null;
        _tapeStep = 0;
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                if (TryModelOwnStep(currentSolution, xBatch, yBatch))
                {
                    _tapeModel = currentSolution;
                    continue;
                }
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                currentSolution = UpdateSolution(currentSolution, gradient);
                if (_lastTapeParameters.Count > 0) _tapeModel = currentSolution;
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

        return StepJoinedSolution(currentSolution, gradient);
    }
}
