using AiDotNet.Engines;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Root Mean Square Propagation (RMSProp) optimization algorithm, an adaptive learning rate method.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// RMSProp is an adaptive learning rate optimization algorithm designed to handle non-stationary
/// objectives and accelerate convergence. It maintains a moving average of the squared gradients
/// for each parameter and divides the learning rate by the square root of this average. This
/// approach allows the algorithm to use a larger learning rate for parameters with small gradients
/// and a smaller learning rate for parameters with large gradients, leading to more efficient optimization.
/// </para>
/// <para><b>For Beginners:</b> RMSProp is like a hiker who adjusts their step size differently for each direction.
/// 
/// Imagine a hiker exploring mountains with different terrains:
/// - On steep slopes (large gradients), the hiker takes small, careful steps
/// - On gentle slopes (small gradients), the hiker takes larger, confident steps
/// - The hiker remembers how steep each direction has been recently (using a moving average)
/// - This memory helps the hiker adjust their steps even as the terrain changes
/// 
/// This adaptive approach helps the algorithm find good solutions more quickly by:
/// - Preventing wild overshooting on steep slopes
/// - Making faster progress on gentle terrain
/// - Adjusting automatically to different parts of the solution space
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class RootMeanSquarePropagationOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes the momentum-free, uncentered RMSProp update supported by the
    /// fused kernel. The centered Graves variant, momentum, a nonzero InitialMeanSquare and the TensorFlow
    /// epsilon stay on the eager path because the fused kernel cannot represent them.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        // The fused kernel's mean-square state starts at zero, and it has no momentum on the raw gradient.
        if (_options.UseAdaptiveLearningRate || RequiresExtendedState || _options.InitialMeanSquare > 0.0
            || ActiveLoopMomentum != 0.0)
        {
            return false;
        }
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.RMSprop,
            GetCurrentLearningRate(),
            0f, _options.Decay, _options.Epsilon, 0f, schedule);
        return true;
    }


    /// <summary>
    /// Configuration options specific to the RMSProp algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration parameters for the RMSProp algorithm, such as
    /// the decay rate for the moving average, epsilon for numerical stability, and the
    /// maximum number of iterations. These parameters control the behavior of the optimizer
    /// and affect its performance and convergence properties.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the instruction manual for the optimizer.
    /// 
    /// The options control:
    /// - How quickly the algorithm forgets old gradient information (decay rate)
    /// - How to prevent division by very small numbers (epsilon)
    /// - When to stop the optimization process (maximum iterations, tolerance)
    /// 
    /// Adjusting these settings can help the algorithm work better for different types of problems.
    /// </para>
    /// </remarks>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput> _options
        => (RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="RootMeanSquarePropagationOptimizer{T}"/> class with the specified options and components.
    /// </summary>
    /// <param name="options">The RMSProp optimization options, or null to use default options.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new RMSProp optimizer with the specified options and components.
    /// If any parameter is null, a default implementation is used. The constructor initializes
    /// the iteration counter, squared gradient vector, and options.
    /// </para>
    /// <para><b>For Beginners:</b> This is the starting point for creating a new optimizer.
    /// 
    /// Think of it like preparing for a hiking expedition:
    /// - You can provide custom settings (options) or use the default ones
    /// - You can provide specialized tools (evaluators, calculators) or use the basic ones
    /// - It initializes everything the optimizer needs to start working
    /// - The squared gradient starts empty because there's no history yet
    /// - The step counter starts at zero because no steps have been taken
    /// 
    /// This constructor gets everything ready so you can start the optimization process.
    /// </para>
    /// </remarks>
    public RootMeanSquarePropagationOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {
        ThrowIfNotPyTorchFormula(_options);
        CurrentMomentum = NumOps.FromDouble(_options.InitialMomentum);
    }


    /// <summary>
    /// Creates an RMSProp optimizer for minimizing a plain function, with no model attached.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Use this with <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}.Minimize(Vector{T}, Func{Vector{T}, ValueTuple{T, Vector{T}}}, int, T)"/>
    /// when you want to minimize a mathematical function directly rather than train a model.
    /// <see cref="Optimize"/> requires a model and is not available on an instance created
    /// this way.
    /// </para>
    /// <para><b>For Beginners:</b> The constructor above asks for a model because it is set up
    /// to tune that model against training data. If all you have is a formula you want to make
    /// as small as possible, there is no model to hand over — use this factory instead.
    /// </para>
    /// </remarks>
    /// <param name="options">The optimizer-specific options. If null, defaults are used.</param>
    public static RootMeanSquarePropagationOptimizer<T, TInput, TOutput> CreateForFunction(
        RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private RootMeanSquarePropagationOptimizer(RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {
        ThrowIfNotPyTorchFormula(_options);
        CurrentMomentum = NumOps.FromDouble(_options.InitialMomentum);
    }

    private static void ThrowIfNotPyTorchFormula(RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput> options)
    {
        if (!options.UsePyTorchFormula) return;
        if (options.VelocityIncludesLearningRate)
            throw new ArgumentException("UsePyTorchFormula and VelocityIncludesLearningRate exclude each other. "
                + "PyTorch applies the learning rate after accumulating momentum.", nameof(options));
        if (options.EpsilonInsideRoot)
            throw new ArgumentException("UsePyTorchFormula and EpsilonInsideRoot exclude each other: PyTorch adds epsilon "
                + "outside the square root. Turn one of them off.", nameof(options));
        if (options.InitialMomentum != 0.0)
            throw new ArgumentException("UsePyTorchFormula and a non-zero InitialMomentum exclude each other: PyTorch "
                + "applies momentum to the scaled step. Set Momentum instead and leave InitialMomentum at 0.", nameof(options));
    }


    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    /// <summary>The training loop adds InitialMomentum to the raw gradient of the uncentered update; the centered one
    /// applies it to the scaled step instead (<see cref="ActiveMomentum"/>).</summary>
    private protected override double TrainingLoopMomentum => _options.Centered ? 0.0 : _options.InitialMomentum;

    /// <summary>
    /// Performs the RMSProp optimization to find the best solution for the given input data.
    /// </summary>
    /// <param name="inputData">The input data to optimize against.</param>
    /// <returns>An optimization result containing the best solution found and associated metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the main RMSProp algorithm. It starts from a random solution and
    /// iteratively improves it by calculating the gradient, applying momentum, updating the solution
    /// based on the adaptive learning rates, and evaluating the new solution. The process continues
    /// until either the maximum number of iterations is reached, early stopping criteria are met,
    /// or the improvement falls below the specified tolerance.
    /// </para>
    /// <para><b>For Beginners:</b> This is the main search process where the algorithm looks for the best solution.
    /// 
    /// The process works like this:
    /// 1. Start at a random position on the "landscape"
    /// 2. Initialize the squared gradient history and step counter
    /// 3. For each iteration:
    ///    - Figure out which direction is most uphill (calculate gradient)
    ///    - Apply momentum to smooth the movement
    ///    - Take a step using adaptive step sizes for each direction
    ///    - Check if the new position is better than the best found so far
    ///    - Update the adaptive parameters based on progress
    /// 4. Stop when enough iterations are done, when no more improvement is happening, or when the
    ///    improvement is very small
    /// 
    /// This approach efficiently finds good solutions by adapting its behavior based on the shape
    /// of the optimization landscape.
    /// </para>
    /// <para><b>DataLoader Integration:</b> This method uses the DataLoader API for efficient batch processing.
    /// It creates a batcher using <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.CreateBatcher"/>
    /// and notifies the sampler of epoch starts using
    /// <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.NotifyEpochStart"/>.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();

        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                currentSolution = TrainBatch(currentSolution, xBatch, yBatch);
            }

            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);

            UpdateAdaptiveParameters(currentStepData, previousStepData);

            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                break;
            }

            // Check convergence against previousStepData (per-epoch progress),
            // not bestStepData. UpdateBestSolution above copies currentStepData
            // into bestStepData on the first iteration, so |best - current|
            // would always be 0 < tolerance and the optimiser would exit after
            // the first epoch. Issue #1340 / PR #1351 fix swept across the
            // optimizer suite.
            if (epoch > 0 && FitnessChangeBelow(previousStepData.FitnessScore, currentStepData.FitnessScore, _options.Tolerance))
            {
                break;
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Updates the squared-gradient average (and, when <paramref name="meanGradient"/> is given, the centered mean
    /// gradient) in place and returns the RMSProp denominator: sqrt(max(E[g^2] - E[g]^2, 0) + eps) when centered,
    /// sqrt(E[g^2]) + eps otherwise. PyTorch's form keeps eps outside the root in both.
    /// </summary>
    private Tensor<T> UpdateSecondMomentsAndDenominator(
        Tensor<T> gradient, Tensor<T> squaredGradient, Tensor<T>? meanGradient, T decay, T oneMinusDecay, T epsilon)
    {
        var engine = Engine;
        var squared = engine.TensorAddScaled(
            squaredGradient, engine.TensorMultiply(gradient, gradient), decay, oneMinusDecay);
        engine.TensorCopy(squared, squaredGradient);

        if (meanGradient is null)
        {
            return _options.EpsilonInsideRoot
                ? engine.TensorSqrt(engine.TensorAddScalar(squared, epsilon))
                : engine.TensorAddScalar(engine.TensorSqrt(squared), epsilon);
        }

        var mean = engine.TensorAddScaled(meanGradient, gradient, decay, oneMinusDecay);
        engine.TensorCopy(mean, meanGradient);
        var variance = engine.TensorMax(engine.TensorSubtract(squared, engine.TensorMultiply(mean, mean)), NumOps.Zero);
        return _options.UsePyTorchFormula
            ? engine.TensorAddScalar(engine.TensorSqrt(variance), epsilon)
            : engine.TensorSqrt(engine.TensorAddScalar(variance, epsilon));
    }

    /// <summary>Centering, momentum or the TensorFlow epsilon need the explicit per-parameter update; the GPU and
    /// sparse kernels implement only the plain uncentered one. A non-zero InitialMeanSquare does not: every kernel
    /// starts its state there.</summary>
    private bool RequiresExtendedState => _options.Centered || _options.Momentum != 0 || _options.EpsilonInsideRoot;

    /// <summary>The centered update's momentum is the optimizer's InitialMomentum (its historical behaviour); the
    /// uncentered update's, and both in PyTorch's form, is
    /// <see cref="RootMeanSquarePropagationOptimizerOptions{T, TInput, TOutput}.Momentum"/>.</summary>
    private T ActiveMomentum => _options.Centered && !_options.UsePyTorchFormula
        ? CurrentMomentum
        : NumOps.FromDouble(_options.Momentum);

    // Per-parameter state for tape-based training. These dictionaries are also
    // captured by the optimizer's tape-state serializer.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeSqGrad = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeMeanGrad = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeMomentum = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    private protected override (string SavedAs, string Field)? RateScaledVelocityOfEarlierVersions
        => ("_tapeVelocity", nameof(_tapeMomentum));

    /// <inheritdoc />
    private protected override bool VelocityCarriesLearningRate => _options.VelocityIncludesLearningRate;

    /// <inheritdoc />
    protected override void ValidateRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        base.ValidateRestoredOptions(options);
        if (options is RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput> restored)
        {
            restored.KeepVelocityFormOf(_options);
            ThrowIfNotPyTorchFormula(restored);
        }
    }

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        T decay = NumOps.FromDouble(_options.Decay);
        T oneMinusDecay = NumOps.FromDouble(1 - _options.Decay);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T momentum = ActiveMomentum;
        bool requiresExtendedState = RequiresExtendedState;

        // Existing GPU and sparse kernels implement only uncentered, momentum-free RMSProp.
        bool gpuRmsProp = !requiresExtendedState && SupportsGpuUpdate
            && typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuRmsProp
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryRmspropStepMultiTensor", 1,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeSqGrad, p, q => NewTapeMeanSquare(q._shape, gpuRmsProp))
                },
                (float)learningRateValue, (float)_options.Decay, (float)_options.Epsilon, 0f)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            if (!requiresExtendedState
                && !gpuRmsProp
                && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeSqGrad.TryGetValue(param, out var sqGradSp))
                {
                    sqGradSp = NewTapeMeanSquare(param._shape, onDevice: false);
                    _tapeSqGrad[param] = sqGradSp;
                }

                if (SparseEmbeddingOptimizerHelpers.TryApplyRmspropSparse(
                        param, sqGradSp,
                        learningRateValue,
                        _options.Decay, _options.Epsilon, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeSqGrad.TryGetValue(param, out var sqGrad))
            {
                sqGrad = NewTapeMeanSquare(param._shape, gpuRmsProp);
                _tapeSqGrad[param] = sqGrad;
            }

            if (gpuRmsProp && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryRmspropStep(
                    (Tensor<float>)(object)param,
                    (Tensor<float>)(object)grad,
                    (Tensor<float>)(object)sqGrad,
                    (float)learningRateValue,
                    (float)_options.Decay,
                    (float)_options.Epsilon,
                    0f))
            {
                continue;
            }

            if (requiresExtendedState)
            {
                if (!_tapeMeanGrad.TryGetValue(param, out var meanGrad))
                {
                    meanGrad = new Tensor<T>(param._shape);
                    _tapeMeanGrad[param] = meanGrad;
                }

                if (!_tapeMomentum.TryGetValue(param, out var velocity))
                {
                    velocity = new Tensor<T>(param._shape);
                    _tapeMomentum[param] = velocity;
                }

                if (TryFusedHostRmsPropExtendedStep(
                    param, grad, sqGrad, _options.Centered ? meanGrad : null, velocity,
                    learningRateValue, _options.Decay, _options.Epsilon, NumOps.ToDouble(momentum),
                    _options.Centered, _options.EpsilonInsideRoot, _options.UsePyTorchFormula, _options.VelocityIncludesLearningRate))
                {
                    continue;
                }

                var denominator = UpdateSecondMomentsAndDenominator(
                    grad, sqGrad, _options.Centered ? meanGrad : null, decay, oneMinusDecay, epsilon);
                bool rateInVelocity = _options.VelocityIncludesLearningRate;
                var normalizedStep = Engine.TensorDivide(
                    rateInVelocity ? Engine.TensorMultiplyScalar(grad, CurrentLearningRate) : grad, denominator);
                var nextVelocity = Engine.TensorAdd(Engine.TensorMultiplyScalar(velocity, momentum), normalizedStep);
                Engine.TensorCopy(nextVelocity, velocity);
                Engine.TensorSubtractInPlace(
                    param, rateInVelocity ? velocity : Engine.TensorMultiplyScalar(velocity, CurrentLearningRate));

                continue;
            }

            if (TryFusedHostRmsPropPlainStep(param, grad, sqGrad, learningRateValue, _options.Decay, _options.Epsilon))
            {
                continue;
            }

            // Momentum-free, uncentered path retained for fused/eager parity.
            var sqGradNew = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(sqGrad, decay),
                Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusDecay));
            Engine.TensorCopy(sqGradNew, sqGrad);

            var denom = Engine.TensorAddScalar(Engine.TensorSqrt(sqGrad), epsilon);
            var update = Engine.TensorMultiplyScalar(Engine.TensorDivide(grad, denom), CurrentLearningRate);
            Engine.TensorSubtractInPlace(param, update);
        }
    }

    /// <summary>
    /// Zero-allocation, single-pass SIMD host RMSProp update (uncentered, momentum-free) for contiguous
    /// <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostRmsPropPlainStep(
        Tensor<T> param, Tensor<T> grad, Tensor<T> sqGrad,
        double learningRate, double decay, double epsilon)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != sqGrad.Length
            || !param.IsContiguous || !grad.IsContiguous || !sqGrad.IsContiguous)
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        double oneMinusDecay = 1.0 - decay;
        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var sqA = ((Tensor<float>)(object)sqGrad).GetCpuBackingForContiguousWrite(out int sqO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(sqA, sqO, length) || !CoversHostRange(gA, gO, length))
                return false;

            float lr = (float)learningRate;
            float d = (float)decay;
            float omd = (float)oneMinusDecay;
            float eps = (float)epsilon;
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vLr = new System.Numerics.Vector<float>(lr);
                var vD = new System.Numerics.Vector<float>(d);
                var vOmd = new System.Numerics.Vector<float>(omd);
                var vEps = new System.Numerics.Vector<float>(eps);
                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<float>(pA, pO + i);
                    var vg = new System.Numerics.Vector<float>(gA, gO + i);
                    var vsq = new System.Numerics.Vector<float>(sqA, sqO + i);
                    vsq = vsq * vD + (vg * vg) * vOmd;
                    vsq.CopyTo(sqA, sqO + i);
                    var vDenom = System.Numerics.Vector.SquareRoot(vsq) + vEps;
                    (vp - (vg / vDenom) * vLr).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float sq = sqA[sqO + i] * d + g * g * omd;
                sqA[sqO + i] = sq;
                pA[pO + i] -= (g / ((float)Math.Sqrt(sq) + eps)) * lr;
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var sqA = ((Tensor<double>)(object)sqGrad).GetCpuBackingForContiguousWrite(out int sqO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(sqA, sqO, length) || !CoversHostRange(gA, gO, length))
                return false;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vLr = new System.Numerics.Vector<double>(learningRate);
                var vD = new System.Numerics.Vector<double>(decay);
                var vOmd = new System.Numerics.Vector<double>(oneMinusDecay);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<double>(pA, pO + i);
                    var vg = new System.Numerics.Vector<double>(gA, gO + i);
                    var vsq = new System.Numerics.Vector<double>(sqA, sqO + i);
                    vsq = vsq * vD + (vg * vg) * vOmd;
                    vsq.CopyTo(sqA, sqO + i);
                    var vDenom = System.Numerics.Vector.SquareRoot(vsq) + vEps;
                    (vp - (vg / vDenom) * vLr).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double sq = sqA[sqO + i] * decay + g * g * oneMinusDecay;
                sqA[sqO + i] = sq;
                pA[pO + i] -= (g / (Math.Sqrt(sq) + epsilon)) * learningRate;
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        sqGrad.IncrementVersion();
        return true;
    }

    /// <summary>
    /// Zero-allocation, single-pass host RMSProp update for extended modes (centered, momentum,
    /// epsilon-inside-root, PyTorch formula, or rate-scaled velocity) on contiguous
    /// <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostRmsPropExtendedStep(
        Tensor<T> param, Tensor<T> grad, Tensor<T> sqGrad, Tensor<T>? meanGrad, Tensor<T> velocity,
        double learningRate, double decay, double epsilon, double momentum,
        bool centered, bool epsilonInsideRoot, bool usePyTorchFormula, bool rateInVelocity)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != sqGrad.Length || param.Length != velocity.Length
            || (meanGrad is not null && param.Length != meanGrad.Length)
            || !param.IsContiguous || !grad.IsContiguous || !sqGrad.IsContiguous || !velocity.IsContiguous
            || (meanGrad is not null && !meanGrad.IsContiguous))
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        double oneMinusDecay = 1.0 - decay;
        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var sqA = ((Tensor<float>)(object)sqGrad).GetCpuBackingForContiguousWrite(out int sqO);
            var velA = ((Tensor<float>)(object)velocity).GetCpuBackingForContiguousWrite(out int velO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? mA = null;
            int mO = 0;
            if (meanGrad is not null)
                mA = ((Tensor<float>)(object)meanGrad).GetCpuBackingForContiguousWrite(out mO);

            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(sqA, sqO, length)
                || !CoversHostRange(velA, velO, length) || !CoversHostRange(gA, gO, length)
                || (meanGrad is not null && !CoversHostRange(mA, mO, length)))
                return false;

            float lr = (float)learningRate;
            float d = (float)decay;
            float omd = (float)oneMinusDecay;
            float eps = (float)epsilon;
            float mom = (float)momentum;

            for (int i = 0; i < length; i++)
            {
                float g = gA[gO + i];
                float sq = sqA[sqO + i] * d + g * g * omd;
                sqA[sqO + i] = sq;

                float denom;
                if (centered && mA is not null)
                {
                    float m = mA[mO + i] * d + g * omd;
                    mA[mO + i] = m;
                    float variance = sq - m * m;
                    if (variance < 0f) variance = 0f;
                    denom = usePyTorchFormula
                        ? (float)Math.Sqrt(variance) + eps
                        : (float)Math.Sqrt(variance + eps);
                }
                else
                {
                    denom = epsilonInsideRoot
                        ? (float)Math.Sqrt(sq + eps)
                        : (float)Math.Sqrt(sq) + eps;
                }

                float normalizedStep = (rateInVelocity ? g * lr : g) / denom;
                float nextVel = velA[velO + i] * mom + normalizedStep;
                velA[velO + i] = nextVel;
                pA[pO + i] -= rateInVelocity ? nextVel : nextVel * lr;
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var sqA = ((Tensor<double>)(object)sqGrad).GetCpuBackingForContiguousWrite(out int sqO);
            var velA = ((Tensor<double>)(object)velocity).GetCpuBackingForContiguousWrite(out int velO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? mA = null;
            int mO = 0;
            if (meanGrad is not null)
                mA = ((Tensor<double>)(object)meanGrad).GetCpuBackingForContiguousWrite(out mO);

            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(sqA, sqO, length)
                || !CoversHostRange(velA, velO, length) || !CoversHostRange(gA, gO, length)
                || (meanGrad is not null && !CoversHostRange(mA, mO, length)))
                return false;

            for (int i = 0; i < length; i++)
            {
                double g = gA[gO + i];
                double sq = sqA[sqO + i] * decay + g * g * oneMinusDecay;
                sqA[sqO + i] = sq;

                double denom;
                if (centered && mA is not null)
                {
                    double m = mA[mO + i] * decay + g * oneMinusDecay;
                    mA[mO + i] = m;
                    double variance = sq - m * m;
                    if (variance < 0.0) variance = 0.0;
                    denom = usePyTorchFormula
                        ? Math.Sqrt(variance) + epsilon
                        : Math.Sqrt(variance + epsilon);
                }
                else
                {
                    denom = epsilonInsideRoot
                        ? Math.Sqrt(sq + epsilon)
                        : Math.Sqrt(sq) + epsilon;
                }

                double normalizedStep = (rateInVelocity ? g * learningRate : g) / denom;
                double nextVel = velA[velO + i] * momentum + normalizedStep;
                velA[velO + i] = nextVel;
                pA[pO + i] -= rateInVelocity ? nextVel : nextVel * learningRate;
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        sqGrad.IncrementVersion();
        meanGrad?.IncrementVersion();
        velocity.IncrementVersion();
        return true;
    }

    /// <summary>
    /// Updates a solution model using the RMSProp algorithm.
    /// </summary>
    /// <param name="currentSolution">The current solution model to update.</param>
    /// <param name="gradient">The gradient vector for the solution.</param>
    /// <returns>The updated solution model.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the RMSProp update rule to the coefficients of a solution model.
    /// It follows the same steps as UpdateVector, but operates directly on the solution model's
    /// coefficients. For each coefficient, it:
    /// 1. Updates the running average of squared gradients
    /// 2. Calculates an adaptive learning rate by dividing the base learning rate by the square root
    ///    of the running average (plus epsilon for numerical stability)
    /// 3. Updates the coefficient by subtracting the product of the adaptive learning rate and the gradient
    /// </para>
    /// <para><b>For Beginners:</b> This method moves the solution in the direction of improvement.
    /// 
    /// Think of it as the hiker taking one step:
    /// - For each direction, it updates the memory of how steep that direction has been
    /// - It calculates custom step sizes for each direction based on their history
    /// - Steeper directions get smaller, more careful steps
    /// - Gentler directions get larger, more confident steps
    /// - The solution then moves according to these personalized step sizes
    /// 
    /// This adaptive movement helps the algorithm navigate efficiently toward better solutions.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution
        // which synthesizes a TapeStepContext and delegates to Step
        // (one source of truth, matches PyTorch/TF/JAX). Other solutions
        // (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient);
    }

    /// <summary>
    /// Generates a unique key for caching gradients based on the model, input data, and optimizer state.
    /// </summary>
    /// <param name="model">The model for which the gradient is calculated.</param>
    /// <param name="X">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>A string key that uniquely identifies this gradient calculation.</returns>
    /// <remarks>
    /// <para>
    /// This method overrides the base implementation to include RMSProp-specific information in the cache key.
    /// It extends the base key with information about the current learning rate, decay rate, epsilon value,
    /// and iteration count. This ensures that gradients are properly cached and retrieved even as the
    /// optimizer's state changes.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a unique identification tag for each gradient calculation.
    /// 
    /// Think of it like a file naming system:
    /// - It includes information about the model and data being used
    /// - It adds details specific to the RMSProp optimizer's current state
    /// - This unique tag helps the optimizer avoid redundant calculations
    /// - If the same gradient is needed again, it can be retrieved from cache instead of recalculated
    /// 
    /// This caching mechanism improves efficiency by avoiding duplicate work.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_RMSprop_{CurrentLearningRate}_{CurrentMomentum}_{_options.Decay}_{_options.Epsilon}_{_options.Centered}_{_options.UsePyTorchFormula}"
            + $"_{_options.Momentum}_{_options.EpsilonInsideRoot}_{_options.VelocityIncludesLearningRate}_{_options.InitialMeanSquare}";
    }

    /// <summary>
    /// Resets the optimizer to its initial state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method overrides the base implementation to reset RMSProp-specific state variables
    /// in addition to the base state. It resets the iteration counter and clears the squared
    /// gradient history, preparing the optimizer for a fresh start.
    /// </para>
    /// <para><b>For Beginners:</b> This method prepares the optimizer to start fresh.
    /// 
    /// It's like a hiker:
    /// - Returning to the starting point
    /// - Resetting their step counter to zero
    /// - Clearing their memory of previous terrain steepness
    /// 
    /// This allows the optimizer to begin a new optimization process without being influenced
    /// by previous runs.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        _tapeSqGrad.Clear();
        _tapeMeanGrad.Clear();
        _tapeMomentum.Clear();
        CurrentMomentum = NumOps.FromDouble(_options.InitialMomentum);
    }

    /// <summary>
    /// Gets the current options for this optimizer.
    /// </summary>
    /// <returns>The current RMSProp optimization options.</returns>
    /// <remarks>
    /// <para>
    /// This method overrides the base implementation to return the RMSProp-specific options.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns the current settings of the optimizer.
    /// 
    /// It's like checking what settings are currently active:
    /// - You can see the current decay rate
    /// - You can see the current epsilon value
    /// - You can see all the other parameters that control the optimizer
    /// 
    /// This is useful for understanding how the optimizer is currently configured
    /// or for making a copy of the settings to modify and apply later.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    private Tensor<T> NewTapeMeanSquare(int[] shape, bool onDevice)
    {
        ValidateInitialMeanSquare();
        var state = CreateOptimizerStateTensor(shape, onDevice);
        if (_options.InitialMeanSquare > 0.0)
            Engine.TensorCopy(Engine.TensorAddScalar(state, NumOps.FromDouble(_options.InitialMeanSquare)), state);
        return state;
    }

    // The options' setter rejects these values too; this guards an options type that overrides or bypasses it.
    private void ValidateInitialMeanSquare()
    {
        double v = _options.InitialMeanSquare;
        if (double.IsNaN(v) || v < 0.0 || double.IsInfinity(v))
            throw new ArgumentOutOfRangeException(nameof(_options.InitialMeanSquare), v,
                "The initial mean of squared gradients must be finite and zero or positive.");
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// The available kernel is uncentered and has no velocity state.
    /// </summary>
    public override bool SupportsGpuUpdate => !_options.Centered;

    #endregion
}
