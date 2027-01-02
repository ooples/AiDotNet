using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Nesterov Accelerated Gradient optimization algorithm.
/// </summary>
/// <remarks>
/// <para>
/// The Nesterov Accelerated Gradient (NAG) is an optimization algorithm that improves upon standard gradient descent.
/// It introduces a smart prediction of the next position of the parameters, which helps to dampen oscillations and
/// improve convergence, especially in scenarios with high curvature or small but consistent gradients.
/// </para>
/// <para><b>For Beginners:</b>
/// Imagine you're skiing down a hill. Regular gradient descent is like looking at your current position to decide where to go next.
/// NAG is like looking ahead to where you'll be after your next move, and then deciding how to adjust your path.
/// This "look-ahead" helps you navigate the slope more efficiently, especially around tricky turns.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class NesterovAcceleratedGradientOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes this optimizer for the compiled fused-training kernel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Maps to <see cref="Tensors.Engines.Compilation.OptimizerType.SGDMomentum"/> with the Nesterov flag
    /// set, which runs exactly the three lines <see cref="Step"/> runs:
    /// <c>v = mu*v + g; update = g + mu*v; p -= lr*update</c>.
    /// </para>
    /// <para>
    /// This spec could not be written correctly until two things were fixed. The kernel took a hardcoded
    /// <c>false</c> for its nesterov argument, so the flag had no way to reach it (Tensors #949). And this
    /// optimizer applied CLASSICAL momentum despite its name, so requesting Nesterov here would have run a
    /// different algorithm from the eager path — the divergence a comment in this file had already recorded,
    /// and the reason the CUDA path was left unwired. Both are now closed, so eager, fused and GPU agree.
    /// </para>
    /// <para>
    /// Unlike the CoordinateDescent mapping, no constant-schedule guard is needed. The learning rate is no
    /// longer folded into the velocity, so <c>v</c> means the same thing on both sides at every step and a
    /// moving lr rescales only the current update rather than the accumulated history.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;

        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.SGDMomentum,
            GetCurrentLearningRate(),
            NumOps.ToDouble(CurrentMomentum),   // Beta1 carries the momentum coefficient
            0f, 0f, 0f, schedule)
        {
            Extras = new Tensors.Engines.Compilation.FusedOptimizerExtras { Nesterov = true },
        };
        return true;
    }

    /// <summary>
    /// The options specific to the Nesterov Accelerated Gradient optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private NesterovAcceleratedGradientOptimizerOptions<T, TInput, TOutput> _options => (NesterovAcceleratedGradientOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the NesterovAcceleratedGradientOptimizer class.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This constructor sets up the NAG optimizer with the provided options and dependencies.
    /// If no options are provided, it uses default settings.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like preparing your skis and gear before you start your descent. You're setting up all the tools and rules you'll use during your optimization journey.
    /// </para>
    /// </remarks>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The NAG-specific optimization options.</param>
    /// <param name="predictionOptions">Options for prediction statistics.</param>
    /// <param name="modelOptions">Options for model statistics.</param>
    /// <param name="modelEvaluator">The model evaluator to use.</param>
    /// <param name="fitDetector">The fit detector to use.</param>
    /// <param name="fitnessCalculator">The fitness calculator to use.</param>
    /// <param name="modelCache">The model cache to use.</param>
    /// <param name="gradientCache">The gradient cache to use.</param>
    public NesterovAcceleratedGradientOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        NesterovAcceleratedGradientOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a Nesterov accelerated gradient optimizer for minimizing a plain function, with no model attached.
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
    public static NesterovAcceleratedGradientOptimizer<T, TInput, TOutput> CreateForFunction(
        NesterovAcceleratedGradientOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private NesterovAcceleratedGradientOptimizer(NesterovAcceleratedGradientOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters for the NAG optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the initial values for the learning rate and momentum.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like setting your initial speed and direction before you start skiing. You're deciding how fast to move and how much to consider your previous direction.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        ResetLearningRateToSchedule();
        CurrentMomentum = NumOps.FromDouble(_options.InitialMomentum);
    }

    /// <summary>
    /// Performs the optimization process using the Nesterov Accelerated Gradient algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method implements the main optimization loop. It uses the NAG algorithm to update the solution iteratively,
    /// aiming to find the optimal set of parameters that minimize the loss function.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is your actual ski run. You start at the top of the hill (your initial solution) and then repeatedly:
    /// 1. Look ahead to where you might be after your next move.
    /// 2. Check the steepness (gradient) at that future position.
    /// 3. Adjust your speed and direction based on what you see.
    /// 4. Make your move.
    /// You keep doing this until you reach the bottom of the hill or decide you're close enough to the best spot.
    /// </para>
    /// <para><b>DataLoader Integration:</b> This method uses the DataLoader API for efficient batch processing.
    /// It creates a batcher using <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.CreateBatcher"/>
    /// and notifies the sampler of epoch starts using
    /// <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.NotifyEpochStart"/>.
    /// </para>
    /// </remarks>
    /// <param name="inputData">The input data for the optimization process.</param>
    /// <returns>The result of the optimization process.</returns>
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
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own objective, if it has one
                // The step itself looks ahead: the parameters it returns are already the lookahead point.
                currentSolution = TrainBatch(currentSolution, xBatch, yBatch);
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
                // H6 convergence fix (PR #1364): compare CURRENT vs PREVIOUS
                // epoch (not bestStepData — UpdateBestSolution copies
                // currentStepData into bestStepData on epoch 0, so |best -
                // current| = 0 < tolerance would falsely converge). Skip
                // check on epoch 0 where previousStepData is the pre-training
                // baseline. Helper is on GradientBasedOptimizerBase.
                return CreateOptimizationResult(bestStepData, inputData);
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Takes one momentum step from the current solution.
    /// </summary>
    /// <param name="currentSolution">The current model solution.</param>
    /// <param name="velocity">The loss gradient. The step accumulates it into the velocity itself.</param>
    /// <returns>The solution after the step.</returns>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> velocity)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution
        // which synthesizes a TapeStepContext and delegates to Step
        // (one source of truth, matches PyTorch/TF/JAX). Other solutions
        // (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, velocity);
        }

        return StepJoinedSolution(currentSolution, velocity);
    }

    private protected override bool CanStepOwnObjective => true;

    // Per-parameter velocity for tape-based NAG training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeVelocity = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        bool gpuActive = typeof(T) == typeof(float)
            && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        float lrF = (float)NumOps.ToDouble(CurrentLearningRate);
        float momF = (float)NumOps.ToDouble(CurrentMomentum);
        var gpuUpdated = gpuActive
            ? TryExecuteGpuListStep(
                context,
                "TryNagStepMultiTensor",
                stateCount: 1,
                param => new[] { GetOrCreateShapedOptimizerStateTensor(_tapeVelocity, param, gpuActive) },
                lrF, momF, 0.0f)
            : null;

        // Nesterov look-ahead (Sutskever et al. 2013 reformulation, as in PyTorch's nesterov=True).
        // This path previously applied v = momentum*v + lr*grad; param -= v, i.e. CLASSICAL momentum —
        // which is why the CUDA nag_update kernel, which does the true look-ahead, was left unwired to
        // avoid a silent behaviour change. The CPU formula is now the correct one, so the two agree and
        // the fused SGDMomentum kernel can be reached with nesterov set.
        foreach (var param in context.Parameters)
        {
            if (gpuUpdated is not null && gpuUpdated.Contains(param))
                continue;

            // No sparse fast path here, deliberately. TryApplySgdSparse applies CLASSICAL momentum
            // (velocity = mu*v + g; param -= lr*v) and has no look-ahead term, so routing embedding
            // parameters through it would run a different algorithm from the dense parameters in the
            // same step — the silent-substitution failure this optimizer just stopped committing.
            // Densifying costs throughput on sparse embeddings; running the wrong optimizer costs
            // correctness, so the dense path below handles every parameter until a Nesterov-capable
            // sparse helper exists.

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var vel = GetOrCreateShapedOptimizerStateTensor(_tapeVelocity, param, gpuActive);

            if (TryFusedHostNagStep(param, grad, vel, NumOps.ToDouble(CurrentLearningRate), NumOps.ToDouble(CurrentMomentum)))
                continue;

            // Nesterov look-ahead, matching the fused SGDMomentum kernel's
            // nesterov branch exactly:
            //     v      = momentum*v + g
            //     update = g + momentum*v
            //     param -= lr*update
            var velNew = Engine.TensorAdd(Engine.TensorMultiplyScalar(vel, CurrentMomentum), grad);
            Engine.TensorCopy(velNew, vel);

            var update = Engine.TensorAdd(grad, Engine.TensorMultiplyScalar(vel, CurrentMomentum));
            Engine.TensorSubtractInPlace(param, Engine.TensorMultiplyScalar(update, CurrentLearningRate));
        }
    }

    /// <summary>
    /// Updates the adaptive parameters of the NAG optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method adjusts the learning rate and momentum based on the improvement in fitness.
    /// It's used to fine-tune the algorithm's behavior as the optimization progresses.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like adjusting your skiing technique as you go down the hill. If you're making good progress, you might decide to go a bit faster or trust your momentum more.
    /// If you're not improving, you might slow down or be more cautious about following your previous direction.
    /// </para>
    /// </remarks>
    /// <param name="currentStepData">The current optimization step data.</param>
    /// <param name="previousStepData">The previous optimization step data.</param>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        if (_options.UseAdaptiveLearningRate)
        {
            if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                CurrentLearningRate = NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(_options.LearningRateIncreaseFactor));
            }
            else
            {
                CurrentLearningRate = NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(_options.LearningRateDecreaseFactor));
            }

            CurrentLearningRate = MathHelper.Max(NumOps.FromDouble(_options.MinLearningRate),
                MathHelper.Min(NumOps.FromDouble(_options.MaxLearningRate), CurrentLearningRate));
        }

        if (_options.UseAdaptiveMomentum)
        {
            if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                CurrentMomentum = NumOps.Multiply(CurrentMomentum, NumOps.FromDouble(_options.MomentumIncreaseFactor));
            }
            else
            {
                CurrentMomentum = NumOps.Multiply(CurrentMomentum, NumOps.FromDouble(_options.MomentumDecreaseFactor));
            }

            CurrentMomentum = MathHelper.Max(NumOps.FromDouble(_options.MinMomentum),
                MathHelper.Min(NumOps.FromDouble(_options.MaxMomentum), CurrentMomentum));
        }
    }


    /// <summary>
    /// Gets the current options of the Nesterov Accelerated Gradient optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method returns the current configuration options of the optimizer.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like asking to see the current set of rules the skier is following on their descent.
    /// </para>
    /// </remarks>
    /// <returns>The current optimization algorithm options.</returns>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients in the Nesterov Accelerated Gradient optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradients, incorporating the base key and NAG-specific parameters.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like creating a special label for each unique skiing situation, considering not just the slope (model and data) but also the specific NAG skiing technique being used (initial momentum and learning rate).
    /// </para>
    /// </remarks>
    /// <param name="model">The symbolic model for which the gradient is being calculated.</param>
    /// <param name="X">The input data matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string key uniquely identifying the gradient calculation scenario for caching purposes.</returns>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_NAG_{_options.InitialMomentum}_{_options.InitialLearningRate}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    #endregion

    /// <summary>
    /// Zero-allocation, single-pass SIMD host NAG update for contiguous <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostNagStep(Tensor<T> param, Tensor<T> grad, Tensor<T> velocity, double learningRate, double momentum)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != velocity.Length
            || !param.IsContiguous || !grad.IsContiguous || !velocity.IsContiguous)
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var vA = ((Tensor<float>)(object)velocity).GetCpuBackingForContiguousWrite(out int vO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(vA, vO, length) || !CoversHostRange(gA, gO, length))
                return false;

            float lr = (float)learningRate;
            float mom = (float)momentum;

            int i = 0;
#if NET8_0_OR_GREATER
            bool useFma = System.Runtime.Intrinsics.X86.Fma.IsSupported
                || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported;
            if (System.Runtime.Intrinsics.X86.Fma.IsSupported && length >= System.Runtime.Intrinsics.Vector256<float>.Count)
            {
                int vecLen = System.Runtime.Intrinsics.Vector256<float>.Count;
                int limit = length - vecLen;
                var vNegLr = System.Runtime.Intrinsics.Vector256.Create(-lr);
                var vMom = System.Runtime.Intrinsics.Vector256.Create(mom);

                for (; i <= limit; i += vecLen)
                {
                    var vp = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref pA[pO], (nuint)i);
                    var vg = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref gA[gO], (nuint)i);
                    var vv = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref vA[vO], (nuint)i);

                    vv = vMom * vv + vg;
                    System.Runtime.Intrinsics.Vector256.StoreUnsafe(vv, ref vA[vO], (nuint)i);
                    var vu = vg + vMom * vv;
                    System.Runtime.Intrinsics.Vector256.StoreUnsafe(System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(vNegLr, vu, vp), ref pA[pO], (nuint)i);
                }
            }
            else if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && length >= System.Runtime.Intrinsics.Vector128<float>.Count)
            {
                int vecLen = System.Runtime.Intrinsics.Vector128<float>.Count;
                int limit = length - vecLen;
                var vNegLr = System.Runtime.Intrinsics.Vector128.Create(-lr);
                var vMom = System.Runtime.Intrinsics.Vector128.Create(mom);

                for (; i <= limit; i += vecLen)
                {
                    var vp = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref pA[pO], (nuint)i);
                    var vg = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref gA[gO], (nuint)i);
                    var vv = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref vA[vO], (nuint)i);

                    vv = vMom * vv + vg;
                    System.Runtime.Intrinsics.Vector128.StoreUnsafe(vv, ref vA[vO], (nuint)i);
                    var vu = vg + vMom * vv;
                    System.Runtime.Intrinsics.Vector128.StoreUnsafe(System.Runtime.Intrinsics.Arm.AdvSimd.FusedMultiplyAdd(vp, vNegLr, vu), ref pA[pO], (nuint)i);
                }
            }
            else
#endif
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vLr = new System.Numerics.Vector<float>(lr);
                var vMom = new System.Numerics.Vector<float>(mom);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<float>(pA, pO + i);
                    var vg = new System.Numerics.Vector<float>(gA, gO + i);
                    var vv = new System.Numerics.Vector<float>(vA, vO + i);

                    vv = vMom * vv + vg;
                    vv.CopyTo(vA, vO + i);
                    (vp - vLr * (vg + vMom * vv)).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float vi = mom * vA[vO + i] + g;
                vA[vO + i] = vi;
                float u = g + mom * vi;
#if NET8_0_OR_GREATER
                pA[pO + i] = useFma ? MathF.FusedMultiplyAdd(-lr, u, pA[pO + i]) : pA[pO + i] - lr * u;
#else
                pA[pO + i] -= lr * u;
#endif
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var vA = ((Tensor<double>)(object)velocity).GetCpuBackingForContiguousWrite(out int vO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(vA, vO, length) || !CoversHostRange(gA, gO, length))
                return false;

            int i = 0;
#if NET8_0_OR_GREATER
            bool useFma = System.Runtime.Intrinsics.X86.Fma.IsSupported
                || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported;
            if (System.Runtime.Intrinsics.X86.Fma.IsSupported && length >= System.Runtime.Intrinsics.Vector256<double>.Count)
            {
                int vecLen = System.Runtime.Intrinsics.Vector256<double>.Count;
                int limit = length - vecLen;
                var vNegLr = System.Runtime.Intrinsics.Vector256.Create(-learningRate);
                var vMom = System.Runtime.Intrinsics.Vector256.Create(momentum);

                for (; i <= limit; i += vecLen)
                {
                    var vp = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref pA[pO], (nuint)i);
                    var vg = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref gA[gO], (nuint)i);
                    var vv = System.Runtime.Intrinsics.Vector256.LoadUnsafe(ref vA[vO], (nuint)i);

                    vv = vMom * vv + vg;
                    System.Runtime.Intrinsics.Vector256.StoreUnsafe(vv, ref vA[vO], (nuint)i);
                    var vu = vg + vMom * vv;
                    System.Runtime.Intrinsics.Vector256.StoreUnsafe(System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(vNegLr, vu, vp), ref pA[pO], (nuint)i);
                }
            }
            else if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && length >= System.Runtime.Intrinsics.Vector128<double>.Count)
            {
                int vecLen = System.Runtime.Intrinsics.Vector128<double>.Count;
                int limit = length - vecLen;
                var vNegLr = System.Runtime.Intrinsics.Vector128.Create(-learningRate);
                var vMom = System.Runtime.Intrinsics.Vector128.Create(momentum);

                for (; i <= limit; i += vecLen)
                {
                    var vp = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref pA[pO], (nuint)i);
                    var vg = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref gA[gO], (nuint)i);
                    var vv = System.Runtime.Intrinsics.Vector128.LoadUnsafe(ref vA[vO], (nuint)i);

                    vv = vMom * vv + vg;
                    System.Runtime.Intrinsics.Vector128.StoreUnsafe(vv, ref vA[vO], (nuint)i);
                    var vu = vg + vMom * vv;
                    System.Runtime.Intrinsics.Vector128.StoreUnsafe(System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.FusedMultiplyAdd(vp, vNegLr, vu), ref pA[pO], (nuint)i);
                }
            }
            else
#endif
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vLr = new System.Numerics.Vector<double>(learningRate);
                var vMom = new System.Numerics.Vector<double>(momentum);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<double>(pA, pO + i);
                    var vg = new System.Numerics.Vector<double>(gA, gO + i);
                    var vv = new System.Numerics.Vector<double>(vA, vO + i);

                    vv = vMom * vv + vg;
                    vv.CopyTo(vA, vO + i);
                    (vp - vLr * (vg + vMom * vv)).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double vi = momentum * vA[vO + i] + g;
                vA[vO + i] = vi;
                double u = g + momentum * vi;
#if NET8_0_OR_GREATER
                pA[pO + i] = useFma ? Math.FusedMultiplyAdd(-learningRate, u, pA[pO + i]) : pA[pO + i] - learningRate * u;
#else
                pA[pO + i] -= learningRate * u;
#endif
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        velocity.IncrementVersion();
        return true;
    }
}
