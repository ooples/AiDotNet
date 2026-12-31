using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the AMSGrad optimization algorithm, an improved version of Adam optimizer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// AMSGrad is an adaptive learning rate optimization algorithm that addresses some of the convergence issues in Adam.
/// It maintains the maximum of past squared gradients to ensure non-decreasing step sizes.
/// </para>
/// <para><b>For Beginners:</b> AMSGrad is like a smart assistant that helps adjust the learning process.
/// It remembers past information to make better decisions about how quickly to learn in different parts of the problem.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AMSGradOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// The options specific to the AMSGrad optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AMSGradOptimizerOptions<T, TInput, TOutput> _options => (AMSGradOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the AMSGradOptimizer class.
    /// </summary>
    /// <param name="options">The options for configuring the AMSGrad optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the AMSGrad optimizer with its initial configuration.
    /// You can customize various aspects of how it learns, or use default settings.
    /// </para>
    /// </remarks>
    public AMSGradOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AMSGradOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an AMSGrad optimizer for minimizing a plain function, with no model attached.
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
    public static AMSGradOptimizer<T, TInput, TOutput> CreateForFunction(
        AMSGradOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private AMSGradOptimizer(AMSGradOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Describes this AMSGrad optimizer for the compiled fused-training kernel.
    /// AMSGrad is Adam with a running maximum of the second moment, which the
    /// Tensors fused kernel implements directly as
    /// <see cref="Tensors.Engines.Compilation.OptimizerType.AMSGrad"/> (the same
    /// variant <see cref="AdamOptimizer{T, TInput, TOutput}"/> selects when its
    /// <c>UseAMSGrad</c> flag is set). Wiring it here lets a standalone
    /// AMSGradOptimizer engage the compiled forward/backward fast path instead of
    /// falling back to the eager autograd tape every step (the multi-× perf cliff).
    /// Falls back (returns false) when an adaptive learning rate or an
    /// unsupported LR scheduler is configured, exactly like the Adam/AdaMax specs.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.AMSGrad,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            0f, schedule)
        {
            // The kernel's own default is PyTorch's bias-corrected form; the paper's Algorithm 2 has no correction.
            Extras = _options.BiasCorrection == AMSGradBiasCorrection.PyTorch
                ? null
                : new Tensors.Engines.Compilation.FusedOptimizerExtras { AmsgradDisableBiasCorrection = true },
        };
        return true;
    }

    /// <summary>
    /// Initializes the adaptive parameters used by the AMSGrad optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This resets the learning rate and time step to their starting values,
    /// preparing the optimizer for a new optimization run.
    /// </para>
    /// </remarks>
    /// <summary>
    /// The learning rate and epsilon to hand a PyTorch (bias-corrected) AMSGrad kernel so it computes the configured
    /// variant. For the paper, lr·bc1/sqrt(bc2) and eps/sqrt(bc2) turn lr·(m/bc1)/(sqrt(vMax/bc2)+eps) into
    /// lr·m/(sqrt(vMax)+eps) exactly, with bc1 = 1-beta1^t and bc2 = 1-beta2^t.
    /// </summary>
    private (float LearningRate, float Epsilon) KernelLearningRateAndEpsilon(double learningRate, int step)
    {
        if (_options.BiasCorrection == AMSGradBiasCorrection.PyTorch)
        {
            return ((float)learningRate, (float)_options.Epsilon);
        }

        double bc1 = 1 - Math.Pow(_options.Beta1, step);
        double sqrtBc2 = Math.Sqrt(1 - Math.Pow(_options.Beta2, step));
        return ((float)(learningRate * bc1 / sqrtBc2), (float)(_options.Epsilon / sqrtBc2));
    }

    /// <summary>The first-moment bias correction for step <paramref name="step"/>: 1 - beta1^t, or 1 for the paper.</summary>
    private double FirstMomentCorrection(int step)
        => _options.BiasCorrection == AMSGradBiasCorrection.PyTorch ? 1 - Math.Pow(_options.Beta1, step) : 1.0;

    /// <summary>The correction applied to the running max of the second moment: 1 - beta2^t, or 1 for the paper.</summary>
    private double SecondMomentCorrection(int step)
        => _options.BiasCorrection == AMSGradBiasCorrection.PyTorch ? 1 - Math.Pow(_options.Beta2, step) : 1.0;

    /// <inheritdoc />
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        // Learning rate is now set by base class from options.InitialLearningRate
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the AMSGrad algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the main optimization process. It repeatedly updates the solution
    /// using the AMSGrad steps until it reaches the best possible solution or hits a stopping condition.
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
        // Reset the NN tape-side state. It uses parameter-tensor-keyed
        // dictionaries (_tapeM/_tapeV/_tapeVHat) plus a separate
        // _tapeStep counter that PERSIST across Optimize calls on the
        // same optimizer instance. Without this clear, a second Optimize
        // call on the same optimizer would carry the prior run's first/
        // second moments AND its v̂_max running maximum (the AMSGrad
        // bound that defines this optimizer), plus a pre-advanced bias-
        // correction counter — biasing every per-parameter step from
        // iteration 1.
        _tapeM.Clear();
        _tapeV.Clear();
        _tapeVHat.Clear();
        _tapeStep = 0;
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                var newSolution = UpdateSolution(currentSolution, gradient);
                currentSolution = newSolution;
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
    /// Updates the current solution using the AMSGrad update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The gradient of the current solution.</param>
    /// <returns>A new solution with updated coefficients.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method applies the AMSGrad formula to update each parameter of the solution.
    /// It uses the current and past gradients to determine how much to change each parameter.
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

    // Per-parameter AMSGrad state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeVHat = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T biasCorrection1 = NumOps.FromDouble(FirstMomentCorrection(_tapeStep));
        T biasCorrection2 = NumOps.FromDouble(SecondMomentCorrection(_tapeStep));

        // GPU-resident step; CPU fallback per-param when not GPU-resident.
        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var (listLr, listEps) = KernelLearningRateAndEpsilon(learningRateValue, _tapeStep);
        var gpuListUpdated = gpuAdam
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryAmsgradStepMultiTensor", 3,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeM, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam)),
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeV, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam)),
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeVHat, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam))
                },
                listLr, (float)_options.Beta1, (float)_options.Beta2, listEps, 0f, _tapeStep)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // True sparse scatter AMSGrad: m + v + vMax + param at touched indices.
            // vMax updates only at touched (untouched vMax stays at previous max — consistent
            // with the sparse-history semantics for state buffers).
            // Existing momentum can still move rows absent from this step; retain the full update in that case.
            if (!_tapeM.ContainsKey(param) && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeM.TryGetValue(param, out var mSp)) { mSp = new Tensor<T>(param._shape); _tapeM[param] = mSp; }
                if (!_tapeV.TryGetValue(param, out var vSp)) { vSp = new Tensor<T>(param._shape); _tapeV[param] = vSp; }
                if (!_tapeVHat.TryGetValue(param, out var vHatSp)) { vHatSp = new Tensor<T>(param._shape); _tapeVHat[param] = vHatSp; }
                double bc1 = FirstMomentCorrection(_tapeStep);
                double bc2 = SecondMomentCorrection(_tapeStep);
                if (SparseEmbeddingOptimizerHelpers.TryApplyAmsgradSparse(
                        param, mSp, vSp, vHatSp,
                        learningRateValue,
                        _options.Beta1, _options.Beta2, bc1, bc2,
                        _options.Epsilon, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeM.TryGetValue(param, out var m)) { m = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeM[param] = m; }
            if (!_tapeV.TryGetValue(param, out var v)) { v = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeV[param] = v; }
            if (!_tapeVHat.TryGetValue(param, out var vHat)) { vHat = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeVHat[param] = vHat; }

            // The GPU kernel is PyTorch's bias-corrected AMSGrad; KernelLearningRateAndEpsilon makes it compute the
            // configured variant exactly.
            var (kernelLr, kernelEps) = KernelLearningRateAndEpsilon(learningRateValue, _tapeStep);
            if (gpuAdam && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAmsgradStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)m, (Tensor<float>)(object)v, (Tensor<float>)(object)vHat,
                    kernelLr, (float)_options.Beta1, (float)_options.Beta2, kernelEps, 0f, _tapeStep))
                continue;

            if (TryFusedHostAmsgradStep(param, grad, m, v, vHat, learningRateValue,
                _options.Beta1, _options.Beta2, FirstMomentCorrection(_tapeStep), SecondMomentCorrection(_tapeStep), _options.Epsilon))
                continue;

            // m = beta1 * m + (1 - beta1) * grad
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)), m);

            // v = beta2 * v + (1 - beta2) * grad^2
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(v, beta2), Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2)), v);

            // vHat = max(vHat, v)
            Engine.TensorCopy(Engine.TensorMax(vHat, v), vHat);

            // mHat = m / (1 - beta1^t)
            var mHat = Engine.TensorDivideScalar(m, biasCorrection1);

            // update = lr * mHat / (sqrt(vHat / bc2) + epsilon); bc1 = bc2 = 1 for the paper variant.
            var denom = Engine.TensorAddScalar(Engine.TensorSqrt(Engine.TensorDivideScalar(vHat, biasCorrection2)), epsilon);
            var update = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHat, denom), CurrentLearningRate);
            Engine.TensorSubtractInPlace(param, update);
        }
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adjusts the learning rate based on how well the optimization is progressing.
    /// If the solution is improving, it might increase the learning rate to learn faster.
    /// If not, it might decrease the rate to be more careful.
    /// </para>
    /// </remarks>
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

            CurrentLearningRate = MathHelper.Clamp(CurrentLearningRate,
                NumOps.FromDouble(_options.MinLearningRate),
                NumOps.FromDouble(_options.MaxLearningRate));
        }
    }


    /// <summary>
    /// Retrieves the current options of the optimizer.
    /// </summary>
    /// <returns>The current optimization algorithm options.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you check what settings the AMSGrad optimizer is currently using.
    /// It's like looking at the current settings on a machine.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients based on the current state of the optimizer and input data.
    /// </summary>
    /// <param name="model">The symbolic model being optimized.</param>
    /// <param name="X">The input matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string that uniquely identifies the current optimization state for gradient caching.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a unique label for the current state of the AMSGrad optimization.
    /// It's used to efficiently store and retrieve calculated gradients, which helps speed up the optimization process.
    /// The key includes specific AMSGrad parameters to ensure it's unique to this optimizer's current state.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_AMSGrad_{_options.Beta1}_{_options.Beta2}";
    }

    /// <summary>
    /// Zero-allocation, single-pass SIMD host AMSGrad update for contiguous <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostAmsgradStep(
        Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> v, Tensor<T> vHat,
        double learningRate, double beta1, double beta2,
        double biasCorrection1, double biasCorrection2, double epsilon)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != m.Length
            || param.Length != v.Length || param.Length != vHat.Length
            || !param.IsContiguous || !grad.IsContiguous || !m.IsContiguous || !v.IsContiguous || !vHat.IsContiguous)
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<float>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var vA = ((Tensor<float>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            var vhA = ((Tensor<float>)(object)vHat).GetCpuBackingForContiguousWrite(out int vhO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length)
                || !CoversHostRange(vA, vO, length) || !CoversHostRange(vhA, vhO, length)
                || !CoversHostRange(gA, gO, length))
                return false;

            float b1 = (float)beta1;
            float omb1 = (float)(1.0 - beta1);
            float b2 = (float)beta2;
            float omb2 = (float)(1.0 - beta2);
            float stepSize = (float)(learningRate / biasCorrection1);
            float invBc2 = (float)(1.0 / biasCorrection2);
            float eps = (float)epsilon;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vB1 = new System.Numerics.Vector<float>(b1);
                var vOmb1 = new System.Numerics.Vector<float>(omb1);
                var vB2 = new System.Numerics.Vector<float>(b2);
                var vOmb2 = new System.Numerics.Vector<float>(omb2);
                var vStep = new System.Numerics.Vector<float>(stepSize);
                var vInvBc2 = new System.Numerics.Vector<float>(invBc2);
                var vEps = new System.Numerics.Vector<float>(eps);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<float>(pA, pO + i);
                    var vg = new System.Numerics.Vector<float>(gA, gO + i);
                    var vm = new System.Numerics.Vector<float>(mA, mO + i);
                    var vv = new System.Numerics.Vector<float>(vA, vO + i);
                    var vvh = new System.Numerics.Vector<float>(vhA, vhO + i);

                    vm = vB1 * vm + vOmb1 * vg;
                    vv = vB2 * vv + vOmb2 * (vg * vg);
                    vvh = System.Numerics.Vector.Max(vvh, vv);

                    vm.CopyTo(mA, mO + i);
                    vv.CopyTo(vA, vO + i);
                    vvh.CopyTo(vhA, vhO + i);

                    var denom = System.Numerics.Vector.SquareRoot(vvh * vInvBc2) + vEps;
                    (vp - vStep * (vm / denom)).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float mi = b1 * mA[mO + i] + omb1 * g;
                float vi = b2 * vA[vO + i] + omb2 * g * g;
                float vhi = Math.Max(vhA[vhO + i], vi);
                mA[mO + i] = mi;
                vA[vO + i] = vi;
                vhA[vhO + i] = vhi;

                pA[pO + i] -= stepSize * (mi / ((float)Math.Sqrt(vhi * invBc2) + eps));
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<double>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var vA = ((Tensor<double>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            var vhA = ((Tensor<double>)(object)vHat).GetCpuBackingForContiguousWrite(out int vhO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length)
                || !CoversHostRange(vA, vO, length) || !CoversHostRange(vhA, vhO, length)
                || !CoversHostRange(gA, gO, length))
                return false;

            double omb1 = 1.0 - beta1;
            double omb2 = 1.0 - beta2;
            double stepSize = learningRate / biasCorrection1;
            double invBc2 = 1.0 / biasCorrection2;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vB1 = new System.Numerics.Vector<double>(beta1);
                var vOmb1 = new System.Numerics.Vector<double>(omb1);
                var vB2 = new System.Numerics.Vector<double>(beta2);
                var vOmb2 = new System.Numerics.Vector<double>(omb2);
                var vStep = new System.Numerics.Vector<double>(stepSize);
                var vInvBc2 = new System.Numerics.Vector<double>(invBc2);
                var vEps = new System.Numerics.Vector<double>(epsilon);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<double>(pA, pO + i);
                    var vg = new System.Numerics.Vector<double>(gA, gO + i);
                    var vm = new System.Numerics.Vector<double>(mA, mO + i);
                    var vv = new System.Numerics.Vector<double>(vA, vO + i);
                    var vvh = new System.Numerics.Vector<double>(vhA, vhO + i);

                    vm = vB1 * vm + vOmb1 * vg;
                    vv = vB2 * vv + vOmb2 * (vg * vg);
                    vvh = System.Numerics.Vector.Max(vvh, vv);

                    vm.CopyTo(mA, mO + i);
                    vv.CopyTo(vA, vO + i);
                    vvh.CopyTo(vhA, vhO + i);

                    var denom = System.Numerics.Vector.SquareRoot(vvh * vInvBc2) + vEps;
                    (vp - vStep * (vm / denom)).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double mi = beta1 * mA[mO + i] + omb1 * g;
                double vi = beta2 * vA[vO + i] + omb2 * g * g;
                double vhi = Math.Max(vhA[vhO + i], vi);
                mA[mO + i] = mi;
                vA[vO + i] = vi;
                vhA[vhO + i] = vhi;

                pA[pO + i] -= stepSize * (mi / (Math.Sqrt(vhi * invBc2) + epsilon));
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        m.IncrementVersion();
        v.IncrementVersion();
        vHat.IncrementVersion();
        return true;
    }
}
