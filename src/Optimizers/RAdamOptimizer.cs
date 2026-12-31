using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements RAdam (Rectified Adam), the variant of Adam that rectifies the variance of the adaptive
/// learning rate instead of relying on a hand-tuned warmup schedule.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type of the model being optimized.</typeparam>
/// <typeparam name="TOutput">The output data type of the model being optimized.</typeparam>
/// <remarks>
/// <para>
/// Faithful to Algorithm 2 of "On the Variance of the Adaptive Learning Rate and Beyond"
/// (Liu, Jiang, He, Chen, Liu, Gao and Han; ICLR 2020; arXiv:1908.03265). Per step t:
/// </para>
/// <code>
/// rho_inf = 2 / (1 - beta2) - 1
/// m_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
/// v_t     = beta2 * v_{t-1} + (1 - beta2) * g_t^2
/// mHat_t  = m_t / (1 - beta1^t)
/// rho_t   = rho_inf - 2 * t * beta2^t / (1 - beta2^t)
/// if rho_t &gt; 4:
///     l_t   = sqrt((1 - beta2^t) / v_t)
///     r_t   = sqrt(((rho_t - 4)(rho_t - 2) rho_inf) / ((rho_inf - 4)(rho_inf - 2) rho_t))
///     theta = theta - alpha * r_t * mHat_t * l_t
/// else:
///     theta = theta - alpha * mHat_t
/// </code>
/// <para>
/// Both branches matter. The <c>else</c> branch is not a degenerate case to be optimized away: for the first
/// few steps the variance of the adaptive term is not merely large but undefined, so the algorithm deliberately
/// takes a plain (bias-corrected) momentum step with NO adaptive scaling at all. At the default beta2 = 0.999
/// that covers roughly the first four steps. Collapsing the two branches into one is the single easiest way to
/// get RAdam subtly wrong, because the resulting optimizer still trains -- just without the property the paper
/// exists to provide.
/// </para>
/// <para>
/// Epsilon is a numerical guard on the rectified branch only, matching the reference implementation. The paper's
/// l_t has no epsilon, and the un-rectified branch has no denominator to guard.
/// </para>
/// <para><b>For Beginners:</b> Adam decides how big a step to take for each individual parameter by looking at
/// how much that parameter's gradient has been bouncing around. Early in training there are only a few gradients
/// to judge from, so that measurement is unreliable -- and acting on an unreliable measurement is what makes Adam
/// unstable at the start. The usual fix is "warmup", where you manually start with a tiny learning rate and ramp
/// it up. RAdam works out mathematically how trustworthy the measurement currently is and scales the step by
/// that, and for the first few steps -- when it is not trustworthy at all -- it just takes an ordinary momentum
/// step instead. The result behaves like Adam-with-warmup without you having to tune a warmup schedule.</para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class RAdamOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// The options specific to the RAdam optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private RAdamOptimizerOptions<T, TInput, TOutput> _options => (RAdamOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the RAdamOptimizer class.
    /// </summary>
    /// <param name="model">The model whose parameters this optimizer updates.</param>
    /// <param name="options">The options for configuring the RAdam optimizer, or null for paper defaults.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the RAdam optimizer. Passing no options gives you the settings
    /// from the paper (learning rate 0.001, beta1 0.9, beta2 0.999), which are a good default for most models.
    /// </para>
    /// </remarks>
    public RAdamOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        RAdamOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Describes this RAdam optimizer for the compiled fused-training kernel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The Tensors fused kernel implements RAdam directly as
    /// <see cref="Tensors.Engines.Compilation.OptimizerType.RAdam"/>, including the rectification term and the
    /// un-rectified momentum branch, so the mapping is one-to-one with the eager
    /// <see cref="Step"/> path -- same formula, same epsilon placement,
    /// same step counter semantics.
    /// </para>
    /// <para>
    /// Declines (returns false) when an outer adaptive learning rate or an unsupported LR scheduler is
    /// configured, because those change the learning rate after the plan has baked it in -- exactly like the
    /// Adam, AdaMax and AMSGrad specs.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.RAdam,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            0f, schedule);
        return true;
    }

    /// <summary>
    /// Initializes the adaptive parameters used by the RAdam optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This resets the learning rate and time step to their starting values,
    /// preparing the optimizer for a new optimization run.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        // Learning rate is set by the base class from options.InitialLearningRate.
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the RAdam algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the main optimization loop. It repeatedly updates the solution using
    /// RAdam steps until it converges or hits a stopping condition.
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
        // Reset the NN tape-side state. It uses
        // parameter-tensor-keyed dictionaries plus a separate _tapeStep counter that PERSIST across Optimize
        // calls on the same optimizer instance. Without this clear, a second Optimize call would carry the
        // prior run's moments AND -- critically for RAdam -- a pre-advanced step counter, which drives the
        // rectification term. A carried-over counter would silently skip the un-rectified warmup phase that
        // is the entire point of this optimizer.
        _tapeM.Clear();
        _tapeV.Clear();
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
                return CreateOptimizationResult(bestStepData, inputData);
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Updates the current solution using the RAdam update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The gradient of the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution which synthesizes a
        // TapeStepContext and delegates to Step (one source of truth, matches PyTorch/TF/JAX).
        // Non-NN solutions (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient);
    }

    /// <summary>
    /// Computes the rectification scalars for the current step.
    /// </summary>
    /// <param name="step">The 1-based time step t.</param>
    /// <param name="rectified">True when rho_t &gt; 4 and the adaptive term may be used.</param>
    /// <param name="rt">The rectification factor r_t; meaningless (and unused) when not rectified.</param>
    /// <remarks>
    /// <para>
    /// Decides when the adaptive term switches on. These are the rho_inf / rho_t / r_t lines of Algorithm 2 and depend only
    /// on beta2 and the step count -- never on the parameters -- so they are computed once per step, not per
    /// element.
    /// </para>
    /// </remarks>
    private void ComputeRectification(int step, out bool rectified, out double rt)
    {
        double beta2 = _options.Beta2;
        double bc2 = 1.0 - Math.Pow(beta2, step);
        double rhoInf = 2.0 / (1.0 - beta2) - 1.0;
        double rhoT = rhoInf - 2.0 * step * Math.Pow(beta2, step) / bc2;

        rectified = rhoT > 4.0;
        rt = rectified
            ? Math.Sqrt(((rhoT - 4.0) * (rhoT - 2.0) * rhoInf) /
                        ((rhoInf - 4.0) * (rhoInf - 2.0) * rhoT))
            : 0.0;
    }

    // Per-parameter RAdam state for tape-based (neural-network) training.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);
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
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _tapeStep));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _tapeStep));

        ComputeRectification(_tapeStep, out bool rectified, out double rt);
        T scaledLr = rectified
            ? NumOps.Multiply(CurrentLearningRate, NumOps.FromDouble(rt))
            : CurrentLearningRate;

        bool gpuState = typeof(T) == typeof(float)
            && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        var gpuEngine = gpuState ? Engine as AiDotNet.Tensors.Engines.DirectGpuTensorEngine : null;
        using var gpuOp = gpuEngine?.EnterGpuOp();

        foreach (var param in context.Parameters)
        {
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var m = GetOrCreateShapedOptimizerStateTensor(_tapeM, param, gpuState);
            var v = GetOrCreateShapedOptimizerStateTensor(_tapeV, param, gpuState);

            if (TryFusedHostRAdamStep(param, grad, m, v,
                NumOps.ToDouble(scaledLr), _options.Beta1, _options.Beta2,
                1.0 - Math.Pow(_options.Beta1, _tapeStep), 1.0 - Math.Pow(_options.Beta2, _tapeStep),
                _options.Epsilon, rectified))
                continue;

            using var scope = TensorScope.Begin();

            // m = beta1 * m + (1 - beta1) * grad
            Engine.TensorCopy(
                Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)),
                m);

            // v = beta2 * v + (1 - beta2) * grad^2
            Engine.TensorCopy(
                Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(v, beta2),
                    Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2)),
                v);

            // mHat = m / (1 - beta1^t)
            var mHat = Engine.TensorDivideScalar(m, biasCorrection1);

            Tensor<T> update;
            if (rectified)
            {
                // update = lr * r_t * mHat / (sqrt(v / (1 - beta2^t)) + epsilon)
                var denom = Engine.TensorAddScalar(
                    Engine.TensorSqrt(Engine.TensorDivideScalar(v, biasCorrection2)),
                    epsilon);
                update = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHat, denom), scaledLr);
            }
            else
            {
                // Un-rectified phase: plain bias-corrected momentum step, no adaptive scaling.
                update = Engine.TensorMultiplyScalar(mHat, scaledLr);
            }

            Engine.TensorSubtractInPlace(param, update);
        }
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adjusts the learning rate between epochs based on whether the model is
    /// improving. It is switched off by default, because RAdam's own rectification already handles the part of
    /// training that most needs learning-rate care.</para>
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
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Restores the optimizer's state from a byte array previously created by <see cref="Serialize"/>.
    /// </summary>
    /// <param name="data">The byte array containing the serialized optimizer state.</param>
    /// <summary>
    /// Generates a unique key for caching gradients based on the current state of the optimizer and input data.
    /// </summary>
    /// <param name="model">The model being optimized.</param>
    /// <param name="X">The input data.</param>
    /// <param name="y">The target values.</param>
    /// <returns>A string that uniquely identifies the current optimization state for gradient caching.</returns>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_RAdam_{_options.Beta1}_{_options.Beta2}";
    }

    /// <summary>
    /// Zero-allocation, single-pass SIMD host RAdam update for contiguous <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostRAdamStep(
        Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> v,
        double scaledLr, double beta1, double beta2,
        double biasCorrection1, double biasCorrection2,
        double epsilon, bool rectified)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != m.Length || param.Length != v.Length
            || !param.IsContiguous || !grad.IsContiguous || !m.IsContiguous || !v.IsContiguous)
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<float>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var vA = ((Tensor<float>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length)
                || !CoversHostRange(vA, vO, length) || !CoversHostRange(gA, gO, length))
                return false;

            float b1 = (float)beta1;
            float omb1 = (float)(1.0 - beta1);
            float b2 = (float)beta2;
            float omb2 = (float)(1.0 - beta2);
            float stepSize = (float)(scaledLr / biasCorrection1);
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

                if (rectified)
                {
                    var vInvBc2 = new System.Numerics.Vector<float>(invBc2);
                    var vEps = new System.Numerics.Vector<float>(eps);
                    for (; i <= limit; i += vecLen)
                    {
                        var vp = new System.Numerics.Vector<float>(pA, pO + i);
                        var vg = new System.Numerics.Vector<float>(gA, gO + i);
                        var vm = new System.Numerics.Vector<float>(mA, mO + i);
                        var vv = new System.Numerics.Vector<float>(vA, vO + i);

                        vm = vB1 * vm + vOmb1 * vg;
                        vv = vB2 * vv + vOmb2 * (vg * vg);
                        vm.CopyTo(mA, mO + i);
                        vv.CopyTo(vA, vO + i);

                        var denom = System.Numerics.Vector.SquareRoot(vv * vInvBc2) + vEps;
                        (vp - vStep * (vm / denom)).CopyTo(pA, pO + i);
                    }
                }
                else
                {
                    for (; i <= limit; i += vecLen)
                    {
                        var vp = new System.Numerics.Vector<float>(pA, pO + i);
                        var vg = new System.Numerics.Vector<float>(gA, gO + i);
                        var vm = new System.Numerics.Vector<float>(mA, mO + i);
                        var vv = new System.Numerics.Vector<float>(vA, vO + i);

                        vm = vB1 * vm + vOmb1 * vg;
                        vv = vB2 * vv + vOmb2 * (vg * vg);
                        vm.CopyTo(mA, mO + i);
                        vv.CopyTo(vA, vO + i);

                        (vp - vStep * vm).CopyTo(pA, pO + i);
                    }
                }
            }
            if (rectified)
            {
                for (; i < length; i++)
                {
                    float g = gA[gO + i];
                    float mi = b1 * mA[mO + i] + omb1 * g;
                    float vi = b2 * vA[vO + i] + omb2 * g * g;
                    mA[mO + i] = mi;
                    vA[vO + i] = vi;

                    pA[pO + i] -= stepSize * (mi / ((float)Math.Sqrt(vi * invBc2) + eps));
                }
            }
            else
            {
                for (; i < length; i++)
                {
                    float g = gA[gO + i];
                    float mi = b1 * mA[mO + i] + omb1 * g;
                    float vi = b2 * vA[vO + i] + omb2 * g * g;
                    mA[mO + i] = mi;
                    vA[vO + i] = vi;

                    pA[pO + i] -= stepSize * mi;
                }
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<double>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var vA = ((Tensor<double>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length)
                || !CoversHostRange(vA, vO, length) || !CoversHostRange(gA, gO, length))
                return false;

            double omb1 = 1.0 - beta1;
            double omb2 = 1.0 - beta2;
            double stepSize = scaledLr / biasCorrection1;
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

                if (rectified)
                {
                    var vInvBc2 = new System.Numerics.Vector<double>(invBc2);
                    var vEps = new System.Numerics.Vector<double>(epsilon);
                    for (; i <= limit; i += vecLen)
                    {
                        var vp = new System.Numerics.Vector<double>(pA, pO + i);
                        var vg = new System.Numerics.Vector<double>(gA, gO + i);
                        var vm = new System.Numerics.Vector<double>(mA, mO + i);
                        var vv = new System.Numerics.Vector<double>(vA, vO + i);

                        vm = vB1 * vm + vOmb1 * vg;
                        vv = vB2 * vv + vOmb2 * (vg * vg);
                        vm.CopyTo(mA, mO + i);
                        vv.CopyTo(vA, vO + i);

                        var denom = System.Numerics.Vector.SquareRoot(vv * vInvBc2) + vEps;
                        (vp - vStep * (vm / denom)).CopyTo(pA, pO + i);
                    }
                }
                else
                {
                    for (; i <= limit; i += vecLen)
                    {
                        var vp = new System.Numerics.Vector<double>(pA, pO + i);
                        var vg = new System.Numerics.Vector<double>(gA, gO + i);
                        var vm = new System.Numerics.Vector<double>(mA, mO + i);
                        var vv = new System.Numerics.Vector<double>(vA, vO + i);

                        vm = vB1 * vm + vOmb1 * vg;
                        vv = vB2 * vv + vOmb2 * (vg * vg);
                        vm.CopyTo(mA, mO + i);
                        vv.CopyTo(vA, vO + i);

                        (vp - vStep * vm).CopyTo(pA, pO + i);
                    }
                }
            }
            if (rectified)
            {
                for (; i < length; i++)
                {
                    double g = gA[gO + i];
                    double mi = beta1 * mA[mO + i] + omb1 * g;
                    double vi = beta2 * vA[vO + i] + omb2 * g * g;
                    mA[mO + i] = mi;
                    vA[vO + i] = vi;

                    pA[pO + i] -= stepSize * (mi / (Math.Sqrt(vi * invBc2) + epsilon));
                }
            }
            else
            {
                for (; i < length; i++)
                {
                    double g = gA[gO + i];
                    double mi = beta1 * mA[mO + i] + omb1 * g;
                    double vi = beta2 * vA[vO + i] + omb2 * g * g;
                    mA[mO + i] = mi;
                    vA[vO + i] = vi;

                    pA[pO + i] -= stepSize * mi;
                }
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        m.IncrementVersion();
        v.IncrementVersion();
        return true;
    }
}
