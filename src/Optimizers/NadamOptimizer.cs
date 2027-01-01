using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Nesterov-accelerated Adaptive Moment Estimation (Nadam) optimization algorithm.
/// </summary>
/// <remarks>
/// <para>
/// Nadam combines the ideas of Adam (adaptive learning rates) and Nesterov accelerated gradient (NAG).
/// It adapts the learning rates of each parameter and incorporates momentum using Nesterov's method.
/// </para>
/// <para><b>For Beginners:</b>
/// Imagine you're rolling a smart ball down a hill. This ball can adjust its speed for different parts of the hill (adaptive learning rates),
/// and it can look ahead to anticipate slopes (Nesterov's method). This combination helps it find the lowest point more efficiently.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class NadamOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes this Nadam instance for the fused-compiled training kernel
    /// (Tensors <c>OptimizerType.Nadam</c> — Nesterov-accelerated Adam). No
    /// decoupled weight decay, so WeightDecay is 0. Declines (falls back to
    /// eager) when an adaptive LR or an unmappable scheduler is configured.
    /// Verified fused-vs-eager parity in FusedOptimizerParityTests.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.Nadam,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            0f, schedule);
        return true;
    }

    /// <summary>
    /// The options specific to the Nadam optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private NadamOptimizerOptions<T, TInput, TOutput> _options => (NadamOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the NadamOptimizer class.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This constructor sets up the Nadam optimizer with the provided options and dependencies.
    /// If no options are provided, it uses default settings.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like preparing your smart ball for the hill-rolling experiment. You're setting up its initial properties
    /// and deciding how it will adapt during its journey.
    /// </para>
    /// </remarks>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The Nadam-specific optimization options.</param>
    public NadamOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        NadamOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a Nadam optimizer for minimizing a plain function, with no model attached.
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
    public static NadamOptimizer<T, TInput, TOutput> CreateForFunction(
        NadamOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private NadamOptimizer(NadamOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters for the Nadam optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the initial learning rate and resets the time step counter.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like setting the initial speed of your smart ball and resetting its internal clock before it starts rolling.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        // Learning rate is now set by base class from options.InitialLearningRate
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the Nadam algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method implements the main optimization loop. It iterates through the data, calculating gradients,
    /// updating the momentum and adaptive learning rates, and adjusting the model parameters accordingly.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is the actual process of rolling your smart ball down the hill. In each step, you're calculating which way
    /// the ball should roll (gradient), how fast it's moving (momentum), and how it should adapt its speed (adaptive learning rates).
    /// You keep doing this until the ball finds the lowest point or you've rolled it enough times.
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
        // Clear the tape-side moments / step so a reused optimizer instance starts a
        // new run with fresh Nadam state instead of resuming the previous run's.
        _tapeM.Clear();
        _tapeV2.Clear();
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
    /// Updates the current solution based on the calculated gradient using the Nadam algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method applies the Nadam update rule to adjust the model parameters. It uses both momentum
    /// and adaptive learning rates, incorporating Nesterov's accelerated gradient.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like adjusting the ball's position based on its current speed, the slope it's on, and its ability
    /// to look ahead. It's a complex calculation that helps the ball move more efficiently towards the lowest point.
    /// </para>
    /// </remarks>
    /// <param name="currentSolution">The current model solution.</param>
    /// <param name="gradient">The calculated gradient.</param>
    /// <returns>An updated symbolic model with improved coefficients.</returns>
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

    // Per-parameter Nadam state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV2 = new(TensorReferenceComparer<Tensor<T>>.Instance);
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
        // Dozat (2016), Alg. 8 with constant momentum: the momentum term is bias-corrected with 1 - beta1^(t+1) (it
        // stands for the NEXT step's momentum), the gradient term with 1 - beta1^t. Using 1 - beta1^t for both made
        // the first steps up to ~2x off the fused kernel and the paper.
        double bc1Val = 1.0 - Math.Pow(_options.Beta1, _tapeStep);
        double bc1NextVal = 1.0 - Math.Pow(_options.Beta1, _tapeStep + 1);
        double bc2Val = 1.0 - Math.Pow(_options.Beta2, _tapeStep);
        T biasCorrectionM = NumOps.FromDouble(bc1Val);
        T biasCorrectionMNext = NumOps.FromDouble(bc1NextVal);
        T biasCorrectionV = NumOps.FromDouble(bc2Val);
        T nesterovFactor = NumOps.Divide(oneMinusBeta1, biasCorrectionM);

        // GPU-resident step; CPU fallback per-param when not GPU-resident.
        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuAdam
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryNadamStepMultiTensor", 2,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeM, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam)),
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeV2, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam))
                },
                (float)learningRateValue, (float)_options.Beta1, (float)_options.Beta2, (float)_options.Epsilon, 0f, _tapeStep)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // True sparse scatter NAdam: m + v + param at touched indices only.
            // Existing momentum can still move rows absent from this step; retain the full update in that case.
            if (!_tapeM.ContainsKey(param) && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeM.TryGetValue(param, out var mSp)) { mSp = new Tensor<T>(param._shape); _tapeM[param] = mSp; }
                if (!_tapeV2.TryGetValue(param, out var vSp)) { vSp = new Tensor<T>(param._shape); _tapeV2[param] = vSp; }
                double bc1 = 1.0 - Math.Pow(_options.Beta1, _tapeStep);
                double bc1Next = 1.0 - Math.Pow(_options.Beta1, _tapeStep + 1);
                double bc2 = 1.0 - Math.Pow(_options.Beta2, _tapeStep);
                if (SparseEmbeddingOptimizerHelpers.TryApplyNadamSparse(
                        param, mSp, vSp,
                        learningRateValue,
                        _options.Beta1, _options.Beta2, bc1, bc1Next, bc2,
                        _options.Epsilon, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeM.TryGetValue(param, out var m)) { m = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeM[param] = m; }
            if (!_tapeV2.TryGetValue(param, out var v)) { v = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeV2[param] = v; }

            if (gpuAdam && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryNadamStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)m, (Tensor<float>)(object)v,
                    (float)learningRateValue, (float)_options.Beta1, (float)_options.Beta2, (float)_options.Epsilon, 0f, _tapeStep))
                continue;

            if (TryStepHostSimd(param, grad, m, v, learningRateValue, _options.Beta1, _options.Beta2, _options.Epsilon, bc1Val, bc1NextVal, bc2Val))
                continue;

            // m = beta1 * m + (1 - beta1) * grad
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)), m);

            // v = beta2 * v + (1 - beta2) * grad^2
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(v, beta2), Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2)), v);

            // Bias-corrected estimates (the momentum look-ahead uses step t+1's correction)
            var mHat = Engine.TensorDivideScalar(m, biasCorrectionMNext);
            var vHat = Engine.TensorDivideScalar(v, biasCorrectionV);

            // Nesterov momentum term: mHatNesterov = beta1 * mHat + nesterovFactor * grad
            var mHatNesterov = Engine.TensorAdd(Engine.TensorMultiplyScalar(mHat, beta1), Engine.TensorMultiplyScalar(grad, nesterovFactor));

            // param -= lr * mHatNesterov / (sqrt(vHat) + epsilon)
            var denom = Engine.TensorAddScalar(Engine.TensorSqrt(vHat), epsilon);
            var update = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHatNesterov, denom), CurrentLearningRate);
            Engine.TensorSubtractInPlace(param, update);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> v,
        double lr, double beta1, double beta2, double epsilon, double bc1, double bc1Next, double bc2)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || m.Length != length || v.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !m.IsContiguous || !v.IsContiguous)
        {
            return false;
        }

        double invBc1Next = 1.0 / bc1Next;
        double invBc2 = 1.0 / bc2;
        double nesterovVal = (1.0 - beta1) / bc1;

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? mA = ((Tensor<float>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            float[]? vA = ((Tensor<float>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            if (pA is null || gA is null || mA is null || vA is null
                || pO < 0 || gO < 0 || mO < 0 || vO < 0
                || pO + length > pA.Length || gO + length > gA.Length || mO + length > mA.Length || vO + length > vA.Length)
            {
                return false;
            }

            float lrF = (float)lr;
            float b1F = (float)beta1;
            float oneMinusB1F = (float)(1.0 - beta1);
            float b2F = (float)beta2;
            float oneMinusB2F = (float)(1.0 - beta2);
            float epsF = (float)epsilon;
            float invBc1NextF = (float)invBc1Next;
            float invBc2F = (float)invBc2;
            float nesterovF = (float)nesterovVal;

            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<float>(lrF);
                var vB1 = new System.Numerics.Vector<float>(b1F);
                var vOneMinusB1 = new System.Numerics.Vector<float>(oneMinusB1F);
                var vB2 = new System.Numerics.Vector<float>(b2F);
                var vOneMinusB2 = new System.Numerics.Vector<float>(oneMinusB2F);
                var vEps = new System.Numerics.Vector<float>(epsF);
                var vInvBc1Next = new System.Numerics.Vector<float>(invBc1NextF);
                var vInvBc2 = new System.Numerics.Vector<float>(invBc2F);
                var vNesterov = new System.Numerics.Vector<float>(nesterovF);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var mVal = vB1 * new System.Numerics.Vector<float>(mA, mO + i) + vOneMinusB1 * g;
                    mVal.CopyTo(mA, mO + i);
                    var vVal = vB2 * new System.Numerics.Vector<float>(vA, vO + i) + vOneMinusB2 * (g * g);
                    vVal.CopyTo(vA, vO + i);

                    var mHatNesterov = vB1 * (mVal * vInvBc1Next) + vNesterov * g;
                    var denom = System.Numerics.Vector.SquareRoot(vVal * vInvBc2) + vEps;
                    var p = new System.Numerics.Vector<float>(pA, pO + i) - (mHatNesterov / denom) * vLr;
                    p.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float mVal = b1F * mA[mO + i] + oneMinusB1F * g;
                mA[mO + i] = mVal;
                float vVal = b2F * vA[vO + i] + oneMinusB2F * (g * g);
                vA[vO + i] = vVal;

                float mHatNesterov = b1F * (mVal * invBc1NextF) + nesterovF * g;
                float denom = (float)Math.Sqrt(vVal * invBc2F) + epsF;
                pA[pO + i] -= (mHatNesterov / denom) * lrF;
            }

            m.IncrementVersion();
            v.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? mA = ((Tensor<double>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            double[]? vA = ((Tensor<double>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            if (pA is null || gA is null || mA is null || vA is null
                || pO < 0 || gO < 0 || mO < 0 || vO < 0
                || pO + length > pA.Length || gO + length > gA.Length || mO + length > mA.Length || vO + length > vA.Length)
            {
                return false;
            }

            double oneMinusB1 = 1.0 - beta1;
            double oneMinusB2 = 1.0 - beta2;

            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<double>(lr);
                var vB1 = new System.Numerics.Vector<double>(beta1);
                var vOneMinusB1 = new System.Numerics.Vector<double>(oneMinusB1);
                var vB2 = new System.Numerics.Vector<double>(beta2);
                var vOneMinusB2 = new System.Numerics.Vector<double>(oneMinusB2);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                var vInvBc1Next = new System.Numerics.Vector<double>(invBc1Next);
                var vInvBc2 = new System.Numerics.Vector<double>(invBc2);
                var vNesterov = new System.Numerics.Vector<double>(nesterovVal);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var mVal = vB1 * new System.Numerics.Vector<double>(mA, mO + i) + vOneMinusB1 * g;
                    mVal.CopyTo(mA, mO + i);
                    var vVal = vB2 * new System.Numerics.Vector<double>(vA, vO + i) + vOneMinusB2 * (g * g);
                    vVal.CopyTo(vA, vO + i);

                    var mHatNesterov = vB1 * (mVal * vInvBc1Next) + vNesterov * g;
                    var denom = System.Numerics.Vector.SquareRoot(vVal * vInvBc2) + vEps;
                    var p = new System.Numerics.Vector<double>(pA, pO + i) - (mHatNesterov / denom) * vLr;
                    p.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double mVal = beta1 * mA[mO + i] + oneMinusB1 * g;
                mA[mO + i] = mVal;
                double vVal = beta2 * vA[vO + i] + oneMinusB2 * (g * g);
                vA[vO + i] = vVal;

                double mHatNesterov = beta1 * (mVal * invBc1Next) + nesterovVal * g;
                double denom = Math.Sqrt(vVal * invBc2) + epsilon;
                pA[pO + i] -= (mHatNesterov / denom) * lr;
            }

            m.IncrementVersion();
            v.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method adjusts the learning rate based on the performance of the current step compared to the previous step.
    /// If improvement is seen, the learning rate may be increased, otherwise it may be decreased.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like adjusting how fast your ball rolls based on whether it's getting closer to the bottom of the hill.
    /// If it's improving, you might let it roll a bit faster. If not, you might slow it down to be more careful.
    /// </para>
    /// </remarks>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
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
    /// Gets the current optimization algorithm options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method returns the current options used by the Nadam optimizer.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like checking your current smart ball rolling rules. It lets you see all the settings and strategies 
    /// you're currently using in your experiment.
    /// </para>
    /// </remarks>
    /// <returns>The current NadamOptimizerOptions object.</returns>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradients based on the current model, input data,
    /// and Nadam-specific parameters. This helps in efficiently reusing previously calculated gradients when possible.
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This is like creating a special label for each unique situation your smart ball encounters. It helps the ball
    /// remember and quickly recall how it should move in similar situations, making the whole process more efficient.
    /// </para>
    /// </remarks>
    /// <param name="model">The current symbolic model.</param>
    /// <param name="X">The input feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string that uniquely identifies the current gradient calculation scenario.</returns>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Nadam_{_options.Beta1}_{_options.Beta2}";
    }
}
