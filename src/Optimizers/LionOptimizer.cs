using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Lion (Evolved Sign Momentum) optimization algorithm for gradient-based optimization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Lion is a modern optimization algorithm discovered through symbolic program search that offers significant
/// advantages over traditional optimizers like Adam. It achieves 50% memory reduction by maintaining only a
/// single momentum state (compared to Adam's two states) while often achieving superior performance on large
/// transformer models and other deep learning architectures.
/// </para>
/// <para>
/// The algorithm uses sign-based gradient updates, which provides implicit regularization and better
/// generalization. Unlike Adam's magnitude-based updates, Lion focuses purely on the direction of gradients,
/// making it more robust to gradient scale variations and leading to more consistent training dynamics.
/// </para>
/// <para><b>For Beginners:</b> Lion is like a simplified but more powerful version of Adam. Instead of
/// carefully measuring how big each step should be (like Adam does), Lion only looks at which direction
/// to go and takes consistent-sized steps in that direction. This is like following a compass that only
/// shows direction - it's simpler, uses less memory, and often gets you to your destination faster.
/// Lion is particularly good for training large neural networks.</para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class LionOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes this Lion instance for the fused kernel (Tensors
    /// <c>OptimizerType.Lion</c> = <c>LionUpdateSimd(lr, b1, b2, wd)</c>):
    /// Beta1/Beta2 → β1/β2, WeightDecay → wd. No epsilon term. Declines (eager)
    /// on adaptive LR or an unmappable scheduler. Parity-gated.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.Lion,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, 0f, _options.WeightDecay, schedule);
        return true;
    }

    /// <summary>
    /// The options specific to the Lion optimizer.
    /// </summary>
    private LionOptimizerOptions<T, TInput, TOutput> _options;

    /// <summary>
    /// The current value of beta1 (interpolation momentum).
    /// </summary>
    private T _currentBeta1;

    /// <summary>
    /// The current value of beta2 (update momentum).
    /// </summary>
    private T _currentBeta2;

    /// <summary>
    /// Initializes a new instance of the LionOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the Lion optimizer.</param>
    /// <param name="engine">The computation engine (CPU or GPU) for vectorized operations.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the Lion optimizer with its initial configuration.
    /// Lion requires minimal tuning compared to other optimizers - the default settings work well
    /// for most deep learning problems. The main parameter you might want to adjust is the learning
    /// rate, which is typically set lower than Adam (around 1e-4 instead of 1e-3).</para>
    /// </remarks>
    public LionOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        LionOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {
        _options = options ?? new();
        _currentBeta1 = NumOps.Zero;
        _currentBeta2 = NumOps.Zero;

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a Lion optimizer for minimizing a plain function, with no model attached.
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
    public static LionOptimizer<T, TInput, TOutput> CreateForFunction(
        LionOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    /// <summary>
    /// Initializes the adaptive parameters used by the Lion optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the momentum factors.
    /// Lion typically uses fixed values for these parameters, but they can be made adaptive if needed.
    /// Learning rate is handled by the base class and synced with any configured scheduler.</para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        // Learning rate is handled by base class (synced with scheduler)
        _currentBeta1 = NumOps.FromDouble(_options.Beta1);
        _currentBeta2 = NumOps.FromDouble(_options.Beta2);
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the Lion algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the main learning process. It repeatedly improves the model's
    /// parameters using the Lion algorithm. Lion's sign-based updates make it particularly efficient
    /// for large-scale optimization problems, often converging faster than Adam while using less memory.</para>
    /// <para><b>DataLoader Integration:</b> This method uses the DataLoader API for efficient batch processing.
    /// It creates a batcher using <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.CreateBatcher"/>
    /// and notifies the sampler of epoch starts using
    /// <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.NotifyEpochStart"/>.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();

        InitializeAdaptiveParameters();

        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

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
                break;
            }

            // Check convergence against previousStepData (per-epoch progress),
            // not bestStepData. UpdateBestSolution above copies currentStepData
            // into bestStepData on the first iteration, so |best - current|
            // would always be 0 < tolerance and the optimiser would exit after
            // the first epoch. Issue #1340 / PR #1351 fix swept across the
            // optimizer suite.
            if (FitnessChangeBelow(previousStepData.FitnessScore, currentStepData.FitnessScore, _options.Tolerance))
            {
                break;
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method can adjust how the optimizer learns based on its recent performance.
    /// However, Lion typically works well with fixed parameters, so this is mainly useful for advanced scenarios.</para>
    /// </remarks>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        // Adaptive Beta1 updates (if enabled)
        if (_options.UseAdaptiveBeta1)
        {
            // Increase Beta1 (more smoothing) if fitness is improving, decrease (faster adaptation) otherwise
            if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                _currentBeta1 = NumOps.Multiply(_currentBeta1, NumOps.FromDouble(_options.Beta1IncreaseFactor));
            }
            else
            {
                _currentBeta1 = NumOps.Multiply(_currentBeta1, NumOps.FromDouble(_options.Beta1DecreaseFactor));
            }

            // Clamp to configured bounds
            _currentBeta1 = MathHelper.Max(NumOps.FromDouble(_options.MinBeta1),
                MathHelper.Min(NumOps.FromDouble(_options.MaxBeta1), _currentBeta1));
        }

        // Adaptive Beta2 updates (if enabled)
        if (_options.UseAdaptiveBeta2)
        {
            // Increase Beta2 (more stability) if fitness is improving, decrease otherwise
            if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                _currentBeta2 = NumOps.Multiply(_currentBeta2, NumOps.FromDouble(_options.Beta2IncreaseFactor));
            }
            else
            {
                _currentBeta2 = NumOps.Multiply(_currentBeta2, NumOps.FromDouble(_options.Beta2DecreaseFactor));
            }

            // Clamp to configured bounds
            _currentBeta2 = MathHelper.Max(NumOps.FromDouble(_options.MinBeta2),
                MathHelper.Min(NumOps.FromDouble(_options.MaxBeta2), _currentBeta2));
        }
    }

    /// <summary>
    /// Updates the current solution using the Lion update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The calculated gradient for the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method applies the Lion algorithm's unique approach to parameter updates.
    /// The algorithm works in three steps:
    /// 1. Interpolate between current gradient and past momentum
    /// 2. Take the sign of this interpolation and use it to update parameters
    /// 3. Update the momentum for the next iteration
    /// This sign-based approach is what makes Lion both simple and powerful.</para>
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

    // Per-parameter momentum for tape-based Lion training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeMomentum = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        var oneMinusBeta1 = NumOps.Subtract(NumOps.One, _currentBeta1);
        var oneMinusBeta2 = NumOps.Subtract(NumOps.One, _currentBeta2);

        // GPU-resident step: see AdamOptimizer.Step; falls back to the CPU
        // tensor-op path per-parameter when not GPU-resident.
        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        double beta1Value = NumOps.ToDouble(_currentBeta1);
        double beta2Value = NumOps.ToDouble(_currentBeta2);
        // The list step decays every parameter alike, so with exempt parameters each one is stepped by itself.
        bool uniformDecay = _options.WeightDecay == 0.0 || context.Parameters.All(p => WeightDecayOf(p, 1.0) == 1.0);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuAdam && uniformDecay
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryLionStepMultiTensor", 1,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeMomentum, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam))
                },
                (float)learningRateValue, (float)beta1Value, (float)beta2Value, (float)_options.WeightDecay)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            double parameterDecay = WeightDecayOf(param, _options.WeightDecay);
            // True sparse scatter Lion: m + param at touched indices only.
            // Existing momentum can still move rows absent from this step; retain the full update in that case.
            if (!_tapeMomentum.ContainsKey(param) && parameterDecay == 0.0 && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeMomentum.TryGetValue(param, out var mSp)) { mSp = new Tensor<T>(param._shape); _tapeMomentum[param] = mSp; }
                if (SparseEmbeddingOptimizerHelpers.TryApplyLionSparse(
                        param, mSp,
                        learningRateValue,
                        beta1Value, beta2Value,
                        parameterDecay))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeMomentum.TryGetValue(param, out var m)) { m = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeMomentum[param] = m; }

            if (gpuAdam && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryLionStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)m,
                    (float)learningRateValue, (float)beta1Value, (float)beta2Value, (float)parameterDecay))
                continue;

            if (TryStepHostSimd(param, grad, m, learningRateValue, beta1Value, beta2Value, parameterDecay))
                continue;

            // Interpolate: c = beta1 * m + (1 - beta1) * grad
            var interpolated = Engine.TensorAdd(Engine.TensorMultiplyScalar(m, _currentBeta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1));

            // Sign update
            var signUpdate = Engine.TensorSign(interpolated);

            // Weight decay: update += weightDecay * param
            if (parameterDecay != 0.0)
            {
                var decayTerm = Engine.TensorMultiplyScalar(param, NumOps.FromDouble(parameterDecay));
                Engine.TensorAddInPlace(signUpdate, decayTerm);
            }

            // param -= lr * update
            Engine.TensorSubtractInPlace(param, Engine.TensorMultiplyScalar(signUpdate, CurrentLearningRate));

            // Update momentum: m = beta2 * m + (1 - beta2) * grad
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(m, _currentBeta2), Engine.TensorMultiplyScalar(grad, oneMinusBeta2)), m);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> m, double lr, double beta1, double beta2, double weightDecay)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || m.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !m.IsContiguous)
        {
            return false;
        }

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? mA = ((Tensor<float>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            if (pA is null || gA is null || mA is null
                || pO < 0 || gO < 0 || mO < 0
                || pO + length > pA.Length || gO + length > gA.Length || mO + length > mA.Length)
            {
                return false;
            }

            float lrF = (float)lr;
            float b1F = (float)beta1;
            float oneMinusB1F = (float)(1.0 - beta1);
            float b2F = (float)beta2;
            float oneMinusB2F = (float)(1.0 - beta2);
            float wdF = (float)weightDecay;
            bool hasDecay = weightDecay != 0.0;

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
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                var vNegOne = new System.Numerics.Vector<float>(-1f);

                if (hasDecay)
                {
                    var vWd = new System.Numerics.Vector<float>(wdF);
                    for (; i <= simdEnd; i += vLen)
                    {
                        var g = new System.Numerics.Vector<float>(gA, gO + i);
                        var mOld = new System.Numerics.Vector<float>(mA, mO + i);
                        var c = vB1 * mOld + vOneMinusB1 * g;
                        var sign = System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.GreaterThan(c, vZero), vOne,
                            System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(c, vZero), vNegOne, vZero));

                        var p = new System.Numerics.Vector<float>(pA, pO + i);
                        p -= (sign + vWd * p) * vLr;
                        p.CopyTo(pA, pO + i);

                        var mNew = vB2 * mOld + vOneMinusB2 * g;
                        mNew.CopyTo(mA, mO + i);
                    }
                }
                else
                {
                    for (; i <= simdEnd; i += vLen)
                    {
                        var g = new System.Numerics.Vector<float>(gA, gO + i);
                        var mOld = new System.Numerics.Vector<float>(mA, mO + i);
                        var c = vB1 * mOld + vOneMinusB1 * g;
                        var sign = System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.GreaterThan(c, vZero), vOne,
                            System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(c, vZero), vNegOne, vZero));

                        var p = new System.Numerics.Vector<float>(pA, pO + i) - sign * vLr;
                        p.CopyTo(pA, pO + i);

                        var mNew = vB2 * mOld + vOneMinusB2 * g;
                        mNew.CopyTo(mA, mO + i);
                    }
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float mOld = mA[mO + i];
                float c = b1F * mOld + oneMinusB1F * g;
                float upd = c > 0f ? 1f : (c < 0f ? -1f : 0f);
                if (hasDecay)
                {
                    upd += wdF * pA[pO + i];
                }

                pA[pO + i] -= upd * lrF;
                mA[mO + i] = b2F * mOld + oneMinusB2F * g;
            }

            m.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? mA = ((Tensor<double>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            if (pA is null || gA is null || mA is null
                || pO < 0 || gO < 0 || mO < 0
                || pO + length > pA.Length || gO + length > gA.Length || mO + length > mA.Length)
            {
                return false;
            }

            double oneMinusB1 = 1.0 - beta1;
            double oneMinusB2 = 1.0 - beta2;
            bool hasDecay = weightDecay != 0.0;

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
                var vZero = System.Numerics.Vector<double>.Zero;
                var vOne = System.Numerics.Vector<double>.One;
                var vNegOne = new System.Numerics.Vector<double>(-1.0);

                if (hasDecay)
                {
                    var vWd = new System.Numerics.Vector<double>(weightDecay);
                    for (; i <= simdEnd; i += vLen)
                    {
                        var g = new System.Numerics.Vector<double>(gA, gO + i);
                        var mOld = new System.Numerics.Vector<double>(mA, mO + i);
                        var c = vB1 * mOld + vOneMinusB1 * g;
                        var sign = System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.GreaterThan(c, vZero), vOne,
                            System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(c, vZero), vNegOne, vZero));

                        var p = new System.Numerics.Vector<double>(pA, pO + i);
                        p -= (sign + vWd * p) * vLr;
                        p.CopyTo(pA, pO + i);

                        var mNew = vB2 * mOld + vOneMinusB2 * g;
                        mNew.CopyTo(mA, mO + i);
                    }
                }
                else
                {
                    for (; i <= simdEnd; i += vLen)
                    {
                        var g = new System.Numerics.Vector<double>(gA, gO + i);
                        var mOld = new System.Numerics.Vector<double>(mA, mO + i);
                        var c = vB1 * mOld + vOneMinusB1 * g;
                        var sign = System.Numerics.Vector.ConditionalSelect(
                            System.Numerics.Vector.GreaterThan(c, vZero), vOne,
                            System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(c, vZero), vNegOne, vZero));

                        var p = new System.Numerics.Vector<double>(pA, pO + i) - sign * vLr;
                        p.CopyTo(pA, pO + i);

                        var mNew = vB2 * mOld + vOneMinusB2 * g;
                        mNew.CopyTo(mA, mO + i);
                    }
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double mOld = mA[mO + i];
                double c = beta1 * mOld + oneMinusB1 * g;
                double upd = c > 0.0 ? 1.0 : (c < 0.0 ? -1.0 : 0.0);
                if (hasDecay)
                {
                    upd += weightDecay * pA[pO + i];
                }

                pA[pO + i] -= upd * lr;
                mA[mO + i] = beta2 * mOld + oneMinusB2 * g;
            }

            m.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }


    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is like resetting the optimizer's memory.
    /// It forgets all past momentum and starts fresh, which can be useful when you want to
    /// reuse the optimizer for a new problem or restart training from scratch.</para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        // Clear the tape-side fast-path momentum so a reused instance starts fresh.
        _tapeMomentum.Clear();
    }

    /// <summary>
    /// Updates the optimizer's options.
    /// </summary>
    /// <param name="options">The new options to be set.</param>
    /// <exception cref="ArgumentException">Thrown when the provided options are not of type LionOptimizerOptions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method allows you to change the optimizer's settings during training.
    /// However, Lion is designed to work well with fixed settings, so you typically won't need to change
    /// these mid-training.</para>
    /// </remarks>
    protected override void UpdateOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        if (options is LionOptimizerOptions<T, TInput, TOutput> lionOptions)
        {
            _options = lionOptions;
            InitializeAdaptiveParameters();
        }
        else
        {
            throw new ArgumentException("Invalid options type. Expected LionOptimizerOptions.");
        }
    }

    /// <summary>
    /// Gets the current optimizer options.
    /// </summary>
    /// <returns>The current LionOptimizerOptions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you check what settings the optimizer is currently using.
    /// It's useful for debugging or logging your training configuration.</para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    /// <param name="model">The symbolic model.</param>
    /// <param name="X">The input matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string key for gradient caching.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a unique identifier for a specific optimization scenario.
    /// It helps the optimizer efficiently store and retrieve previously calculated gradients, speeding up training.</para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Lion_{_options.InitialLearningRate}_{_options.MaxIterations}";
    }
}
