using AiDotNet.Helpers;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using Newtonsoft.Json;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the LAMB (Layer-wise Adaptive Moments for Batch training) optimization algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// LAMB combines Adam's adaptive learning rates with LARS's layer-wise scaling, enabling
/// training with extremely large batch sizes (up to 32K) while maintaining accuracy.
/// </para>
/// <para><b>Key Formula:</b></para>
/// <code>
/// var batchSize = 32;
/// m = beta1 * m + (1 - beta1) * g
/// v = beta2 * v + (1 - beta2) * g^2
/// m_hat = m / (1 - beta1^t)
/// v_hat = v / (1 - beta2^t)
/// r = m_hat / (sqrt(v_hat) + epsilon) + weight_decay * w
/// trust_ratio = ||w|| / ||r||
/// w = w - lr * trust_ratio * r
/// </code>
/// <para><b>For Beginners:</b> LAMB is the optimizer of choice for training large language models
/// like BERT with massive batch sizes. It works by:
/// <list type="number">
/// <item>Computing Adam-style updates (momentum + adaptive learning rates)</item>
/// <item>Adding weight decay to prevent overfitting</item>
/// <item>Scaling the update per-layer based on weight/update magnitude ratios</item>
/// </list>
/// This combination allows training to scale linearly with batch size while maintaining
/// the same final accuracy as small-batch training.
/// </para>
/// <para>
/// Based on the paper "Large Batch Optimization for Deep Learning: Training BERT in 76 minutes"
/// by You et al. (2019).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var batchSize = 32;
/// // For BERT-style transformer training
/// var options = new LAMBOptimizerOptions&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;
/// {
///     InitialLearningRate = 0.00176 * Math.Sqrt(batchSize / 256.0),
///     Beta1 = 0.9,
///     Beta2 = 0.999,
///     WeightDecay = 0.01,
///     WarmupEpochs = 1
/// };
/// var model = new SimpleRegression&lt;float&gt;();
/// var optimizer = new LAMBOptimizer&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;(model, options);
/// </code>
/// </example>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class LAMBOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// LAMB does not map to the fused kernel. Two measured differences keep it eager:
    /// <list type="bullet">
    /// <item>The kernel computes the unclamped trust ratio ||w|| / ||r||, while LAMB clips it at MaxTrustRatio (10) by
    /// default: 2.9e-4 divergence over 40 steps against 6.7e-7 for the Adam control.</item>
    /// <item>Even unclamped, the per-tensor trust ratio amplifies rounding differences. Divergence is at the Adam
    /// control's level for 20 steps (6e-8 after one step, 3e-6 after twenty) and then grows to 4.6e-5 to over 1e-4
    /// by step 40, varying between runs, so the mapping cannot hold a parity bound.</item>
    /// </list>
    /// FusedOptimizerParityTests pins the decline; revisit once the Tensors kernel clamps and its norm reductions
    /// match the eager ones.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        return false;
    }

    /// <summary>
    /// The options specific to the LAMB optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private LAMBOptimizerOptions<T, TInput, TOutput> _options => (LAMBOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// The current time step (iteration count).
    /// </summary>
    private int _t;

    /// <summary>
    /// The total number of warmup steps.
    /// </summary>
    private int _warmupSteps;

    /// <summary>
    /// Initializes a new instance of the LAMBOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the LAMB optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the LAMB optimizer. Key parameters:
    /// <list type="bullet">
    /// <item>Learning rate: Use sqrt scaling (base_lr * sqrt(batch_size / 256))</item>
    /// <item>Beta1/Beta2: Keep at 0.9/0.999 for most cases</item>
    /// <item>Weight decay: 0.01 is typical for transformers</item>
    /// </list>
    /// </para>
    /// </remarks>
    public LAMBOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        LAMBOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        _t = 0;
        _warmupSteps = 0;

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a LAMB optimizer for minimizing a plain function, with no model attached.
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
    public static LAMBOptimizer<T, TInput, TOutput> CreateForFunction(
        LAMBOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    /// <summary>
    /// Initializes the adaptive parameters used by the LAMB optimizer.
    /// </summary>
    protected override void InitializeAdaptiveParameters()
    {
        // Base learning rate is handled by base class
    }

    /// <summary>
    /// Gets the current weight decay coefficient.
    /// </summary>
    public double WeightDecay => _options.WeightDecay;

    /// <summary>
    /// Gets the current beta1 value.
    /// </summary>
    public double Beta1 => _options.Beta1;

    /// <summary>
    /// Gets the current beta2 value.
    /// </summary>
    public double Beta2 => _options.Beta2;

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the LAMB algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization.</param>
    /// <returns>The result of the optimization process.</returns>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Initialize with random solution
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        _t = 0;

        // Calculate warmup steps based on data size and batch size
        int stepsPerEpoch = (int)Math.Ceiling((double)GetDataSize(inputData) / _options.BatchSize);
        _warmupSteps = _options.WarmupEpochs * stepsPerEpoch;

        // Initialize parameters
        InitializeAdaptiveParameters();

        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            // Notify sampler of new epoch
            NotifyEpochStart(epoch);

            // Create batcher for the current epoch
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                _t++;

                // Calculate gradient on the batch
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);

                var newSolution = UpdateSolution(currentSolution, gradient);

                currentSolution = newSolution;
            }

            // Evaluate after processing all batches in the epoch
            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);
            UpdateAdaptiveParameters(currentStepData, previousStepData);

            // Check early stopping criteria
            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                return CreateOptimizationResult(bestStepData, inputData);
            }

            // Check convergence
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
    /// Gets the learning rate with warmup applied.
    /// </summary>
    private double GetWarmupLearningRate()
    {
        // An attached schedule owns the rate, as it does for every other optimizer: the base advances it per
        // batch and GetCurrentLearningRate reports it. LAMB read only InitialLearningRate here, so a recipe's
        // warmup or decay was installed and silently ignored, and GetCurrentLearningRate described a rate LAMB
        // was not using (S4's 32-step warmup never ran; the full 0.005 overshot its first steps).
        if (LearningRateScheduler is not null)
            return GetCurrentLearningRate();

        if (_t < _warmupSteps && _warmupSteps > 0)
        {
            // Linear warmup
            return _options.InitialLearningRate * (double)_t / _warmupSteps;
        }
        return _options.InitialLearningRate;
    }

    /// <summary>
    /// Updates the current solution using the LAMB update rule.
    /// </summary>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(
        IFullModel<T, TInput, TOutput> currentSolution,
        Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution
        // which synthesizes a TapeStepContext and delegates to Step
        // (one source of truth, matches PyTorch/TF/JAX). Other solutions
        // (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient, _options.LayerBoundaries, _options.SkipTrustRatioLayers);
    }

    /// <summary>
    /// The LAMB step scale baseLr * trust ratio, with trust ratio ||w|| / ||r||: 1 when either norm is zero (the
    /// reference implementations and the fused kernel; Adam's epsilon is not a norm threshold), clipped to
    /// MaxTrustRatio when ClipTrustRatio is set. Both norms are positive past the guard, so the ratio is never
    /// negative and needs no floor. One scalar per layer or parameter tensor.
    /// </summary>
    private T LambStepScale(T baseLr, T paramNorm, T updateNorm, T maxTrustRatio)
    {
        if (!NumOps.GreaterThan(paramNorm, NumOps.Zero) || !NumOps.GreaterThan(updateNorm, NumOps.Zero))
        {
            return baseLr;
        }

        T trustRatio = NumOps.Divide(paramNorm, updateNorm);
        if (_options.ClipTrustRatio && NumOps.GreaterThan(trustRatio, maxTrustRatio))
        {
            trustRatio = maxTrustRatio;
        }

        return NumOps.Multiply(baseLr, trustRatio);
    }

    // Per-parameter LAMB state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    /// <remarks>
    /// The reference this class follows (timm's Lamb) keeps one step count per parameter group: a parameter without a
    /// gradient is skipped, and the bias correction of every parameter uses the group's count.
    /// </remarks>
    private protected override bool CountsStepsPerParameter => false;

    /// <inheritdoc />
    internal override bool ScalesByParameterNorms => true;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1.0 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1.0 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T maxTrustRatio = NumOps.FromDouble(_options.MaxTrustRatio);
        T baseLr = NumOps.FromDouble(GetWarmupLearningRate());

        T biasCorrection1 = _options.UseBiasCorrection
            ? NumOps.FromDouble(1.0 - Math.Pow(_options.Beta1, _tapeStep))
            : NumOps.One;
        T biasCorrection2 = _options.UseBiasCorrection
            ? NumOps.FromDouble(1.0 - Math.Pow(_options.Beta2, _tapeStep))
            : NumOps.One;

        // NOTE: the CUDA lamb_update kernel computes the layer-wise trust ratio
        // (||w|| / ||update||) with a different convention than this CPU
        // implementation (parity harness ~6e-4 at step 1), so the fused kernel
        // is NOT wired for LAMB — it would silently change training dynamics.
        // Instead, keep moments GPU-resident and compute norms/trust-ratio on-device
        // so there is zero per-parameter D2H synchronization stall.
        bool gpuResident = typeof(T) == typeof(float)
            && AiDotNetEngine.Current is DirectGpuTensorEngine;
        var gpuEngine = gpuResident ? AiDotNetEngine.Current as DirectGpuTensorEngine : null;
        using var gpuOp = gpuEngine?.EnterGpuOp();

        double baseLrValue = NumOps.ToDouble(baseLr);
        double biasCorrection1Value = NumOps.ToDouble(biasCorrection1);
        double biasCorrection2Value = NumOps.ToDouble(biasCorrection2);
        var shardNorms = ShardNorms;
        List<(Tensor<T> Parameter, Tensor<T> M, Tensor<T> V, T Decay)>? splitParameters = null;
        int layerIndex = -1;
        foreach (var param in context.Parameters)
        {
            layerIndex++;
            if (param.Length == 0)
                continue;

            // True sparse fast path: scatter LAMB step at touched embedding-table rows
            // only. ‖p‖₂ via one full-param read; Adam math + ‖update‖₂² collected only
            // at touched indices. The trust ratio is exact since untouched indices have
            // zero update so ‖update_sparse‖₂ = ‖update_dense‖₂.
            //
            // ClipTrustRatio bail: the helper has no way to honor a MaxTrustRatio clamp,
            // so callers configured with ClipTrustRatio=true would get an un-clamped
            // sparse step that diverges from the dense branch's clipped step. The
            // helper itself also bails when WeightDecay != 0 (untouched rows would
            // stop decaying); checking it here too lets the dense branch handle the
            // weight-decay case without an extra helper-internal failure path.
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param)
                && !_options.ClipTrustRatio
                && _options.WeightDecay == 0.0)
            {
                var mSp = _tapeM.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                var vSp = _tapeV.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                if (SparseEmbeddingOptimizerHelpers.TryApplyLambSparse(
                        param, mSp, vSp,
                        baseLrValue,
                        _options.Beta1, _options.Beta2,
                        biasCorrection1Value, biasCorrection2Value,
                        _options.Epsilon, _options.WeightDecay))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var m = _tapeM.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
            var v = _tapeV.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));

            // ExcludeBiasFromWeightDecay: biases and normalization scales/shifts are the rank <= 1 parameters (the same
            // rule timm uses to build its no-decay group), and they take no decay. A segment of a sharded parameter is
            // flat, so its parameter's rank decides.
            int parameterRank = shardNorms?.ParameterRank(param) ?? param.Rank;
            double parameterDecayValue = _options.ExcludeBiasFromWeightDecay && parameterRank <= 1 && !StepsJoinedParameters
                ? 0.0
                : WeightDecayOf(param, _options.WeightDecay);

            if ((shardNorms is null || !shardNorms.IsSplit(param))
                && TryFusedHostLambStep(
                    param, grad, m, v,
                    baseLrValue, _options.Beta1, _options.Beta2,
                    biasCorrection1Value, biasCorrection2Value,
                    _options.Epsilon, parameterDecayValue,
                    _options.ClipTrustRatio, _options.MaxTrustRatio,
                    IsExemptJoinedLayer(layerIndex)))
            {
                continue;
            }

            using var scope = TensorScope.Begin();

            // Update moments
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)), m);
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(v, beta2), Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2)), v);

            T parameterDecay = NumOps.FromDouble(parameterDecayValue);
            var fullUpdate = LambUpdate(param, m, v, biasCorrection1, biasCorrection2, epsilon, parameterDecay);

            if (shardNorms is not null && shardNorms.IsSplit(param))
            {
                // Other ranks hold the rest of this parameter: the trust ratio needs the norms of all of it.
                shardNorms.SetSquares(
                    param,
                    SparseEmbeddingOptimizerHelpers.SumOfSquares(param),
                    SparseEmbeddingOptimizerHelpers.SumOfSquares(fullUpdate));
                (splitParameters ??= new List<(Tensor<T>, Tensor<T>, Tensor<T>, T)>()).Add((param, m, v, parameterDecay));
                continue;
            }

            // LAMB trust ratio: ||param|| / ||fullUpdate||, falling back to 1 when either norm is zero,
            // computed 100% on-device with zero D2H host sync.
            var wNorm = ComputeOnDeviceL2Norm(Engine, param);
            var rNorm = ComputeOnDeviceL2Norm(Engine, fullUpdate);
            var wPos = Engine.TensorGreaterThan(wNorm, NumOps.Zero);
            var rPos = Engine.TensorGreaterThan(rNorm, NumOps.Zero);
            var ones = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(wNorm, NumOps.Zero), NumOps.One);
            var safeRNorm = Engine.TensorWhere(rPos, rNorm, ones);
            var rawRatio = Engine.TensorDivide(wNorm, safeRNorm);
            if (_options.ClipTrustRatio)
            {
                rawRatio = Engine.TensorClamp(rawRatio, NumOps.Zero, maxTrustRatio);
            }

            var trustRatio = Engine.TensorWhere(wPos, Engine.TensorWhere(rPos, rawRatio, ones), ones);
            var stepScale = Engine.TensorMultiplyScalar(IsExemptJoinedLayer(layerIndex) ? ones : trustRatio, baseLr);

            // param -= baseLr * trustRatio * fullUpdate
            var scaledUpdate = Engine.TensorMultiply(fullUpdate, stepScale);
            Engine.TensorSubtractInPlace(param, scaledUpdate);
        }

        if (shardNorms is null) return;
        shardNorms.Reduce();
        if (splitParameters is null) return;
        foreach (var (param, m, v, decay) in splitParameters)
        {
            using var scope = TensorScope.Begin();
            var (paramNorm, updateNorm) = shardNorms.Norms(param);
            T stepScale = LambStepScale(baseLr, paramNorm, updateNorm, maxTrustRatio);
            var fullUpdate = LambUpdate(param, m, v, biasCorrection1, biasCorrection2, epsilon, decay);
            Engine.TensorSubtractInPlace(param, Engine.TensorMultiplyScalar(fullUpdate, stepScale));
        }
    }

    // LAMB's update before the trust ratio: the bias-corrected Adam direction plus weight decay.
    private Tensor<T> LambUpdate(
        Tensor<T> param, Tensor<T> m, Tensor<T> v, T biasCorrection1, T biasCorrection2, T epsilon, T weightDecay)
    {
        var mHat = Engine.TensorDivideScalar(m, biasCorrection1);
        var vHat = Engine.TensorDivideScalar(v, biasCorrection2);
        var adamUpdate = Engine.TensorDivide(mHat, Engine.TensorAddScalar(Engine.TensorSqrt(vHat), epsilon));
        return Engine.TensorAdd(adamUpdate, Engine.TensorMultiplyScalar(param, weightDecay));
    }

    /// <summary>
    /// Gets the size of the training data.
    /// </summary>
    private int GetDataSize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        if (inputData.XTrain is Matrix<T> matrix)
        {
            return matrix.Rows;
        }
        if (inputData.XTrain is Tensor<T> tensor && tensor.Shape.Length > 0)
        {
            return tensor.Shape[0];
        }
        return 1000;
    }

    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _t = 0;
    }


    /// <summary>
    /// Gets the current optimizer options.
    /// </summary>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_LAMB_{_options.InitialLearningRate}_{_options.Beta1}_{_options.Beta2}_{_options.WeightDecay}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    #endregion

    /// <summary>
    /// Zero-allocation, two-pass SIMD host LAMB update for contiguous <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostLambStep(
        Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> v,
        double baseLr, double beta1, double beta2,
        double biasCorrection1, double biasCorrection2,
        double epsilon, double weightDecay,
        bool clipTrustRatio, double maxTrustRatio,
        bool isExemptLayer)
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
            float invBc1 = (float)(1.0 / biasCorrection1);
            float invBc2 = (float)(1.0 / biasCorrection2);
            float eps = (float)epsilon;
            float wd = (float)weightDecay;

            double wNormSq = 0.0;
            double rNormSq = 0.0;

            // Pass 1: update m, v and accumulate ||param||^2 and ||fullUpdate||^2
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vB1 = new System.Numerics.Vector<float>(b1);
                var vOmb1 = new System.Numerics.Vector<float>(omb1);
                var vB2 = new System.Numerics.Vector<float>(b2);
                var vOmb2 = new System.Numerics.Vector<float>(omb2);
                var vInvBc1 = new System.Numerics.Vector<float>(invBc1);
                var vInvBc2 = new System.Numerics.Vector<float>(invBc2);
                var vEps = new System.Numerics.Vector<float>(eps);
                var vWd = new System.Numerics.Vector<float>(wd);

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

                    var mHat = vm * vInvBc1;
                    var vHat = vv * vInvBc2;
                    var fullUpdate = mHat / (System.Numerics.Vector.SquareRoot(vHat) + vEps) + vp * vWd;

                    wNormSq += System.Numerics.Vector.Dot(vp, vp);
                    rNormSq += System.Numerics.Vector.Dot(fullUpdate, fullUpdate);
                }
            }
            for (; i < length; i++)
            {
                float p = pA[pO + i];
                float g = gA[gO + i];
                float mi = b1 * mA[mO + i] + omb1 * g;
                float vi = b2 * vA[vO + i] + omb2 * g * g;
                mA[mO + i] = mi;
                vA[vO + i] = vi;

                float fullUpdate = (mi * invBc1) / ((float)Math.Sqrt(vi * invBc2) + eps) + p * wd;
                wNormSq += (double)p * p;
                rNormSq += (double)fullUpdate * fullUpdate;
            }

            double trustRatio = 1.0;
            if (!isExemptLayer && wNormSq > 0.0 && rNormSq > 0.0)
            {
                trustRatio = Math.Sqrt(wNormSq) / Math.Sqrt(rNormSq);
                if (clipTrustRatio)
                {
                    if (trustRatio < 0.0) trustRatio = 0.0;
                    else if (trustRatio > maxTrustRatio) trustRatio = maxTrustRatio;
                }
            }

            float stepScale = (float)(baseLr * trustRatio);

            // Pass 2: apply param -= stepScale * fullUpdate
            i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vInvBc1 = new System.Numerics.Vector<float>(invBc1);
                var vInvBc2 = new System.Numerics.Vector<float>(invBc2);
                var vEps = new System.Numerics.Vector<float>(eps);
                var vWd = new System.Numerics.Vector<float>(wd);
                var vScale = new System.Numerics.Vector<float>(stepScale);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<float>(pA, pO + i);
                    var vm = new System.Numerics.Vector<float>(mA, mO + i);
                    var vv = new System.Numerics.Vector<float>(vA, vO + i);

                    var fullUpdate = (vm * vInvBc1) / (System.Numerics.Vector.SquareRoot(vv * vInvBc2) + vEps) + vp * vWd;
                    (vp - vScale * fullUpdate).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                float p = pA[pO + i];
                float fullUpdate = (mA[mO + i] * invBc1) / ((float)Math.Sqrt(vA[vO + i] * invBc2) + eps) + p * wd;
                pA[pO + i] = p - stepScale * fullUpdate;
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
            double invBc1 = 1.0 / biasCorrection1;
            double invBc2 = 1.0 / biasCorrection2;

            double wNormSq = 0.0;
            double rNormSq = 0.0;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vB1 = new System.Numerics.Vector<double>(beta1);
                var vOmb1 = new System.Numerics.Vector<double>(omb1);
                var vB2 = new System.Numerics.Vector<double>(beta2);
                var vOmb2 = new System.Numerics.Vector<double>(omb2);
                var vInvBc1 = new System.Numerics.Vector<double>(invBc1);
                var vInvBc2 = new System.Numerics.Vector<double>(invBc2);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                var vWd = new System.Numerics.Vector<double>(weightDecay);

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

                    var fullUpdate = (vm * vInvBc1) / (System.Numerics.Vector.SquareRoot(vv * vInvBc2) + vEps) + vp * vWd;
                    wNormSq += System.Numerics.Vector.Dot(vp, vp);
                    rNormSq += System.Numerics.Vector.Dot(fullUpdate, fullUpdate);
                }
            }
            for (; i < length; i++)
            {
                double p = pA[pO + i];
                double g = gA[gO + i];
                double mi = beta1 * mA[mO + i] + omb1 * g;
                double vi = beta2 * vA[vO + i] + omb2 * g * g;
                mA[mO + i] = mi;
                vA[vO + i] = vi;

                double fullUpdate = (mi * invBc1) / (Math.Sqrt(vi * invBc2) + epsilon) + p * weightDecay;
                wNormSq += p * p;
                rNormSq += fullUpdate * fullUpdate;
            }

            double trustRatio = 1.0;
            if (!isExemptLayer && wNormSq > 0.0 && rNormSq > 0.0)
            {
                trustRatio = Math.Sqrt(wNormSq) / Math.Sqrt(rNormSq);
                if (clipTrustRatio)
                {
                    if (trustRatio < 0.0) trustRatio = 0.0;
                    else if (trustRatio > maxTrustRatio) trustRatio = maxTrustRatio;
                }
            }

            double stepScale = baseLr * trustRatio;

            i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vInvBc1 = new System.Numerics.Vector<double>(invBc1);
                var vInvBc2 = new System.Numerics.Vector<double>(invBc2);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                var vWd = new System.Numerics.Vector<double>(weightDecay);
                var vScale = new System.Numerics.Vector<double>(stepScale);

                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<double>(pA, pO + i);
                    var vm = new System.Numerics.Vector<double>(mA, mO + i);
                    var vv = new System.Numerics.Vector<double>(vA, vO + i);

                    var fullUpdate = (vm * vInvBc1) / (System.Numerics.Vector.SquareRoot(vv * vInvBc2) + vEps) + vp * vWd;
                    (vp - vScale * fullUpdate).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                double p = pA[pO + i];
                double fullUpdate = (mA[mO + i] * invBc1) / (Math.Sqrt(vA[vO + i] * invBc2) + epsilon) + p * weightDecay;
                pA[pO + i] = p - stepScale * fullUpdate;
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
