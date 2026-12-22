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
    /// The first moment vector (moving average of gradients).
    /// </summary>
    private Vector<T> _m;

    /// <summary>
    /// The second moment vector (moving average of squared gradients).
    /// </summary>
    private Vector<T> _v;

    /// <summary>
    /// The current time step (iteration count).
    /// </summary>
    private int _t;

    /// <summary>
    /// The total number of warmup steps.
    /// </summary>
    private int _warmupSteps;

    /// <summary>
    /// Previous first moment for reverse updates.
    /// </summary>
    private Vector<T>? _previousM;

    /// <summary>
    /// Previous second moment for reverse updates.
    /// </summary>
    private Vector<T>? _previousV;

    /// <summary>
    /// Previous step count for reverse updates.
    /// </summary>
    private int _previousT;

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
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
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
        var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();
        _m = new Vector<T>(parameters.Length);
        _v = new Vector<T>(parameters.Length);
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

                // Route through UpdateSolution (NOT UpdateSolutionWithLAMB
                // directly) so the #1413 NN-branch at line 394 actually
                // engages — calling UpdateSolutionWithLAMB here would skip
                // the INeuralNetwork<T> dispatch and force every NN model
                // through the legacy flat-vector path. UpdateSolution
                // applies GetWarmupLearningRate() internally on the non-NN
                // path so behaviour for non-NN solvers is unchanged.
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
    /// Updates the solution using the LAMB algorithm.
    /// </summary>
    private IFullModel<T, TInput, TOutput> UpdateSolutionWithLAMB(
        IFullModel<T, TInput, TOutput> currentSolution,
        Vector<T> gradient,
        double effectiveLr)
    {
        var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();

        // Get layer boundaries or treat as single layer
        var layerBoundaries = _options.LayerBoundaries ?? [parameters.Length];
        var skipLayers = new HashSet<int>(_options.SkipTrustRatioLayers ?? []);

        int layerStart = 0;
        var layerIndex = 0;

        // Pre-compute constants
        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1.0 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1.0 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);
        T baseLr = NumOps.FromDouble(effectiveLr);
        T maxTrustRatio = NumOps.FromDouble(_options.MaxTrustRatio);

        // Bias correction factors
        T biasCorrection1 = _options.UseBiasCorrection
            ? NumOps.FromDouble(1.0 - Math.Pow(_options.Beta1, _t))
            : NumOps.One;
        T biasCorrection2 = _options.UseBiasCorrection
            ? NumOps.FromDouble(1.0 - Math.Pow(_options.Beta2, _t))
            : NumOps.One;

        // Process each layer
        foreach (var layerEnd in layerBoundaries)
        {
            int layerSize = layerEnd - layerStart;
            if (layerSize <= 0)
            {
                layerIndex++;
                continue;
            }

            // Extract layer parameters, gradients, and moment vectors
            var layerParams = ExtractLayerVector(parameters, layerStart, layerSize);
            var layerGrad = ExtractLayerVector(gradient, layerStart, layerSize);
            var layerM = ExtractLayerVector(_m, layerStart, layerSize);
            var layerV = ExtractLayerVector(_v, layerStart, layerSize);

            // Update first moment: m = beta1 * m + (1 - beta1) * g
            var mScaled = (Vector<T>)Engine.Multiply(layerM, beta1);
            var gradScaled = (Vector<T>)Engine.Multiply(layerGrad, oneMinusBeta1);
            var newM = (Vector<T>)Engine.Add(mScaled, gradScaled);

            // Update second moment: v = beta2 * v + (1 - beta2) * g^2
            var gradSquared = (Vector<T>)Engine.Multiply(layerGrad, layerGrad);
            var vScaled = (Vector<T>)Engine.Multiply(layerV, beta2);
            var gradSquaredScaled = (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2);
            var newV = (Vector<T>)Engine.Add(vScaled, gradSquaredScaled);

            // Store updated moments
            UpdateLayerVector(_m, newM, layerStart, layerSize);
            UpdateLayerVector(_v, newV, layerStart, layerSize);

            // Bias correction
            var mHat = (Vector<T>)Engine.Divide(newM, biasCorrection1);
            var vHat = (Vector<T>)Engine.Divide(newV, biasCorrection2);

            // Compute Adam update: r = m_hat / (sqrt(v_hat) + epsilon)
            var vHatSqrt = (Vector<T>)Engine.Sqrt(vHat);
            var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, epsilon);
            var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
            var adamUpdate = (Vector<T>)Engine.Divide(mHat, denominator);

            // Add weight decay: r = r + weight_decay * w
            var weightDecayTerm = (Vector<T>)Engine.Multiply(layerParams, weightDecay);
            var fullUpdate = (Vector<T>)Engine.Add(adamUpdate, weightDecayTerm);

            // Trust ratio ||w|| / ||r|| for LAMB (1.0 for skipped layers, so the step is the base rate).
            T stepScale = skipLayers.Contains(layerIndex)
                ? baseLr
                : LambStepScale(baseLr, VectorHelper.L2Norm(layerParams), VectorHelper.L2Norm(fullUpdate),
                    maxTrustRatio);

            // Final update: w = w - lr * trust_ratio * r
            var scaledUpdate = (Vector<T>)Engine.Multiply(fullUpdate, stepScale);
            var newLayerParams = (Vector<T>)Engine.Subtract(layerParams, scaledUpdate);

            // Write back to parameters
            UpdateLayerVector(parameters, newLayerParams, layerStart, layerSize);

            layerStart = layerEnd;
            layerIndex++;
        }

        return InterfaceGuard.Parameterizable(currentSolution).WithParameters(parameters);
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
        // (one source of truth, matches PyTorch/TF/JAX). Non-NN solutions
        // (regression, clustering, classical models) keep the legacy
        // flat-vector path below for backward compatibility.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }
        return UpdateSolutionWithLAMB(currentSolution, gradient, GetWarmupLearningRate());
    }

    /// <summary>
    /// Updates a vector of parameters using the LAMB optimization algorithm.
    /// </summary>
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        }

        if (_m == null || _v == null || _m.Length != parameters.Length || _v.Length != parameters.Length)
        {
            _m = new Vector<T>(parameters.Length);
            _v = new Vector<T>(parameters.Length);
            _previousM = new Vector<T>(parameters.Length);
            _previousV = new Vector<T>(parameters.Length);
            _t = 0;
        }

        // Save pre-update state
        if (_previousM == null || _previousM.Length != parameters.Length)
        {
            _previousM = new Vector<T>(parameters.Length);
        }
        if (_previousV == null || _previousV.Length != parameters.Length)
        {
            _previousV = new Vector<T>(parameters.Length);
        }
        _m.AsSpan().CopyTo(_previousM.AsWritableSpan());
        _v.AsSpan().CopyTo(_previousV.AsWritableSpan());
        _previousT = _t;

        _t++;

        var effectiveLr = GetWarmupLearningRate();
        return UpdateParametersLAMB(parameters, gradient, effectiveLr);
    }

    /// <summary>
    /// Internal LAMB parameter update.
    /// </summary>
    private Vector<T> UpdateParametersLAMB(Vector<T> parameters, Vector<T> gradient, double effectiveLr)
    {
        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1.0 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1.0 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);
        T baseLr = NumOps.FromDouble(effectiveLr);
        T maxTrustRatio = NumOps.FromDouble(_options.MaxTrustRatio);

        // Bias correction
        T biasCorrection1 = _options.UseBiasCorrection
            ? NumOps.FromDouble(1.0 - Math.Pow(_options.Beta1, _t))
            : NumOps.One;
        T biasCorrection2 = _options.UseBiasCorrection
            ? NumOps.FromDouble(1.0 - Math.Pow(_options.Beta2, _t))
            : NumOps.One;

        // First pass: update moments in place and use the returned vector as temporary storage for
        // the full Adam-plus-decay update. LAMB needs its norm before it can apply the trust ratio.
        var engine = Engine;
        var p = parameters.AsTensor();
        var g = gradient.AsTensor();
        var mState = _m.AsTensor();
        var vState = _v.AsTensor();

        var m = engine.TensorAddScaled(mState, g, beta1, oneMinusBeta1);
        var v = engine.TensorAdd(
            engine.TensorMultiplyScalar(vState, beta2),
            engine.TensorMultiplyScalar(engine.TensorMultiply(g, g), oneMinusBeta2));
        engine.TensorCopy(m, mState);
        engine.TensorCopy(v, vState);

        var mHat = engine.TensorDivideScalar(m, biasCorrection1);
        var vHat = engine.TensorDivideScalar(v, biasCorrection2);
        var adamUpdate = engine.TensorDivide(mHat, engine.TensorAddScalar(engine.TensorSqrt(vHat), epsilon));
        var fullUpdate = engine.TensorAdd(adamUpdate, engine.TensorMultiplyScalar(p, weightDecay));

        // Trust ratio ||w|| / ||r||, then w - (lr * trust_ratio) * r.
        T stepScale = LambStepScale(baseLr, VectorHelper.L2Norm(parameters), VectorHelper.L2Norm(fullUpdate.AsVector()),
            maxTrustRatio);
        return engine.TensorSubtract(p, engine.TensorMultiplyScalar(fullUpdate, stepScale)).AsVector();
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
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);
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
        foreach (var param in context.Parameters)
        {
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

            using var scope = TensorScope.Begin();

            // Update moments
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)), m);
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(v, beta2), Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2)), v);

            // ExcludeBiasFromWeightDecay: biases and normalization scales/shifts are the rank <= 1 parameters (the same
            // rule timm uses to build its no-decay group), and they take no decay. A segment of a sharded parameter is
            // flat, so its parameter's rank decides.
            int parameterRank = shardNorms?.ParameterRank(param) ?? param.Rank;
            T parameterDecay = _options.ExcludeBiasFromWeightDecay && parameterRank <= 1 ? NumOps.Zero : weightDecay;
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
            var stepScale = Engine.TensorMultiplyScalar(trustRatio, baseLr);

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
            T stepScale = LambStepScale(baseLr, NumOps.FromDouble(paramNorm), NumOps.FromDouble(updateNorm), maxTrustRatio);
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
    /// Updates a matrix of parameters using the LAMB optimization algorithm.
    /// </summary>
    public override Matrix<T> UpdateParameters(Matrix<T> parameters, Matrix<T> gradient)
    {
        int totalSize = parameters.Rows * parameters.Columns;

        if (_m == null || _v == null || _m.Length != totalSize)
        {
            _m = new Vector<T>(totalSize);
            _v = new Vector<T>(totalSize);
            _t = 0;
        }

        _t++;

        // Flatten matrix to vector
        var paramVec = parameters.ToRowVector();
        var gradVec = gradient.ToRowVector();

        // Apply LAMB update
        var updatedVec = UpdateParametersLAMB(paramVec, gradVec, GetWarmupLearningRate());

        // Unflatten vector back to matrix
        var updatedMatrix = new Matrix<T>(parameters.Rows, parameters.Columns);
        updatedVec.AsSpan().CopyTo(updatedMatrix.AsWritableSpan());

        return updatedMatrix;
    }

    /// <summary>
    /// Extracts a layer's parameters from the full parameter vector.
    /// </summary>
    private Vector<T> ExtractLayerVector(Vector<T> fullVector, int start, int length)
    {
        return Vector<T>.FromSpan(fullVector.AsSpan().Slice(start, length));
    }

    /// <summary>
    /// Updates a layer's values in the full parameter vector.
    /// </summary>
    private void UpdateLayerVector(Vector<T> fullVector, Vector<T> layerVector, int start, int length)
    {
        layerVector.AsSpan().Slice(0, length).CopyTo(fullVector.AsWritableSpan().Slice(start, length));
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
    /// Reverses a LAMB gradient update to recover original parameters.
    /// </summary>
    public override Vector<T> ReverseUpdate(Vector<T> updatedParameters, Vector<T> appliedGradients)
    {
        if (updatedParameters == null)
            throw new ArgumentNullException(nameof(updatedParameters));
        if (appliedGradients == null)
            throw new ArgumentNullException(nameof(appliedGradients));

        if (_previousM == null || _previousV == null || _previousT == 0)
        {
            return base.ReverseUpdate(updatedParameters, appliedGradients);
        }

        // LAMB reverse is approximate due to trust ratio complexity
        // Recompute the update direction and reverse it
        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1.0 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1.0 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);

        // Recompute moments at update time
        var mAtUpdate = (Vector<T>)Engine.Add(
            (Vector<T>)Engine.Multiply(_previousM, beta1),
            (Vector<T>)Engine.Multiply(appliedGradients, oneMinusBeta1));

        var gradSquared = (Vector<T>)Engine.Multiply(appliedGradients, appliedGradients);
        var vAtUpdate = (Vector<T>)Engine.Add(
            (Vector<T>)Engine.Multiply(_previousV, beta2),
            (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2));

        // Bias correction
        T biasCorrection1 = NumOps.FromDouble(1.0 - Math.Pow(_options.Beta1, _previousT + 1));
        T biasCorrection2 = NumOps.FromDouble(1.0 - Math.Pow(_options.Beta2, _previousT + 1));

        var mHat = (Vector<T>)Engine.Divide(mAtUpdate, biasCorrection1);
        var vHat = (Vector<T>)Engine.Divide(vAtUpdate, biasCorrection2);

        // Compute the update that was applied
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHat);
        var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, epsilon);
        var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
        var adamUpdate = (Vector<T>)Engine.Divide(mHat, denominator);

        // Weight decay term (using updated params as approximation)
        var weightDecay = NumOps.FromDouble(_options.WeightDecay);
        var weightDecayTerm = (Vector<T>)Engine.Multiply(updatedParameters, weightDecay);
        var fullUpdate = (Vector<T>)Engine.Add(adamUpdate, weightDecayTerm);

        // Approximate reversal
        var baseLr = NumOps.FromDouble(_options.InitialLearningRate);
        var scaledUpdate = (Vector<T>)Engine.Multiply(fullUpdate, baseLr);

        return (Vector<T>)Engine.Add(updatedParameters, scaledUpdate);
    }

    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        _previousM = null;
        _previousV = null;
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
    /// GPU buffer for first moment estimates (m).
    /// </summary>
    private IGpuBuffer? _gpuM;

    /// <summary>
    /// GPU buffer for second moment estimates (v).
    /// </summary>
    private IGpuBuffer? _gpuV;

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    /// <summary>
    /// Initializes LAMB optimizer state on the GPU.
    /// </summary>
    public override void InitializeGpuState(int parameterCount, IDirectGpuBackend backend)
    {
        if (_gpuStateInitialized && _gpuM != null && _gpuV != null)
            return;

        var zeros = new float[parameterCount];
        _gpuM = backend.AllocateBuffer(zeros);
        _gpuV = backend.AllocateBuffer(zeros);

        _t = 0;
        _gpuStateInitialized = true;
    }

    /// <summary>
    /// Updates parameters on the GPU using the LAMB kernel.
    /// </summary>
    public override void UpdateParametersGpu(IGpuBuffer parameters, IGpuBuffer gradients, int parameterCount, IDirectGpuBackend backend)
    {
        if (!_gpuStateInitialized || _gpuM == null || _gpuV == null)
        {
            InitializeGpuState(parameterCount, backend);
        }

        _t++;

        backend.LambUpdate(
            parameters,
            gradients,
            (_gpuM ?? throw new InvalidOperationException("_gpuM is null where it is required.")),
            (_gpuV ?? throw new InvalidOperationException("_gpuV is null where it is required.")),
            (float)NumOps.ToDouble(CurrentLearningRate),
            (float)_options.Beta1,
            (float)_options.Beta2,
            (float)_options.Epsilon,
            (float)_options.WeightDecay,
            _t,
            parameterCount
        );
    }

    /// <summary>
    /// Disposes GPU-allocated optimizer state.
    /// </summary>
    public override void DisposeGpuState()
    {
        _gpuM?.Dispose();
        _gpuM = null;
        _gpuV?.Dispose();
        _gpuV = null;
        _gpuStateInitialized = false;
    }

    #endregion
}
