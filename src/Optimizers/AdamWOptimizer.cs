using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the AdamW (Adam with decoupled Weight decay) optimization algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// AdamW is a variant of Adam that fixes the weight decay implementation. In standard Adam with L2 regularization,
/// weight decay is coupled with the adaptive learning rate, which can lead to suboptimal regularization effects.
/// AdamW decouples weight decay from the gradient-based update, applying it directly to the weights.
/// </para>
/// <para>
/// The key difference:
/// - Adam with L2: gradient = gradient + lambda * weights (then apply Adam update)
/// - AdamW: weights = weights - lr * adam_update - lr * lambda * weights (decoupled)
/// </para>
/// <para><b>For Beginners:</b> AdamW is like Adam but handles regularization (preventing overfitting) in a smarter way.
/// The difference might seem technical, but AdamW consistently achieves better results on tasks like training transformers
/// and large neural networks. If you're choosing between Adam and AdamW, AdamW is generally the better choice.
/// </para>
/// <para>
/// Based on the paper "Decoupled Weight Decay Regularization" by Ilya Loshchilov and Frank Hutter.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new AdamWOptimizerOptions&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;
/// {
///     InitialLearningRate = 0.001,
///     WeightDecay = 0.01,
///     Beta1 = 0.9,
///     Beta2 = 0.999
/// };
/// var model = new SimpleRegression&lt;float&gt;();
/// var optimizer = new AdamWOptimizer&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;(model, options);
/// </code>
/// </example>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AdamWOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// The options specific to the AdamW optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AdamWOptimizerOptions<T, TInput, TOutput> _options => (AdamWOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// The first moment vector (moving average of gradients).
    /// </summary>
    private Vector<T> _m;

    /// <summary>
    /// The second moment vector (moving average of squared gradients).
    /// </summary>
    private Vector<T> _v;

    /// <summary>
    /// Maximum of past squared gradients (used when AMSGrad is enabled).
    /// </summary>
    private Vector<T>? _vMax;

    /// <summary>
    /// The current time step (iteration count).
    /// </summary>
    private int _t;

    /// <summary>
    /// The current value of beta1 (exponential decay rate for first moment estimates).
    /// </summary>
    private T _currentBeta1;

    /// <summary>
    /// The current value of beta2 (exponential decay rate for second moment estimates).
    /// </summary>
    private T _currentBeta2;

    /// <summary>
    /// Stores the pre-update snapshot of first moment vector for accurate reverse updates.
    /// </summary>
    private Vector<T>? _previousM;

    /// <summary>
    /// Stores the pre-update snapshot of second moment vector for accurate reverse updates.
    /// </summary>
    private Vector<T>? _previousV;

    /// <summary>
    /// Stores the pre-update timestep for accurate reverse updates.
    /// </summary>
    private int _previousT;

    /// <inheritdoc />
    internal override bool SupportsShardedTapeStateConsolidation =>
        _options.MomentStorage != Enums.OptimizerMomentStorage.Int8Blockwise;

    /// <summary>
    /// Initializes a new instance of the AdamWOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the AdamW optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the AdamW optimizer with its initial configuration.
    /// The most important parameters are learning rate (how fast to learn) and weight decay (how much to regularize).
    /// </para>
    /// </remarks>
    public AdamWOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AdamWOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        _t = 0;
        _currentBeta1 = NumOps.Zero;
        _currentBeta2 = NumOps.Zero;

        InitializeAdamWScalars();
    }

    /// <summary>
    /// Creates an AdamW optimizer for minimizing a plain function, with no model attached.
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
    public static AdamWOptimizer<T, TInput, TOutput> CreateForFunction(
        AdamWOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    /// <summary>
    /// Initializes the adaptive parameters used by the AdamW optimizer.
    /// </summary>
    protected override void InitializeAdaptiveParameters()
        => InitializeAdamWScalars();

    /// <summary>
    /// Resets AdamW's adaptive scalars without dispatching to an override during construction.
    /// </summary>
    /// <remarks>
    /// The optimizer is intentionally extensible, so <see cref="InitializeAdaptiveParameters"/>
    /// remains virtual for normal lifecycle resets. Its constructor must not call that virtual
    /// surface while a derived optimizer is only partially initialized.
    /// </remarks>
    private void InitializeAdamWScalars()
    {
        // Learning rate is handled by base class (synced with scheduler)
        _currentBeta1 = NumOps.FromDouble(_options.Beta1);
        _currentBeta2 = NumOps.FromDouble(_options.Beta2);
    }

    /// <summary>
    /// Gets the current weight decay coefficient.
    /// </summary>
    public double WeightDecay => _options.WeightDecay;

    /// <summary>
    /// Gets whether AMSGrad variant is enabled.
    /// </summary>
    public bool UseAMSGrad => _options.UseAMSGrad;

    /// <inheritdoc/>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        // A masked run cannot be expressed here: the config below carries decay as a single float, so
        // the compiled kernel would decay every parameter including the ones the mask exempts. Decline
        // rather than diverge from the eager path.
        if (_options.WeightDecayMask is not null || _options.LearningRateMask is not null) return false;
        // The eager tape step clips before the update. The compiled plan can reproduce a global-norm
        // clip (carried below) but not a per-element value clip, so a value-clipped run stays eager.
        bool clips = GradientOptions.EnableGradientClipping;
        if (clips && GradientOptions.GradientClippingMethod == GradientClippingMethod.ByValue) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        // Compressed moments have no AMSGrad kernel (its running max is a third moment); the eager step refuses the
        // combination with a clear error, so decline here rather than compile a plan that drops the storage request.
        if (_options.UseAMSGrad && _options.MomentStorage != OptimizerMomentStorage.Float32) return false;
        if (_options.MomentStorage != OptimizerMomentStorage.Float32 && typeof(T) != typeof(float)) return false;
        if (_options.MomentStorage == OptimizerMomentStorage.Int8Blockwise && _options.Int8MomentBlockSize <= 0) return false;
        // AdamW + AMSGrad runs the max-second-moment kernel with its decay switched to decoupled via Extras.
        config = new Fused.FusedOptimizerConfig(
            _options.UseAMSGrad
                ? Tensors.Engines.Compilation.OptimizerType.AMSGrad
                : Tensors.Engines.Compilation.OptimizerType.AdamW,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            _options.WeightDecay, schedule)
        {
            // The fused plan stores the same compressed moments (bf16, or 8-bit with decay inside the kernel).
            MomentStorage = _options.MomentStorage,
            Int8MomentBlockSize = _options.Int8MomentBlockSize,
            Int8MinQuantizedLength = _options.Int8MinQuantizedLength,
            // The AMSGrad kernel's own decay is Adam's L2 (g += wd*p); AdamW's is decoupled, so say so -
            // otherwise the fused step silently ran L2-regularized AMSGrad instead of AdamW + AMSGrad.
            Extras = _options.UseAMSGrad
                ? new Tensors.Engines.Compilation.FusedOptimizerExtras { DecoupledWeightDecay = true }
                : null,
        };
        return true;
    }

    /// <inheritdoc/>
    /// <remarks>StepCore clips by norm or value before the update (see the clipping block there).</remarks>
    private protected override bool ClipsGradientsInStepCore => true;

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the AdamW algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para><b>DataLoader Integration:</b>
    /// This optimizer now uses the DataLoader batching infrastructure which supports:
    /// - Custom samplers (weighted, stratified, curriculum, importance, active learning)
    /// - Reproducible shuffling via RandomSeed
    /// - Option to drop incomplete final batches
    /// Set these options via GradientBasedOptimizerOptions.DataSampler, ShuffleData, DropLastBatch, and RandomSeed.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Initialize with random solution
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        // Issue #1221 + #1296: defer _m/_v allocation. Lazy-shape models
        // (Transformers, etc.) report a truncated parameter count BEFORE the
        // first forward pass materialises weights. Sizing _m/_v eagerly here
        // bakes in the wrong length and the next UpdateSolution call throws
        // "Vector lengths must match" when gradient arrives at the post-
        // materialisation length. UpdateSolution now lazy-resizes on first
        // call instead.
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        if (_options.UseAMSGrad)
        {
            _vMax = Vector<T>.Empty();
        }
        DisposeCachedGpuGradBuffers();
        _t = 0;

        // Initialize parameters
        InitializeAdaptiveParameters();

        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            // Notify sampler of new epoch (for curriculum/self-paced learning)
            NotifyEpochStart(epoch);

            // Create batcher for the current epoch using DataLoader infrastructure
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                _t++;
                // Calculate gradient on the batch
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);

                // Update solution using AdamW algorithm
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
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        if (_options.UseAdaptiveBetas)
        {
            _currentBeta1 = MathHelper.Max(NumOps.FromDouble(_options.MinBeta1),
                MathHelper.Min(NumOps.FromDouble(_options.MaxBeta1), _currentBeta1));
            _currentBeta2 = MathHelper.Max(NumOps.FromDouble(_options.MinBeta2),
                MathHelper.Min(NumOps.FromDouble(_options.MaxBeta2), _currentBeta2));
        }
    }

    /// <summary>
    /// Updates the current solution using the AdamW update rule with decoupled weight decay.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The calculated gradient for the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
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
        var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();
        var configuredMask = GetValidatedWeightDecayMask(parameters.Length);
        var rateMask = GetValidatedLearningRateMask(parameters.Length);

        // Right-size _m/_v/_vMax to gradient on first call or after lazy-layer
        // expansion. Mirrors the AdamOptimizer #1221 fix: lazy-shape models
        // (e.g. Transformers) report a truncated parameter count before the
        // first forward pass materialises layer weights, then expand mid-Train.
        // Without this guard, the next Engine.Add(mScaled, gradScaled) throws
        // "Vector lengths must match" because _m is sized to the pre-expansion
        // parameter count while gradient is sized to the post-expansion count.
        if (_m.Length != gradient.Length)
        {
            var newM = new Vector<T>(gradient.Length);
            var newV = new Vector<T>(gradient.Length);
            int copyLen = Math.Min(_m.Length, gradient.Length);
            _m.AsSpan().Slice(0, copyLen).CopyTo(newM.AsWritableSpan());
            _v.AsSpan().Slice(0, copyLen).CopyTo(newV.AsWritableSpan());
            _m = newM;
            _v = newV;
            if (_options.UseAMSGrad)
            {
                var newVMax = new Vector<T>(gradient.Length);
                if (_vMax != null)
                {
                    int copyVMax = Math.Min(_vMax.Length, gradient.Length);
                    _vMax.AsSpan().Slice(0, copyVMax).CopyTo(newVMax.AsWritableSpan());
                }
                _vMax = newVMax;
            }
        }

        T oneMinusBeta1 = NumOps.Subtract(NumOps.One, _currentBeta1);
        T oneMinusBeta2 = NumOps.Subtract(NumOps.One, _currentBeta2);
        T biasCorrection1 = NumOps.Subtract(NumOps.One, NumOps.Power(_currentBeta1, NumOps.FromDouble(_t)));
        T biasCorrection2 = NumOps.Subtract(NumOps.One, NumOps.Power(_currentBeta2, NumOps.FromDouble(_t)));
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);

        // Update biased first moment: m = beta1 * m + (1 - beta1) * gradient
        var mScaled = (Vector<T>)Engine.Multiply(_m, _currentBeta1);
        var gradScaled = (Vector<T>)Engine.Multiply(gradient, oneMinusBeta1);
        _m = (Vector<T>)Engine.Add(mScaled, gradScaled);

        // Update biased second moment: v = beta2 * v + (1 - beta2) * gradient^2
        var gradSquared = (Vector<T>)Engine.Multiply(gradient, gradient);
        var vScaled = (Vector<T>)Engine.Multiply(_v, _currentBeta2);
        var gradSquaredScaled = (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2);
        _v = (Vector<T>)Engine.Add(vScaled, gradSquaredScaled);

        // Compute bias-corrected first moment: mHat = m / (1 - beta1^t)
        var mHat = (Vector<T>)Engine.Divide(_m, biasCorrection1);

        // Compute bias-corrected second moment: vHat = v / (1 - beta2^t)
        var vHat = (Vector<T>)Engine.Divide(_v, biasCorrection2);

        // Handle AMSGrad variant using vectorized max operation
        Vector<T> vHatEffective;
        if (_options.UseAMSGrad && _vMax != null)
        {
            // vMax = max(vMax, v) over the RAW second moment, bias-corrected at use - PyTorch
            // AdamW(amsgrad=True) and the fused AMSGrad kernel this optimizer dispatches to.
            _vMax = (Vector<T>)Engine.Max(_vMax, _v);
            vHatEffective = (Vector<T>)Engine.Divide(_vMax, biasCorrection2);
        }
        else
        {
            vHatEffective = vHat;
        }

        // Compute Adam update: update = mHat / (sqrt(vHat) + epsilon)
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHatEffective);
        var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, epsilon);
        var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
        var adamUpdate = (Vector<T>)Engine.Divide(mHat, denominator);

        // Scale Adam update by learning rate
        var scaledAdamUpdate = (Vector<T>)Engine.Multiply(adamUpdate, CurrentLearningRate);

        // DECOUPLED WEIGHT DECAY: Apply weight decay directly to parameters
        // AdamW: parameters = parameters - lr * adam_update - lr * weight_decay * parameters
        var weightDecayTerm = (Vector<T>)Engine.Multiply(parameters, weightDecay);
        // Per-parameter exemption (see AdamWOptimizerOptions.WeightDecayMask). Null means decay
        // everything, which is the behaviour every caller had before the mask existed.
        if (configuredMask is { } decayMask)
            weightDecayTerm = Engine.Multiply(weightDecayTerm, decayMask);
        var scaledWeightDecay = (Vector<T>)Engine.Multiply(weightDecayTerm, CurrentLearningRate);
        if (rateMask is { } rates)
        {
            scaledAdamUpdate = Engine.Multiply(scaledAdamUpdate, rates);
            scaledWeightDecay = Engine.Multiply(scaledWeightDecay, rates);
        }

        // Combine: parameters = parameters - scaledAdamUpdate - scaledWeightDecay
        var afterAdamUpdate = (Vector<T>)Engine.Subtract(parameters, scaledAdamUpdate);
        var updatedParams = (Vector<T>)Engine.Subtract(afterAdamUpdate, scaledWeightDecay);

        return InterfaceGuard.Parameterizable(currentSolution).WithParameters(updatedParams);
    }

    /// <summary>
    /// Updates a vector of parameters using the AdamW optimization algorithm with decoupled weight decay.
    /// </summary>
    /// <param name="parameters">The current parameter vector to be updated.</param>
    /// <param name="gradient">The gradient vector corresponding to the parameters.</param>
    /// <returns>The updated parameter vector.</returns>
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        }

        var configuredMask = GetValidatedWeightDecayMask(parameters.Length);
        var rateMask = GetValidatedLearningRateMask(parameters.Length);

        if (_m == null || _v == null || _m.Length != parameters.Length || _v.Length != parameters.Length)
        {
            _m = new Vector<T>(parameters.Length);
            _v = new Vector<T>(parameters.Length);
            if (_options.UseAMSGrad)
            {
                _vMax = new Vector<T>(parameters.Length);
            }
            _previousM = new Vector<T>(parameters.Length);
            _previousV = new Vector<T>(parameters.Length);
            _t = 0;
        }
        if (_options.UseAMSGrad && (_vMax is null || _vMax.Length != parameters.Length))
        {
            _vMax = new Vector<T>(parameters.Length);
        }

        // Save pre-update state for accurate reverse updates. Allocated once, then copied into IN
        // PLACE -- same fix as AdamOptimizer. `new Vector<T>(_m)` ran per step and allocated two
        // FULL-LENGTH vectors each time (measured: 32 MB/step of the 48.98 MB AdamW was spending at
        // 2,000,000 parameters), and it binds to Vector(IEnumerable<T>), so the copy went through an
        // enumerator one element at a time instead of a memmove. The allocations in the guard were
        // dead too: overwritten by the next two lines before anything could read them.
        if (_previousM == null || _previousM.Length != _m.Length)
        {
            _previousM = new Vector<T>(_m.Length, skipZeroInit: true);
        }
        if (_previousV == null || _previousV.Length != _v.Length)
        {
            _previousV = new Vector<T>(_v.Length, skipZeroInit: true);
        }

        _m.AsSpan().CopyTo(_previousM.AsWritableSpan());
        _v.AsSpan().CopyTo(_previousV.AsWritableSpan());
        _previousT = _t;

        _t++;

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _t));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _t));
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);

        // Update biased first moment: m = beta1 * m + (1 - beta1) * gradient
        // Whole-vector engine ops in T: _m, _v (and the AMSGrad running max) are updated in place and
        // every constant stays a scalar operand.
        //
        // Per-element operand and association order is preserved, including AdamW's DECOUPLED weight
        // decay -- applied to the parameters rather than folded into the gradient
        // (Loshchilov & Hutter 2019) -- and its order relative to the Adam step:
        //   out = (p - (mHat / (sqrt(vHat) + eps)) * lr) - ((p * wd) * lr)
        // The decay term uses the ORIGINAL p, not the post-Adam value.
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

        Tensor<T> vHat;
        if (_options.UseAMSGrad && _vMax is { } vMaxVector)
        {
            // Running max of the RAW v, bias-corrected at use (PyTorch AdamW(amsgrad=True)).
            var vMaxState = vMaxVector.AsTensor();
            var vMax = engine.TensorMax(vMaxState, v);
            engine.TensorCopy(vMax, vMaxState);
            vHat = engine.TensorDivideScalar(vMax, biasCorrection2);
        }
        else
        {
            vHat = engine.TensorDivideScalar(v, biasCorrection2);
        }

        var mHat = engine.TensorDivideScalar(m, biasCorrection1);
        var adamUpdate = engine.TensorDivide(mHat, engine.TensorAddScalar(engine.TensorSqrt(vHat), epsilon));
        Tensor<T>? perElementLr = rateMask is { } lrMask
            ? engine.TensorMultiplyScalar(lrMask.AsTensor(), CurrentLearningRate)
            : null;
        var afterAdam = perElementLr is not null
            ? engine.TensorSubtract(p, engine.TensorMultiply(adamUpdate, perElementLr))
            : engine.TensorSubtract(p, engine.TensorMultiplyScalar(adamUpdate, CurrentLearningRate));

        // Per-parameter exemption (see AdamWOptimizerOptions.WeightDecayMask). Null means decay
        // everything, which is the behaviour every caller had before the mask existed.
        var decayed = configuredMask is { } wdMask
            ? engine.TensorMultiply(p, engine.TensorMultiplyScalar(wdMask.AsTensor(), weightDecay))
            : engine.TensorMultiplyScalar(p, weightDecay);
        var scaledDecay = perElementLr is not null
            ? engine.TensorMultiply(decayed, perElementLr)
            : engine.TensorMultiplyScalar(decayed, CurrentLearningRate);
        return engine.TensorSubtract(afterAdam, scaledDecay).AsVector();
    }

    /// <summary>
    /// Updates a matrix of parameters using the AdamW optimization algorithm.
    /// </summary>
    public override Matrix<T> UpdateParameters(Matrix<T> parameters, Matrix<T> gradient)
    {
        int totalSize = parameters.Rows * parameters.Columns;
        GetValidatedWeightDecayMask(totalSize);
        GetValidatedLearningRateMask(totalSize);

        if (_m == null || _v == null || _m.Length != totalSize)
        {
            _m = new Vector<T>(totalSize);
            _v = new Vector<T>(totalSize);
            if (_options.UseAMSGrad)
            {
                _vMax = new Vector<T>(totalSize);
            }
            _t = 0;
        }

        _t++;

        // Flatten matrix to vector
        var paramVec = parameters.ToRowVector();
        var gradVec = gradient.ToRowVector();

        // Apply AdamW update
        var updatedVec = UpdateParametersInternal(paramVec, gradVec);

        // Unflatten vector back to matrix
        var updatedMatrix = new Matrix<T>(parameters.Rows, parameters.Columns);
        updatedVec.AsSpan().CopyTo(updatedMatrix.AsWritableSpan());

        return updatedMatrix;
    }

    /// <summary>
    /// Internal method to update parameters without reinitializing moment vectors.
    /// </summary>
    private Vector<T> UpdateParametersInternal(Vector<T> parameters, Vector<T> gradient)
    {
        var configuredMask = GetValidatedWeightDecayMask(parameters.Length);
        var rateMask = GetValidatedLearningRateMask(parameters.Length);
        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _t));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _t));
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);

        // Update moments
        var mScaled = (Vector<T>)Engine.Multiply(_m, beta1);
        var gradScaled = (Vector<T>)Engine.Multiply(gradient, oneMinusBeta1);
        _m = (Vector<T>)Engine.Add(mScaled, gradScaled);

        var gradSquared = (Vector<T>)Engine.Multiply(gradient, gradient);
        var vScaled = (Vector<T>)Engine.Multiply(_v, beta2);
        var gradSquaredScaled = (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2);
        _v = (Vector<T>)Engine.Add(vScaled, gradSquaredScaled);

        // Bias correction
        var mHat = (Vector<T>)Engine.Divide(_m, biasCorrection1);
        var vHat = (Vector<T>)Engine.Divide(_v, biasCorrection2);

        // AMSGrad: this path allocated _vMax under UseAMSGrad but never applied it, so a Matrix-parameter
        // AdamW silently ran without AMSGrad. Running max of the RAW v, bias-corrected at use.
        if (_options.UseAMSGrad)
        {
            if (_vMax is null || _vMax.Length != _v.Length) _vMax = new Vector<T>(_v.Length);
            _vMax = (Vector<T>)Engine.Max(_vMax, _v);
            vHat = (Vector<T>)Engine.Divide(_vMax, biasCorrection2);
        }

        // Compute update
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHat);
        var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, epsilon);
        var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
        var adamUpdate = (Vector<T>)Engine.Divide(mHat, denominator);
        var scaledAdamUpdate = (Vector<T>)Engine.Multiply(adamUpdate, CurrentLearningRate);

        // Decoupled weight decay
        var weightDecayTerm = (Vector<T>)Engine.Multiply(parameters, weightDecay);
        // Per-parameter exemption (see AdamWOptimizerOptions.WeightDecayMask). Null means decay
        // everything, which is the behaviour every caller had before the mask existed.
        if (configuredMask is { } decayMask)
            weightDecayTerm = Engine.Multiply(weightDecayTerm, decayMask);
        var scaledWeightDecay = (Vector<T>)Engine.Multiply(weightDecayTerm, CurrentLearningRate);
        if (rateMask is { } rates)
        {
            scaledAdamUpdate = Engine.Multiply(scaledAdamUpdate, rates);
            scaledWeightDecay = Engine.Multiply(scaledWeightDecay, rates);
        }

        var afterAdamUpdate = (Vector<T>)Engine.Subtract(parameters, scaledAdamUpdate);
        return (Vector<T>)Engine.Subtract(afterAdamUpdate, scaledWeightDecay);
    }

    // Per-parameter AdamW state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeVMax = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    /// <remarks>A step that the anomaly guard skips is reported rejected; every other step is reported accepted.</remarks>
    protected override bool ReportsRetainedOutputUpdateOutcome => true;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        int flattenedParameterCount = 0;
        var stepParameters = AllStepParameters(context);
        foreach (var parameter in stepParameters)
            flattenedParameterCount = checked(flattenedParameterCount + parameter.Length);
        // With MaskParameters the masks describe that list, and a step may reach only part of it. Positional masks
        // describe the whole step, of which this call may get the parameters of one step count.
        var maskOffsets = MaskOffsets();
        if (maskOffsets is null && !ReferenceEquals(stepParameters, context.Parameters)
            && (_options.WeightDecayMask is not null || _options.LearningRateMask is not null))
            maskOffsets = OffsetsOf(stepParameters);
        int maskLength = maskOffsets?.Length ?? flattenedParameterCount;
        var configuredMask = GetValidatedWeightDecayMask(maskLength);
        var rateMask = GetValidatedLearningRateMask(maskLength);
        // Either mask makes the update elementwise, which the scalar fast paths below cannot express.
        bool masked = configuredMask is not null || rateMask is not null;

        // Global-norm gradient clipping BEFORE the AdamW update. AdamW is the
        // canonical optimizer for transformer / classifier fine-tuning, and
        // the reference recipes pair it with torch.nn.utils.clip_grad_norm_
        // after every backward. Without clipping, CrossEntropyLoss against a
        // non-distribution target (as in the model-family invariant tests,
        // which feed uniform-random targets to a softmax classifier) produces
        // gradients large enough to drive logits past float range in a few
        // iterations — ODISE diverged 770× (initial MSE 0.24 → final 184.69)
        // before clipping was wired into the tape path.
        // Gradients clipped ahead of the step (regularization after the clip) are not clipped again.
        if (GradientOptions.EnableGradientClipping && !GradientsClippedAhead)
        {
            switch (GradientOptions.GradientClippingMethod)
            {
                case GradientClippingMethod.ByNorm:
                    ApplyTapeGlobalNormGradientClippingDeferred(context, GradientOptions.MaxGradientNorm);
                    break;
                case GradientClippingMethod.ByValue:
                    ApplyTapeValueGradientClipping(context, GradientOptions.MaxGradientValue);
                    break;
            }
        }

        // PyTorch GradScaler-style anomaly guard: skip the entire step (don't
        // update weights, don't poison m/v) when ANY gradient contains NaN/Inf.
        // Without this, a single NaN gradient permanently poisons m/v and
        // every subsequent step produces NaN weights.
        // The guard runs BEFORE _tapeStep++ so a skipped step doesn't
        // advance bias-correction time and distort the next real update.
        if (TryGetClippedAheadGradNormSq(out double preNormSq))
        {
            if (double.IsNaN(preNormSq) || (double.IsInfinity(preNormSq) && (typeof(T) == typeof(float) || HasAnomalousTapeGradients(context))))
            {
                ReportRetainedOutputUpdateRejected();
                return;
            }
        }
        else if (!GradientsClippedAhead && TryCheckClippedDeviceNormFinite(out bool clippedDeviceFinite))
        {
            if (!clippedDeviceFinite)
            {
                ReportRetainedOutputUpdateRejected();
                return;
            }
        }
        else if (HasAnomalousTapeGradients(context))
        {
            ReportRetainedOutputUpdateRejected();
            return;
        }

        _tapeStep++;

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _tapeStep));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _tapeStep));
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);

        // GPU-RESIDENT ADAMW: see AdamOptimizer.Step for the rationale — run the
        // update on the GPU (GpuOptimizer.TryAdamWStep -> backend.AdamWUpdate, decoupled weight decay) so grads
        // never download. Moments are GPU-resident; falls back to the tensor-op path per-param otherwise.
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine? gpuEngine =
            typeof(T) == typeof(float) && !_options.UseAMSGrad
                ? AiDotNet.Tensors.Engines.AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine
                : null;
        IDirectGpuBackend? gpuBackend = gpuEngine?.GetBackend();
        bool gpuAdam = gpuEngine is not null && gpuBackend is not null;
        var multiAdamW = gpuAdam && !_options.UseAMSGrad
            ? Training.GpuMultiTensorAdamBridge.TryAdamWMultiTensor
            : null;
        Dictionary<(float Lr, float Wd), (
            List<Tensor<float>> Params,
            List<Tensor<float>> Grads,
            List<Tensor<float>> Ms,
            List<Tensor<float>> Vs,
            List<(Tensor<T> Param, Tensor<T> Grad, Tensor<T> M, Tensor<T> V, int MaskOffset, bool UniformMasks, double EffLr, double EffWd)> Fallbacks)>? mtBuckets = null;

        int maskOffset = 0;
        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        T decayScale = NumOps.Multiply(CurrentLearningRate, weightDecay);
        foreach (var param in context.Parameters)
        {
            int parameterMaskOffset = maskOffset;
            maskOffset += param.Length;
            if (maskOffsets is not null && (configuredMask is not null || rateMask is not null))
            {
                if (!maskOffsets.Value.Offsets.TryGetValue(param, out parameterMaskOffset))
                    throw new InvalidOperationException("A stepped parameter is not among AdamWOptimizerOptions.MaskParameters.");
            }
            double paramRateMultiplier = 1.0;
            bool uniformParameterMasks = TryGetUniformMaskMultiplier(configuredMask, parameterMaskOffset, param.Length, out double paramDecayMultiplier)
                && TryGetUniformMaskMultiplier(rateMask, parameterMaskOffset, param.Length, out paramRateMultiplier);
            double effectiveLr = uniformParameterMasks ? learningRateValue * paramRateMultiplier : learningRateValue;
            double effectiveWeightDecay = uniformParameterMasks ? _options.WeightDecay * paramDecayMultiplier : _options.WeightDecay;
            // Cheap presence check — defer sparse→dense materialization until after
            // the sparse fast path declines, so a sparse-only embedding param isn't
            // ToDense'd into a full [vocab, dim] tensor that the scatter path below
            // would then discard via `continue` (review #1526).
            bool hasDenseGrad = context.Gradients.TryGetValue(param, out var denseGradLookup) && denseGradLookup is not null;
            bool hasSparseGrad = SparseEmbeddingOptimizerHelpers.HasSparseEmbeddingGrad(param);
            if (!hasDenseGrad && !hasSparseGrad)
                continue;

            // Compressed moments (MomentStorage bf16 / 8-bit): one state for the device and host steps, no 32-bit m/v.
            if (UsesCompressedMoments(param))
            {
                if (SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var compressedGrad))
                {
                    if (compressedGrad.Length != param.Length)
                        throw new ArgumentException("Compressed AdamW gradient length must match the parameter length.", nameof(context));
                    CompressedMomentStep(param, compressedGrad, gpuAdam);
                }
                continue;
            }

            var m = GetOrCreateShapedOptimizerStateTensor(_tapeM, param, gpuAdam);
            var v = GetOrCreateShapedOptimizerStateTensor(_tapeV, param, gpuAdam);

            // Sparse-embedding scatter path (Tensors#553). Same rationale as the
            // AdamOptimizer path — only the ~16 accessed rows of a 250 002-vocab
            // embedding table receive real gradients per step, and touching m/v/θ
            // on the other 249 986 rows is the actual bottleneck. AdamW differs
            // from Adam only in decoupled weight decay (θ ← θ(1 − lr·wd) − step),
            // which the helper applies per-row when weightDecay > 0. AMSGrad
            // keeps the dense path (vMax invariant requires touching every row).
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param)
                && (!masked || (uniformParameterMasks && effectiveWeightDecay == 0.0))
                && !_options.UseAMSGrad
                && SparseEmbeddingOptimizerHelpers.TryApplyAdamSparse(
                    param, m, v,
                    effectiveLr,
                    _options.Beta1, _options.Beta2,
                    1.0 - Math.Pow(_options.Beta1, _tapeStep),
                    1.0 - Math.Pow(_options.Beta2, _tapeStep),
                    _options.Epsilon,
                    weightDecay: effectiveWeightDecay))
            {
                continue;
            }

            // Sparse path declined (AMSGrad / non-rank-2 / no sparse grads) — resolve
            // the dense gradient now (ToDense only happens here, for a path that needs
            // it). Reuse the lookup performed by the presence check above.
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!param._shape.SequenceEqual(grad._shape) && param.Length == grad.Length)
            {
                grad = Engine.Reshape(grad, param._shape);
            }

            // GPU-resident fused AdamW: promotes deserialized/host m and v to GPU once, uploads host-only
            // gradients in-place into reusable per-parameter GPU buffers, and commits updated parameters on device.
            if (uniformParameterMasks &&
                gpuEngine is not null &&
                gpuBackend is not null &&
                param.Length > 0 &&
                param.Length == grad.Length)
            {
                if (multiAdamW is not null)
                {
                    var key = ((float)effectiveLr, (float)effectiveWeightDecay);
                    mtBuckets ??= new();
                    if (!mtBuckets.TryGetValue(key, out var bucket))
                    {
                        bucket = (new(), new(), new(), new(), new());
                        mtBuckets[key] = bucket;
                    }
                    bucket.Params.Add((Tensor<float>)(object)param);
                    bucket.Grads.Add((Tensor<float>)(object)grad);
                    bucket.Ms.Add((Tensor<float>)(object)m);
                    bucket.Vs.Add((Tensor<float>)(object)v);
                    bucket.Fallbacks.Add((param, grad, m, v, parameterMaskOffset, uniformParameterMasks, effectiveLr, effectiveWeightDecay));
                    continue;
                }

                if (TryExecuteGpuAdamOrAdamWStep(
                        gpuEngine, gpuBackend, param,
                        (Tensor<float>)(object)param, (Tensor<float>)(object)grad,
                        (Tensor<float>)(object)m, (Tensor<float>)(object)v,
                        (float)effectiveLr, (float)_options.Beta1, (float)_options.Beta2,
                        (float)_options.Epsilon, (float)effectiveWeightDecay, _tapeStep,
                        decoupledWeightDecay: true))
                {
                    continue;
                }
            }

            ApplyHostAdamWParameter(param, grad, m, v, parameterMaskOffset, uniformParameterMasks, effectiveLr, effectiveWeightDecay);
        }

        if (mtBuckets is not null && multiAdamW is not null)
        {
            foreach (var kvp in mtBuckets)
            {
                var (keyLr, keyWd) = kvp.Key;
                var bkt = kvp.Value;
                if (!multiAdamW(
                        bkt.Params, bkt.Grads, bkt.Ms, bkt.Vs,
                        keyLr, (float)_options.Beta1, (float)_options.Beta2,
                        (float)_options.Epsilon, keyWd, _tapeStep))
                {
                    for (int i = 0; i < bkt.Fallbacks.Count; i++)
                    {
                        var fb = bkt.Fallbacks[i];
                        if (gpuEngine is not null && gpuBackend is not null && TryExecuteGpuAdamOrAdamWStep(
                                gpuEngine, gpuBackend, fb.Param,
                                (Tensor<float>)(object)fb.Param, (Tensor<float>)(object)fb.Grad,
                                (Tensor<float>)(object)fb.M, (Tensor<float>)(object)fb.V,
                                (float)fb.EffLr, (float)_options.Beta1, (float)_options.Beta2,
                                (float)_options.Epsilon, (float)fb.EffWd, _tapeStep,
                                decoupledWeightDecay: true))
                        {
                            continue;
                        }
                        ApplyHostAdamWParameter(fb.Param, fb.Grad, fb.M, fb.V, fb.MaskOffset, fb.UniformMasks, fb.EffLr, fb.EffWd);
                    }
                }
            }
        }

        ReportRetainedOutputUpdateAccepted();
        return;

        void ApplyHostAdamWParameter(
            Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> v,
            int parameterMaskOffset, bool uniformParameterMasks,
            double effectiveLr, double effectiveWeightDecay)
        {

            // Host fast path: one fused pass per parameter (m, v and the decayed parameter updated in place),
            // chunked across the pool. Per-tensor uniform masks (e.g. 0 on embeddings/LayerNorm/biases, 1 on 2D weights)
            // fold directly into effectiveLr and effectiveWeightDecay.
            if (uniformParameterMasks && !_options.UseAMSGrad
                && TryFusedHostAdamWStep(param, grad, m, v, effectiveLr, effectiveWeightDecay,
                    1.0 - Math.Pow(_options.Beta1, _tapeStep), 1.0 - Math.Pow(_options.Beta2, _tapeStep)))
            {
                return;
            }

            // m = beta1 * m + (1 - beta1) * grad
            var mNew = Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1));
            Engine.TensorCopy(mNew, m);

            // v = beta2 * v + (1 - beta2) * grad^2
            var vNew = Engine.TensorAdd(Engine.TensorMultiplyScalar(v, beta2), Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2));
            Engine.TensorCopy(vNew, v);

            // Bias-corrected estimates
            var mHat = Engine.TensorDivideScalar(m, biasCorrection1);
            var vHat = Engine.TensorDivideScalar(v, biasCorrection2);

            // AMSGrad variant
            Tensor<T> vHatEffective;
            if (_options.UseAMSGrad)
            {
                if (!_tapeVMax.TryGetValue(param, out var vMax))
                {
                    vMax = new Tensor<T>(param._shape);
                    _tapeVMax[param] = vMax;
                }
                var vMaxNew = Engine.TensorMax(vMax, v);   // max of the RAW v (PyTorch), corrected at use
                Engine.TensorCopy(vMaxNew, vMax);
                vHatEffective = Engine.TensorDivideScalar(vMax, biasCorrection2);
            }
            else
            {
                vHatEffective = vHat;
            }

            // update = mHat / (sqrt(vHat) + epsilon)
            var denom = Engine.TensorAddScalar(Engine.TensorSqrt(vHatEffective), epsilon);
            var adamUpdate = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHat, denom), CurrentLearningRate);

            // Decoupled weight decay uses the pre-Adam parameter value. A configured mask is a
            // single flat vector in the same order as context.Parameters, so slice the segment
            // belonging to this tensor. GPU and sparse scalar-decay fast paths are deliberately
            // bypassed above when a mask is present because neither can express elementwise decay.
            Tensor<T> decayTerm;
            if (configuredMask is null)
            {
                decayTerm = Engine.TensorMultiplyScalar(param, decayScale);
            }
            else
            {
                var parameterMask = Engine.Reshape(
                    Vector<T>.FromSpan(configuredMask.AsSpan().Slice(parameterMaskOffset, param.Length)).AsTensor(), param._shape);
                using var parameterDecayMultiplier = Engine.TensorMultiplyScalar(parameterMask, decayScale);
                decayTerm = Engine.TensorMultiply(param, parameterDecayMultiplier);
            }

            if (rateMask is not null)
            {
                using var parameterRates = new Tensor<T>(param._shape);
                var rateSpan = parameterRates.Data.Span;
                var rateMaskSpan = rateMask.AsSpan();
                for (int i = 0; i < param.Length; i++) rateSpan[i] = rateMaskSpan[parameterMaskOffset + i];
                adamUpdate = Engine.TensorMultiply(adamUpdate, parameterRates);
                decayTerm = Engine.TensorMultiply(decayTerm, parameterRates);
            }

            Engine.TensorSubtractInPlace(param, adamUpdate);
            Engine.TensorSubtractInPlace(param, decayTerm);
        }
    }

    /// <summary>
    /// One AdamW step on a host parameter with the single-pass SIMD kernel the compiled plan uses
    /// (FusedOptimizer.AdamWUpdateSimd: m, v and the decayed parameter in one pass), split into fixed chunks across the
    /// pool. Same arithmetic as the tensor-op path: m and v moments, bias corrections, update
    /// lr * mHat / (sqrt(vHat) + eps), decoupled decay of the pre-update parameter. False (nothing done) for a GPU
    /// engine, a non-float element type, or a layout without zero-copy host arrays.
    /// </summary>
    private bool TryFusedHostAdamWStep(Tensor<T> param, Tensor<T> grad, Tensor<T> m, Tensor<T> v, double lr, double effectiveWeightDecay, double bc1, double bc2)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || param.Length != m.Length || param.Length != v.Length
            || !param.IsContiguous || !grad.IsContiguous || !m.IsContiguous || !v.IsContiguous)
            return false;
        int length = param.Length;
        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<float>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var vA = ((Tensor<float>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length) || !CoversHostRange(vA, vO, length)
                || !CoversHostRange(gA, gO, length)) return false;
            AiDotNet.Tensors.Engines.Compilation.FusedOptimizer.AdamWStepHost(pA, pO, gA, gO, mA, mO, vA, vO, length,
                (float)lr, (float)_options.Beta1, (float)_options.Beta2, (float)_options.Epsilon,
                (float)effectiveWeightDecay, (float)bc1, (float)bc2);
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var mA = ((Tensor<double>)(object)m).GetCpuBackingForContiguousWrite(out int mO);
            var vA = ((Tensor<double>)(object)v).GetCpuBackingForContiguousWrite(out int vO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(mA, mO, length) || !CoversHostRange(vA, vO, length)
                || !CoversHostRange(gA, gO, length)) return false;
            AiDotNet.Tensors.Engines.Compilation.FusedOptimizer.AdamWStepHost(pA, pO, gA, gO, mA, mO, vA, vO, length,
                lr, _options.Beta1, _options.Beta2, _options.Epsilon, effectiveWeightDecay, bc1, bc2);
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

    private static bool TryAllFiniteInUnitInterval(Vector<T> mask)
    {
        if (mask.Length == 0) return true;
        if (typeof(T) == typeof(float))
        {
            var s = ((Vector<float>)(object)mask).AsSpan();
            for (int i = 0; i < s.Length; i++)
            {
                float v = s[i];
                if (!(v >= 0f && v <= 1f)) return false;
            }
            return true;
        }
        if (typeof(T) == typeof(double))
        {
            var s = ((Vector<double>)(object)mask).AsSpan();
            for (int i = 0; i < s.Length; i++)
            {
                double v = s[i];
                if (!(v >= 0.0 && v <= 1.0)) return false;
            }
            return true;
        }
        return false;
    }

    private static bool TryGetUniformMaskMultiplier(Vector<T>? mask, int offset, int length, out double value)
    {
        if (mask is null || length <= 0)
        {
            value = 1.0;
            return true;
        }
        if (typeof(T) == typeof(float))
        {
            var s = ((Vector<float>)(object)mask).AsSpan().Slice(offset, length);
            float first = s[0];
#if NET8_0_OR_GREATER
            if (s.IndexOfAnyExcept(first) >= 0) { value = 0.0; return false; }
#else
            for (int i = 1; i < s.Length; i++)
                if (s[i] != first) { value = 0.0; return false; }
#endif
            value = first;
            return true;
        }
        if (typeof(T) == typeof(double))
        {
            var s = ((Vector<double>)(object)mask).AsSpan().Slice(offset, length);
            double first = s[0];
#if NET8_0_OR_GREATER
            if (s.IndexOfAnyExcept(first) >= 0) { value = 0.0; return false; }
#else
            for (int i = 1; i < s.Length; i++)
                if (s[i] != first) { value = 0.0; return false; }
#endif
            value = first;
            return true;
        }
        value = 0.0;
        return false;
    }

    /// <summary>
    /// Validates the mutable mask at the point of use and returns it when configured.
    /// </summary>
    private Vector<T>? GetValidatedWeightDecayMask(int expectedLength)
    {
        var mask = _options.WeightDecayMask;
        if (mask is null) return null;

        if (mask.Length != expectedLength)
        {
            throw new ArgumentException(
                $"Weight-decay mask length ({mask.Length}) must match the flattened parameter length ({expectedLength}).",
                nameof(_options.WeightDecayMask));
        }

        if (mask.Length > 0 && !TryAllFiniteInUnitInterval(mask))
        {
            // Valid entries are finite and in [0, 1]: NaN/Inf are mapped outside the range first, then an entry is
            // valid exactly when clamping it to [0, 1] leaves it unchanged. One reduction finds any invalid entry and
            // an arg-min locates the first one for the message.
            var maskTensor = mask.AsTensor();
            var finiteMask = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, maskTensor, nan: -1.0, posinf: -1.0, neginf: -1.0);
            var valid = Engine.TensorEquals(Engine.TensorClamp(finiteMask, NumOps.Zero, NumOps.One), maskTensor);
            if (NumOps.Equals(Engine.TensorMinValue(valid), NumOps.Zero))
            {
                int i = Engine.TensorArgMin(valid, 0).AsSpan()[0];
                double multiplier = NumOps.ToDouble(mask[i]);
                throw new ArgumentOutOfRangeException(
                    nameof(_options.WeightDecayMask),
                    $"Weight-decay mask entry {i} must be finite and in [0, 1]; got {multiplier}.");
            }
        }

        return mask;
    }

    private IReadOnlyList<Tensor<T>>? _maskOffsetsFor;
    private (Dictionary<Tensor<T>, int> Offsets, int Length)? _maskOffsets;

    /// <summary>Each of <see cref="AdamWOptimizerOptions{T, TInput, TOutput}.MaskParameters"/>' offset into the masks, and
    /// their total length; null when the masks are positional.</summary>
    private (Dictionary<Tensor<T>, int> Offsets, int Length)? MaskOffsets()
    {
        var parameters = _options.MaskParameters;
        if (parameters is null) return null;
        if (ReferenceEquals(parameters, _maskOffsetsFor) && _maskOffsets is not null) return _maskOffsets;
        _maskOffsetsFor = parameters;
        _maskOffsets = OffsetsOf(parameters);
        return _maskOffsets;
    }

    private static (Dictionary<Tensor<T>, int> Offsets, int Length) OffsetsOf(IReadOnlyList<Tensor<T>> parameters)
    {
        var offsets = new Dictionary<Tensor<T>, int>(TensorReferenceComparer<Tensor<T>>.Instance);
        int length = 0;
        foreach (var p in parameters)
        {
            if (!offsets.ContainsKey(p)) offsets[p] = length;
            length = checked(length + p.Length);
        }
        return (offsets, length);
    }

    /// <summary>
    /// Validates the mutable learning-rate mask at the point of use and returns it when configured.
    /// </summary>
    private Vector<T>? GetValidatedLearningRateMask(int expectedLength)
    {
        var mask = _options.LearningRateMask;
        if (mask is null) return null;
        if (mask.Length != expectedLength)
        {
            throw new ArgumentException(
                $"Learning-rate mask length ({mask.Length}) must match the flattened parameter length ({expectedLength}).",
                nameof(_options.LearningRateMask));
        }
        for (int i = 0; i < mask.Length; i++)
        {
            double multiplier = NumOps.ToDouble(mask[i]);
            if (double.IsNaN(multiplier) || double.IsInfinity(multiplier) || multiplier < 0.0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(_options.LearningRateMask),
                    $"Learning-rate mask entry {i} must be finite and non-negative; got {multiplier}.");
            }
        }
        return mask;
    }

    /// <summary>
    /// Reverses an AdamW gradient update to recover original parameters.
    /// </summary>
    public override Vector<T> ReverseUpdate(Vector<T> updatedParameters, Vector<T> appliedGradients)
    {
        if (updatedParameters == null)
            throw new ArgumentNullException(nameof(updatedParameters));
        if (appliedGradients == null)
            throw new ArgumentNullException(nameof(appliedGradients));

        if (updatedParameters.Length != appliedGradients.Length)
        {
            throw new ArgumentException(
                $"Updated parameters size ({updatedParameters.Length}) must match applied gradients size ({appliedGradients.Length})",
                nameof(appliedGradients));
        }

        var configuredMask = GetValidatedWeightDecayMask(updatedParameters.Length);

        if (_previousM == null || _previousV == null || _previousM.Length != updatedParameters.Length || _previousT == 0)
        {
            return base.ReverseUpdate(updatedParameters, appliedGradients);
        }

        // Recompute the moments that were used during the update
        var beta1Vec = Vector<T>.CreateDefault(_previousM.Length, NumOps.FromDouble(_options.Beta1));
        var oneMinusBeta1Vec = Vector<T>.CreateDefault(_previousM.Length, NumOps.FromDouble(1 - _options.Beta1));
        var beta2Vec = Vector<T>.CreateDefault(_previousV.Length, NumOps.FromDouble(_options.Beta2));
        var oneMinusBeta2Vec = Vector<T>.CreateDefault(_previousV.Length, NumOps.FromDouble(1 - _options.Beta2));

        var mAtUpdateTime = (Vector<T>)Engine.Add(
            (Vector<T>)Engine.Multiply(_previousM, beta1Vec),
            (Vector<T>)Engine.Multiply(appliedGradients, oneMinusBeta1Vec)
        );

        var gradSquared = (Vector<T>)Engine.Multiply(appliedGradients, appliedGradients);
        var vAtUpdateTime = (Vector<T>)Engine.Add(
            (Vector<T>)Engine.Multiply(_previousV, beta2Vec),
            (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2Vec)
        );

        // Compute bias-corrected moments
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _previousT + 1));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _previousT + 1));
        var biasCorrection1Vec = Vector<T>.CreateDefault(mAtUpdateTime.Length, biasCorrection1);
        var biasCorrection2Vec = Vector<T>.CreateDefault(vAtUpdateTime.Length, biasCorrection2);

        var mHat = (Vector<T>)Engine.Divide(mAtUpdateTime, biasCorrection1Vec);
        var vHat = (Vector<T>)Engine.Divide(vAtUpdateTime, biasCorrection2Vec);

        // Compute the Adam update that was applied
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHat);
        var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, NumOps.FromDouble(_options.Epsilon));
        var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
        var adamUpdate = (Vector<T>)Engine.Divide(mHat, denominator);
        var currentLrVec = Vector<T>.CreateDefault(adamUpdate.Length, CurrentLearningRate);
        var scaledAdamUpdate = (Vector<T>)Engine.Multiply(adamUpdate, currentLrVec);

        // Reverse: params_old = params_new + scaledAdamUpdate + scaledWeightDecay
        // But we need the original params for weight decay, which is what we're trying to find
        // This is an approximation using the updated params
        var weightDecayVec = Vector<T>.CreateDefault(updatedParameters.Length, NumOps.FromDouble(_options.WeightDecay));
        var weightDecayTerm = (Vector<T>)Engine.Multiply(updatedParameters, weightDecayVec);
        if (configuredMask is { } reverseMask)
            weightDecayTerm = Engine.Multiply(weightDecayTerm, reverseMask);
        var scaledWeightDecay = (Vector<T>)Engine.Multiply(weightDecayTerm, currentLrVec);
        if (GetValidatedLearningRateMask(updatedParameters.Length) is { } reverseRates)
        {
            scaledAdamUpdate = Engine.Multiply(scaledAdamUpdate, reverseRates);
            scaledWeightDecay = Engine.Multiply(scaledWeightDecay, reverseRates);
        }

        var afterAdamReverse = (Vector<T>)Engine.Add(updatedParameters, scaledAdamUpdate);
        return (Vector<T>)Engine.Add(afterAdamReverse, scaledWeightDecay);
    }

    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        _vMax = null;
        _t = 0;
        // Clear the tape-side fast-path state so a reused optimizer instance does
        // not carry stale moments / bias-correction step into the next run.
        _tapeM.Clear();
        _tapeV.Clear();
        _tapeVMax.Clear();
        ResetCompressedMoments();
        _tapeStep = 0;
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
        return $"{baseKey}_AdamW_{_options.InitialLearningRate}_{_options.WeightDecay}_{_options.MaxIterations}";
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
    public override bool SupportsGpuUpdate =>
        _options.WeightDecayMask is null && _options.MomentStorage == OptimizerMomentStorage.Float32;

    /// <summary>
    /// Initializes AdamW optimizer state on the GPU.
    /// </summary>
    public override void InitializeGpuState(int parameterCount, IDirectGpuBackend backend)
    {
        if (_options.MomentStorage != OptimizerMomentStorage.Float32)
            throw new NotSupportedException("The scalar GPU AdamW kernel supports only Float32 moments. Use the eager optimizer path for compressed moments.");

        if (_gpuStateInitialized && _gpuM != null && _gpuV != null)
            return;

        var zeros = new float[parameterCount];
        _gpuM = backend.AllocateBuffer(zeros);
        _gpuV = backend.AllocateBuffer(zeros);

        _t = 0;
        _gpuStateInitialized = true;
    }

    /// <summary>
    /// Updates parameters on the GPU using the AdamW kernel.
    /// </summary>
    public override void UpdateParametersGpu(IGpuBuffer parameters, IGpuBuffer gradients, int parameterCount, IDirectGpuBackend backend)
    {
        if (_options.MomentStorage != OptimizerMomentStorage.Float32)
            throw new NotSupportedException("The scalar GPU AdamW kernel supports only Float32 moments. Use the eager optimizer path for compressed moments.");

        if (GetValidatedWeightDecayMask(parameterCount) is not null)
        {
            throw new NotSupportedException(
                "The scalar GPU AdamW kernel cannot apply an elementwise weight-decay mask. " +
                "Use the eager optimizer update path for masked decay.");
        }

        if (!_gpuStateInitialized || _gpuM == null || _gpuV == null)
        {
            InitializeGpuState(parameterCount, backend);
        }

        _t++;

        backend.AdamWUpdate(
            parameters,
            gradients,
            (_gpuM ?? throw new InvalidOperationException("_gpuM is null where it is required.")),
            (_gpuV ?? throw new InvalidOperationException("_gpuV is null where it is required.")),
            (float)_options.InitialLearningRate,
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
    /// <remarks>
    /// Compressed moments are read back to the host first. A slot whose read-back fails (the active engine is no
    /// longer the GPU engine, or the download throws) still has its device buffers freed, every other slot is still
    /// read back, and the dense device moments are still disposed; the failures are rethrown afterwards, because the
    /// failed slots' moments are lost and the caller must not continue as if they were kept.
    /// </remarks>
    public override void DisposeGpuState()
    {
        List<Exception>? failures = null;
        try
        {
            foreach (var slot in _compressedSlots.Values)
            {
                try
                {
                    slot.MoveToHost();
                }
                catch (Exception ex)
                {
                    slot.FreeDevice();
                    (failures ??= new List<Exception>()).Add(ex);
                }
            }
        }
        finally
        {
            _gpuM?.Dispose();
            _gpuM = null;
            _gpuV?.Dispose();
            _gpuV = null;
            _gpuStateInitialized = false;
            base.DisposeGpuState();
        }
        if (failures is { Count: 1 })
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failures[0]).Throw();
        if (failures is not null)
            throw new AggregateException("AdamW could not read its compressed moments back from the GPU.", failures);
    }

    #endregion
}
