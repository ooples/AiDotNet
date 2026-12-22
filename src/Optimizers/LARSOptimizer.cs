using AiDotNet.Helpers;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using Newtonsoft.Json;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the LARS (Layer-wise Adaptive Rate Scaling) optimization algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// LARS is specifically designed for training with very large batch sizes (4096-32768).
/// It automatically adapts the learning rate for each layer based on the ratio of
/// parameter norm to gradient norm, which helps maintain stable training at scale.
/// </para>
/// <para><b>Key Formula:</b></para>
/// <code>
/// var batchSize = 32;
/// local_lr = trust_coeff * ||w|| / (||g|| + weight_decay * ||w|| + epsilon)
/// update = local_lr * (g + weight_decay * w)
/// w = w - lr * update (with momentum)
/// </code>
/// <para><b>For Beginners:</b> When training with very large batches (common in self-supervised
/// learning like SimCLR), regular optimizers can become unstable because gradients get averaged
/// over more samples, making them smaller. LARS solves this by looking at each layer and asking
/// "how big are the weights compared to the gradients?" and scaling the learning rate accordingly.
/// This allows stable training with batch sizes of 4096 or even larger.</para>
/// <para>
/// Based on the paper "Large Batch Training of Convolutional Networks" by You et al. (2017).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var batchSize = 32;
/// // For SimCLR training with large batches
/// var options = new LARSOptimizerOptions&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;
/// {
///     InitialLearningRate = 0.3 * batchSize / 256.0,  // Linear scaling rule
///     Momentum = 0.9,
///     WeightDecay = 1e-4,
///     TrustCoefficient = 0.001,
///     WarmupEpochs = 10
/// };
/// var model = new SimpleRegression&lt;float&gt;();
/// var optimizer = new LARSOptimizer&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;(model, options);
/// </code>
/// </example>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class LARSOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>
{
    /// <summary>
    /// The options specific to the LARS optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private LARSOptimizerOptions<T, TInput, TOutput> _options => (LARSOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// The velocity/momentum buffer for each parameter.
    /// </summary>
    private Vector<T> _velocity;

    /// <summary>
    /// The current time step (iteration count).
    /// </summary>
    private int _t;

    /// <summary>
    /// The total number of warmup steps.
    /// </summary>
    private int _warmupSteps;

    /// <summary>
    /// Previous velocity for reverse updates.
    /// </summary>
    private Vector<T>? _previousVelocity;

    /// <summary>
    /// Previous step count for reverse updates.
    /// </summary>
    private int _previousT;

    /// <summary>
    /// Initializes a new instance of the LARSOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the LARS optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the LARS optimizer with its initial configuration.
    /// The most important parameters for SSL are:
    /// - Learning rate: Use linear scaling (base_lr * batch_size / 256)
    /// - Trust coefficient: Controls layer-wise scaling (0.001 is typical)
    /// - Warmup epochs: Gradually ramp up learning rate (10 epochs typical)
    /// </para>
    /// </remarks>
    public LARSOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        LARSOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        _velocity = Vector<T>.Empty();
        _t = 0;
        _warmupSteps = 0;

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates a LARS optimizer for minimizing a plain function, with no model attached.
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
    public static LARSOptimizer<T, TInput, TOutput> CreateForFunction(
        LARSOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    /// <summary>
    /// Initializes the adaptive parameters used by the LARS optimizer.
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
    /// Gets the current momentum coefficient.
    /// </summary>
    public double Momentum => _options.Momentum;

    /// <summary>
    /// Gets the LARS trust coefficient.
    /// </summary>
    public double TrustCoefficient => _options.TrustCoefficient;

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the LARS algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization.</param>
    /// <returns>The result of the optimization process.</returns>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Initialize with random solution
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();
        _velocity = new Vector<T>(parameters.Length);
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

                // Route through UpdateSolution (NOT UpdateSolutionWithLARS
                // directly) so the #1413 NN-branch in the UpdateSolution
                // override actually engages — calling
                // UpdateSolutionWithLARS here would skip the
                // INeuralNetwork<T> dispatch and force every NN model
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
        if (_t < _warmupSteps && _warmupSteps > 0)
        {
            // Linear warmup
            return _options.InitialLearningRate * (double)_t / _warmupSteps;
        }
        return _options.InitialLearningRate;
    }

    /// <summary>
    /// Updates the solution using the LARS algorithm with layer-wise adaptive rate scaling.
    /// </summary>
    private IFullModel<T, TInput, TOutput> UpdateSolutionWithLARS(
        IFullModel<T, TInput, TOutput> currentSolution,
        Vector<T> gradient,
        double effectiveLr)
    {
        var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();

        // Get layer boundaries or treat as single layer
        var layerBoundaries = _options.LayerBoundaries ?? [parameters.Length];
        var skipLayers = new HashSet<int>(_options.SkipLARSLayers ?? []);

        int layerStart = 0;
        var layerIndex = 0;

        // Pre-compute constants
        T momentum = NumOps.FromDouble(_options.Momentum);
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);
        T trustCoeff = NumOps.FromDouble(_options.TrustCoefficient);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T baseLr = NumOps.FromDouble(effectiveLr);
        T one = NumOps.One;
        T zero = NumOps.Zero;

        // Process each layer
        foreach (var layerEnd in layerBoundaries)
        {
            int layerSize = layerEnd - layerStart;
            if (layerSize <= 0)
            {
                layerIndex++;
                continue;
            }

            // Extract layer parameters and gradients
            var layerParams = ExtractLayerVector(parameters, layerStart, layerSize);
            var layerGrad = ExtractLayerVector(gradient, layerStart, layerSize);

            // Compute layer-wise LARS scaling
            T localLr;
            if (skipLayers.Contains(layerIndex))
            {
                // Skip LARS for this layer, use base learning rate only
                localLr = baseLr;
            }
            else
            {
                // LARS scaling: trust_coeff * ||w|| / (||g|| + weight_decay * ||w|| + epsilon)
                localLr = LarsLocalLearningRate(baseLr, VectorHelper.L2Norm(layerParams), VectorHelper.L2Norm(layerGrad),
                    weightDecay, trustCoeff, epsilon);
            }

            // Compute update with weight decay: update = g + weight_decay * w
            var weightDecayTerm = (Vector<T>)Engine.Multiply(layerParams, weightDecay);
            var updateWithDecay = (Vector<T>)Engine.Add(layerGrad, weightDecayTerm);

            // Scale by local learning rate
            var scaledUpdate = (Vector<T>)Engine.Multiply(updateWithDecay, localLr);

            // Apply momentum: v = momentum * v + scaled_update
            var layerVelocity = ExtractLayerVector(_velocity, layerStart, layerSize);
            var velocityScaled = (Vector<T>)Engine.Multiply(layerVelocity, momentum);

            Vector<T> newVelocity;
            if (_options.UseNesterov)
            {
                // Nesterov momentum: v = momentum * v + scaled_update
                // update = momentum * v + scaled_update
                newVelocity = (Vector<T>)Engine.Add(velocityScaled, scaledUpdate);
                var nesterovUpdate = (Vector<T>)Engine.Add(
                    (Vector<T>)Engine.Multiply(newVelocity, momentum),
                    scaledUpdate);
                scaledUpdate = nesterovUpdate;
            }
            else
            {
                // Standard momentum
                newVelocity = (Vector<T>)Engine.Add(velocityScaled, scaledUpdate);
                scaledUpdate = newVelocity;
            }

            // Update velocity buffer
            UpdateLayerVector(_velocity, newVelocity, layerStart, layerSize);

            // Update parameters: w = w - v
            var newLayerParams = (Vector<T>)Engine.Subtract(layerParams, scaledUpdate);

            // Write back to parameters
            UpdateLayerVector(parameters, newLayerParams, layerStart, layerSize);

            layerStart = layerEnd;
            layerIndex++;
        }

        return InterfaceGuard.Parameterizable(currentSolution).WithParameters(parameters);
    }

    /// <summary>
    /// Updates the current solution using the LARS update rule.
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
        return UpdateSolutionWithLARS(currentSolution, gradient, GetWarmupLearningRate());
    }

    /// <summary>
    /// Updates a vector of parameters using the LARS optimization algorithm.
    /// </summary>
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        }

        if (_velocity == null || _velocity.Length != parameters.Length)
        {
            _velocity = new Vector<T>(parameters.Length);
            _previousVelocity = new Vector<T>(parameters.Length);
            _t = 0;
        }

        // Save pre-update state
        if (_previousVelocity == null || _previousVelocity.Length != parameters.Length)
        {
            _previousVelocity = new Vector<T>(parameters.Length);
        }
        _velocity.AsSpan().CopyTo(_previousVelocity.AsWritableSpan());
        _previousT = _t;

        _t++;

        var effectiveLr = GetWarmupLearningRate();
        return UpdateParametersLARS(parameters, gradient, effectiveLr);
    }

    /// <summary>
    /// Internal LARS parameter update.
    /// </summary>
    private Vector<T> UpdateParametersLARS(Vector<T> parameters, Vector<T> gradient, double effectiveLr)
    {
        // Treat as single layer if no boundaries specified
        T momentum = NumOps.FromDouble(_options.Momentum);
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);
        T trustCoeff = NumOps.FromDouble(_options.TrustCoefficient);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T baseLr = NumOps.FromDouble(effectiveLr);

        // LARS scaling, applied only if the norms are non-trivial
        T localLr = LarsLocalLearningRate(baseLr, VectorHelper.L2Norm(parameters), VectorHelper.L2Norm(gradient),
            weightDecay, trustCoeff, epsilon);

        // update = g + wd * w ; velocity = momentum * velocity + localLr * update ; w -= velocity
        var engine = Engine;
        var p = parameters.AsTensor();
        var velocityState = _velocity.AsTensor();
        var updateWithDecay = engine.TensorAdd(gradient.AsTensor(), engine.TensorMultiplyScalar(p, weightDecay));
        var velocity = engine.TensorAddScaled(velocityState, updateWithDecay, momentum, localLr);
        engine.TensorCopy(velocity, velocityState);
        return engine.TensorSubtract(p, velocity).AsVector();
    }

    /// <summary>
    /// LARS layer-wise rate baseLr * trust_coeff * ||w|| / (||g|| + weight_decay * ||w|| + epsilon), or baseLr when
    /// either norm is below epsilon. One scalar per layer or parameter tensor.
    /// </summary>
    private T LarsLocalLearningRate(T baseLr, T paramNorm, T gradNorm, T weightDecay, T trustCoeff, T epsilon)
    {
        if (NumOps.LessThan(paramNorm, epsilon) || NumOps.LessThan(gradNorm, epsilon))
        {
            return baseLr;
        }

        T denominator = NumOps.Add(gradNorm, NumOps.Add(NumOps.Multiply(weightDecay, paramNorm), epsilon));
        return NumOps.Multiply(baseLr, NumOps.Divide(NumOps.Multiply(trustCoeff, paramNorm), denominator));
    }

    // Per-parameter LARS velocity for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeVelocity = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    /// <remarks>LARS has no formula of the step count.</remarks>
    private protected override bool CountsStepsPerParameter => false;

    /// <inheritdoc />
    internal override bool ScalesByParameterNorms => true;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T momentum = NumOps.FromDouble(_options.Momentum);
        T weightDecay = NumOps.FromDouble(_options.WeightDecay);
        T trustCoeff = NumOps.FromDouble(_options.TrustCoefficient);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T baseLr = NumOps.FromDouble(GetWarmupLearningRate());

        // NOTE: the CUDA lars_update kernel uses a different trust-ratio /
        // weight-decay convention than this CPU implementation (parity harness
        // showed maxDiff ~3e-2 at step 1), so the fused kernel is NOT wired
        // for LARS — it would silently change training dynamics. Instead, keep
        // velocity GPU-resident and compute norms/local LR on-device with zero
        // per-parameter D2H synchronization stalls.
        bool gpuResident = typeof(T) == typeof(float)
            && AiDotNetEngine.Current is DirectGpuTensorEngine;
        var gpuEngine = gpuResident ? AiDotNetEngine.Current as DirectGpuTensorEngine : null;
        using var gpuOp = gpuEngine?.EnterGpuOp();

        T safeDenomFloor = NumOps.FromDouble(Math.Max(_options.Epsilon, 1e-30));
        double baseLrValue = NumOps.ToDouble(baseLr);
        var shardNorms = ShardNorms;
        if (shardNorms is not null)
        {
            // Other ranks hold the rest of a split parameter: its local rate needs the norms of all of it.
            foreach (var param in context.Parameters)
            {
                if (param.Length > 0 && shardNorms.IsSplit(param)
                    && SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                {
                    shardNorms.SetSquares(
                        param,
                        SparseEmbeddingOptimizerHelpers.SumOfSquares(param),
                        SparseEmbeddingOptimizerHelpers.SumOfSquares(grad));
                }
            }

            shardNorms.Reduce();
        }

        foreach (var param in context.Parameters)
        {
            if (param.Length == 0)
                continue;

            // True sparse fast path: ‖p‖₂ via full-param read; ‖g‖₂² over touched values
            // (= dense ‖g‖₂² since untouched g = 0); scatter velocity + param updates.
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                var velSp = _tapeVelocity.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                if (SparseEmbeddingOptimizerHelpers.TryApplyLarsSparse(
                        param, velSp,
                        baseLrValue,
                        _options.Momentum, _options.WeightDecay, _options.TrustCoefficient,
                        _options.Epsilon))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var vel = _tapeVelocity.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));

            using var scope = TensorScope.Begin();

            // LARS scaling: localLr = baseLr * trustCoeff * ||param|| / (||grad|| + weightDecay * ||param|| + eps),
            // falling back to baseLr when either norm < eps. Computed 100% on-device.
            Tensor<T> paramNorm, gradNorm;
            if (shardNorms is not null && shardNorms.IsSplit(param))
            {
                var (wholeParamNorm, wholeGradNorm) = shardNorms.Norms(param);
                paramNorm = Engine.TensorAddScalar(new Tensor<T>(new[] { 1 }), NumOps.FromDouble(wholeParamNorm));
                gradNorm = Engine.TensorAddScalar(new Tensor<T>(new[] { 1 }), NumOps.FromDouble(wholeGradNorm));
            }
            else
            {
                paramNorm = ComputeOnDeviceL2Norm(Engine, param);
                gradNorm = ComputeOnDeviceL2Norm(Engine, grad);
            }

            var denom = Engine.TensorAddScalar(
                Engine.TensorAdd(gradNorm, Engine.TensorMultiplyScalar(paramNorm, weightDecay)),
                epsilon);
            var safeDenom = Engine.TensorMax(denom, safeDenomFloor);
            var larsScale = Engine.TensorDivide(Engine.TensorMultiplyScalar(paramNorm, trustCoeff), safeDenom);
            var ones = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(paramNorm, NumOps.Zero), NumOps.One);
            var paramSmall = Engine.TensorLessThan(paramNorm, epsilon);
            var gradSmall = Engine.TensorLessThan(gradNorm, epsilon);
            var trustRatio = Engine.TensorWhere(paramSmall, ones, Engine.TensorWhere(gradSmall, ones, larsScale));
            var localLr = Engine.TensorMultiplyScalar(trustRatio, baseLr);

            // grad_with_decay = grad + weightDecay * param
            var gradWithDecay = Engine.TensorAdd(grad, Engine.TensorMultiplyScalar(param, weightDecay));
            var scaledGrad = Engine.TensorMultiply(gradWithDecay, localLr);

            // velocity = momentum * velocity + scaledGrad
            var velNew = Engine.TensorAdd(Engine.TensorMultiplyScalar(vel, momentum), scaledGrad);
            Engine.TensorCopy(velNew, vel);

            // param -= velocity
            Engine.TensorSubtractInPlace(param, vel);
        }
    }

    /// <summary>
    /// Updates a matrix of parameters using the LARS optimization algorithm.
    /// </summary>
    public override Matrix<T> UpdateParameters(Matrix<T> parameters, Matrix<T> gradient)
    {
        int totalSize = parameters.Rows * parameters.Columns;

        if (_velocity == null || _velocity.Length != totalSize)
        {
            _velocity = new Vector<T>(totalSize);
            _t = 0;
        }

        _t++;

        // Flatten matrix to vector
        var paramVec = parameters.ToRowVector();
        var gradVec = gradient.ToRowVector();

        // Apply LARS update
        var updatedVec = UpdateParametersLARS(paramVec, gradVec, GetWarmupLearningRate());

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
        // Try to get the batch dimension from XTrain
        if (inputData.XTrain is Matrix<T> matrix)
        {
            return matrix.Rows;
        }
        if (inputData.XTrain is Tensor<T> tensor && tensor.Shape.Length > 0)
        {
            return tensor.Shape[0];
        }
        // Fallback to a reasonable default
        return 1000;
    }

    /// <summary>
    /// Reverses a LARS gradient update to recover original parameters.
    /// </summary>
    public override Vector<T> ReverseUpdate(Vector<T> updatedParameters, Vector<T> appliedGradients)
    {
        if (updatedParameters == null)
            throw new ArgumentNullException(nameof(updatedParameters));
        if (appliedGradients == null)
            throw new ArgumentNullException(nameof(appliedGradients));

        if (_previousVelocity == null || _previousT == 0)
        {
            return base.ReverseUpdate(updatedParameters, appliedGradients);
        }

        // LARS reverse is approximate due to layer-wise scaling complexity
        // Use the stored velocity for reversal
        return (Vector<T>)Engine.Add(updatedParameters, _previousVelocity);
    }

    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _velocity = Vector<T>.Empty();
        _previousVelocity = null;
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
        return $"{baseKey}_LARS_{_options.InitialLearningRate}_{_options.TrustCoefficient}_{_options.WeightDecay}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// GPU buffer for velocity state.
    /// </summary>
    private IGpuBuffer? _gpuVelocity;

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    /// <summary>
    /// Initializes LARS optimizer state on the GPU.
    /// </summary>
    public override void InitializeGpuState(int parameterCount, IDirectGpuBackend backend)
    {
        if (_gpuStateInitialized && _gpuVelocity != null)
            return;

        var zeros = new float[parameterCount];
        _gpuVelocity = backend.AllocateBuffer(zeros);

        _gpuStateInitialized = true;
    }

    /// <summary>
    /// Updates parameters on the GPU using the LARS kernel.
    /// </summary>
    public override void UpdateParametersGpu(IGpuBuffer parameters, IGpuBuffer gradients, int parameterCount, IDirectGpuBackend backend)
    {
        if (!_gpuStateInitialized || _gpuVelocity == null)
        {
            InitializeGpuState(parameterCount, backend);
        }

        backend.LarsUpdate(
            parameters,
            gradients,
            (_gpuVelocity ?? throw new InvalidOperationException("_gpuVelocity is null where it is required.")),
            (float)NumOps.ToDouble(CurrentLearningRate),
            (float)_options.InitialMomentum,
            (float)_options.WeightDecay,
            (float)_options.TrustCoefficient,
            (float)_options.Epsilon,
            parameterCount
        );
    }

    /// <summary>
    /// Disposes GPU-allocated optimizer state.
    /// </summary>
    public override void DisposeGpuState()
    {
        _gpuVelocity?.Dispose();
        _gpuVelocity = null;
        _gpuStateInitialized = false;
    }

    #endregion
}
