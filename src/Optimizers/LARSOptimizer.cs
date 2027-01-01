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
    /// The current time step (iteration count).
    /// </summary>
    private int _t;

    /// <summary>
    /// The total number of warmup steps.
    /// </summary>
    private int _warmupSteps;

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
        if (_t < _warmupSteps && _warmupSteps > 0)
        {
            // Linear warmup
            return _options.InitialLearningRate * (double)_t / _warmupSteps;
        }
        return _options.InitialLearningRate;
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
        // (one source of truth, matches PyTorch/TF/JAX). Other solutions
        // (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient, _options.LayerBoundaries, _options.SkipLARSLayers);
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

        int layerIndex = -1;
        foreach (var param in context.Parameters)
        {
            layerIndex++;
            if (param.Length == 0)
                continue;

            double parameterDecay = WeightDecayOf(param, _options.WeightDecay);
            T weightDecay = NumOps.FromDouble(parameterDecay);

            // True sparse fast path: ‖p‖₂ via full-param read; ‖g‖₂² over touched values
            // (= dense ‖g‖₂² since untouched g = 0); scatter velocity + param updates.
            if (!_options.UseNesterov && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                var velSp = _tapeVelocity.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));
                if (SparseEmbeddingOptimizerHelpers.TryApplyLarsSparse(
                        param, velSp,
                        baseLrValue,
                        _options.Momentum, parameterDecay, _options.TrustCoefficient,
                        _options.Epsilon))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var vel = _tapeVelocity.GetOrAdd(param, p => CreateOptimizerStateTensor(p._shape, gpuResident));

            bool isSplit = false;
            double externalParamNorm = 0.0;
            double externalGradNorm = 0.0;
            if (shardNorms is not null && shardNorms.IsSplit(param))
            {
                isSplit = true;
                var (wholeP, wholeG) = shardNorms.Norms(param);
                externalParamNorm = NumOps.ToDouble(wholeP);
                externalGradNorm = NumOps.ToDouble(wholeG);
            }
            if (TryStepHostSimd(
                param, grad, vel,
                baseLrValue, _options.Momentum, parameterDecay, _options.TrustCoefficient, _options.Epsilon,
                Math.Max(_options.Epsilon, 1e-30), _options.UseNesterov, IsExemptJoinedLayer(layerIndex),
                isSplit, externalParamNorm, externalGradNorm))
            {
                continue;
            }

            using var scope = TensorScope.Begin();

            // LARS scaling: localLr = baseLr * trustCoeff * ||param|| / (||grad|| + weightDecay * ||param|| + eps),
            // falling back to baseLr when either norm < eps. Computed 100% on-device.
            Tensor<T> paramNorm, gradNorm;
            if (shardNorms is not null && shardNorms.IsSplit(param))
            {
                var (wholeParamNorm, wholeGradNorm) = shardNorms.Norms(param);
                paramNorm = Engine.TensorAddScalar(new Tensor<T>(new[] { 1 }), wholeParamNorm);
                gradNorm = Engine.TensorAddScalar(new Tensor<T>(new[] { 1 }), wholeGradNorm);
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
            var localLr = Engine.TensorMultiplyScalar(IsExemptJoinedLayer(layerIndex) ? ones : trustRatio, baseLr);

            // grad_with_decay = grad + weightDecay * param
            var gradWithDecay = Engine.TensorAdd(grad, Engine.TensorMultiplyScalar(param, weightDecay));
            var scaledGrad = Engine.TensorMultiply(gradWithDecay, localLr);

            // velocity = momentum * velocity + scaledGrad
            var velNew = Engine.TensorAdd(Engine.TensorMultiplyScalar(vel, momentum), scaledGrad);
            Engine.TensorCopy(velNew, vel);

            // param -= velocity
            // Nesterov looks one momentum step ahead of the velocity it just updated.
            Engine.TensorSubtractInPlace(
                param,
                _options.UseNesterov ? Engine.TensorAdd(Engine.TensorMultiplyScalar(vel, momentum), scaledGrad) : vel);
        }
    }

    private bool TryStepHostSimd(
        Tensor<T> param,
        Tensor<T> grad,
        Tensor<T> vel,
        double baseLr,
        double momentum,
        double weightDecay,
        double trustCoeff,
        double epsilon,
        double safeDenomFloor,
        bool useNesterov,
        bool isExempt,
        bool hasExternalNorms,
        double externalParamNorm,
        double externalGradNorm)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || vel.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !vel.IsContiguous)
        {
            return false;
        }

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? vA = ((Tensor<float>)(object)vel).GetCpuBackingForContiguousWrite(out int vO);
            if (pA is null || gA is null || vA is null
                || pO < 0 || gO < 0 || vO < 0
                || pO + length > pA.Length || gO + length > gA.Length || vO + length > vA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<float>.Count;
            int simdEnd = length - vLen;

            double paramNormVal, gradNormVal;
            if (hasExternalNorms)
            {
                paramNormVal = externalParamNorm;
                gradNormVal = externalGradNorm;
            }
            else
            {
                double sumPSq = 0.0;
                double sumGSq = 0.0;
                int i = 0;
                if (simdEnd >= 0)
                {
                    var vSumP = System.Numerics.Vector<float>.Zero;
                    var vSumG = System.Numerics.Vector<float>.Zero;
                    for (; i <= simdEnd; i += vLen)
                    {
                        var p = new System.Numerics.Vector<float>(pA, pO + i);
                        var g = new System.Numerics.Vector<float>(gA, gO + i);
                        vSumP += p * p;
                        vSumG += g * g;
                    }
                    for (int k = 0; k < vLen; k++)
                    {
                        sumPSq += vSumP[k];
                        sumGSq += vSumG[k];
                    }
                }
                for (; i < length; i++)
                {
                    float p = pA[pO + i];
                    float g = gA[gO + i];
                    sumPSq += (double)p * p;
                    sumGSq += (double)g * g;
                }
                paramNormVal = Math.Sqrt(sumPSq);
                gradNormVal = Math.Sqrt(sumGSq);
            }

            double localLr;
            float epsF = (float)epsilon;
            if (isExempt || (float)paramNormVal < epsF || (float)gradNormVal < epsF)
            {
                localLr = baseLr;
            }
            else
            {
                double denom = Math.Max(gradNormVal + weightDecay * paramNormVal + epsilon, safeDenomFloor);
                localLr = (paramNormVal * trustCoeff / denom) * baseLr;
            }

            float localLrF = (float)localLr;
            float momF = (float)momentum;
            float wdF = (float)weightDecay;
            bool hasDecay = weightDecay != 0.0;

            int j = 0;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<float>(localLrF);
                var vMom = new System.Numerics.Vector<float>(momF);
                var vWd = new System.Numerics.Vector<float>(wdF);

                for (; j <= simdEnd; j += vLen)
                {
                    var p = new System.Numerics.Vector<float>(pA, pO + j);
                    var g = new System.Numerics.Vector<float>(gA, gO + j);
                    var gEff = hasDecay ? (g + vWd * p) : g;
                    var scaledGrad = gEff * vLr;
                    var velNew = vMom * new System.Numerics.Vector<float>(vA, vO + j) + scaledGrad;
                    velNew.CopyTo(vA, vO + j);
                    var step = useNesterov ? (vMom * velNew + scaledGrad) : velNew;
                    (p - step).CopyTo(pA, pO + j);
                }
            }

            for (; j < length; j++)
            {
                float p = pA[pO + j];
                float g = gA[gO + j];
                float gEff = hasDecay ? (g + wdF * p) : g;
                float scaledGrad = gEff * localLrF;
                float velNew = momF * vA[vO + j] + scaledGrad;
                vA[vO + j] = velNew;
                pA[pO + j] = p - (useNesterov ? (momF * velNew + scaledGrad) : velNew);
            }

            vel.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? vA = ((Tensor<double>)(object)vel).GetCpuBackingForContiguousWrite(out int vO);
            if (pA is null || gA is null || vA is null
                || pO < 0 || gO < 0 || vO < 0
                || pO + length > pA.Length || gO + length > gA.Length || vO + length > vA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<double>.Count;
            int simdEnd = length - vLen;

            double paramNormVal, gradNormVal;
            if (hasExternalNorms)
            {
                paramNormVal = externalParamNorm;
                gradNormVal = externalGradNorm;
            }
            else
            {
                double sumPSq = 0.0;
                double sumGSq = 0.0;
                int i = 0;
                if (simdEnd >= 0)
                {
                    var vSumP = System.Numerics.Vector<double>.Zero;
                    var vSumG = System.Numerics.Vector<double>.Zero;
                    for (; i <= simdEnd; i += vLen)
                    {
                        var p = new System.Numerics.Vector<double>(pA, pO + i);
                        var g = new System.Numerics.Vector<double>(gA, gO + i);
                        vSumP += p * p;
                        vSumG += g * g;
                    }
                    for (int k = 0; k < vLen; k++)
                    {
                        sumPSq += vSumP[k];
                        sumGSq += vSumG[k];
                    }
                }
                for (; i < length; i++)
                {
                    double p = pA[pO + i];
                    double g = gA[gO + i];
                    sumPSq += p * p;
                    sumGSq += g * g;
                }
                paramNormVal = Math.Sqrt(sumPSq);
                gradNormVal = Math.Sqrt(sumGSq);
            }

            double localLr;
            float epsF = (float)epsilon;
            if (isExempt || (float)paramNormVal < epsF || (float)gradNormVal < epsF)
            {
                localLr = baseLr;
            }
            else
            {
                double denom = Math.Max(gradNormVal + weightDecay * paramNormVal + epsilon, safeDenomFloor);
                localLr = (paramNormVal * trustCoeff / denom) * baseLr;
            }

            bool hasDecay = weightDecay != 0.0;
            int j = 0;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<double>(localLr);
                var vMom = new System.Numerics.Vector<double>(momentum);
                var vWd = new System.Numerics.Vector<double>(weightDecay);

                for (; j <= simdEnd; j += vLen)
                {
                    var p = new System.Numerics.Vector<double>(pA, pO + j);
                    var g = new System.Numerics.Vector<double>(gA, gO + j);
                    var gEff = hasDecay ? (g + vWd * p) : g;
                    var scaledGrad = gEff * vLr;
                    var velNew = vMom * new System.Numerics.Vector<double>(vA, vO + j) + scaledGrad;
                    velNew.CopyTo(vA, vO + j);
                    var step = useNesterov ? (vMom * velNew + scaledGrad) : velNew;
                    (p - step).CopyTo(pA, pO + j);
                }
            }

            for (; j < length; j++)
            {
                double p = pA[pO + j];
                double g = gA[gO + j];
                double gEff = hasDecay ? (g + weightDecay * p) : g;
                double scaledGrad = gEff * localLr;
                double velNew = momentum * vA[vO + j] + scaledGrad;
                vA[vO + j] = velNew;
                pA[pO + j] = p - (useNesterov ? (momentum * velNew + scaledGrad) : velNew);
            }

            vel.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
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
        return $"{baseKey}_LARS_{_options.InitialLearningRate}_{_options.TrustCoefficient}_{_options.WeightDecay}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    #endregion
}
