using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Represents a Follow The Regularized Leader (FTRL) optimizer for machine learning models.
/// </summary>
/// <remarks>
/// <para>
/// The FTRL optimizer is an online learning algorithm that adapts regularization in a per-coordinate fashion.
/// It's particularly effective for sparse datasets and is widely used in click-through rate (CTR) prediction
/// and other online learning scenarios.
/// </para>
/// <para><b>For Beginners:</b> FTRL is an advanced optimization technique that's good at handling large-scale,
/// sparse data. It's often used in online advertising and recommendation systems.
/// 
/// Think of FTRL like a smart learning system that:
/// - Adjusts its learning speed for each feature independently
/// - Can handle situations where most features are zero (sparse data)
/// - Is good at balancing between finding a good solution and not overfitting
/// 
/// For example, in an online advertising system, FTRL might:
/// - Quickly learn which ad categories are important for a user
/// - Ignore or learn slowly from features that rarely appear
/// - Automatically adjust how much it learns from each new piece of data
/// 
/// This makes FTRL particularly good for systems that need to learn and predict in real-time with lots of data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class FTRLOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <inheritdoc/>
    /// <remarks>This optimizer's update is not proportional to one learning rate per parameter.</remarks>
    internal override bool SupportsLearningRatePerParameter => false;

    /// <summary>
    /// Describes this optimizer for the compiled fused-training kernel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Maps to <see cref="Tensors.Engines.Compilation.OptimizerType.FTRL"/>, which implements the same
    /// FTRL-Proximal update (McMahan et al., 2013) this optimizer runs:
    /// </para>
    /// <code>
    /// sigma = (sqrt(n_new) - sqrt(n_old)) / alpha
    /// z    += g - sigma*w
    /// w     = 0                                                                  if |z| &lt;= lambda1
    /// w     = -sign(z)*(|z| - lambda1) / (lambda2 + (sqrt(n_new) + beta)/alpha)  otherwise
    /// </code>
    /// <para>
    /// The kernel expresses the same thing with a general learning-rate power:
    /// <c>sigma = (n_new^-p - n_old^-p)/lr</c> and <c>denom = (beta + n_new^-p)/lr + l2</c>. Passing
    /// <c>LrPower = -0.5</c> turns both powers into square roots, so the two coincide with <c>lr = Alpha</c>
    /// and <c>l2 = Lambda2</c>. The kernel's numerator <c>-(z - sign(z)*l1)</c> is algebraically identical
    /// to <c>-sign(z)*(|z| - l1)</c>, since <c>z = sign(z)*|z|</c>.
    /// </para>
    /// <para>
    /// <c>FtrlBeta</c> has to be passed because the kernel previously assumed beta = 0 — it computed
    /// <c>sqrt(n)/lr</c> with no beta term at all. McMahan's paper uses beta = 1 and this optimizer defaults
    /// to 1, so fusing before that flag existed would have run a different per-coordinate learning-rate
    /// schedule from the eager path on every step.
    /// </para>
    /// <para>
    /// The learning rate is <c>Alpha</c>, not <c>CurrentLearningRate</c>, because Alpha is what the eager
    /// update actually reads. A learning-rate schedule therefore has nothing to act on here, so one being
    /// attached means the caller expects behaviour this optimizer does not have — hence the decline rather
    /// than silently ignoring it.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        if (schedule is not null) return false;

        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.FTRL,
            _options.Alpha,
            0f, 0f, 0f, 0f, schedule)
        {
            Extras = new Tensors.Engines.Compilation.FusedOptimizerExtras
            {
                L1 = (float)_options.Lambda1,
                L2 = (float)_options.Lambda2,
                FtrlBeta = (float)_options.Beta,
                LrPower = -0.5f,
            },
            // The L1 term holds a weight at exactly zero while |z| <= lambda1, so a step can change nothing.
            UpdateCanBeExactlyZero = _options.Lambda1 > 0.0,
        };
        return true;
    }

    /// <summary>
    /// The options specific to the FTRL algorithm.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private FTRLOptimizerOptions<T, TInput, TOutput> _options => (FTRLOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the FTRLOptimizer class.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor sets up the FTRL optimizer with its initial configuration.
    /// You can customize various aspects of how it works, or use default settings if you're unsure.
    /// </para>
    /// </remarks>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the FTRL algorithm.</param>
    /// <param name="engine">The computation engine (CPU or GPU) for vectorized operations.</param>
    public FTRLOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        FTRLOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an FTRL optimizer for minimizing a plain function, with no model attached.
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
    public static FTRLOptimizer<T, TInput, TOutput> CreateForFunction(
        FTRLOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private FTRLOptimizer(FTRLOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters used in the FTRL algorithm.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method sets up the initial learning rate and resets the time step.
    /// The learning rate determines how big the steps are when the algorithm is searching for the best solution.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();

        CurrentLearningRate = NumOps.FromDouble(_options.Alpha);
    }

    // Per-parameter FTRL state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeZ = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeN = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        var alpha = NumOps.FromDouble(_options.Alpha);
        var beta = NumOps.FromDouble(_options.Beta);
        var lambda1 = NumOps.FromDouble(_options.Lambda1);
        var lambda2 = NumOps.FromDouble(_options.Lambda2);

        // On a float GPU engine the FTRL step runs on the device (falls back per parameter when a
        // tensor is not device-resident).
        bool useGpuOptimizer = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = useGpuOptimizer
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryFtrlStepMultiTensor", 2,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeZ, p, q => CreateOptimizerStateTensor(q._shape, useGpuOptimizer)),
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeN, p, q => CreateOptimizerStateTensor(q._shape, useGpuOptimizer))
                },
                (float)_options.Alpha, (float)_options.Lambda1, (float)_options.Lambda2, (float)_options.Beta)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // True sparse scatter FTRL: z, n accumulators + param at touched indices.
            // FTRL's sqrt(n) schedule is encoded via lr_power = -0.5; pass that
            // explicitly so callers can override if they want a different power.
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeZ.TryGetValue(param, out var zSp)) { zSp = new Tensor<T>(param._shape); _tapeZ[param] = zSp; }
                if (!_tapeN.TryGetValue(param, out var nSp)) { nSp = new Tensor<T>(param._shape); _tapeN[param] = nSp; }
                if (SparseEmbeddingOptimizerHelpers.TryApplyFtrlSparse(
                        param, zSp, nSp,
                        _options.Alpha,
                        _options.Lambda1, _options.Lambda2, lrPower: -0.5, beta: _options.Beta))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeZ.TryGetValue(param, out var z))
            {
                z = CreateOptimizerStateTensor(param._shape, useGpuOptimizer);
                _tapeZ[param] = z;
            }
            if (!_tapeN.TryGetValue(param, out var n))
            {
                n = CreateOptimizerStateTensor(param._shape, useGpuOptimizer);
                _tapeN[param] = n;
            }

            if (useGpuOptimizer && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryFtrlStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)z, (Tensor<float>)(object)n,
                    (float)_options.Alpha, (float)_options.Lambda1, (float)_options.Lambda2, (float)_options.Beta))
                continue;

            if (TryStepHostSimd(param, grad, z, n, _options.Alpha, _options.Beta, _options.Lambda1, _options.Lambda2))
                continue;

            // n_new = n + grad^2
            var gradSq = Engine.TensorMultiply(grad, grad);
            var nNew = Engine.TensorAdd(n, gradSq);

            // sigma = (sqrt(n_new) - sqrt(n)) / alpha
            var sigma = Engine.TensorDivideScalar(Engine.TensorSubtract(Engine.TensorSqrt(nNew), Engine.TensorSqrt(n)), alpha);

            // z = z + grad - sigma * param
            Engine.TensorAddInPlace(z, Engine.TensorSubtract(grad, Engine.TensorMultiply(sigma, param)));

            // n = n_new
            Engine.TensorCopy(nNew, n);

            // Vectorized L1 proximal operator:
            // mask = |z| > lambda1 (nonzero = true for TensorWhere)
            var absZ = Engine.TensorAbs(z);
            var sparseMask = Engine.TensorGreaterThan(absZ, lambda1);

            // For non-sparse elements: w = -sign(z) * (|z| - lambda1) / (lambda2 + (sqrt(n) + beta) / alpha)
            var signZ = Engine.TensorSign(z);
            var numerator = Engine.TensorMultiply(Engine.TensorNegate(signZ), Engine.TensorSubtractScalar(absZ, lambda1));
            var denom = Engine.TensorAddScalar(Engine.TensorDivideScalar(Engine.TensorAddScalar(Engine.TensorSqrt(nNew), beta), alpha), lambda2);
            var ftrlUpdate = Engine.TensorDivide(numerator, denom);

            // Apply: where |z| > lambda1 use ftrl_update, else zero
            var zeros = new Tensor<T>(param._shape);
            var result = Engine.TensorWhere(sparseMask, ftrlUpdate, zeros);
            Engine.TensorCopy(result, param);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> z, Tensor<T> n,
        double alpha, double beta, double lambda1, double lambda2)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || z.Length != length || n.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !z.IsContiguous || !n.IsContiguous)
        {
            return false;
        }

        double invAlpha = 1.0 / alpha;

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? zA = ((Tensor<float>)(object)z).GetCpuBackingForContiguousWrite(out int zO);
            float[]? nA = ((Tensor<float>)(object)n).GetCpuBackingForContiguousWrite(out int nO);
            if (pA is null || gA is null || zA is null || nA is null
                || pO < 0 || gO < 0 || zO < 0 || nO < 0
                || pO + length > pA.Length || gO + length > gA.Length || zO + length > zA.Length || nO + length > nA.Length)
            {
                return false;
            }

            float invAlphaF = (float)invAlpha;
            float betaF = (float)beta;
            float l1F = (float)lambda1;
            float l2F = (float)lambda2;
            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vInvAlpha = new System.Numerics.Vector<float>(invAlphaF);
                var vBeta = new System.Numerics.Vector<float>(betaF);
                var vL1 = new System.Numerics.Vector<float>(l1F);
                var vL2 = new System.Numerics.Vector<float>(l2F);
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                var vNegOne = new System.Numerics.Vector<float>(-1f);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var nOld = new System.Numerics.Vector<float>(nA, nO + i);
                    var nNew = nOld + g * g;
                    nNew.CopyTo(nA, nO + i);

                    var sqrtNOld = System.Numerics.Vector.SquareRoot(nOld);
                    var sqrtNNew = System.Numerics.Vector.SquareRoot(nNew);
                    var sigma = (sqrtNNew - sqrtNOld) * vInvAlpha;

                    var pOld = new System.Numerics.Vector<float>(pA, pO + i);
                    var zVal = new System.Numerics.Vector<float>(zA, zO + i) + (g - sigma * pOld);
                    zVal.CopyTo(zA, zO + i);

                    var absZ = System.Numerics.Vector.Abs(zVal);
                    var mask = System.Numerics.Vector.GreaterThan(absZ, vL1);
                    var negSignZ = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(zVal, vZero), vNegOne,
                        System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(zVal, vZero), vOne, vZero));
                    var denom = vL2 + (sqrtNNew + vBeta) * vInvAlpha;
                    var update = (negSignZ * (absZ - vL1)) / denom;
                    var pNew = System.Numerics.Vector.ConditionalSelect(mask, update, vZero);
                    pNew.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float nOld = nA[nO + i];
                float nNew = nOld + g * g;
                nA[nO + i] = nNew;

                float sqrtNNew = (float)Math.Sqrt(nNew);
                float sigma = (sqrtNNew - (float)Math.Sqrt(nOld)) * invAlphaF;
                float zVal = zA[zO + i] + (g - sigma * pA[pO + i]);
                zA[zO + i] = zVal;

                float absZ = Math.Abs(zVal);
                if (absZ > l1F)
                {
                    float negSignZ = zVal > 0f ? -1f : (zVal < 0f ? 1f : 0f);
                    float denom = l2F + (sqrtNNew + betaF) * invAlphaF;
                    pA[pO + i] = (negSignZ * (absZ - l1F)) / denom;
                }
                else
                {
                    pA[pO + i] = 0f;
                }
            }

            z.IncrementVersion();
            n.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? zA = ((Tensor<double>)(object)z).GetCpuBackingForContiguousWrite(out int zO);
            double[]? nA = ((Tensor<double>)(object)n).GetCpuBackingForContiguousWrite(out int nO);
            if (pA is null || gA is null || zA is null || nA is null
                || pO < 0 || gO < 0 || zO < 0 || nO < 0
                || pO + length > pA.Length || gO + length > gA.Length || zO + length > zA.Length || nO + length > nA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vInvAlpha = new System.Numerics.Vector<double>(invAlpha);
                var vBeta = new System.Numerics.Vector<double>(beta);
                var vL1 = new System.Numerics.Vector<double>(lambda1);
                var vL2 = new System.Numerics.Vector<double>(lambda2);
                var vZero = System.Numerics.Vector<double>.Zero;
                var vOne = System.Numerics.Vector<double>.One;
                var vNegOne = new System.Numerics.Vector<double>(-1.0);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var nOld = new System.Numerics.Vector<double>(nA, nO + i);
                    var nNew = nOld + g * g;
                    nNew.CopyTo(nA, nO + i);

                    var sqrtNOld = System.Numerics.Vector.SquareRoot(nOld);
                    var sqrtNNew = System.Numerics.Vector.SquareRoot(nNew);
                    var sigma = (sqrtNNew - sqrtNOld) * vInvAlpha;

                    var pOld = new System.Numerics.Vector<double>(pA, pO + i);
                    var zVal = new System.Numerics.Vector<double>(zA, zO + i) + (g - sigma * pOld);
                    zVal.CopyTo(zA, zO + i);

                    var absZ = System.Numerics.Vector.Abs(zVal);
                    var mask = System.Numerics.Vector.GreaterThan(absZ, vL1);
                    var negSignZ = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(zVal, vZero), vNegOne,
                        System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(zVal, vZero), vOne, vZero));
                    var denom = vL2 + (sqrtNNew + vBeta) * vInvAlpha;
                    var update = (negSignZ * (absZ - vL1)) / denom;
                    var pNew = System.Numerics.Vector.ConditionalSelect(mask, update, vZero);
                    pNew.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double nOld = nA[nO + i];
                double nNew = nOld + g * g;
                nA[nO + i] = nNew;

                double sqrtNNew = Math.Sqrt(nNew);
                double sigma = (sqrtNNew - Math.Sqrt(nOld)) * invAlpha;
                double zVal = zA[zO + i] + (g - sigma * pA[pO + i]);
                zA[zO + i] = zVal;

                double absZ = Math.Abs(zVal);
                if (absZ > lambda1)
                {
                    double negSignZ = zVal > 0.0 ? -1.0 : (zVal < 0.0 ? 1.0 : 0.0);
                    double denom = lambda2 + (sqrtNNew + beta) * invAlpha;
                    pA[pO + i] = (negSignZ * (absZ - lambda1)) / denom;
                }
                else
                {
                    pA[pO + i] = 0.0;
                }
            }

            z.IncrementVersion();
            n.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the main optimization process using the FTRL algorithm.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the heart of the FTRL algorithm. It starts with a random solution
    /// and iteratively improves it. In each iteration, it:
    /// 1. Calculates how to improve the current solution (the gradient)
    /// 2. Updates the solution based on this calculation
    /// 3. Checks if this new solution is the best one found so far
    /// 4. Decides whether to stop or continue improving
    ///
    /// It's like a climber trying to find the highest peak, taking steps based on the slope they feel under their feet.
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
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                currentSolution = UpdateSolution(currentSolution, gradient);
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
    /// Updates the current solution using the FTRL update rule.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method applies the FTRL algorithm's specific way of updating the solution.
    /// It's like adjusting the recipe based on how well the last batch of cookies turned out, but in a very
    /// sophisticated way that considers the history of all previous batches.
    /// </para>
    /// </remarks>
    /// <param name="currentSolution">The current solution.</param>
    /// <param name="gradient">The calculated gradient.</param>
    /// <returns>The updated solution.</returns>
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

    /// <summary>
    /// Updates the adaptive parameters based on the optimization progress.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adjusts how fast the algorithm learns based on its recent performance.
    /// If it's improving, it might speed up. If it's not improving, it might slow down to be more careful.
    /// It's like adjusting your study pace based on how well you're understanding the material.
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
    /// Retrieves the current options of the FTRL optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you see what settings the optimizer is currently using.
    /// It's like checking the current settings on a machine to understand how it's configured.
    /// </para>
    /// </remarks>
    /// <returns>The current optimization algorithm options.</returns>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a unique identifier for storing and retrieving
    /// calculated gradients. It's like creating a label for a file drawer where you store specific calculations.
    /// This helps the optimizer avoid redoing calculations it has already performed, making it more efficient.
    /// </para>
    /// </remarks>
    /// <param name="model">The current model.</param>
    /// <param name="X">The input data matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>A string that uniquely identifies the gradient for the given inputs.</returns>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_FTRL_{_options.Alpha}_{_options.Beta}_{_options.Lambda1}_{_options.Lambda2}";
    }
}
