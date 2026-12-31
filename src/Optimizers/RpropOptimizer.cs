using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements Rprop (resilient backpropagation): a per-weight adaptive step size driven by the SIGN of the
/// gradient, with the magnitude discarded entirely.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type of the model being optimized.</typeparam>
/// <typeparam name="TOutput">The output data type of the model being optimized.</typeparam>
/// <remarks>
/// <para>
/// Faithful to the pseudocode of Riedmiller and Braun, "A Direct Adaptive Method for Faster Backpropagation
/// Learning: The RPROP Algorithm" (Proc. IEEE International Conference on Neural Networks, 1993, pp. 586-591,
/// doi:10.1109/ICNN.1993.298623). For each weight, with g_prev the gradient stored from the previous step:
/// </para>
/// <code>
/// if g_prev * g &gt; 0:   Delta = min(Delta * eta_plus,  Delta_max);  w -= sign(g) * Delta;  g_prev = g
/// if g_prev * g &lt; 0:   Delta = max(Delta * eta_minus, Delta_min);  (no move);             g_prev = 0
/// if g_prev * g == 0:  w -= sign(g) * Delta;                                               g_prev = g
/// </code>
/// <para>
/// The sign-reversal branch is the one that is easy to get wrong. The paper takes NO step when the gradient
/// reverses -- it shrinks the step size and waits -- and it zeroes the stored gradient so the following step is
/// treated as a fresh sign rather than as a second reversal. Both halves matter: without the zeroing, a single
/// oscillation would be counted twice and the step size would halve twice for one overshoot. This is the variant
/// Igel and Huesken later labelled Rprop-minus (no weight backtracking), and it is what the paper's published
/// pseudocode and the fused Rprop kernel both implement.
/// </para>
/// <para>
/// Both eager paths are written branchlessly over whole vectors/tensors rather than as elementwise loops with
/// data-dependent branches. The three cases are recovered from sign(g_prev * g) as three disjoint indicator
/// vectors, which keeps the update on the vectorized engine while remaining exactly the three-case rule above.
/// </para>
/// <para>
/// <b>Rprop requires full-batch gradients.</b> The paper is explicit that this is a batch method, and the reason
/// is structural: the algorithm interprets a sign flip as "I overshot the minimum", but on a mini-batch the sign
/// flips constantly from sampling noise alone, so every step size is driven down to Delta_min and training
/// stalls. <see cref="Optimize"/> therefore evaluates the gradient over the entire training set each iteration
/// and this optimizer exposes no batch size. On the tape path the caller controls batching, so the same
/// requirement applies to the caller.
/// </para>
/// <para><b>For Beginners:</b> Nearly every other optimizer moves further when the gradient is large. Rprop
/// throws the size away and keeps only the direction. Each weight carries its own step size: keep pushing the
/// same way and the step grows by 20%, reverse direction and you must have gone too far, so the step is halved
/// and this turn is skipped. That makes it completely immune to gradients that are vanishingly small or
/// explosively large -- but it also means it needs an honest gradient computed over all your data, not a noisy
/// one from a small batch.</para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class RpropOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <inheritdoc/>
    /// <remarks>This optimizer's update is not proportional to one learning rate per parameter.</remarks>
    internal override bool SupportsLearningRatePerParameter => false;

    /// <summary>
    /// The options specific to the Rprop optimizer.
    /// </summary>
    private RpropOptimizerOptions<T, TInput, TOutput> _options;

    /// <summary>
    /// Initializes a new instance of the RpropOptimizer class.
    /// </summary>
    /// <param name="model">The model whose parameters this optimizer updates.</param>
    /// <param name="options">The options for configuring Rprop, or null for the paper's defaults.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when a hyperparameter falls outside the range the algorithm is defined for.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up Rprop with the values from the 1993 paper (grow by 1.2, shrink by
    /// 0.5, first step 0.1). Those defaults are well tested and rarely worth changing.</para>
    /// </remarks>
    public RpropOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        RpropOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        _options = options ?? new RpropOptimizerOptions<T, TInput, TOutput>();

        ValidateHyperparameters(_options);
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Rejects hyperparameters the algorithm is not defined for, at construction rather than mid-training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The Delta_0 range check is not pedantry. The eager paths clamp the step size into
    /// [MinStepSize, MaxStepSize] on every step, which is equivalent to the kernel's one-sided clamps ONLY while
    /// the step size is already inside that interval -- an invariant established by Delta_0 and preserved by every
    /// later step. Starting outside the interval would break the equivalence on the first step, so it is refused.
    /// </para>
    /// </remarks>
    private static void ValidateHyperparameters(RpropOptimizerOptions<T, TInput, TOutput> options)
    {
        if (!(options.EtaPlus > 1.0))
            throw new ArgumentOutOfRangeException(nameof(options.EtaPlus), options.EtaPlus,
                "Rprop's EtaPlus must be greater than 1, otherwise the step size can never grow.");

        if (!(options.EtaMinus > 0.0) || !(options.EtaMinus < 1.0))
            throw new ArgumentOutOfRangeException(nameof(options.EtaMinus), options.EtaMinus,
                "Rprop's EtaMinus must lie strictly between 0 and 1, otherwise a sign reversal cannot shrink the step size.");

        if (!(options.MinStepSize > 0.0))
            throw new ArgumentOutOfRangeException(nameof(options.MinStepSize), options.MinStepSize,
                "Rprop's MinStepSize must be greater than 0.");

        if (!(options.MaxStepSize > options.MinStepSize))
            throw new ArgumentOutOfRangeException(nameof(options.MaxStepSize), options.MaxStepSize,
                $"Rprop's MaxStepSize must exceed MinStepSize ({options.MinStepSize}).");

        if (options.InitialStepSize < options.MinStepSize || options.InitialStepSize > options.MaxStepSize)
            throw new ArgumentOutOfRangeException(nameof(options.InitialStepSize), options.InitialStepSize,
                $"Rprop's InitialStepSize must lie within [{options.MinStepSize}, {options.MaxStepSize}].");
    }

    /// <summary>
    /// Describes this Rprop optimizer for the compiled fused-training kernel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Maps to <see cref="Tensors.Engines.Compilation.OptimizerType.Rprop"/>. All five hyperparameters travel in
    /// <see cref="Tensors.Engines.Compilation.FusedOptimizerExtras"/>, and all five are set explicitly rather
    /// than left to the extras' own defaults -- the extras default Delta_0 to 0.01 while the paper (and this
    /// optimizer) use 0.1, so relying on the default would have started the fused path from a different step size
    /// than the eager path.
    /// </para>
    /// <para>
    /// Declines whenever ANY learning-rate schedule is configured, not merely an unsupported one. Rprop has no
    /// learning rate for a schedule to act on and the fused kernel takes no lr argument, so a scheduled run would
    /// have the schedule quietly ignored on the compiled path while still being visible in configuration.
    /// Refusing to fuse is the honest response.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        if (schedule is not null) return false;

        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.Rprop,
            0f, 0f, 0f, 0f, 0f, null)
        {
            Extras = new Tensors.Engines.Compilation.FusedOptimizerExtras
            {
                RpropEtaPlus = (float)_options.EtaPlus,
                RpropEtaMinus = (float)_options.EtaMinus,
                RpropStepMin = (float)_options.MinStepSize,
                RpropStepMax = (float)_options.MaxStepSize,
                RpropInitialStep = (float)_options.InitialStepSize,
            }
        };
        return true;
    }

    /// <summary>
    /// Initializes the adaptive parameters used by the Rprop optimizer.
    /// </summary>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
    }

    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the Rprop algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para>
    /// Unlike every other gradient optimizer here, this loop does NOT create a batcher. The gradient is computed
    /// over the whole training set on each iteration, because Rprop reads meaning into gradient sign changes and
    /// mini-batch noise would flip those signs for reasons unrelated to the loss surface, collapsing every step
    /// size to Delta_min. That is the paper's stated requirement, not a simplification.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        ValidationHelper<T>.ValidateInputData(inputData);

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();
        // Reset the tape-side state, which persists across Optimize calls on the same instance. Carrying over
        // grown or collapsed step sizes from a previous run would start the next one mid-adaptation.
        _tapePrevGradient.Clear();
        _tapeStepSize.Clear();
        _tapeStep = 0;
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);

            // Full-batch gradient: one honest gradient over all the data, exactly once per iteration.
            if (!TryModelOwnStep(currentSolution, inputData.XTrain, inputData.YTrain))
            {
                var gradient = CalculateGradient(currentSolution, inputData.XTrain, inputData.YTrain);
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
                return CreateOptimizationResult(bestStepData, inputData);
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Updates the current solution using the Rprop update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The gradient of the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution which synthesizes a
        // TapeStepContext and delegates to Step (one source of truth, matches PyTorch/TF/JAX).
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient);
    }

    // Per-parameter Rprop state for tape-based (neural-network) training.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapePrevGradient = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeStepSize = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    /// <remarks>Rprop has no formula of the step count.</remarks>
    private protected override bool CountsStepsPerParameter => false;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T etaPlus = NumOps.FromDouble(_options.EtaPlus);
        T etaMinus = NumOps.FromDouble(_options.EtaMinus);
        T minStep = NumOps.FromDouble(_options.MinStepSize);
        T maxStep = NumOps.FromDouble(_options.MaxStepSize);
        T initialStep = NumOps.FromDouble(_options.InitialStepSize);
        T negativeOne = NumOps.FromDouble(-1.0);

        bool gpuState = typeof(T) == typeof(float)
            && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        foreach (var param in context.Parameters)
        {
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var prevGrad = GetOrCreateShapedOptimizerStateTensor(_tapePrevGradient, param, gpuState);
            if (!_tapeStepSize.TryGetValue(param, out var stepSize))
            {
                stepSize = CreateOptimizerStateTensor(param._shape, gpuState);
                stepSize.Fill(initialStep);
                _tapeStepSize[param] = stepSize;
            }

            if (TryStepHostSimd(param, grad, prevGrad, stepSize, _options.EtaPlus, _options.EtaMinus, _options.MinStepSize, _options.MaxStepSize))
                continue;

            var signOfProduct = Engine.TensorSign(Engine.TensorMultiply(prevGrad, grad));

            // The sign is exactly -1, 0, or +1. Scalar clamps create the one-hot masks without
            // allocating and filling full-size ones/zeros tensors for every parameter on every step.
            var grew = Engine.TensorClamp(signOfProduct, NumOps.Zero, NumOps.One);
            var shrank = Engine.TensorClamp(
                Engine.TensorMultiplyScalar(signOfProduct, negativeOne),
                NumOps.Zero,
                NumOps.One);
            var held = Engine.TensorNegate(
                Engine.TensorSubtractScalar(Engine.TensorAbs(signOfProduct), NumOps.One));

            var factor = Engine.TensorAdd(
                Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(grew, etaPlus),
                    Engine.TensorMultiplyScalar(shrank, etaMinus)),
                held);
            Engine.TensorCopy(
                Engine.TensorClamp(Engine.TensorMultiply(stepSize, factor), minStep, maxStep),
                stepSize);

            var notShrank = Engine.TensorNegate(Engine.TensorSubtractScalar(shrank, NumOps.One));
            var effectiveGradient = Engine.TensorMultiply(grad, notShrank);

            Engine.TensorSubtractInPlace(
                param,
                Engine.TensorMultiply(Engine.TensorSign(effectiveGradient), stepSize));

            Engine.TensorCopy(effectiveGradient, prevGrad);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> prevGrad, Tensor<T> stepSize,
        double etaPlus, double etaMinus, double minStep, double maxStep)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || prevGrad.Length != length || stepSize.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !prevGrad.IsContiguous || !stepSize.IsContiguous)
        {
            return false;
        }

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? pgA = ((Tensor<float>)(object)prevGrad).GetCpuBackingForContiguousWrite(out int pgO);
            float[]? sA = ((Tensor<float>)(object)stepSize).GetCpuBackingForContiguousWrite(out int sO);
            if (pA is null || gA is null || pgA is null || sA is null
                || pO < 0 || gO < 0 || pgO < 0 || sO < 0
                || pO + length > pA.Length || gO + length > gA.Length || pgO + length > pgA.Length || sO + length > sA.Length)
            {
                return false;
            }

            float epF = (float)etaPlus;
            float emF = (float)etaMinus;
            float minF = (float)minStep;
            float maxF = (float)maxStep;
            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vEp = new System.Numerics.Vector<float>(epF);
                var vEm = new System.Numerics.Vector<float>(emF);
                var vMin = new System.Numerics.Vector<float>(minF);
                var vMax = new System.Numerics.Vector<float>(maxF);
                var vZero = System.Numerics.Vector<float>.Zero;
                var vOne = System.Numerics.Vector<float>.One;
                var vNegOne = new System.Numerics.Vector<float>(-1f);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var pg = new System.Numerics.Vector<float>(pgA, pgO + i);
                    var prod = pg * g;

                    var posMask = System.Numerics.Vector.GreaterThan(prod, vZero);
                    var negMask = System.Numerics.Vector.LessThan(prod, vZero);
                    var factor = System.Numerics.Vector.ConditionalSelect(
                        posMask, vEp,
                        System.Numerics.Vector.ConditionalSelect(negMask, vEm, vOne));

                    var sNew = System.Numerics.Vector.Min(
                        System.Numerics.Vector.Max(new System.Numerics.Vector<float>(sA, sO + i) * factor, vMin),
                        vMax);
                    sNew.CopyTo(sA, sO + i);

                    var effG = System.Numerics.Vector.ConditionalSelect(negMask, vZero, g);
                    effG.CopyTo(pgA, pgO + i);

                    var signEff = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(effG, vZero), vOne,
                        System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(effG, vZero), vNegOne, vZero));

                    var pNew = new System.Numerics.Vector<float>(pA, pO + i) - signEff * sNew;
                    pNew.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float prod = pgA[pgO + i] * g;
                float factor = prod > 0f ? epF : (prod < 0f ? emF : 1f);
                float sNew = sA[sO + i] * factor;
                if (sNew < minF) sNew = minF;
                else if (sNew > maxF) sNew = maxF;
                sA[sO + i] = sNew;

                float effG = prod < 0f ? 0f : g;
                pgA[pgO + i] = effG;

                float signEff = effG > 0f ? 1f : (effG < 0f ? -1f : 0f);
                pA[pO + i] -= signEff * sNew;
            }

            stepSize.IncrementVersion();
            prevGrad.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? pgA = ((Tensor<double>)(object)prevGrad).GetCpuBackingForContiguousWrite(out int pgO);
            double[]? sA = ((Tensor<double>)(object)stepSize).GetCpuBackingForContiguousWrite(out int sO);
            if (pA is null || gA is null || pgA is null || sA is null
                || pO < 0 || gO < 0 || pgO < 0 || sO < 0
                || pO + length > pA.Length || gO + length > gA.Length || pgO + length > pgA.Length || sO + length > sA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vEp = new System.Numerics.Vector<double>(etaPlus);
                var vEm = new System.Numerics.Vector<double>(etaMinus);
                var vMin = new System.Numerics.Vector<double>(minStep);
                var vMax = new System.Numerics.Vector<double>(maxStep);
                var vZero = System.Numerics.Vector<double>.Zero;
                var vOne = System.Numerics.Vector<double>.One;
                var vNegOne = new System.Numerics.Vector<double>(-1.0);

                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var pg = new System.Numerics.Vector<double>(pgA, pgO + i);
                    var prod = pg * g;

                    var posMask = System.Numerics.Vector.GreaterThan(prod, vZero);
                    var negMask = System.Numerics.Vector.LessThan(prod, vZero);
                    var factor = System.Numerics.Vector.ConditionalSelect(
                        posMask, vEp,
                        System.Numerics.Vector.ConditionalSelect(negMask, vEm, vOne));

                    var sNew = System.Numerics.Vector.Min(
                        System.Numerics.Vector.Max(new System.Numerics.Vector<double>(sA, sO + i) * factor, vMin),
                        vMax);
                    sNew.CopyTo(sA, sO + i);

                    var effG = System.Numerics.Vector.ConditionalSelect(negMask, vZero, g);
                    effG.CopyTo(pgA, pgO + i);

                    var signEff = System.Numerics.Vector.ConditionalSelect(
                        System.Numerics.Vector.GreaterThan(effG, vZero), vOne,
                        System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(effG, vZero), vNegOne, vZero));

                    var pNew = new System.Numerics.Vector<double>(pA, pO + i) - signEff * sNew;
                    pNew.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double prod = pgA[pgO + i] * g;
                double factor = prod > 0.0 ? etaPlus : (prod < 0.0 ? etaMinus : 1.0);
                double sNew = sA[sO + i] * factor;
                if (sNew < minStep) sNew = minStep;
                else if (sNew > maxStep) sNew = maxStep;
                sA[sO + i] = sNew;

                double effG = prod < 0.0 ? 0.0 : g;
                pgA[pgO + i] = effG;

                double signEff = effG > 0.0 ? 1.0 : (effG < 0.0 ? -1.0 : 0.0);
                pA[pO + i] -= signEff * sNew;
            }

            stepSize.IncrementVersion();
            prevGrad.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    /// <summary>
    /// Gets the current per-weight step sizes, or null before the first update.
    /// </summary>
    /// <returns>The step-size vector Delta.</returns>
    /// <remarks>
    /// <para>
    /// Exposed because these ARE Rprop's learned state, and because they diagnose the classic misuse: step sizes
    /// sitting at <see cref="RpropOptimizerOptions{T, TInput, TOutput}.MinStepSize"/> across the board means the
    /// gradient signs are flipping every step, which in practice means mini-batch noise rather than a genuinely
    /// converged model.
    /// </para>
    /// <para><b>For Beginners:</b> Returns each weight's current step size. If they have all collapsed to the
    /// minimum, Rprop is being fed noisy gradients and is not the right optimizer for that setup.</para>
    /// </remarks>
    public Vector<T>? GetStepSizes()
    {
        var stepSizes = JoinedParameterStep<T>.Current(this) is { Count: 1 } joined && _tapeStepSize.TryGetValue(joined[0], out var live)
            ? live
            : RestoredStateOfSingleParameter(nameof(_tapeStepSize));
        return stepSizes is null ? null : new Vector<T>(stepSizes.ToArray());
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para>
    /// Only the base bookkeeping runs. Rprop has no learning rate to adapt -- the step sizes already adapt
    /// themselves, per weight, which is the entire algorithm -- so the outer increase/decrease machinery the other
    /// optimizers share deliberately has nothing to do here.
    /// </para>
    /// </remarks>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);
    }

    /// <inheritdoc/>
    /// <remarks>Rejects invalid hyperparameters from a checkpoint before any of it is installed.</remarks>
    protected override void ValidateRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        if (options is RpropOptimizerOptions<T, TInput, TOutput> rpropOptions)
            ValidateHyperparameters(rpropOptions);
    }

    /// <summary>
    /// Updates the optimizer's options with new settings.
    /// </summary>
    /// <param name="options">The new options to be applied to the optimizer.</param>
    /// <exception cref="ArgumentException">Thrown when the provided options are not of the correct type.</exception>
    protected override void UpdateOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        if (options is RpropOptimizerOptions<T, TInput, TOutput> rpropOptions)
        {
            ValidateHyperparameters(rpropOptions);
            _options = rpropOptions;
        }
        else
        {
            throw new ArgumentException("Invalid options type. Expected RpropOptimizerOptions.");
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
        return $"{baseKey}_Rprop_{_options.EtaPlus}_{_options.EtaMinus}";
    }
}
