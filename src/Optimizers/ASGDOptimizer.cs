using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements ASGD (Averaged Stochastic Gradient Descent): decayed SGD that additionally maintains a running
/// average of the iterates, which is the quantity the method is named for and the one worth reading out.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type of the model being optimized.</typeparam>
/// <typeparam name="TOutput">The output data type of the model being optimized.</typeparam>
/// <remarks>
/// <para>
/// The averaging result is Ruppert (1988) and Polyak and Juditsky, "Acceleration of Stochastic Approximation by
/// Averaging" (SIAM J. Control Optim. 30(4):838-855, 1992, doi:10.1137/0330046): with a slowly decaying step
/// size, the average of the iterates converges at the optimal asymptotic rate even though no individual iterate
/// does. The schedule and decay parameterization used here follows Xu, "Towards Optimal One Pass Large Scale
/// Learning with Averaged Stochastic Gradient Descent" (arXiv:1107.2490, 2011). Per step t:
/// </para>
/// <code>
/// eta_t = gamma_0 / (1 + lambda * gamma_0 * t)^alpha
/// mu_t  = 1 / max(1, t - t0)
/// g_t   = grad + weightDecay * theta
/// theta = theta * (1 - eta_t * lambda) - eta_t * g_t
/// ax    = ax + mu_t * (theta - ax)
/// </code>
/// <para>
/// Note what mu_t does at the two ends of its range. While t is at or below t0 it equals 1, so <c>ax</c> simply
/// copies the current iterate and no averaging happens; past t0 it becomes 1/(t - t0), which is exactly the
/// incremental form of a running mean over the tail of the trajectory. This is why t0 defaults to 1e6: averaging
/// from step 1 would drag the answer back toward the initialization, so the average is deliberately started only
/// once the iterates are fluctuating around the solution rather than still travelling toward it.
/// </para>
/// <para>
/// <c>eta_t</c> is recomputed from <c>gamma_0</c> and the step count on every step rather than being decayed in
/// place, so the schedule is exact and does not accumulate rounding drift over a long run. That also matches the
/// fused ASGD kernel, which is handed a freshly computed <c>eta_t</c> per step.
/// </para>
/// <para><b>For Beginners:</b> Ordinary SGD never really settles down -- each step reacts to one noisy batch, so
/// the model keeps jittering around the right answer instead of stopping on it. ASGD does not try to stop the
/// jitter. It runs ordinary SGD and quietly keeps a running average of everywhere the model has been, because
/// the average of many jittery positions is far closer to the truth than any one of them. It is the same reason
/// the average of many dart throws finds the bullseye better than any single dart.</para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class ASGDOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <inheritdoc/>
    /// <remarks>This optimizer's update is not proportional to one learning rate per parameter.</remarks>
    internal override bool SupportsLearningRatePerParameter => false;

    /// <summary>
    /// The options specific to the ASGD optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private ASGDOptimizerOptions<T, TInput, TOutput> _options => (ASGDOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the ASGDOptimizer class.
    /// </summary>
    /// <param name="model">The model whose parameters this optimizer updates.</param>
    /// <param name="options">The options for configuring the ASGD optimizer, or null for reference defaults.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the optimizer. With no options you get the standard defaults
    /// (step size 0.01, decay 1e-4, exponent 0.75). Remember that averaging does not start until step
    /// <see cref="ASGDOptimizerOptions{T, TInput, TOutput}.T0"/>, which defaults to a million -- lower it if you
    /// want the averaging to actually engage.</para>
    /// </remarks>
    public ASGDOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        ASGDOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Describes this ASGD optimizer for the compiled fused-training kernel.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Maps to <see cref="Tensors.Engines.Compilation.OptimizerType.ASGD"/>. Lambda, Alpha and T0 travel in
    /// <see cref="Tensors.Engines.Compilation.FusedOptimizerExtras"/> rather than the beta/epsilon slots, because
    /// they are not moment decay rates; the plan recomputes eta_t and mu_t from them per step exactly as the
    /// eager path does.
    /// </para>
    /// <para>
    /// Declines when an outer adaptive learning rate or an unsupported LR scheduler is configured. That guard
    /// matters more here than for most optimizers: ASGD already owns a learning-rate schedule of its own, and the
    /// plan bakes gamma_0 in at build time, so an outer schedule that moved gamma_0 afterwards would silently
    /// give the fused path a different trajectory from the eager one.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.ASGD,
            GetCurrentLearningRate(),
            0f, 0f, 0f,
            _options.WeightDecay, schedule)
        {
            Extras = new Tensors.Engines.Compilation.FusedOptimizerExtras
            {
                Lambd = (float)_options.Lambda,
                Alpha = (float)_options.Alpha,
                T0 = (float)_options.T0,
            }
        };
        return true;
    }

    /// <summary>
    /// Initializes the adaptive parameters used by the ASGD optimizer.
    /// </summary>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        // Learning rate is set by the base class from options.InitialLearningRate.
    }

    /// <summary>
    /// Computes the two per-step scalars of the ASGD update.
    /// </summary>
    /// <param name="step">The 1-based time step t.</param>
    /// <param name="gamma0">The base learning rate gamma_0.</param>
    /// <param name="eta">The decayed step size eta_t.</param>
    /// <param name="mu">The averaging weight mu_t.</param>
    /// <remarks>
    /// <para>
    /// Deliberately mirrors the arithmetic the fused plan performs before calling the kernel.
    /// </para>
    /// </remarks>
    private void ComputeSchedule(int step, double gamma0, out double eta, out double mu)
    {
        eta = gamma0 / Math.Pow(1.0 + _options.Lambda * gamma0 * step, _options.Alpha);
        mu = 1.0 / Math.Max(1.0, step - _options.T0);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Off for ASGD. The model step can run the network's FUSED plan, which advances the compiled optimizer's own
    /// state and never calls <see cref="Step(TapeStepContext{T})"/> - the only place <c>_tapeAx</c>/<c>_tapeStep</c>
    /// advance. The averaged iterate, which is the result ASGD exists to produce, would then never be promoted. The
    /// UpdateSolution path always runs Step, so averaging stays exact.
    /// </remarks>
    protected override bool SupportsModelOwnStep => false;

    private protected override bool CanStepOwnObjective => true;

    // Set while Optimize runs: its result is the averaged iterate, which only Step keeps.
    internal override bool RequiresEagerStep => _averagesForResult || base.RequiresEagerStep;

    private bool _averagesForResult;

    /// <summary>
    /// Performs the optimization process using the ASGD algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para>
    /// Once averaging has actually engaged (t has passed t0), the averaged iterate is evaluated alongside the
    /// final one and kept if it scores better. That is the payoff the method exists for -- the average is
    /// supposed to beat the last iterate -- but it is checked rather than assumed, so enabling averaging can
    /// never make the returned model worse.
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
        bool wasAveraging = _averagesForResult;
        _averagesForResult = true;
        try
        {
            return OptimizeWithAveraging(inputData);
        }
        finally
        {
            _averagesForResult = wasAveraging;
        }
    }

    private OptimizationResult<T, TInput, TOutput> OptimizeWithAveraging(OptimizationInputData<T, TInput, TOutput> inputData)
    {

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();
        // Reset the tape-side state (see RAdam/AMSGrad for why this is not optional): both the per-parameter
        // averages and the step counter persist across Optimize calls on the same instance, and a carried-over
        // counter would put the schedule and the averaging window in the wrong place from iteration 1.
        _tapeAx.Clear();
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

        TryPromoteAveragedSolution(currentSolution, inputData, ref bestStepData);

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Evaluates the averaged iterate and adopts it if it scores better than the best solution seen.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A no-op unless averaging has genuinely started (t &gt; t0) -- below that threshold mu_t is 1 and <c>ax</c>
    /// is just a copy of the current iterate, so there would be nothing to compare.
    /// </para>
    /// </remarks>
    private void TryPromoteAveragedSolution(
        IFullModel<T, TInput, TOutput> currentSolution,
        OptimizationInputData<T, TInput, TOutput> inputData,
        ref OptimizationStepData<T, TInput, TOutput> bestStepData)
    {
        var averaged = AveragedParametersFor(currentSolution);
        if (averaged == null)
        {
            return;
        }

        var averagedSolution = InterfaceGuard.Parameterizable(currentSolution).WithParameters(averaged);
        var averagedStepData = EvaluateSolution(averagedSolution, inputData);
        UpdateBestSolution(averagedStepData, ref bestStepData);
    }

    /// <summary>
    /// The averaged iterate for <paramref name="solution"/>, flattened the way the solution flattens its own
    /// parameters, or null while averaging has not started (t &lt;= t0).
    /// </summary>
    /// <remarks>
    /// The tape step keeps the average per parameter tensor in <c>_tapeAx</c>. It is flattened by writing it into the live tensors,
    /// reading the network's own parameter vector (so the ordering is the network's, not a guess), and
    /// restoring the live values, all through the same TensorCopy write path Step uses.
    /// </remarks>
    private Vector<T>? AveragedParametersFor(IFullModel<T, TInput, TOutput> solution)
    {
        if (solution is not AiDotNet.Interfaces.INeuralNetwork<T>)
            return _tapeStep > _options.T0 ? JoinedAverage() : null;

        if (_tapeAx.IsEmpty || _tapeStep <= _options.T0)
            return null;

        var restore = new List<(Tensor<T> Live, Tensor<T> Saved)>(_tapeAx.Count);
        try
        {
            foreach (var entry in _tapeAx)
            {
                var saved = new Tensor<T>(entry.Key._shape);
                Engine.TensorCopy(entry.Key, saved);
                restore.Add((entry.Key, saved));
                Engine.TensorCopy(entry.Value, entry.Key);
            }

            return InterfaceGuard.Parameterizable(solution).GetParameters().Clone();
        }
        finally
        {
            foreach (var (live, saved) in restore)
                Engine.TensorCopy(saved, live);
        }
    }

    /// <summary>
    /// Gets the running average of the iterates, or null if no step has been taken yet.
    /// </summary>
    /// <returns>The averaged parameter vector, or null.</returns>
    /// <remarks>
    /// <para>
    /// This is the quantity ASGD exists to produce. It is exposed rather than substituted automatically because
    /// the caller owns the parameter vector; <see cref="Optimize"/> does consider it on your behalf. Below the
    /// averaging start step it is equal to the current iterate by construction.
    /// </para>
    /// <para><b>For Beginners:</b> Returns the running average of everywhere the model has been. Once averaging
    /// has started, this is usually a better model than the current one.</para>
    /// </remarks>
    public Vector<T>? GetAveragedParameters() => JoinedAverage();

    private Vector<T>? JoinedAverage()
    {
        var average = JoinedParameterStep<T>.Current(this) is { Count: 1 } joined && _tapeAx.TryGetValue(joined[0], out var live)
            ? live
            : RestoredStateOfSingleParameter(nameof(_tapeAx));
        return average is null ? null : new Vector<T>(average.ToArray());
    }

    /// <summary>
    /// Updates the current solution using the ASGD update rule.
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

    // Per-parameter averaged iterate for tape-based (neural-network) training.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeAx = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        double gamma0 = NumOps.ToDouble(CurrentLearningRate);
        ComputeSchedule(_tapeStep, gamma0, out double eta, out double mu);

        T decayFactor = NumOps.FromDouble(1.0 - eta * _options.Lambda);
        T negEta = NumOps.FromDouble(-eta);
        T muT = NumOps.FromDouble(mu);

        bool gpuState = typeof(T) == typeof(float)
            && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        foreach (var param in context.Parameters)
        {
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            // ax seeds from the parameter itself.
            if (!_tapeAx.TryGetValue(param, out var ax))
            {
                ax = CreateOptimizerStateTensor(param._shape, gpuState);
                Engine.TensorCopy(param, ax);
                _tapeAx[param] = ax;
            }

            // g = grad + weightDecay * theta
            double parameterDecay = WeightDecayOf(param, _options.WeightDecay);

            if (TryStepHostSimd(param, grad, ax, 1.0 - eta * _options.Lambda, -eta, mu, parameterDecay))
                continue;

            var effectiveGradient = parameterDecay != 0.0
                ? Engine.TensorAdd(grad, Engine.TensorMultiplyScalar(param, NumOps.FromDouble(parameterDecay)))
                : grad;

            // theta = theta * (1 - eta * lambda) - eta * g
            Engine.TensorCopy(
                Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(param, decayFactor),
                    Engine.TensorMultiplyScalar(effectiveGradient, negEta)),
                param);

            // ax = ax + mu * (theta - ax)
            Engine.TensorCopy(
                Engine.TensorAdd(ax, Engine.TensorMultiplyScalar(Engine.TensorSubtract(param, ax), muT)),
                ax);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> ax,
        double decayFactor, double negEta, double mu, double weightDecay)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || ax.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !ax.IsContiguous)
        {
            return false;
        }

        bool hasDecay = weightDecay != 0.0;

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? axA = ((Tensor<float>)(object)ax).GetCpuBackingForContiguousWrite(out int axO);
            if (pA is null || gA is null || axA is null
                || pO < 0 || gO < 0 || axO < 0
                || pO + length > pA.Length || gO + length > gA.Length || axO + length > axA.Length)
            {
                return false;
            }

            float dfF = (float)decayFactor;
            float negEtaF = (float)negEta;
            float muF = (float)mu;
            float wdF = (float)weightDecay;
            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vDf = new System.Numerics.Vector<float>(dfF);
                var vNegEta = new System.Numerics.Vector<float>(negEtaF);
                var vMu = new System.Numerics.Vector<float>(muF);
                var vWd = new System.Numerics.Vector<float>(wdF);

                for (; i <= simdEnd; i += vLen)
                {
                    var p = new System.Numerics.Vector<float>(pA, pO + i);
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var gEff = hasDecay ? (g + vWd * p) : g;
                    var pNew = p * vDf + gEff * vNegEta;
                    pNew.CopyTo(pA, pO + i);

                    var axOld = new System.Numerics.Vector<float>(axA, axO + i);
                    var axNew = axOld + vMu * (pNew - axOld);
                    axNew.CopyTo(axA, axO + i);
                }
            }

            for (; i < length; i++)
            {
                float p = pA[pO + i];
                float g = gA[gO + i];
                float gEff = hasDecay ? (g + wdF * p) : g;
                float pNew = p * dfF + gEff * negEtaF;
                pA[pO + i] = pNew;

                float axOld = axA[axO + i];
                axA[axO + i] = axOld + muF * (pNew - axOld);
            }

            ax.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? axA = ((Tensor<double>)(object)ax).GetCpuBackingForContiguousWrite(out int axO);
            if (pA is null || gA is null || axA is null
                || pO < 0 || gO < 0 || axO < 0
                || pO + length > pA.Length || gO + length > gA.Length || axO + length > axA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vDf = new System.Numerics.Vector<double>(decayFactor);
                var vNegEta = new System.Numerics.Vector<double>(negEta);
                var vMu = new System.Numerics.Vector<double>(mu);
                var vWd = new System.Numerics.Vector<double>(weightDecay);

                for (; i <= simdEnd; i += vLen)
                {
                    var p = new System.Numerics.Vector<double>(pA, pO + i);
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var gEff = hasDecay ? (g + vWd * p) : g;
                    var pNew = p * vDf + gEff * vNegEta;
                    pNew.CopyTo(pA, pO + i);

                    var axOld = new System.Numerics.Vector<double>(axA, axO + i);
                    var axNew = axOld + vMu * (pNew - axOld);
                    axNew.CopyTo(axA, axO + i);
                }
            }

            for (; i < length; i++)
            {
                double p = pA[pO + i];
                double g = gA[gO + i];
                double gEff = hasDecay ? (g + weightDecay * p) : g;
                double pNew = p * decayFactor + gEff * negEta;
                pA[pO + i] = pNew;

                double axOld = axA[axO + i];
                axA[axO + i] = axOld + mu * (pNew - axOld);
            }

            ax.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    /// <summary>
    /// Returns the tape-path running average for a parameter so the paper's averaging invariant can be tested.
    /// </summary>
    internal Tensor<T>? GetTapeAveragedParameterForTests(Tensor<T> parameter)
        => _tapeAx.TryGetValue(parameter, out var average) ? average : null;

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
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
        return $"{baseKey}_ASGD_{_options.Lambda}_{_options.Alpha}_{_options.T0}";
    }
}
