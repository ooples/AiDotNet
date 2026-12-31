using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the AdaDelta optimization algorithm for training neural networks and other machine learning models.
/// </summary>
/// <remarks>
/// <para>
/// AdaDelta is an adaptive learning rate method that dynamically adjusts the learning rate for each parameter
/// based on a moving window of gradient updates. This optimizer addresses some of the drawbacks of AdaGrad,
/// particularly its aggressive, monotonically decreasing learning rate.
/// </para>
/// <para><b>For Beginners:</b> AdaDelta is like a smart assistant that helps your model learn more efficiently.
/// 
/// Imagine you're learning a new skill:
/// - Sometimes you need to practice more on difficult parts (bigger learning steps)
/// - Other times you need to be more careful with easier parts (smaller learning steps)
/// 
/// AdaDelta does this automatically for each part of your model, helping it learn better and faster.
/// It remembers recent changes and uses this information to decide how big the next learning step should be.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AdaDeltaOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes this AdaDelta instance for the fused kernel (Tensors
    /// <c>OptimizerType.AdaDelta</c> = <c>AdaDeltaUpdateSimd(lr, rho, eps)</c>):
    /// Rho → Beta2 slot, Epsilon → eps; the two accumulators live in the plan.
    /// A rho the adaptive rule changes between epochs is taken over by the running plan. Parity-gated.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.AdaDelta,
            GetCurrentLearningRate(),
            0f, _options.Rho, _options.Epsilon, 0f, schedule);
        return true;
    }

    /// <summary>
    /// The configuration options specific to the AdaDelta optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration parameters that control the behavior of the AdaDelta algorithm,
    /// such as rho (decay rate), epsilon (small constant for numerical stability), and adaptive settings.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the instruction manual for our learning assistant.
    /// It contains all the settings that determine how the optimizer behaves, such as how much it
    /// remembers from previous steps and how it adapts over time.
    /// 
    /// These settings can be customized to make the optimizer work better for different types of problems.
    /// </para>
    /// </remarks>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AdaDeltaOptimizerOptions<T, TInput, TOutput> _options => (AdaDeltaOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="AdaDeltaOptimizer{T}"/> class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the AdaDelta optimizer.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the AdaDelta optimizer with the specified options and components.
    /// If no options are provided, default AdaDelta options are used.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting up your learning assistant (the optimizer) with specific instructions.
    ///
    /// You can customize how it works by providing different options and tools:
    /// - options: Special settings for AdaDelta (like how much it remembers from past steps)
    /// - predictionOptions and modelOptions: Rules for measuring how well the model is doing
    /// - modelEvaluator, fitDetector, fitnessCalculator: Different ways to check the model's performance
    /// - modelCache and gradientCache: Places to store information to speed up learning
    ///
    /// If you don't provide these, the optimizer will use default settings.
    /// </para>
    /// </remarks>
    public AdaDeltaOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AdaDeltaOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an AdaDelta optimizer for minimizing a plain function, with no model attached.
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
    public static AdaDeltaOptimizer<T, TInput, TOutput> CreateForFunction(
        AdaDeltaOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private AdaDeltaOptimizer(AdaDeltaOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters for the AdaDelta optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the initial learning rate based on the options provided.
    /// It's called during the optimizer's initialization.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting the starting point for how big the learning steps will be.
    /// 
    /// The initial learning rate is like deciding how big your first step will be when starting to learn something new.
    /// This method sets that initial step size based on the options you provided when creating the optimizer.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        ResetLearningRateToSchedule();
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the AdaDelta algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data.</param>
    /// <returns>The result of the optimization process.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the main optimization loop of AdaDelta. It iteratively updates the model parameters
    /// using the AdaDelta update rule, evaluates the new solution, and checks for convergence or early stopping conditions.
    /// </para>
    /// <para><b>For Beginners:</b> This is the main learning process of the optimizer.
    /// 
    /// Here's what happens:
    /// 1. It starts with a random guess for the best solution
    /// 2. In each step (iteration):
    ///    - It calculates how to improve the current solution
    ///    - It updates the solution using the AdaDelta method
    ///    - It checks if the new solution is better than the previous best
    ///    - It decides whether to stop early if the solution is good enough
    /// 3. It repeats this process until it reaches the maximum number of steps or finds a good enough solution
    /// 
    /// This is like practicing a skill over and over, getting a little better each time, until you're satisfied with your performance.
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

        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = new OptimizationStepData<T, TInput, TOutput>();

        // Reset the accumulators. They are parameter-tensor-keyed dictionaries
        // (_tapeAccSqGrad / _tapeAccSqUpd) that PERSIST across Optimize
        // calls on the same optimizer instance. Without this clear, a
        // second Optimize call on the same optimizer would carry the
        // prior run's AdaDelta history into the new model, biasing
        // every per-parameter step size from iteration 1.
        _tapeAccSqGrad.Clear();
        _tapeAccSqUpd.Clear();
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
    /// Updates the current solution using the AdaDelta update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution (model parameters).</param>
    /// <param name="gradient">The computed gradient for the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the AdaDelta update rule to each parameter of the current solution.
    /// It uses accumulated squared gradients and updates to compute adaptive learning rates for each parameter.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the actual learning happens for each part of the model.
    /// 
    /// For each parameter in the model:
    /// 1. It remembers how much this parameter has changed recently (accumulated squared gradients)
    /// 2. It calculates how much to change the parameter this time (update)
    /// 3. It remembers how big these changes have been (accumulated squared updates)
    /// 4. It applies the change to the parameter
    /// 
    /// This process helps the model learn more efficiently by adjusting bigger for parameters that need more change
    /// and smaller for those that need less change.
    /// </para>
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

    // Per-parameter AdaDelta state for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeAccSqGrad = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeAccSqUpd = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        T rho = NumOps.FromDouble(_options.Rho);
        T oneMinusRho = NumOps.FromDouble(1 - _options.Rho);
        T epsilon = NumOps.FromDouble(_options.Epsilon);

        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        bool unitLearningRate = NumOps.Equals(CurrentLearningRate, NumOps.One);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuAdam && unitLearningRate
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryAdadeltaStepMultiTensor", 2,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeAccSqGrad, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam)),
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeAccSqUpd, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam))
                },
                (float)_options.Rho, (float)_options.Epsilon, 0f)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // Once state exists, zero-gradient rows must decay both accumulators too.
            if (!_tapeAccSqGrad.ContainsKey(param) && !_tapeAccSqUpd.ContainsKey(param)
                && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeAccSqGrad.TryGetValue(param, out var agSp)) { agSp = new Tensor<T>(param._shape); _tapeAccSqGrad[param] = agSp; }
                if (!_tapeAccSqUpd.TryGetValue(param, out var auSp)) { auSp = new Tensor<T>(param._shape); _tapeAccSqUpd[param] = auSp; }
                if (SparseEmbeddingOptimizerHelpers.TryApplyAdaDeltaSparse(
                        param, agSp, auSp,
                        lr: learningRateValue,
                        _options.Rho, _options.Epsilon, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeAccSqGrad.TryGetValue(param, out var accSqGrad)) { accSqGrad = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeAccSqGrad[param] = accSqGrad; }
            if (!_tapeAccSqUpd.TryGetValue(param, out var accSqUpd)) { accSqUpd = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeAccSqUpd[param] = accSqUpd; }

            // The fused kernel applies an unscaled update (learning rate one).
            if (gpuAdam && unitLearningRate && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdadeltaStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)accSqGrad, (Tensor<float>)(object)accSqUpd,
                    (float)_options.Rho, (float)_options.Epsilon, 0f))
                continue;

            if (TryStepHostSimd(param, grad, accSqGrad, accSqUpd, learningRateValue, _options.Rho, _options.Epsilon))
                continue;

            // accSqGrad = rho * accSqGrad + (1 - rho) * grad^2
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(accSqGrad, rho), Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusRho)), accSqGrad);

            // updateUnscaled = (sqrt(accSqUpd + eps) / sqrt(accSqGrad + eps)) * grad
            var rmsUpd = Engine.TensorSqrt(Engine.TensorAddScalar(accSqUpd, epsilon));
            var rmsGrad = Engine.TensorSqrt(Engine.TensorAddScalar(accSqGrad, epsilon));
            var updateUnscaled = Engine.TensorMultiply(Engine.TensorDivide(rmsUpd, rmsGrad), grad);

            // accSqUpd = rho * accSqUpd + (1 - rho) * updateUnscaled^2
            Engine.TensorCopy(Engine.TensorAdd(Engine.TensorMultiplyScalar(accSqUpd, rho), Engine.TensorMultiplyScalar(Engine.TensorMultiply(updateUnscaled, updateUnscaled), oneMinusRho)), accSqUpd);

            // param -= lr * updateUnscaled
            var scaledUpdate = Engine.TensorMultiplyScalar(updateUnscaled, CurrentLearningRate);
            Engine.TensorSubtractInPlace(param, scaledUpdate);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> accSqGrad, Tensor<T> accSqUpd, double lr, double rho, double epsilon)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || accSqGrad.Length != length || accSqUpd.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !accSqGrad.IsContiguous || !accSqUpd.IsContiguous)
        {
            return false;
        }

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? agA = ((Tensor<float>)(object)accSqGrad).GetCpuBackingForContiguousWrite(out int agO);
            float[]? auA = ((Tensor<float>)(object)accSqUpd).GetCpuBackingForContiguousWrite(out int auO);
            if (pA is null || gA is null || agA is null || auA is null
                || pO < 0 || gO < 0 || agO < 0 || auO < 0
                || pO + length > pA.Length || gO + length > gA.Length || agO + length > agA.Length || auO + length > auA.Length)
            {
                return false;
            }

            float lrF = (float)lr;
            float rhoF = (float)rho;
            float oneMinusRhoF = (float)(1.0 - rho);
            float epsF = (float)epsilon;
            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<float>(lrF);
                var vRho = new System.Numerics.Vector<float>(rhoF);
                var vOneMinusRho = new System.Numerics.Vector<float>(oneMinusRhoF);
                var vEps = new System.Numerics.Vector<float>(epsF);
                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var ag = vRho * new System.Numerics.Vector<float>(agA, agO + i) + vOneMinusRho * (g * g);
                    ag.CopyTo(agA, agO + i);

                    var auOld = new System.Numerics.Vector<float>(auA, auO + i);
                    var rmsUpd = System.Numerics.Vector.SquareRoot(auOld + vEps);
                    var rmsGrad = System.Numerics.Vector.SquareRoot(ag + vEps);
                    var upd = (rmsUpd / rmsGrad) * g;

                    var auNew = vRho * auOld + vOneMinusRho * (upd * upd);
                    auNew.CopyTo(auA, auO + i);

                    var p = new System.Numerics.Vector<float>(pA, pO + i) - upd * vLr;
                    p.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float ag = rhoF * agA[agO + i] + oneMinusRhoF * (g * g);
                agA[agO + i] = ag;

                float auOld = auA[auO + i];
                float upd = ((float)Math.Sqrt(auOld + epsF) / (float)Math.Sqrt(ag + epsF)) * g;
                auA[auO + i] = rhoF * auOld + oneMinusRhoF * (upd * upd);
                pA[pO + i] -= upd * lrF;
            }

            accSqGrad.IncrementVersion();
            accSqUpd.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? agA = ((Tensor<double>)(object)accSqGrad).GetCpuBackingForContiguousWrite(out int agO);
            double[]? auA = ((Tensor<double>)(object)accSqUpd).GetCpuBackingForContiguousWrite(out int auO);
            if (pA is null || gA is null || agA is null || auA is null
                || pO < 0 || gO < 0 || agO < 0 || auO < 0
                || pO + length > pA.Length || gO + length > gA.Length || agO + length > agA.Length || auO + length > auA.Length)
            {
                return false;
            }

            double oneMinusRhoVal = 1.0 - rho;
            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<double>(lr);
                var vRho = new System.Numerics.Vector<double>(rho);
                var vOneMinusRho = new System.Numerics.Vector<double>(oneMinusRhoVal);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var ag = vRho * new System.Numerics.Vector<double>(agA, agO + i) + vOneMinusRho * (g * g);
                    ag.CopyTo(agA, agO + i);

                    var auOld = new System.Numerics.Vector<double>(auA, auO + i);
                    var rmsUpd = System.Numerics.Vector.SquareRoot(auOld + vEps);
                    var rmsGrad = System.Numerics.Vector.SquareRoot(ag + vEps);
                    var upd = (rmsUpd / rmsGrad) * g;

                    var auNew = vRho * auOld + vOneMinusRho * (upd * upd);
                    auNew.CopyTo(auA, auO + i);

                    var p = new System.Numerics.Vector<double>(pA, pO + i) - upd * vLr;
                    p.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double ag = rho * agA[agO + i] + oneMinusRhoVal * (g * g);
                agA[agO + i] = ag;

                double auOld = auA[auO + i];
                double upd = (Math.Sqrt(auOld + epsilon) / Math.Sqrt(ag + epsilon)) * g;
                auA[auO + i] = rho * auOld + oneMinusRhoVal * (upd * upd);
                pA[pO + i] -= upd * lr;
            }

            accSqGrad.IncrementVersion();
            accSqUpd.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    #region GPU Optimizer Support

    /// <inheritdoc />
    public override bool SupportsGpuUpdate => true;

    /// <summary>
    /// Updates the adaptive parameters of the AdaDelta optimizer.
    /// </summary>
    /// <param name="currentStepData">The optimization step data for the current iteration.</param>
    /// <param name="previousStepData">The optimization step data for the previous iteration.</param>
    /// <remarks>
    /// <para>
    /// This method updates the adaptive parameters of the AdaDelta optimizer, specifically the rho value
    /// if adaptive rho is enabled in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This method adjusts how the optimizer learns over time.
    /// 
    /// If adaptive rho is turned on:
    /// - If the current solution is better than the previous one, it slightly increases rho
    /// - If the current solution is worse, it slightly decreases rho
    /// 
    /// Rho controls how much the optimizer remembers from past steps. Adjusting it helps the optimizer
    /// adapt to the current state of learning, potentially making it more efficient.
    /// </para>
    /// </remarks>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        if (_options.UseAdaptiveRho)
        {
            if (NumOps.GreaterThan(currentStepData.FitnessScore, previousStepData.FitnessScore))
            {
                _options.Rho = Math.Min(_options.Rho * _options.RhoIncreaseFactor, _options.MaxRho);
            }
            else
            {
                _options.Rho = Math.Max(_options.Rho * _options.RhoDecreaseFactor, _options.MinRho);
            }
        }
    }


    /// <summary>
    /// Gets the current optimizer options.
    /// </summary>
    /// <returns>The current AdaDeltaOptimizerOptions.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the current options used by the AdaDelta optimizer.
    /// </para>
    /// <para><b>For Beginners:</b> This is like checking the current settings of your learning assistant.
    /// 
    /// You can use this to see how the optimizer is currently configured, which can be helpful
    /// if you want to understand its behavior or make changes.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    /// <param name="model">The symbolic model.</param>
    /// <param name="X">The input data matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>A string representing the unique gradient cache key.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradients based on the model, input data,
    /// and specific AdaDelta parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a special label for each set of calculations.
    /// 
    /// Imagine you're organizing your homework:
    /// - You start with a basic label (from the base class)
    /// - Then you add specific information about this AdaDelta optimizer (rho and epsilon values)
    /// 
    /// This helps the optimizer quickly find and reuse calculations it has done before,
    /// which can make the learning process faster.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_AdaDelta_{_options.Rho}_{_options.Epsilon}";
    }

    #endregion
}
