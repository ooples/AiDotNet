using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Represents an Adagrad (Adaptive Gradient) optimizer for gradient-based optimization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// The Adagrad optimizer adapts the learning rate for each parameter based on the historical gradients.
/// It performs larger updates for infrequent parameters and smaller updates for frequent ones.
/// </para>
/// <para><b>For Beginners:</b> Adagrad is like a smart learning assistant that adjusts how much it learns
/// for each piece of information based on how often it has seen similar information before.
/// 
/// - It learns more from new or rare information
/// - It learns less from common or frequently seen information
/// - This helps it focus on the most important parts of what it's learning
/// 
/// This can be especially useful when some parts of your data are more important or occur less frequently.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AdagradOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// Describes this Adagrad instance for the fused kernel (Tensors
    /// <c>OptimizerType.Adagrad</c> = <c>AdagradUpdateSimd(lr, eps)</c>):
    /// Epsilon → eps; the running squared-gradient accumulator lives in the plan.
    /// The adaptive LR-increase/decrease factors only fire under
    /// UseAdaptiveLearningRate, which is declined here (→ eager). Parity-gated.
    /// </summary>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            Tensors.Engines.Compilation.OptimizerType.Adagrad,
            GetCurrentLearningRate(),
            0f, 0f, _options.Epsilon, 0f, schedule);
        return true;
    }

    /// <summary>
    /// The configuration options specific to the Adagrad optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration parameters that control the behavior of the Adagrad algorithm,
    /// such as learning rate, epsilon value, and convergence criteria.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the instruction manual for our learning assistant.
    /// It contains all the settings that determine how the optimizer behaves, such as how fast it learns
    /// and when it should consider its job complete.
    /// 
    /// These settings can be customized to make the optimizer work better for different types of problems.
    /// </para>
    /// </remarks>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AdagradOptimizerOptions<T, TInput, TOutput> _options => (AdagradOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the AdagradOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the Adagrad optimizer.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the Adagrad optimizer with the specified options and components.
    /// If no options are provided, it uses default AdagradOptimizerOptions.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting up your learning assistant with specific instructions.
    ///
    /// You can customize:
    /// - How the assistant learns (options)
    /// - How it measures its progress (predictionOptions, modelOptions)
    /// - How it evaluates its performance (modelEvaluator, fitDetector, fitnessCalculator)
    /// - How it remembers what it has learned (modelCache, gradientCache)
    ///
    /// If you don't specify these, it will use default settings.
    /// </para>
    /// </remarks>
    public AdagradOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AdagradOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an Adagrad optimizer for minimizing a plain function, with no model attached.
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
    public static AdagradOptimizer<T, TInput, TOutput> CreateForFunction(
        AdagradOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private AdagradOptimizer(AdagradOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters for the Adagrad optimizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up the initial learning rate for the optimizer based on the options.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting the initial speed at which your assistant learns.
    /// 
    /// The learning rate determines how big the steps are when the optimizer is trying to find the best solution.
    /// A good initial learning rate helps the optimizer start its learning process effectively.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        ResetLearningRateToSchedule();
    }

    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the Adagrad algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization.</param>
    /// <returns>The result of the optimization process.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the main optimization loop of the Adagrad algorithm. It iteratively
    /// updates the solution based on calculated gradients and accumulated squared gradients.
    /// </para>
    /// <para><b>For Beginners:</b> This is the main learning process of the Adagrad optimizer.
    /// 
    /// Here's what happens in each iteration:
    /// 1. Calculate how to improve the current solution (gradient)
    /// 2. Update the memory of past improvements (accumulated squared gradients)
    /// 3. Create a new, hopefully better solution
    /// 4. Check if this new solution is the best so far
    /// 5. Adjust how the optimizer learns (adaptive parameters)
    /// 6. Check if we should stop early (if the solution is good enough)
    /// 
    /// This process repeats until we reach the maximum number of iterations or find a good enough solution.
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

        // Clear the tape-side accumulator so a reused optimizer instance starts a
        // new run with fresh Adagrad state instead of bleeding the previous run's.
        _tapeAccSqGrad.Clear();
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;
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
    /// Updates the current solution using the Adagrad update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution model.</param>
    /// <param name="gradient">The calculated gradient.</param>
    /// <returns>A new solution model after applying the Adagrad update.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the Adagrad update rule to each coefficient of the current solution.
    /// It uses the accumulated squared gradients to adapt the learning rate for each parameter.
    /// </para>
    /// <para><b>For Beginners:</b> This is like taking a step towards a better solution.
    /// 
    /// For each part of the solution:
    /// 1. Calculate a custom learning rate based on past improvements
    /// 2. Use this rate to decide how big a step to take
    /// 3. Take the step by updating that part of the solution
    /// 
    /// This adaptive approach allows the optimizer to take larger steps for less frequently updated parts
    /// and smaller steps for more frequently updated parts.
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

    // Per-parameter accumulated squared gradient for tape-based training
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeAccSqGrad = new(TensorReferenceComparer<Tensor<T>>.Instance);

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        T epsilon = NumOps.FromDouble(_options.Epsilon);

        // GPU-resident step; CPU fallback per-param when not GPU-resident.
        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;

        double learningRateValue = NumOps.ToDouble(CurrentLearningRate);
        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuAdam
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TryAdagradStepMultiTensor", 1,
                p => new[]
                {
                    GpuListOptimizerStep<T>.GetOrAddState(_tapeAccSqGrad, p, q => CreateOptimizerStateTensor(q._shape, gpuAdam))
                },
                (float)learningRateValue, (float)_options.Epsilon, 0f)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // True sparse scatter: accumulator + param at touched rows only.
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (!_tapeAccSqGrad.TryGetValue(param, out var accSqSp)) { accSqSp = new Tensor<T>(param._shape); _tapeAccSqGrad[param] = accSqSp; }
                if (SparseEmbeddingOptimizerHelpers.TryApplyAdagradSparse(
                        param, accSqSp,
                        learningRateValue,
                        _options.Epsilon, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            if (!_tapeAccSqGrad.TryGetValue(param, out var accSq)) { accSq = CreateOptimizerStateTensor(param._shape, gpuAdam); _tapeAccSqGrad[param] = accSq; }

            if (gpuAdam && param.Length == grad.Length
                && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdagradStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad, (Tensor<float>)(object)accSq,
                    (float)learningRateValue, (float)_options.Epsilon, 0f))
                continue;

            if (TryStepHostSimd(param, grad, accSq, learningRateValue, _options.Epsilon))
                continue;

            // accSqGrad += grad^2
            Engine.TensorAddInPlace(accSq, Engine.TensorMultiply(grad, grad));

            // param -= lr * grad / (sqrt(accSqGrad) + epsilon)
            var denom = Engine.TensorAddScalar(Engine.TensorSqrt(accSq), epsilon);
            var update = Engine.TensorMultiplyScalar(Engine.TensorDivide(grad, denom), CurrentLearningRate);
            Engine.TensorSubtractInPlace(param, update);
        }
    }

    private bool TryStepHostSimd(Tensor<T> param, Tensor<T> grad, Tensor<T> accSq, double lr, double epsilon)
    {
        int length = param.Length;
        if (Engine.SupportsGpu || grad.Length != length || accSq.Length != length
            || !param.IsContiguous || !grad.IsContiguous || !accSq.IsContiguous)
        {
            return false;
        }

        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            float[]? aA = ((Tensor<float>)(object)accSq).GetCpuBackingForContiguousWrite(out int aO);
            if (pA is null || gA is null || aA is null
                || pO < 0 || gO < 0 || aO < 0
                || pO + length > pA.Length || gO + length > gA.Length || aO + length > aA.Length)
            {
                return false;
            }

            float lrF = (float)lr;
            float epsF = (float)epsilon;
            int vLen = System.Numerics.Vector<float>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<float>(lrF);
                var vEps = new System.Numerics.Vector<float>(epsF);
                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<float>(gA, gO + i);
                    var a = new System.Numerics.Vector<float>(aA, aO + i) + g * g;
                    a.CopyTo(aA, aO + i);
                    var p = new System.Numerics.Vector<float>(pA, pO + i);
                    p -= (g / (System.Numerics.Vector.SquareRoot(a) + vEps)) * vLr;
                    p.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                float g = gA[gO + i];
                float a = aA[aO + i] + g * g;
                aA[aO + i] = a;
                pA[pO + i] -= (g / ((float)Math.Sqrt(a) + epsF)) * lrF;
            }

            accSq.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            double[]? aA = ((Tensor<double>)(object)accSq).GetCpuBackingForContiguousWrite(out int aO);
            if (pA is null || gA is null || aA is null
                || pO < 0 || gO < 0 || aO < 0
                || pO + length > pA.Length || gO + length > gA.Length || aO + length > aA.Length)
            {
                return false;
            }

            int vLen = System.Numerics.Vector<double>.Count;
            int i = 0;
            int simdEnd = length - vLen;
            if (simdEnd >= 0)
            {
                var vLr = new System.Numerics.Vector<double>(lr);
                var vEps = new System.Numerics.Vector<double>(epsilon);
                for (; i <= simdEnd; i += vLen)
                {
                    var g = new System.Numerics.Vector<double>(gA, gO + i);
                    var a = new System.Numerics.Vector<double>(aA, aO + i) + g * g;
                    a.CopyTo(aA, aO + i);
                    var p = new System.Numerics.Vector<double>(pA, pO + i);
                    p -= (g / (System.Numerics.Vector.SquareRoot(a) + vEps)) * vLr;
                    p.CopyTo(pA, pO + i);
                }
            }

            for (; i < length; i++)
            {
                double g = gA[gO + i];
                double a = aA[aO + i] + g * g;
                aA[aO + i] = a;
                pA[pO + i] -= (g / (Math.Sqrt(a) + epsilon)) * lr;
            }

            accSq.IncrementVersion();
            param.IncrementVersion();
            return true;
        }

        return false;
    }

    /// <summary>
    /// Updates the adaptive parameters of the Adagrad optimizer.
    /// </summary>
    /// <param name="currentStepData">The optimization step data for the current iteration.</param>
    /// <param name="previousStepData">The optimization step data for the previous iteration.</param>
    /// <remarks>
    /// <para>
    /// This method updates the learning rate if adaptive learning rate is enabled in the options.
    /// It increases or decreases the learning rate based on whether the current solution is better than the previous one.
    /// </para>
    /// <para><b>For Beginners:</b> This is like adjusting how fast the optimizer learns based on its recent progress.
    /// 
    /// If adaptive learning rate is turned on:
    /// - If the current solution is better, slightly increase the learning rate
    /// - If the current solution is worse, slightly decrease the learning rate
    /// - Keep the learning rate within specified limits
    /// 
    /// This helps the optimizer adapt its learning speed based on how well it's doing,
    /// potentially making the learning process more efficient.
    /// </para>
    /// </remarks>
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

            CurrentLearningRate = MathHelper.Max(NumOps.FromDouble(_options.MinLearningRate),
                MathHelper.Min(NumOps.FromDouble(_options.MaxLearningRate), CurrentLearningRate));
        }
    }


    /// <summary>
    /// Retrieves the current options of the Adagrad optimizer.
    /// </summary>
    /// <returns>The current AdagradOptimizerOptions.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the current configuration options of the Adagrad optimizer.
    /// </para>
    /// <para><b>For Beginners:</b> This is like asking your learning assistant for its current instructions.
    /// 
    /// It allows you to check:
    /// - What learning rate the optimizer is using
    /// - How many iterations it will run
    /// - Other specific settings for the Adagrad method
    /// 
    /// This can be useful for understanding how the optimizer is currently set up or for saving its configuration.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients based on the model, input data, and Adagrad-specific parameters.
    /// </summary>
    /// <param name="model">The symbolic model.</param>
    /// <param name="X">The input feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string representing the unique gradient cache key.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradients. It combines the base cache key with
    /// Adagrad-specific parameters to ensure that cached gradients are only reused when all relevant factors are identical.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a unique label for each set of calculations.
    /// 
    /// The label includes:
    /// - Information about the model and data (from the base class)
    /// - Specific settings of the Adagrad optimizer (initial learning rate and epsilon)
    /// 
    /// This helps the optimizer quickly find and reuse previous calculations when the same situation occurs again,
    /// which can save time and computational resources.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Adagrad_{_options.InitialLearningRate}_{_options.Epsilon}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    #endregion
}
