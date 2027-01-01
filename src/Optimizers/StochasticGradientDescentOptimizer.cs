using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Represents a Stochastic Gradient Descent (SGD) optimizer for machine learning models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// The StochasticGradientDescentOptimizer is a gradient-based optimization algorithm that iteratively
/// adjusts model parameters to minimize the loss function. It uses a stochastic approach, updating
/// parameters based on a subset of the training data in each iteration.
/// </para>
/// <para><b>For Beginners:</b> Think of this optimizer as a hiker trying to find the lowest point in a hilly landscape:
/// 
/// - The hiker (optimizer) takes steps downhill to find the lowest point (best model parameters)
/// - Instead of looking at the entire landscape at once, the hiker looks at small patches (subsets of data)
/// - The hiker adjusts their step size (learning rate) as they go
/// - This approach helps the hiker find a good low point quickly, even in a complex landscape
/// 
/// This method is efficient for large datasets and can often find good solutions quickly.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class StochasticGradientDescentOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private StochasticGradientDescentOptimizerOptions<T, TInput, TOutput> _options => (StochasticGradientDescentOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the StochasticGradientDescentOptimizer class.
    /// </summary>
    /// <param name="options">Options specific to the SGD optimizer.</param>
    /// <param name="predictionOptions">Options for prediction statistics.</param>
    /// <param name="modelOptions">Options for model statistics.</param>
    /// <param name="modelEvaluator">The model evaluator to use.</param>
    /// <param name="fitDetector">The fit detector to use.</param>
    /// <param name="fitnessCalculator">The fitness calculator to use.</param>
    /// <param name="modelCache">The model cache to use.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the SGD optimizer with the specified options and components.
    /// If no options are provided, default options are used.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting up your hiker with their gear before the hike:
    /// 
    /// - You can give the hiker special instructions (options) for how to search
    /// - You can provide tools to measure progress (evaluator, fit detector, etc.)
    /// - If you don't provide instructions, the hiker will use a standard set
    /// 
    /// This setup ensures the optimizer is ready to start finding the best solution.
    /// </para>
    /// </remarks>
    public StochasticGradientDescentOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        StochasticGradientDescentOptimizerOptions<T, TInput, TOutput>? options = null,
        IEngine? engine = null)
        : base(model, options ?? new())
    {
    }

    /// <summary>
    /// Creates a stochastic gradient descent optimizer for minimizing a plain function, with no model attached.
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
    public static StochasticGradientDescentOptimizer<T, TInput, TOutput> CreateForFunction(
        StochasticGradientDescentOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(options);

    /// <summary>
    /// Backs <see cref="CreateForFunction"/>: the same setup with no model.
    /// </summary>
    private StochasticGradientDescentOptimizer(StochasticGradientDescentOptimizerOptions<T, TInput, TOutput>? options)
        : base(null, options ?? new())
    {
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Reports plain <see cref="Tensors.Engines.Compilation.OptimizerType.SGD"/>, because that is what
    /// <see cref="Step"/> does: <c>param -= lr * grad</c>, with the sparse path passing an explicit
    /// <c>momentum: 0.0</c>.
    /// </para>
    /// <para>
    /// <c>Optimize</c> DOES call <c>ApplyMomentum</c>, and <c>InitialMomentum</c> defaults to 0.9 — which
    /// makes it tempting to conclude this should map to SGDMomentum. It should not. The two are different
    /// paths: <c>Optimize</c>'s flat-vector loop drives non-neural models (regression, clustering) and never
    /// reaches the compiled plan at all, while <c>Step</c> is the per-tensor tape path that the fused kernel
    /// actually replaces. The spec must match <c>Step</c>; mapping it to SGDMomentum would ADD momentum on the
    /// fused path that the eager tape path does not apply.
    /// </para>
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
        => TryGetGradientDescentFusedConfig(out config);

    /// <inheritdoc />
    protected override bool SupportsModelOwnStep => true;

    // ApplyMomentum uses the configured coefficient throughout; it does not follow the adaptive one.
    private protected override double TrainingLoopMomentum => GradientOptions.InitialMomentum;

    /// <summary>
    /// Performs the optimization process to find the best solution for the given input data.
    /// </summary>
    /// <param name="inputData">The input data to optimize against.</param>
    /// <returns>An optimization result containing the best solution found and associated metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the main SGD algorithm. It iteratively updates the model parameters
    /// based on the calculated gradient, applying momentum and adaptive learning rates if configured.
    /// The process continues until either the maximum number of iterations is reached or early stopping
    /// criteria are met.
    /// </para>
    /// <para><b>For Beginners:</b> This is the main journey of our hiker:
    ///
    /// 1. Start at a random point on the hill (initialize random solution)
    /// 2. For each epoch (pass through the data):
    ///    - Process data in batches (default BatchSize=1 for true stochastic)
    ///    - For each batch:
    ///      - Look around to decide which way is downhill (calculate gradient)
    ///      - Apply momentum if configured
    ///      - Take a step in that direction (update solution)
    ///    - Check if this is the lowest point found so far (evaluate and update best solution)
    ///    - Adjust step size if needed (update adaptive parameters)
    ///    - Decide whether to stop early if no progress is being made
    /// 3. Return the lowest point found during the entire journey
    ///
    /// This process helps find a good solution efficiently, even in complex landscapes.
    /// </para>
    /// <para><b>DataLoader Integration:</b>
    /// This optimizer now uses the DataLoader batching infrastructure which supports:
    /// - Custom samplers (weighted, stratified, curriculum, importance, active learning)
    /// - Reproducible shuffling via RandomSeed
    /// - Option to drop incomplete final batches
    /// - True stochastic behavior with BatchSize=1 (default)
    /// Set these options via GradientBasedOptimizerOptions.DataSampler, ShuffleData, DropLastBatch, and RandomSeed.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Initialize with random solution
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

        // Initialize parameters
        InitializeAdaptiveParameters();

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            // Notify sampler of new epoch (for curriculum/self-paced learning)
            NotifyEpochStart(epoch);

            // Create batcher for the current epoch using DataLoader infrastructure
            // Default BatchSize=1 gives true stochastic gradient descent
            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                currentSolution = TrainBatch(currentSolution, xBatch, yBatch);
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
    /// Updates the current solution based on the calculated gradient.
    /// </summary>
    /// <param name="currentSolution">The current solution to update.</param>
    /// <param name="gradient">The calculated gradient.</param>
    /// <returns>A new ISymbolicModel representing the updated solution.</returns>
    /// <remarks>
    /// <para>
    /// This method applies the gradient descent update rule, subtracting the gradient multiplied by
    /// the learning rate from the current solution's coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the hiker taking a step:
    /// 
    /// - The direction to step is given by the gradient
    /// - The size of the step is controlled by the learning rate
    /// - The hiker moves from their current position in this direction and distance
    /// 
    /// This small step helps the hiker gradually move towards the lowest point.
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


    /// <summary>
    /// Gets the current options for this optimizer.
    /// </summary>
    /// <returns>The current StochasticGradientDescentOptimizerOptions.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the current configuration options of the SGD optimizer.
    /// </para>
    /// <para><b>For Beginners:</b> This is like asking the hiker what their current instructions are:
    /// 
    /// - You can see how the hiker is currently set up to search
    /// - This includes things like how big their steps are, how many steps they're allowed to take, etc.
    /// 
    /// This is useful for understanding or checking the current setup of the optimizer.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique cache key for gradient calculations.
    /// </summary>
    /// <param name="model">The symbolic model for which the gradient is being calculated.</param>
    /// <param name="X">The input data matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string representing the unique cache key.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a unique identifier for caching gradient calculations. It combines the base
    /// cache key with SGD-specific parameters to ensure that cached gradients are only reused when all
    /// relevant parameters are identical.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a unique label for each calculation the hiker does:
    /// 
    /// - It starts with a basic label (baseKey) that describes the general calculation
    /// - It adds SGD-specific information like the current step size (learning rate) and how many steps
    ///   the hiker is allowed to take (max iterations)
    /// - This unique label helps the hiker remember and quickly recall previous calculations
    ///   instead of redoing them unnecessarily
    /// 
    /// This improves efficiency by avoiding redundant calculations.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_SGD_{CurrentLearningRate}_{_options.MaxIterations}";
    }

    /// <inheritdoc />
    internal override bool HasRetainedOutputOutcomeReporting => true;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        // GPU-resident step; CPU fallback when not GPU-resident.
        bool gpuAdam = typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        double learningRate = NumOps.ToDouble(CurrentLearningRate);

        // One whole-parameter-list GPU step for every eligible parameter; the loop below skips the ones it
        // updated and runs every other parameter (and all of them, when the list step declines) as before.
        var gpuListUpdated = gpuAdam
            ? GpuListOptimizerStep<T>.TryApply(context, Engine, "TrySgdStepMultiTensor", 0,
                p => Array.Empty<Tensor<T>>(),
                (float)learningRate)
            : null;
        foreach (var param in context.Parameters)
        {
            if (gpuListUpdated is not null && gpuListUpdated.Contains(param)) continue;
            // True sparse scatter plain SGD.
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                if (SparseEmbeddingOptimizerHelpers.TryApplySgdSparse(
                        param, velocity: null,
                        learningRate,
                        momentum: 0.0, weightDecay: 0.0))
                {
                    continue;
                }
            }

            if (SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
            {
                if (gpuAdam && param.Length == grad.Length
                    && AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TrySgdStep((Tensor<float>)(object)param, (Tensor<float>)(object)grad,
                        (float)learningRate))
                    continue;

                if (TryFusedHostSgdStep(param, grad, learningRate))
                    continue;

                var update = Engine.TensorMultiplyScalar(grad, CurrentLearningRate);
                Engine.TensorSubtractInPlace(param, update);
            }
        }

        ReportRetainedOutputUpdateAccepted();
    }

    /// <summary>
    /// Zero-allocation, single-pass SIMD host SGD update (<c>param -= lr * grad</c>) for contiguous
    /// <see cref="float"/> and <see cref="double"/> tensors.
    /// </summary>
    private bool TryFusedHostSgdStep(Tensor<T> param, Tensor<T> grad, double learningRate)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || !param.IsContiguous || !grad.IsContiguous)
            return false;

        int length = param.Length;
        if (length == 0)
            return true;

        if (typeof(T) == typeof(float))
        {
            var pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(gA, gO, length))
                return false;

            float lr = (float)learningRate;
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<float>.Count)
            {
                int vecLen = System.Numerics.Vector<float>.Count;
                int limit = length - vecLen;
                var vLr = new System.Numerics.Vector<float>(lr);
                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<float>(pA, pO + i);
                    var vg = new System.Numerics.Vector<float>(gA, gO + i);
                    (vp - vLr * vg).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                pA[pO + i] -= lr * gA[gO + i];
            }
        }
        else if (typeof(T) == typeof(double))
        {
            var pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            var gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(gA, gO, length))
                return false;

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<double>.Count)
            {
                int vecLen = System.Numerics.Vector<double>.Count;
                int limit = length - vecLen;
                var vLr = new System.Numerics.Vector<double>(learningRate);
                for (; i <= limit; i += vecLen)
                {
                    var vp = new System.Numerics.Vector<double>(pA, pO + i);
                    var vg = new System.Numerics.Vector<double>(gA, gO + i);
                    (vp - vLr * vg).CopyTo(pA, pO + i);
                }
            }
            for (; i < length; i++)
            {
                pA[pO + i] -= learningRate * gA[gO + i];
            }
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        return true;
    }
}
