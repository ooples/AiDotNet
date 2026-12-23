using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Quasi-hyperbolic Adam: Adam whose step mixes the average gradient with the current one.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type of the model being optimized.</typeparam>
/// <typeparam name="TOutput">The output data type of the model being optimized.</typeparam>
/// <remarks>
/// <para>
/// Ma and Yarats 2019, "Quasi-hyperbolic momentum and Adam for deep learning" (arXiv:1810.06801), algorithm 2. With the
/// bias-corrected averages m and v of the gradient g and of its square, a step is
/// </para>
/// <code>
/// theta = theta - lr * ((1 - nu1) * g + nu1 * m) / (sqrt((1 - nu2) * g^2 + nu2 * v) + epsilon)
/// </code>
/// <para>
/// With nu1 = nu2 = 1 this is Adam, and with nu1 = 0 and nu2 = 1 it is RMSProp with bias correction.
/// </para>
/// <para>
/// <b>For Beginners:</b> Adam follows the average of the recent gradients, which reacts late when the slope changes. This
/// variant also listens to the newest gradient, so the average can be a long one without the steps lagging behind.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class QHAdamOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>
{
    /// <summary>
    /// The options specific to the QHAdam optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private QHAdamOptimizerOptions<T, TInput, TOutput> _options => (QHAdamOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Initializes a new instance of the QHAdamOptimizer class.
    /// </summary>
    /// <param name="model">The model whose parameters this optimizer updates.</param>
    /// <param name="options">The options for configuring the QHAdam optimizer, or null for paper defaults.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the QHAdam optimizer. Passing no options gives you the settings
    /// from the paper (learning rate 0.001, beta1 0.995, beta2 0.999, nu1 0.7, nu2 1), which are a good default for most models.
    /// </para>
    /// </remarks>
    public QHAdamOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        QHAdamOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        _options.Validate();
        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Initializes the adaptive parameters used by the QHAdam optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This resets the learning rate and time step to their starting values,
    /// preparing the optimizer for a new optimization run.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        base.InitializeAdaptiveParameters();
        // Learning rate is set by the base class from options.InitialLearningRate.
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the QHAdam algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the main optimization loop. It repeatedly updates the solution using
    /// QHAdam steps until it converges or hits a stopping condition.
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
        // Reset the NN tape-side state. It uses
        // parameter-tensor-keyed dictionaries plus a separate _tapeStep counter that PERSIST across Optimize
        // calls on the same optimizer instance, so a second Optimize call would start with the first run's averages.
        _tapeM.Clear();
        _tapeV.Clear();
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

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Updates the current solution using the QHAdam update rule.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The gradient of the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution which synthesizes a
        // TapeStepContext and delegates to Step (one source of truth, matches PyTorch/TF/JAX).
        // Non-NN solutions (regression, clustering, classical models) step on their joined parameters.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }

        return StepJoinedSolution(currentSolution, gradient);
    }

    // Per-parameter QHAdam state for tape-based (neural-network) training.
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        // The weights of the bias-corrected averages.
        T averageWeight = NumOps.FromDouble(_options.Nu1 / (1 - Math.Pow(_options.Beta1, _tapeStep)));
        T squareWeight = NumOps.FromDouble(_options.Nu2 / (1 - Math.Pow(_options.Beta2, _tapeStep)));

        bool gpuState = typeof(T) == typeof(float)
            && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        var gpuEngine = gpuState ? Engine as AiDotNet.Tensors.Engines.DirectGpuTensorEngine : null;
        using var gpuOp = gpuEngine?.EnterGpuOp();

        foreach (var param in context.Parameters)
        {
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            var m = GetOrCreateShapedOptimizerStateTensor(_tapeM, param, gpuState);
            var v = GetOrCreateShapedOptimizerStateTensor(_tapeV, param, gpuState);

            using var scope = TensorScope.Begin();

            // m = beta1 * m + (1 - beta1) * grad
            Engine.TensorCopy(
                Engine.TensorAdd(Engine.TensorMultiplyScalar(m, beta1), Engine.TensorMultiplyScalar(grad, oneMinusBeta1)),
                m);

            // v = beta2 * v + (1 - beta2) * grad^2
            Engine.TensorCopy(
                Engine.TensorAdd(
                    Engine.TensorMultiplyScalar(v, beta2),
                    Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), oneMinusBeta2)),
                v);

            var direction = Engine.TensorMultiplyScalar(m, averageWeight);
            if (_options.Nu1 != 1.0)
                direction = Engine.TensorAdd(direction, Engine.TensorMultiplyScalar(grad, NumOps.FromDouble(1 - _options.Nu1)));
            var square = Engine.TensorMultiplyScalar(v, squareWeight);
            if (_options.Nu2 != 1.0)
                square = Engine.TensorAdd(square, Engine.TensorMultiplyScalar(Engine.TensorMultiply(grad, grad), NumOps.FromDouble(1 - _options.Nu2)));
            var update = Engine.TensorMultiplyScalar(
                Engine.TensorDivide(direction, Engine.TensorAddScalar(Engine.TensorSqrt(square), epsilon)), CurrentLearningRate);

            Engine.TensorSubtractInPlace(param, update);
        }
    }

    /// <summary>
    /// Raises or lowers the learning rate after an epoch, when <c>UseAdaptiveLearningRate</c> is on. Off by default; the paper
    /// has no such rule.
    /// </summary>
    /// <param name="currentStepData">The step data for the epoch that just finished.</param>
    /// <param name="previousStepData">The step data for the epoch before it.</param>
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
        return $"{baseKey}_QHAdam_{_options.Beta1}_{_options.Beta2}_{_options.Nu1}_{_options.Nu2}";
    }
}
