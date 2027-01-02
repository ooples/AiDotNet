using AiDotNet.ActiveLearning.Interfaces;
using AiDotNet.Attributes;
using AiDotNet.ContinualLearning.Interfaces;
using AiDotNet.ContinualLearning.Results;
using AiDotNet.ContinualLearning.Strategies;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.ContinualLearning.Trainers;

/// <summary>
/// Configuration options for the SI trainer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> These options control how the SI trainer operates.
/// SI tracks parameter importance along the optimization trajectory.</para>
/// </remarks>
public class SITrainerOptions<T>
{

    /// <summary>
    /// Weight for the regularization loss relative to task loss.
    /// Default: 1.0 (equal weighting).
    /// </summary>
    public double? RegularizationWeight { get; set; }

    /// <summary>
    /// Damping parameter (ξ) to prevent division by zero in importance computation.
    /// Default: 0.1.
    /// </summary>
    public double? DampingParameter { get; set; }

    /// <summary>
    /// Whether to use experience replay alongside SI regularization.
    /// Default: true.
    /// </summary>
    public bool? UseExperienceReplay { get; set; }

    /// <summary>
    /// Fraction of learning rate to use for replay samples.
    /// Default: 0.5 (half the main learning rate).
    /// </summary>
    public double? ReplayLearningRateFactor { get; set; }

    /// <summary>
    /// Whether to compute validation metrics after each epoch.
    /// Default: true if validation data is provided.
    /// </summary>
    public bool? ComputeValidationMetrics { get; set; }

    /// <summary>
    /// Gradient clipping threshold. Gradients with L2 norm above this will be clipped.
    /// Default: null (no clipping).
    /// </summary>
    public double? GradientClipThreshold { get; set; }

    /// <summary>
    /// Whether to normalize importance values after each task.
    /// Default: true.
    /// </summary>
    public bool? NormalizeImportance { get; set; }

    /// <summary>
    /// Decay factor for path integral accumulation.
    /// Default: 0.99.
    /// </summary>
    public double? PathIntegralDecay { get; set; }
}

/// <summary>
/// Continual learning trainer using Synaptic Intelligence (SI).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> This trainer implements continual learning using SI,
/// which prevents catastrophic forgetting by tracking how much each parameter
/// contributes to reducing the loss during training.</para>
///
/// <para><b>How SI Works:</b></para>
/// <list type="number">
/// <item><description>During training, accumulate a "path integral" for each parameter</description></item>
/// <item><description>The integral measures: gradient * parameter change (how much the parameter helped)</description></item>
/// <item><description>After training, compute importance from the accumulated integral</description></item>
/// <item><description>When learning new tasks, protect important parameters with regularization</description></item>
/// </list>
///
/// <para><b>Path Integral Formula:</b></para>
/// <code>
/// ω_k += -g_k * Δθ_k  (accumulated during training)
/// Ω_k = ω_k / (Δθ_k² + ξ)  (computed after training)
/// </code>
/// <para>Where g_k is the gradient, Δθ_k is parameter change, and ξ is damping.</para>
///
/// <para><b>Key Advantage:</b> SI computes importance online during training,
/// making it more computationally efficient than EWC which requires a separate pass.</para>
///
/// <para><b>Usage Example:</b></para>
/// <code>
/// var model = new MyNeuralNetwork();
/// var lossFunction = new CrossEntropyLoss&lt;double&gt;();
/// var config = new ContinualLearnerConfig&lt;double&gt;();
/// var siStrategy = new SynapticIntelligence&lt;double, Matrix, Vector&gt;(lossFunction, 1.0, 0.1);
/// var trainer = new SITrainer&lt;double, Matrix, Vector&gt;(model, lossFunction, config, siStrategy);
///
/// // Learn tasks sequentially
/// var task1Result = trainer.LearnTask(task1Data);
/// var task2Result = trainer.LearnTask(task2Data);
///
/// // Evaluate on all tasks
/// var evalResult = trainer.EvaluateAllTasks();
/// </code>
///
/// <para><b>Reference:</b> Zenke et al. "Continual Learning Through Synaptic Intelligence" (ICML 2017)</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Continual Learning Through Synaptic Intelligence", "https://arxiv.org/abs/1703.04200", Year = 2017, Authors = "Friedemann Zenke, Ben Poole, Surya Ganguli")]
[ComponentType(ComponentType.ContinualLearner)]
[PipelineStage(PipelineStage.Training)]
public class SITrainer<T, TInput, TOutput> : ContinualLearnerBase<T, TInput, TOutput>
{
    private IGradientComputable<T, TInput, TOutput>? _cachedGradModel;
    private IGradientComputable<T, TInput, TOutput> GradModel => _cachedGradModel ??= InterfaceGuard.GradientComputable(Model);

    [ThreadStatic]
    private static Random? _random;
    private static Random ThreadRandom => _random ??= RandomHelper.CreateSecureRandom();

    private readonly SITrainerOptions<T> _options;
    private readonly SynapticIntelligence<T, TInput, TOutput>? _siStrategy;

    /// <summary>
    /// Gets the SI-specific strategy if available.
    /// </summary>
    public SynapticIntelligence<T, TInput, TOutput>? SIStrategy => _siStrategy;

    /// <summary>
    /// Initializes a new SI trainer with default options.
    /// </summary>
    /// <param name="model">The model to train.</param>
    /// <param name="lossFunction">The loss function for training.</param>
    /// <param name="config">Configuration for continual learning.</param>
    /// <param name="strategy">The SI strategy (must be SynapticIntelligence or compatible).</param>
    public SITrainer(
        IFullModel<T, TInput, TOutput> model,
        ILossFunction<T> lossFunction,
        IContinualLearnerConfig<T> config,
        IContinualLearningStrategy<T, TInput, TOutput> strategy)
        : this(model, lossFunction, config, strategy, null)
    {
    }

    /// <summary>
    /// Initializes a new SI trainer with custom options.
    /// </summary>
    /// <param name="model">The model to train.</param>
    /// <param name="lossFunction">The loss function for training.</param>
    /// <param name="config">Configuration for continual learning.</param>
    /// <param name="strategy">The SI strategy (must be SynapticIntelligence or compatible).</param>
    /// <param name="options">Training options for SI.</param>
    public SITrainer(
        IFullModel<T, TInput, TOutput> model,
        ILossFunction<T> lossFunction,
        IContinualLearnerConfig<T> config,
        IContinualLearningStrategy<T, TInput, TOutput> strategy,
        SITrainerOptions<T>? options)
        : base(model, lossFunction, config, strategy)
    {
        _options = options ?? new SITrainerOptions<T>();
        _siStrategy = strategy as SynapticIntelligence<T, TInput, TOutput>;
    }

    /// <inheritdoc/>
    protected override ContinualLearningResult<T> TrainOnTask(
        IDataset<T, TInput, TOutput> taskData,
        IDataset<T, TInput, TOutput>? validationData,
        int earlyStoppingPatience)
    {
        var taskId = _tasksLearned;
        var batchSize = Configuration.BatchSize;
        var numSamples = taskData.Count;
        var epochsPerTask = Configuration.EpochsPerTask;

        var lossHistory = new List<T>();
        var regLossHistory = new List<T>();

        var useReplay = _options.UseExperienceReplay ?? true;
        var replayLrFactor = _options.ReplayLearningRateFactor ?? 0.5;
        var regWeight = _options.RegularizationWeight ?? 1.0;
        var gradientClip = _options.GradientClipThreshold;
        var computeValidation = _options.ComputeValidationMetrics ?? (validationData != null);
        var learningRate = Configuration.LearningRate ?? NumOps.FromDouble(0.001);

        T bestValidationLoss = NumOps.MaxValue;
        int epochsWithoutImprovement = 0;
        long totalGradientUpdates = 0;

        // Store initial parameters for path integral computation
        Vector<T>? previousParams = null;
        if (_siStrategy != null)
        {
            previousParams = CloneVector(InterfaceGuard.Parameterizable(Model).GetParameters());
        }

        var regWeightT = NumOps.FromDouble(regWeight);
        var replayLr = NumOps.Multiply(learningRate, NumOps.FromDouble(replayLrFactor));

        for (int epoch = 0; epoch < epochsPerTask; epoch++)
        {
            T epochTaskLoss = NumOps.Zero;
            T epochRegLoss = NumOps.Zero;
            int batchCount = 0;
            var batchTaskLosses = new List<T>();
            var batchRegLosses = new List<T>();

            // Shuffle indices for this epoch
            var indices = Enumerable.Range(0, numSamples)
                .OrderBy(_ => ThreadRandom.Next())
                .ToList();

            // Iterate through batches
            for (int batchStart = 0; batchStart < numSamples; batchStart += batchSize)
            {
                int batchEnd = Math.Min(batchStart + batchSize, numSamples);
                int actualBatchSize = batchEnd - batchStart;

                // Accumulate gradients for the batch
                Vector<T>? batchGradients = null;
                var sampleLosses = new List<T>(actualBatchSize);

                for (int i = batchStart; i < batchEnd; i++)
                {
                    int idx = indices[i];
                    var input = taskData.GetInput(idx);
                    var target = taskData.GetOutput(idx);

                    // Compute gradients for this sample
                    var sampleGradients = GradModel.ComputeGradients(input, target, LossFunction);

                    // Accumulate gradients
                    if (batchGradients == null)
                    {
                        batchGradients = CloneVector(sampleGradients);
                    }
                    else
                    {
                        AccumulateGradients(batchGradients, sampleGradients);
                    }

                    // Compute sample loss
                    var prediction = Model.Predict(input);
                    var predictionVector = ConversionsHelper.ConvertToVector<T, TOutput>(prediction);
                    var targetVector = ConversionsHelper.ConvertToVector<T, TOutput>(target);
                    var sampleLoss = LossFunction.CalculateLoss(predictionVector, targetVector);
                    sampleLosses.Add(sampleLoss);
                }

                if (batchGradients == null)
                    continue;

                // Average gradients over batch
                AverageGradients(batchGradients, actualBatchSize);

                // Compute regularization loss from SI (scaled by the weight when the epoch is averaged)
                var regLoss = Strategy.ComputeRegularizationLoss(Model);

                // Apply gradient clipping if configured
                if (gradientClip.HasValue)
                {
                    ClipGradients(batchGradients, gradientClip.Value);
                }

                // Update path integral for SI before parameter update
                if (_siStrategy != null && previousParams != null)
                {
                    _siStrategy.NotifyParameterUpdate(InterfaceGuard.Parameterizable(Model).GetParameters());
                }

                // Adjust gradients using strategy (SI adds regularization gradients)
                var adjustedGradients = Strategy.AdjustGradients(Model, batchGradients);

                // Apply gradients to update model
                GradModel.ApplyGradients(adjustedGradients, learningRate);
                totalGradientUpdates++;

                // Update previous parameters for next path integral computation
                if (_siStrategy != null)
                {
                    previousParams = CloneVector(InterfaceGuard.Parameterizable(Model).GetParameters());
                }

                // Track losses: the batch loss is the mean sample loss
                batchTaskLosses.Add(Engine.Mean(new Vector<T>(sampleLosses)));
                batchRegLosses.Add(regLoss);
                batchCount++;
            }

            // Experience replay
            if (useReplay && MemoryBuffer.Count > 0)
            {
                int replaySamples = Math.Min(batchSize, MemoryBuffer.Count);
                var replayBatch = MemoryBuffer.SampleBatch(replaySamples);

                if (replayBatch.Count > 0)
                {
                    var replayGradients = ComputeReplayGradients(replayBatch);
                    if (replayGradients != null)
                    {
                        var adjustedReplayGradients = Strategy.AdjustGradients(Model, replayGradients);
                        GradModel.ApplyGradients(adjustedReplayGradients, replayLr);
                        totalGradientUpdates++;

                        // Update previous parameters after replay
                        if (_siStrategy != null)
                        {
                            previousParams = CloneVector(InterfaceGuard.Parameterizable(Model).GetParameters());
                        }
                    }
                }
            }

            // Average epoch losses
            T totalEpochLoss = NumOps.Zero;
            if (batchCount > 0)
            {
                var taskVec = new Vector<T>(batchTaskLosses);
                var scaledRegVec = Engine.Multiply(new Vector<T>(batchRegLosses), regWeightT);
                epochTaskLoss = Engine.Mean(taskVec);
                epochRegLoss = Engine.Mean(scaledRegVec);
                totalEpochLoss = Engine.Mean(Engine.Add(taskVec, scaledRegVec));
            }

            lossHistory.Add(totalEpochLoss);
            regLossHistory.Add(epochRegLoss);

            // Compute validation metrics if requested
            T? validationLoss = default;
            if (computeValidation && validationData != null)
            {
                var valResult = EvaluateOnDataset(validationData);
                validationLoss = valResult.Loss;

                // Early stopping check
                if (IsImproved(valResult.Loss, bestValidationLoss))
                {
                    bestValidationLoss = valResult.Loss;
                    epochsWithoutImprovement = 0;
                }
                else
                {
                    epochsWithoutImprovement++;
                    if (epochsWithoutImprovement >= earlyStoppingPatience)
                    {
                        // Raise epoch completed event before breaking
                        OnEpochCompleted(taskId, epoch, epochsPerTask, totalEpochLoss, validationLoss);
                        break;
                    }
                }
            }

            // Raise epoch completed event
            OnEpochCompleted(taskId, epoch, epochsPerTask, totalEpochLoss, validationLoss);
        }

        // Compute final metrics
        var finalTrainingResult = EvaluateOnDataset(taskData);
        var finalValidationResult = validationData != null
            ? EvaluateOnDataset(validationData)
            : (Accuracy: NumOps.Zero, Loss: NumOps.Zero);

        return new ContinualLearningResult<T>(
            taskId: taskId,
            trainingLoss: lossHistory.Count > 0 ? lossHistory[^1] : NumOps.Zero,
            trainingAccuracy: finalTrainingResult.Accuracy,
            averagePreviousTaskAccuracy: ComputeAveragePreviousTaskAccuracy(),
            trainingTime: TimeSpan.Zero, // Will be set by base class
            lossHistory: new Vector<T>(lossHistory.ToArray()),
            regularizationLossHistory: new Vector<T>(regLossHistory.ToArray()))
        {
            ValidationLoss = validationData != null ? finalValidationResult.Loss : default,
            ValidationAccuracy = validationData != null ? finalValidationResult.Accuracy : default,
            GradientUpdates = (int)totalGradientUpdates,
            EffectiveLearningRate = learningRate
        };
    }

    #region Helper Methods

    private bool IsImproved(T currentLoss, T bestLoss)
    {
        return NumOps.Compare(currentLoss, bestLoss) < 0;
    }

    private Vector<T> CloneVector(Vector<T> source)
    {
        var result = new Vector<T>(source.Length);
        source.AsSpan().CopyTo(result.AsWritableSpan());
        return result;
    }

    private void AccumulateGradients(Vector<T> target, Vector<T> source)
    {
        // In place: target += source (over target's length)
        Engine.TensorAdd(target.AsTensor(), HeadView(source, target.Length)).AsSpan().CopyTo(target.AsWritableSpan());
    }

    private void AverageGradients(Vector<T> gradients, int count)
    {
        var divisor = NumOps.FromDouble(count);
        Engine.Divide(gradients, divisor).AsSpan().CopyTo(gradients.AsWritableSpan());
    }

    private void ClipGradients(Vector<T> gradients, double threshold)
    {
        T norm = ComputeGradientNorm(gradients);
        double normValue = NumOps.ToDouble(norm);

        if (normValue > threshold)
        {
            var scale = NumOps.FromDouble(threshold / normValue);
            Engine.Multiply(gradients, scale).AsSpan().CopyTo(gradients.AsWritableSpan());
        }
    }

    private T ComputeGradientNorm(Vector<T> gradients)
    {
        return NumOps.Sqrt(Engine.DotProduct(gradients, gradients));
    }

    private Vector<T>? ComputeReplayGradients(
        IReadOnlyList<Memory.DataPoint<T, TInput, TOutput>> replayBatch)
    {
        Vector<T>? replayGradients = null;

        foreach (var dataPoint in replayBatch)
        {
            var sampleGradients = GradModel.ComputeGradients(
                dataPoint.Input, dataPoint.Output, LossFunction);

            if (replayGradients == null)
            {
                replayGradients = CloneVector(sampleGradients);
            }
            else
            {
                AccumulateGradients(replayGradients, sampleGradients);
            }
        }

        if (replayGradients != null)
        {
            AverageGradients(replayGradients, replayBatch.Count);
        }

        return replayGradients;
    }

    #endregion
}
