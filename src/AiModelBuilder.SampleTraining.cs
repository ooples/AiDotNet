using AiDotNet.Models.Options;
using AiDotNet.Models.Results;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    private SampleObjectiveTrainingOptions? _sampleObjectiveTrainingOptions;

    // Set by BuildAsync(samples) for the duration of that build, so the shared BuildAsync preamble (determinism,
    // JIT, gradient checkpointing, weight streaming) runs before the sample-objective loop. It closes over the
    // sample type, which the builder itself is not generic in.
    private Func<CancellationToken, Task<AiModelResult<T, TInput, TOutput>>>? _sampleObjectiveBuild;

    /// <summary>
    /// Changes how <see cref="Build{TSample}(IReadOnlyList{TSample})"/> trains a model on its own sample-level
    /// objective. Optional: without it the builder uses the defaults of
    /// <see cref="SampleObjectiveTrainingOptions"/>.
    /// </summary>
    /// <param name="options">The settings to use. A validated copy is stored.</param>
    /// <returns>This builder, for chaining.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Skip this unless you want to change the number of epochs, the held-out
    /// fraction or early stopping; the defaults already shuffle, validate and stop early.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var samples = new List&lt;TtsTrainingSample&lt;float&gt;&gt;();
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(new Tacotron2&lt;float&gt;(architecture, new Tacotron2Options()))
    ///     .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 500, EarlyStoppingPatience = 0 })
    ///     .Build(samples);
    /// </code>
    /// </example>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureSampleObjectiveTraining(SampleObjectiveTrainingOptions options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        var snapshot = new SampleObjectiveTrainingOptions(options);
        snapshot.Validate();
        _sampleObjectiveTrainingOptions = snapshot;
        return this;
    }

    /// <summary>
    /// Trains the configured model on typed samples with the objective its paper defines, blocking until the build
    /// completes.
    /// </summary>
    /// <typeparam name="TSample">The model's training sample, such as <see cref="TextToSpeech.TtsTrainingSample{T}"/>
    /// or <see cref="Audio.MusicGen.MusicGenTrainingSample{T}"/>.</typeparam>
    /// <param name="samples">The training samples.</param>
    /// <returns>The trained result. Its <c>GetTrainingMetricsHistory()</c> holds the mean training loss of every epoch
    /// under <c>"train_loss"</c> and, when samples were held out, the held-out objective under
    /// <c>"validation_loss"</c>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="samples"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="samples"/> is empty or contains null.</exception>
    /// <exception cref="InvalidOperationException">No model is configured, the configured model does not train on
    /// <typeparamref name="TSample"/>, or a data loader is configured as well.</exception>
    /// <remarks>
    /// <para>
    /// Some models are trained on more than an input and a target: a text-to-speech model on forced-alignment
    /// durations, codec tokens, a speaker id or a reference recording; a music model on a clip and its description; an
    /// object detector on a picture and any number of boxes with their classes.
    /// <see cref="Build(TInput, TOutput)"/> has nowhere to put that supervision, so such a model
    /// (an <see cref="Interfaces.ISampleObjectiveModel{T, TSample}"/>) is trained through this overload instead.
    /// </para>
    /// <para>
    /// The builder runs the training loop with the defaults of <see cref="SampleObjectiveTrainingOptions"/>: it
    /// reshuffles the samples every epoch, holds 10% out and measures the model's objective on them after every
    /// epoch, stops early when that stops improving, reports every epoch to the configured training callbacks and
    /// monitor, and is reproducible unless <c>AllowNondeterminism()</c> was called. Change any of it with
    /// <see cref="ConfigureSampleObjectiveTraining"/>. Neural models use their own optimizer by default.
    /// An explicitly configured gradient optimizer takes precedence.
    /// </para>
    /// <para><b>For Beginners:</b> Fill one sample per recording with what your model needs (the error message names
    /// anything missing), hand the list to <c>Build</c>, and use the trained model.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var tokens = new Tensor&lt;float&gt;(new[] { 5 }, new Vector&lt;float&gt;(new float[] { 8, 5, 12, 12, 15 }));
    /// var recording = Tensor&lt;float&gt;.CreateRandom(1, 22050);
    /// var samples = new List&lt;TtsTrainingSample&lt;float&gt;&gt; { new() { Tokens = tokens, Audio = recording } };
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);
    /// var tacotron = new Tacotron2&lt;float&gt;(architecture, new Tacotron2Options());
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(tacotron)
    ///     .Build(samples);
    /// var trainLoss = result.GetTrainingMetricsHistory()?["train_loss"];
    /// </code>
    /// </example>
    public AiModelResult<T, TInput, TOutput> Build<TSample>(IReadOnlyList<TSample> samples) =>
        BuildAsync(samples, CancellationToken.None).GetAwaiter().GetResult();

    /// <summary>
    /// Trains the configured model on typed samples with the objective its paper defines.
    /// </summary>
    /// <typeparam name="TSample">The model's training sample, such as <see cref="TextToSpeech.TtsTrainingSample{T}"/>.</typeparam>
    /// <param name="samples">The training samples.</param>
    /// <returns>A task whose result is the trained result.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="samples"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="samples"/> is empty or contains null.</exception>
    /// <exception cref="InvalidOperationException">No model is configured, the configured model does not train on
    /// <typeparamref name="TSample"/>, or a data loader is configured as well.</exception>
    /// <remarks>
    /// The asynchronous form of <see cref="Build{TSample}(IReadOnlyList{TSample})"/>; see it for the defaults.
    /// </remarks>
    public Task<AiModelResult<T, TInput, TOutput>> BuildAsync<TSample>(IReadOnlyList<TSample> samples) =>
        BuildAsync(samples, CancellationToken.None);

    /// <summary>
    /// Trains the configured model on typed samples with the objective its paper defines, observing a cancellation
    /// token.
    /// </summary>
    /// <typeparam name="TSample">The model's training sample, such as <see cref="TextToSpeech.TtsTrainingSample{T}"/>.</typeparam>
    /// <param name="samples">The training samples.</param>
    /// <param name="cancellationToken">Stops training before the next step; the model trained so far is returned, or the
    /// best epoch's when samples are held out. A token that cancels after a delay is a time limit.</param>
    /// <returns>A task whose result is the trained result.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="samples"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="samples"/> is empty or contains null.</exception>
    /// <exception cref="InvalidOperationException">No model is configured, the configured model does not train on
    /// <typeparamref name="TSample"/>, or a data loader is configured as well.</exception>
    /// <remarks>
    /// The asynchronous form of <see cref="Build{TSample}(IReadOnlyList{TSample})"/>; see it for the defaults.
    /// </remarks>
    public async Task<AiModelResult<T, TInput, TOutput>> BuildAsync<TSample>(
        IReadOnlyList<TSample> samples, CancellationToken cancellationToken)
    {
        if (samples is null) throw new ArgumentNullException(nameof(samples));
        if (samples.Count == 0) throw new ArgumentException("Supply at least one training sample.", nameof(samples));
        for (int i = 0; i < samples.Count; i++)
        {
            if (samples[i] is null) throw new ArgumentException($"Training sample {i} is null.", nameof(samples));
        }

        ThrowIfStreamingTrainingConfigured("a sample-objective Build(samples)");
        if (_dataLoader is not null || _imageDataLoader is not null)
        {
            throw new InvalidOperationException(
                "Build(samples) was called on a builder that already has a data loader configured. Supply the " +
                "training data one way only.");
        }

        Interfaces.ISampleObjectiveModel<T, TSample> RequireSampleModel()
        {
            if (_model is null)
            {
                throw new InvalidOperationException(
                    $"Build(samples) needs a model. Call ConfigureModel with a model that trains on {typeof(TSample).Name} " +
                    "before building.");
            }

            // A speech recognizer trains on a recording and the labels of its text.
            if (_model is AiDotNet.Audio.AudioNeuralNetworkBase<T> { TrainsOnTranscripts: true } recognizer)
            {
                object transcripts = new AiDotNet.Audio.TranscriptObjective<T>(recognizer);
                if (transcripts is Interfaces.ISampleObjectiveModel<T, TSample> objective) return objective;
            }

            if (_model is not Interfaces.ISampleObjectiveModel<T, TSample> trainable)
            {
                throw new InvalidOperationException(
                    $"The configured model, {_model.GetType().Name}, does not train on {typeof(TSample).Name}. " +
                    SampleTypesOf(_model) +
                    "Build(samples) is for models whose paper trains them on typed samples (ISampleObjectiveModel); " +
                    "train other models with Build(features, labels).");
            }

            return trainable;
        }

        var configured = RequireSampleModel();
        var options = _sampleObjectiveTrainingOptions ?? new SampleObjectiveTrainingOptions();
        _sampleObjectiveBuild = token => Task.FromResult(TrainOnSampleObjective(configured, samples, options, token));
        try
        {
            return await BuildAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _sampleObjectiveBuild = null;
        }
    }

    /// <summary>Makes the model step with the configured optimizer; without one it keeps its own.</summary>
    private void InstallSampleOptimizer(object trained)
    {
        if (_optimizer is null) return;
        if (trained is not NeuralNetworks.NeuralNetworkBase<T> network
            || _optimizer is not IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
        {
            throw new InvalidOperationException(
                $"{trained.GetType().Name} cannot train on samples with the configured {_optimizer.GetType().Name}: " +
                "Build(samples) takes gradient steps on a neural network. Configure a gradient-based optimizer, or none " +
                "to use the model's own.");
        }

        InstallTrainingOptimizer(network, optimizer);
    }

    private static string SampleTypesOf(object model)
    {
        var types = model.GetType().GetInterfaces()
            .Where(contract => contract.IsGenericType && contract.GetGenericTypeDefinition() == typeof(Interfaces.ISampleObjectiveModel<,>))
            .Select(contract => contract.GetGenericArguments()[1].ToString()).ToArray();
        return types.Length == 0 ? string.Empty : $"It trains on {string.Join(" or ", types)}. ";
    }

    [AiDotNet.Attributes.ScalarKernel("One scalar loss per training step and per held-out sample, read once each to average and report.")]
    private AiModelResult<T, TInput, TOutput> TrainOnSampleObjective<TSample>(
        Interfaces.ISampleObjectiveModel<T, TSample> trainable,
        IReadOnlyList<TSample> samples,
        SampleObjectiveTrainingOptions options,
        CancellationToken cancellationToken)
    {
        // The state snapshot, the restore and the result all act on the object that trains, not on whatever _model
        // holds by the time this deferred build runs.
        object trained = trainable;
        if (trained is AiDotNet.Audio.TranscriptObjective<T> transcripts) trained = transcripts.Recognizer;
        if (trained is not IFullModel<T, TInput, TOutput> model)
        {
            throw new InvalidOperationException(
                $"{trained.GetType().Name} trains on samples but is not a full model of this builder's types, so its " +
                "state cannot be saved or restored.");
        }
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.SampleObjective);
        InstallSampleOptimizer(trained);
        if (_preprocessingPipeline is not null || _targetPipeline is not null)
        {
            throw new InvalidOperationException(
                "Preprocessing pipelines transform input and target tensors, and a training sample is neither. " +
                "Remove ConfigurePreprocessing for a Build(samples) build.");
        }

        var profilerSession = CreateProfilerSession();
        using var profilerScope = profilerSession?.Scope(nameof(TrainOnSampleObjective));
        ApplyMemoryConfiguration();

        var numOps = MathHelper.GetNumericOperations<T>();
        var random = options.Seed is int seed
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed)
            : _allowNondeterminism
                ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom()
                : AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);

        var batchObjective = trainable as Interfaces.ISampleBatchObjectiveModel<T, TSample>;
        int minimum = Math.Max(1, batchObjective?.MinimumBatchSize ?? 1);
        int batchSize = Math.Max(minimum, batchObjective?.BatchSize ?? 1);
        if (samples.Count < minimum)
            throw new ArgumentException($"This objective requires at least {minimum} training samples.", nameof(samples));

        // Reserve a complete training batch and hold out only a usable validation set.
        var order = Enumerable.Range(0, samples.Count).OrderBy(_ => random.Next()).ToArray();
        int heldOut = Math.Min(samples.Count - minimum, (int)Math.Floor(samples.Count * options.ValidationFraction));
        if (heldOut < minimum) heldOut = 0;
        var validation = order.Take(heldOut).ToArray();
        var training = order.Skip(heldOut).ToArray();

        var trainLosses = new List<double>(options.Epochs);
        var validationLosses = new List<double>(options.Epochs);
        double bestValidation = double.PositiveInfinity;
        // The whole state, not GetParameters: running statistics and other buffers change in training too, and the
        // input/target path keeps a DeepCopy of its best model.
        ModelStateCopy? bestState = null;
        if (validation.Length > 0 && options.RestoreBestModel)
        {
            ModelStateCopy.EnsureRestorable(model);
            bestState = new ModelStateCopy(model);
        }
        if (validation.Length > 0)
            ReportUnusedFitnessCalculator("this model compares its epochs by its own objective on the held-out samples");
        bool captured = false, lastEpochIsBest = true;
        int epochsWithoutImprovement = 0;
        bool earlyStop = false;
        string? stopReason = null;
        int steps = 0;

        // Build(samples) dispatches before the tensor training pipeline. Install an explicit
        // gradient optimizer on the network that owns this objective, just as Build(X, y)
        // does. Leave its declared optimizer and moments alone when no override was supplied.
        if (!_trainsWithModelOptimizer && _optimizer is not null && model is NeuralNetworks.NeuralNetworkBase<T> network)
        {
            if (_optimizer is not Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> configured)
                throw new NotSupportedException(
                    $"{_optimizer.GetType().Name} cannot update a neural sample objective. Configure a gradient-based optimizer.");
            InstallTrainingOptimizer(network, configured);
        }

        // Null when the build was cancelled before the pass was complete.
        double? MeanObjective(int[] indices, bool update)
        {
            try
            {
                return MeanOfSteps(indices, update);
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                // The token was canceled after the check below, and the model refused to begin its next step.
                return null;
            }
        }

        double? MeanOfSteps(int[] indices, bool update)
        {
            double sum = 0;
            for (int i = 0; i < indices.Length;)
            {
                if (cancellationToken.IsCancellationRequested) return null;
                if (batchObjective is null || batchSize == 1)
                {
                    var sample = samples[indices[i++]];
                    if (cancellationToken.IsCancellationRequested) return null; // Reading a sample can take a while.
                    sum += numOps.ToDouble(update ? trainable.Train(sample) : trainable.EvaluateTrainingObjective(sample));
                }
                else
                {
                    // Fold a short tail into the previous batch so every example has a comparison.
                    int remaining = indices.Length - i;
                    int count = remaining - batchSize < minimum ? remaining : batchSize;
                    var batch = new TSample[count];
                    for (int j = 0; j < count; j++) batch[j] = samples[indices[i++]];
                    if (cancellationToken.IsCancellationRequested) return null;
                    sum += count * numOps.ToDouble(update ? batchObjective.TrainBatch(batch) : batchObjective.EvaluateBatch(batch));
                }
                if (update) steps++;
            }
            return sum / indices.Length;
        }

        EpochProgressBridge? epochBridge = null;
        _stoppingLossHistory.Clear();
        if (_trainingCallbacks.Count > 0 || _trainingMonitor is not null || _configuredStoppingCriterion is not null)
        {
            epochBridge = new EpochProgressBridge(this, monitorSessionId: null, cancellationToken, options.Epochs, numOps.Zero);
            InvokeTrainingCallbacksBegin(options.Epochs);
        }

        try
        {
            for (int epoch = 0; epoch < options.Epochs; epoch++)
            {
                if (cancellationToken.IsCancellationRequested)
                {
                    earlyStop = true;
                    stopReason = "Training was cancelled.";
                    break;
                }

                if (options.ShuffleEachEpoch)
                {
                    for (int i = training.Length - 1; i > 0; i--)
                    {
                        int j = random.Next(i + 1);
                        (training[i], training[j]) = (training[j], training[i]);
                    }
                }

                if (MeanObjective(training, update: true) is not { } trainLoss)
                {
                    lastEpochIsBest = false;
                    earlyStop = true;
                    stopReason = $"Training was cancelled during epoch {epoch + 1}.";
                    break;
                }

                trainLosses.Add(trainLoss);

                if (validation.Length == 0 || !options.RestoreBestModel) _returnedEpoch = epoch + 1;
                double monitored = trainLoss;
                if (validation.Length > 0)
                {
                    if (MeanObjective(validation, update: false) is not { } validationLoss)
                    {
                        lastEpochIsBest = false;
                        earlyStop = true;
                        stopReason = $"Training was cancelled while epoch {epoch + 1} was evaluated.";
                        break;
                    }

                    monitored = validationLoss;
                    validationLosses.Add(monitored);

                    if (!double.IsInfinity(monitored) && monitored < bestValidation)
                    {
                        bestValidation = monitored;
                        epochsWithoutImprovement = 0;
                        lastEpochIsBest = true;
                        if (bestState is not null)
                        {
                            bestState.Capture();
                            captured = true;
                            _returnedEpoch = epoch + 1;
                        }
                    }
                    else
                    {
                        epochsWithoutImprovement++;
                        lastEpochIsBest = false;
                    }
                }

                if (epochBridge is not null && !epochBridge.OnEpoch(epoch + 1, options.Epochs, numOps.FromDouble(monitored)))
                {
                    earlyStop = true;
                    stopReason = epochBridge.StopReason ?? "A training callback requested a stop.";
                    break;
                }

                if (validation.Length > 0 && options.EarlyStoppingPatience > 0
                    && epochsWithoutImprovement >= options.EarlyStoppingPatience)
                {
                    earlyStop = true;
                    stopReason = $"The held-out objective did not improve for {options.EarlyStoppingPatience} epochs.";
                    break;
                }
            }
        }
        finally
        {
            if (epochBridge is not null)
            {
                InvokeTrainingCallbacksEnd(epochBridge.LastEpoch, options.Epochs, epochBridge.LastLoss, epochBridge.Elapsed);
            }
        }

        // As the input/target path returns its best step's model: the epoch with the lowest held-out objective.
        if (captured && !lastEpochIsBest) bestState?.Restore();
        if (_returnedEpoch is null && trainLosses.Count > 0)
            ReportLastEpoch(trainLosses.Count, "no epoch had a finite validation score.");

        var history = new Dictionary<string, List<double>> { ["train_loss"] = trainLosses };
        if (validationLosses.Count > 0) history["validation_loss"] = validationLosses;

        var optimizationResult = new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = model,
            Iterations = steps,
            FitnessHistory = new Vector<T>(trainLosses.Select(numOps.FromDouble)),
            BestFitnessScore = numOps.FromDouble(validationLosses.Count > 0
                ? validationLosses.Min()
                : trainLosses.Count > 0 ? trainLosses[trainLosses.Count - 1] : 0.0),
        };

        return CreateOwnObjectiveResult(
            optimizationResult, preprocessingInfo: null, quantizationInfo: null, profilerSession,
            history, earlyStop, stopReason);
    }
}
