using System.Diagnostics;
using System.Runtime.CompilerServices;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <content>
/// Self-supervised learning with an <see cref="ISelfSupervisedLearningMethod{T}"/> (BYOL, MoCo, DINO, MAE, ...). Without
/// a configured model the method trains its encoder on the pictures of the data loader, and the encoder is the result:
/// labels are never read. With a configured model it is a stage in front of the supervised fit. Both take an in-memory
/// or a streaming loader.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    // The seed of every build that sets none, as elsewhere in the builder.
    private const int DefaultSelfSupervisedSeed = 42;

    // Time spent before the supervised fit, which a time budget counts too.
    private TimeSpan _selfSupervisedPretrainingTime;

    /// <summary>
    /// Whether the build trains the method's encoder alone: a method and data are configured, and no model to fit
    /// afterwards.
    /// </summary>
    private bool TrainsSelfSupervisedEncoder =>
        _selfSupervisedLearningConfig?.Method is not null
        && _selfSupervisedLearningPretrainAction is null
        && _model is null
        && _autoMLModel is null
        && _autoMLOptions is null
        && _dataLoader is IInputOutputDataLoader<T, TInput, TOutput> or IStreamingDataLoader<T, TInput, TOutput>;

    private void ResetSelfSupervisedPretraining()
    {
        _selfSupervisedLearningPretrainingResult = null;
        _selfSupervisedPretrainingTime = TimeSpan.Zero;
    }

    /// <summary>
    /// Trains the configured method on the loader's pictures and returns its encoder. Epochs, losses, callbacks, the
    /// monitor, a stopping criterion and cancellation work as in the supervised paths.
    /// </summary>
    private async Task<AiModelResult<T, TInput, TOutput>> BuildSelfSupervisedEncoderAsync(CancellationToken cancellationToken)
    {
        var config = _selfSupervisedLearningConfig
            ?? throw new InvalidOperationException("Self-supervised training requires a configuration.");
        var method = config.Method
            ?? throw new InvalidOperationException("Self-supervised training requires a method.");
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.SelfSupervised);
        RejectOptionsThatNeedLabels();
        RejectPicturesWithChannelsLast();

        object network = method.GetEncoder();
        if (network is not IFullModel<T, TInput, TOutput> encoder)
        {
            throw new NotSupportedException(
                $"Self-supervised training requires Tensor inputs and outputs (got {typeof(TInput).Name} and {typeof(TOutput).Name}).");
        }

        var profilerSession = CreateProfilerSession();
        using var profilerScope = profilerSession?.Scope(nameof(BuildSelfSupervisedEncoderAsync));
        NoteSettingsTheMethodDoesNotUse(config, method, encoderOnly: true);

        // The settings of the build apply to the network that trains, as they do to a model AutoML picks. The builder
        // stays without a model, so building again trains this way again.
        _model = encoder;
        try
        {
            ApplyGradientCheckpointingFromMemoryConfig();
            ApplyWeightStreamingConfig();
            ApplyMemoryConfiguration();

            var loader = _dataLoader ?? throw new InvalidOperationException("Self-supervised training requires a data loader.");
            if (!loader.IsLoaded) await loader.LoadAsync(cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();

            var streaming = loader as IStreamingDataLoader<T, TInput, TOutput>;
            var pictures = streaming is null && loader is IInputOutputDataLoader<T, TInput, TOutput> inMemory
                ? AsPictures(inMemory.Features).Contiguous()
                : null;
            int loaderBatchSize = streaming?.BatchSize ?? (loader as IBatchIterable<(TInput, TOutput)>)?.BatchSize ?? 32;
            var run = PlanSelfSupervisedRun(config, method, defaultEpochs: 100, loaderBatchSize, pictures?.Shape[0]);
            int batchSize = run.BatchSize ?? loaderBatchSize;
            int epochs = run.PretrainingEpochs ?? 0;

            return await WithStreamingBatchSize(streaming, batchSize, async () =>
            {
                Func<int, IAsyncEnumerable<Tensor<T>>> batches = pictures is not null
                    ? epoch => InMemoryPictureBatches(pictures, batchSize, run.Seed, epoch)
                    : epoch => StreamedPictureBatches(
                        streaming ?? throw new InvalidOperationException("The data loader gives no pictures."), run.Seed, epoch);

                // Fitting the preparation and calibrating need a batch at hand.
                Tensor<T>? sample = pictures is not null
                    ? _preprocessingPipeline is { IsFitted: false } ? pictures : SelfSupervisedLearningPretrainer.Slice(pictures, 0, batchSize)
                    : _preprocessingPipeline is { IsFitted: false } || _quantizer is not null || _postprocessingPipeline is { Count: > 0 }
                        ? await FirstBatchAsync(batches(0), cancellationToken).ConfigureAwait(false)
                        : null;
                var prepare = PreparePictures(sample);

                var (report, bridge) = await TrainObservedAsync(
                    method, run, batches, prepare, epochs, cancellationToken).ConfigureAwait(false);
                // Cancelled before anything was learned: there is no model to return.
                if (report.StepsRun == 0) cancellationToken.ThrowIfCancellationRequested();
                method.GetEncoder().SetTrainingMode(false);

                return CreateSelfSupervisedEncoderResult(encoder, method, report, bridge, sample, batchSize, profilerSession);
            }).ConfigureAwait(false);
        }
        finally
        {
            _model = null;
        }
    }

    private async Task<(SelfSupervisedLearningPretrainingResult<T> Report, EpochProgressBridge Bridge)> TrainObservedAsync(
        ISelfSupervisedLearningMethod<T> method,
        SelfSupervisedLearningConfig<T> run,
        Func<int, IAsyncEnumerable<Tensor<T>>> batches,
        Func<Tensor<T>, Tensor<T>>? prepare,
        int epochs,
        CancellationToken cancellationToken)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        string? monitorSessionId = _trainingMonitor?.StartSession(
            sessionName: $"training-{method.Name}",
            metadata: new Dictionary<string, object>
            {
                ["model_type"] = method.GetEncoder().GetType().Name,
                ["self_supervised_method"] = method.Name,
                ["start_time"] = DateTime.UtcNow,
            });
        try
        {
            _stoppingLossHistory.Clear();
            var bridge = new EpochProgressBridge(this, monitorSessionId, cancellationToken, epochs, numOps.Zero);
            InvokeTrainingCallbacksBegin(epochs);
            try
            {
                var report = await RunSelfSupervisedAsync(
                    method, run, batches, prepare, epochs,
                    (epoch, loss) => loss is { } mean
                        ? bridge.OnEpoch(epoch, epochs, numOps.FromDouble(mean))
                        : bridge.OnEpochWithoutLoss(epoch, epochs, "it was cancelled before its first step finished"),
                    linearProbe: null, cancellationToken).ConfigureAwait(false);
                return (report, bridge);
            }
            finally
            {
                InvokeTrainingCallbacksEnd(bridge.LastEpoch, epochs, bridge.LastLoss, bridge.Elapsed);
            }
        }
        finally
        {
            if (_trainingMonitor is not null && monitorSessionId is not null) _trainingMonitor.EndSession(monitorSessionId);
        }
    }

    private AiModelResult<T, TInput, TOutput> CreateSelfSupervisedEncoderResult(
        IFullModel<T, TInput, TOutput> encoder,
        ISelfSupervisedLearningMethod<T> method,
        SelfSupervisedLearningPretrainingResult<T> report,
        EpochProgressBridge bridge,
        Tensor<T>? sample,
        int batchSize,
        ProfilerSession? profilerSession)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var preprocessing = PicturePreprocessing(method);
        var losses = report.EpochLosses.ToList();
        if (losses.Count > 0)
            ReportLastEpoch(losses.Count, "a self-supervised loss does not rank the epochs, so none is held out to compare them.");

        var optimizationResult = new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = encoder,
            Iterations = report.StepsRun,
            FitnessHistory = new Vector<T>(ConversionsHelper.FromDoubles<T>(losses.ToArray())),
            BestFitnessScore = numOps.FromDouble(report.FinalLoss),
        };

        QuantizationInfo? quantizationInfo = null;
        AiDotNet.Diagnostics.QuantizationRetentionReport? retentionReport = null;
        var encoderInput = default(TInput);
        if (sample is not null && (_quantizer is not null || _postprocessingPipeline is { Count: > 0 }))
        {
            var rows = AsInput(SelfSupervisedLearningPretrainer.Slice(sample, 0, Math.Min(batchSize, sample.Shape[0])));
            encoderInput = preprocessing?.Pipeline is { } pipeline ? pipeline.Transform(rows) : rows;
        }

        if (_quantizer is not null && encoderInput is not null)
        {
            ValidateQuantizationConfiguration(encoder, _quantizer);
            var calibration = new List<TInput>();
            SplitBatchedSamples(encoderInput, calibration);
            var (quantized, info, retention) = ApplyQuantizationIfConfigured(
                encoder, _quantizer, calibration.Take(_quantizer.Configuration.NumCalibrationSamples));
            if (quantized is not null && info is not null)
            {
                optimizationResult.BestSolution = quantized;
                quantizationInfo = info;
                retentionReport = retention;
            }
        }

        FitPostprocessingIfNeeded(optimizationResult.BestSolution, encoderInput, nameof(BuildSelfSupervisedEncoderAsync));

        var result = CreateOwnObjectiveResult(
            optimizationResult, preprocessing, quantizationInfo, profilerSession,
            new Dictionary<string, List<double>> { ["train_loss"] = losses },
            bridge.EarlyStopTriggered, bridge.StopReason, retentionReport);
        result.SetSelfSupervisedLearningPretrainingResult(report);
        return result;
    }

    /// <summary>
    /// Runs the configured pretraining on an in-memory training set, in front of the supervised fit: the caller's hook,
    /// or the method's own training. A cancelled one ends within a step, and the supervised fit that follows then stops
    /// after its first batch and returns the model, as a fit without pretraining does.
    /// </summary>
    private async Task PretrainBeforeFitAsync(TInput x, TOutput y, CancellationToken cancellationToken)
    {
        if (await RunPretrainActionAsync(cancellationToken).ConfigureAwait(false)) return;
        // Without a method only settings were stored, for a pretraining step the caller runs.
        if (_selfSupervisedLearningConfig is not { Method: { } method } config) return;

        var pictures = AsPictures(x).Contiguous();
        // Targets feed the optional linear probe; only use them when they line up one-per-sample.
        Vector<T>? targets = null;
        try
        {
            var candidate = ConversionsHelper.ConvertToVector<T, TOutput>(y);
            if (candidate.Length == pictures.Shape[0]) targets = candidate;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            ReportMissing("The linear probe of the self-supervised pretraining", ex);
        }

        var run = PlanSelfSupervisedRun(config, method, defaultEpochs: 5, defaultBatchSize: 32, pictures.Shape[0]);
        int batchSize = run.BatchSize ?? 32;
        Func<double?>? probe = null;
        if (targets is not null)
        {
            probe = () =>
            {
                var (r2, skipped) = SelfSupervisedLearningPretrainer.LinearProbeR2(method, pictures, targets, batchSize);
                if (skipped is not null) ReportMissing("The linear probe of the self-supervised pretraining", skipped);
                return r2;
            };
        }

        await PretrainWithinTimeBudgetAsync(
            config, method, run, epoch => InMemoryPictureBatches(pictures, batchSize, run.Seed, epoch), probe,
            cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// The same in front of a streaming fit. The loader is read once per epoch, as the fit itself does, so nothing has to
    /// be held in memory.
    /// </summary>
    /// <exception cref="NotSupportedException">Several ranks: the methods exchange no gradients.</exception>
    private async Task PretrainBeforeStreamingFitAsync(
        IStreamingDataLoader<T, TInput, TOutput> loader, CancellationToken cancellationToken)
    {
        if (_selfSupervisedLearningPretrainAction is null && _selfSupervisedLearningConfig?.Method is null) return;
        RejectSelfSupervisedTrainingOnSeveralRanks(ResolveStreamingDistributedBackend());
        if (await RunPretrainActionAsync(cancellationToken).ConfigureAwait(false)) return;
        if (_selfSupervisedLearningConfig is not { Method: { } method } config) return;

        var run = PlanSelfSupervisedRun(config, method, defaultEpochs: 5, loader.BatchSize, rows: null);
        await WithStreamingBatchSize(loader, run.BatchSize ?? loader.BatchSize, async () =>
        {
            await PretrainWithinTimeBudgetAsync(
                config, method, run, epoch => StreamedPictureBatches(loader, run.Seed, epoch), linearProbe: null,
                cancellationToken).ConfigureAwait(false);
            return true;
        }).ConfigureAwait(false);
    }

    private async Task<bool> RunPretrainActionAsync(CancellationToken cancellationToken)
    {
        if (_selfSupervisedLearningPretrainAction is null) return false;
        if (_selfSupervisedLearningConfig is null || _model is null)
        {
            throw new InvalidOperationException(
                "_selfSupervisedLearningPretrainAction was set without a configuration or a model: internal builder invariant violated.");
        }

        var watch = Stopwatch.StartNew();
        _model = await _selfSupervisedLearningPretrainAction(_model, _selfSupervisedLearningConfig, cancellationToken)
            .ConfigureAwait(false);
        _selfSupervisedPretrainingTime = watch.Elapsed;
        if (_model is null)
        {
            throw new InvalidOperationException(
                "ConfigureSelfSupervisedLearning's pretrainAction returned null. " +
                "The hook must return a non-null IFullModel<T, TInput, TOutput> for main training to proceed.");
        }

        return true;
    }

    // The callbacks and the monitor follow the supervised fit, whose epochs they were planned for; the losses of this
    // stage are in the result's report. A time budget covers both stages.
    private async Task PretrainWithinTimeBudgetAsync(
        SelfSupervisedLearningConfig<T> config,
        ISelfSupervisedLearningMethod<T> method,
        SelfSupervisedLearningConfig<T> run,
        Func<int, IAsyncEnumerable<Tensor<T>>> batches,
        Func<double?>? linearProbe,
        CancellationToken cancellationToken)
    {
        NoteSettingsTheMethodDoesNotUse(config, method, encoderOnly: false);
        var watch = Stopwatch.StartNew();
        bool WithinBudget(int epoch, double? loss) =>
            _configuredStoppingCriterion is not ActiveLearning.StoppingCriteria.TimeBudgetCriterion<T> budget
            || !budget.ShouldStop(new ActiveLearning.Interfaces.ActiveLearningContext<T>
            {
                CurrentIteration = epoch,
                LossHistory = _stoppingLossHistory,
                ElapsedTime = watch.Elapsed,
            });

        _selfSupervisedLearningPretrainingResult = await RunSelfSupervisedAsync(
            method, run, batches, prepare: null, run.PretrainingEpochs ?? 0, WithinBudget, linearProbe, cancellationToken)
            .ConfigureAwait(false);
        _selfSupervisedPretrainingTime = watch.Elapsed;
    }

    private static async Task<SelfSupervisedLearningPretrainingResult<T>> RunSelfSupervisedAsync(
        ISelfSupervisedLearningMethod<T> method,
        SelfSupervisedLearningConfig<T> run,
        Func<int, IAsyncEnumerable<Tensor<T>>> batches,
        Func<Tensor<T>, Tensor<T>>? prepare,
        int epochs,
        Func<int, double?, bool> onEpoch,
        Func<double?>? linearProbe,
        CancellationToken cancellationToken)
    {
        if (method is SelfSupervisedLearningMethodBase<T> scheduled)
        {
            // The library's methods prepare the views they make: their augmentations work on pixel values.
            using var scope = scheduled.EnterRun(run, prepare);
            return await SelfSupervisedLearningPretrainer.RunAsync(
                method, batches, prepare, epochs, onEpoch, linearProbe, cancellationToken).ConfigureAwait(false);
        }

        // A method of the caller's own gets its batches prepared.
        var prepared = prepare is null ? batches : epoch => PreparedBatches(batches(epoch), prepare);
        return await SelfSupervisedLearningPretrainer.RunAsync(
            method, prepared, prepareInput: null, epochs, onEpoch, linearProbe, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// The settings of this run: the builder's, else those the method was made with, else the defaults. The schedules
    /// follow the epochs and batches the run really has.
    /// </summary>
    private SelfSupervisedLearningConfig<T> PlanSelfSupervisedRun(
        SelfSupervisedLearningConfig<T> config,
        ISelfSupervisedLearningMethod<T> method,
        int defaultEpochs,
        int defaultBatchSize,
        int? rows)
    {
        var own = (method as SelfSupervisedLearningMethodBase<T>)?.Settings;
        int epochs = config.PretrainingEpochs ?? own?.PretrainingEpochs ?? defaultEpochs;
        int batchSize = Math.Max(1, config.BatchSize ?? own?.BatchSize ?? defaultBatchSize);
        if (rows is { } available) batchSize = Math.Min(batchSize, Math.Max(1, available));

        // Each method has its paper's warm-up (none for MoCo, 40 epochs for MoCo v3 and MAE). A warm-up as long as a short run would never reach the rate.
        int? warmup = config.WarmupEpochs;
        if (warmup is null)
        {
            int planned = (method as SelfSupervisedLearningMethodBase<T>)?.PlannedWarmupEpochs ?? 10;
            warmup = planned < epochs ? planned : Math.Max(1, epochs / 10);
            if (warmup != planned && own is not null)
            {
                _trainingNotices.Add(
                    $"The learning rate warms up for {warmup} instead of {planned} epochs, because the self-supervised training " +
                    $"has {epochs}. Set {nameof(config.WarmupEpochs)} to choose it.");
            }
        }

        return new SelfSupervisedLearningConfig<T>
        {
            PretrainingEpochs = epochs,
            BatchSize = batchSize,
            LearningRate = config.LearningRate ?? own?.LearningRate,
            UseCosineDecay = config.UseCosineDecay ?? own?.UseCosineDecay,
            WarmupEpochs = warmup,
            WeightDecay = config.WeightDecay ?? own?.WeightDecay,
            OptimizerType = config.OptimizerType ?? own?.OptimizerType,
            Seed = config.Seed ?? own?.Seed ?? (_allowNondeterminism ? (int?)null : DefaultSelfSupervisedSeed),
        };
    }

    /// <summary>Fits the configured preprocessing when needed and returns what it does to an encoder input.</summary>
    private Func<Tensor<T>, Tensor<T>>? PreparePictures(Tensor<T>? sample)
    {
        if (_preprocessingPipeline is not { } pipeline) return null;
        if (!pipeline.IsFitted)
            pipeline.Fit(AsInput(sample ?? throw new InvalidOperationException("The preprocessing has no data to be fitted on.")));
        return picture => AsPictures(pipeline.Transform(AsInput(picture)));
    }

    // What the finished encoder's inputs go through: the configured preprocessing, and for a masked autoencoder the cut
    // into the patches its encoder reads.
    private PreprocessingInfo<T, TInput, TOutput>? PicturePreprocessing(ISelfSupervisedLearningMethod<T> method)
    {
        var pipeline = _preprocessingPipeline;
        if (method is MAE<T> autoencoder
            && (object)new PicturePatchTransformer<T>(autoencoder.PatchSize) is IDataTransformer<T, TInput, TInput> patches)
        {
            var withPatches = new PreprocessingPipeline<T, TInput, TInput>();
            if (pipeline is not null) withPatches.AddFitted("preprocessing", pipeline);
            pipeline = withPatches.AddFitted("patches", patches);
        }

        return pipeline is null ? null : new PreprocessingInfo<T, TInput, TOutput>(pipeline);
    }

    /// <summary>One epoch over the rows in a new order. Rows that do not fill a batch wait for a later epoch's order, as
    /// in the papers' code: a rest of one picture has nothing to be compared with.</summary>
    private static async IAsyncEnumerable<Tensor<T>> InMemoryPictureBatches(
        Tensor<T> pictures, int batchSize, int? seed, int epoch)
    {
        // Nothing to wait for: the rows are in memory.
        await Task.CompletedTask.ConfigureAwait(false);
        var random = seed is { } value
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(unchecked(value + epoch))
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var order = Enumerable.Range(0, pictures.Shape[0]).ToArray();
        for (int i = order.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        for (int start = 0; start + batchSize <= order.Length; start += batchSize)
        {
            yield return GatherRows(pictures, new ArraySegment<int>(order, start, batchSize));
        }
    }

    private static async IAsyncEnumerable<Tensor<T>> StreamedPictureBatches(
        IStreamingDataLoader<T, TInput, TOutput> loader,
        int? seed,
        int epoch,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        int? epochSeed = seed is { } value ? unchecked(value + epoch) : null;
        bool dropLast = loader.SampleCount >= loader.BatchSize;
        await foreach (var (inputs, _) in loader.GetBatchesAsync(shuffle: true, dropLast, epochSeed, cancellationToken)
            .ConfigureAwait(false))
        {
            yield return StackPictures(inputs);
        }
    }

    private static async IAsyncEnumerable<Tensor<T>> PreparedBatches(
        IAsyncEnumerable<Tensor<T>> batches,
        Func<Tensor<T>, Tensor<T>> prepare,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var batch in batches.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            yield return prepare(batch);
        }
    }

    private static async Task<Tensor<T>> FirstBatchAsync(
        IAsyncEnumerable<Tensor<T>> batches, CancellationToken cancellationToken)
    {
        await foreach (var batch in batches.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            return batch;
        }

        throw new InvalidOperationException("Self-supervised training has no data: the data loader gave no batch.");
    }

    // The batch size of the run is the loader's while it lasts.
    private static async Task<TResult> WithStreamingBatchSize<TResult>(
        IStreamingDataLoader<T, TInput, TOutput>? loader, int batchSize, Func<Task<TResult>> train)
    {
        if (loader is null || loader.BatchSize == batchSize) return await train().ConfigureAwait(false);
        int own = loader.BatchSize;
        loader.BatchSize = batchSize;
        try
        {
            return await train().ConfigureAwait(false);
        }
        finally
        {
            loader.BatchSize = own;
        }
    }

    private static Tensor<T> StackPictures(TInput[] inputs)
    {
        if (!TryStackTensorBatch(inputs.Select(AsPictures).ToArray(), out var stacked) || stacked is null)
        {
            throw new InvalidOperationException(
                "The pictures of a batch differ in shape. Give them one size, or use a data loader that does.");
        }

        // A loader may give each picture as a batch of one, [1, channels, height, width].
        if (stacked.Rank != 5 || stacked.Shape[1] != 1) return stacked;
        return stacked.Reshape(stacked.Shape[0], stacked.Shape[2], stacked.Shape[3], stacked.Shape[4]);
    }

    private static Tensor<T> AsPictures(TInput input) =>
        (object?)input as Tensor<T>
        ?? throw new NotSupportedException(
            $"default self-supervised pretraining requires Tensor inputs (got {typeof(TInput).Name}).");

    private static TInput AsInput(Tensor<T> pictures) =>
        (object)pictures is TInput input
            ? input
            : throw new NotSupportedException(
                $"default self-supervised pretraining requires Tensor inputs (got {typeof(TInput).Name}).");

    /// <summary>Refuses what only means something for a model that is fitted to labels.</summary>
    /// <exception cref="NotSupportedException">One or more such options, or several processes.</exception>
    private void RejectOptionsThatNeedLabels()
    {
        var backend = ResolveConfiguredBackend();
        // Some backends know their number of ranks only once they are started.
        bool started = backend is { IsInitialized: false };
        if (started) backend?.Initialize();
        try
        {
            RejectSelfSupervisedTrainingOnSeveralRanks(backend);
        }
        finally
        {
            if (started) backend?.Shutdown();
        }

        var refused = new List<string>();
        if (_hyperparameterOptimizer is not null && _hyperparameterSearchSpace is not null)
            refused.Add(nameof(ConfigureHyperparameterOptimizer));
        if (_federatedLearningOptions is not null) refused.Add(nameof(ConfigureFederatedLearning));
        if (_continualLearningEnabled) refused.Add(nameof(ConfigureContinualLearning));
        if (_crossValidator is not null) refused.Add(nameof(ConfigureCrossValidation));
        if (_configuredDataSplitter is not null) refused.Add(nameof(ConfigureDataSplitter));
        if (_dataPreparationPipeline is { Count: > 0 }) refused.Add(nameof(ConfigureDataPreparation));
        if (_knowledgeDistillationOptions is not null || _configuredDistillationStrategy is not null)
            refused.Add(nameof(ConfigureKnowledgeDistillation));
        if (_fineTuningConfiguration is { Enabled: true }) refused.Add(nameof(ConfigureFineTuning));
        if (_trainingPipelineConfiguration?.Stages is { Count: > 0 }) refused.Add(nameof(ConfigureTrainingPipeline));
        if (_curriculumLearningOptions is { Dataset: not null }) refused.Add(nameof(ConfigureCurriculumLearning));
        if (_loraConfiguration is not null) refused.Add(nameof(ConfigureLoRA));
        ThrowIfRefused(refused,
            "Self-supervised learning without a configured model trains the method's encoder on inputs alone, which these " +
            "options do not support. Remove them, or configure the model they are for:");
    }

    private static void RejectSelfSupervisedTrainingOnSeveralRanks(DistributedTraining.ICommunicationBackend<T>? backend)
    {
        if (backend is not { WorldSize: > 1 }) return;
        throw new NotSupportedException(
            $"{nameof(ConfigureSelfSupervisedLearning)} cannot run on {backend.WorldSize} ranks: the methods exchange no " +
            "gradients, so every rank would finish with a different encoder. Pretrain with one rank and use the encoder in " +
            "the distributed build.");
    }

    // The views, the patches and the library's convolutions read [batch, channels, height, width].
    private void RejectPicturesWithChannelsLast()
    {
        if (_dataLoader is not Data.Vision.ImageClassificationDataset<T>) return;
        throw new NotSupportedException(
            "ImageClassificationDataset gives pictures as [batch, height, width, channels]; self-supervised learning needs " +
            "[batch, channels, height, width]. Use a loader that gives them in that order.");
    }

    /// <summary>Names the settings that have no effect, so that a caller does not count on them.</summary>
    private void NoteSettingsTheMethodDoesNotUse(
        SelfSupervisedLearningConfig<T> config, ISelfSupervisedLearningMethod<T> method, bool encoderOnly)
    {
        if (method is SelfSupervisedLearningMethodBase<T> { Settings: var own } && !ReferenceEquals(own, config))
        {
            var late = new List<string>();
            if (config.Temperature is { } temperature && temperature != own.Temperature) late.Add(nameof(config.Temperature));
            if (config.ProjectorOutputDimension is not null) late.Add(nameof(config.ProjectorOutputDimension));
            if (config.ProjectorHiddenDimension is not null) late.Add(nameof(config.ProjectorHiddenDimension));
            if (config.ProjectorLayers is not null) late.Add(nameof(config.ProjectorLayers));
            if (config.MoCo is not null && !ReferenceEquals(config.MoCo, own.MoCo)) late.Add(nameof(config.MoCo));
            if (config.BYOL is not null && !ReferenceEquals(config.BYOL, own.BYOL)) late.Add(nameof(config.BYOL));
            if (config.DINO is not null && !ReferenceEquals(config.DINO, own.DINO)) late.Add(nameof(config.DINO));
            if (config.MAE is not null && !ReferenceEquals(config.MAE, own.MAE)) late.Add(nameof(config.MAE));
            if (config.BarlowTwins is not null && !ReferenceEquals(config.BarlowTwins, own.BarlowTwins))
                late.Add(nameof(config.BarlowTwins));
            if (late.Count > 0)
            {
                _trainingNotices.Add(
                    $"{method.Name} did not use {string.Join(", ", late)} of {nameof(ConfigureSelfSupervisedLearning)}: a method " +
                    "reads these when it is made. Pass them to its constructor.");
            }
        }

        // In front of a supervised fit they are that fit's.
        if (!encoderOnly) return;
        var unused = new List<string>();
        if (_optimizer is not null) unused.Add(nameof(ConfigureOptimizer));
        if (_configuredLossFunction is not null) unused.Add(nameof(ConfigureLossFunction));
        if (_configuredLearningRateScheduler is not null) unused.Add(nameof(ConfigureLearningRateScheduler));
        if (_regularization is not null) unused.Add(nameof(ConfigureRegularization));
        if (_mixedPrecisionConfig is not null) unused.Add(nameof(ConfigureMixedPrecision));
        if (_augmentationConfig is { IsEnabled: true }) unused.Add(nameof(ConfigureAugmentation));
        if (_checkpointManager is not null) unused.Add(nameof(ConfigureCheckpointManager));
        if (_targetPipeline is not null) unused.Add("the target preprocessing");
        if (unused.Count > 0)
        {
            _trainingNotices.Add(
                $"{method.Name} trains with its own loss, views and optimizer, so these were not used: " +
                $"{string.Join(", ", unused)}. Set the rate and the optimizer with {nameof(ConfigureSelfSupervisedLearning)}.");
        }
    }
}
