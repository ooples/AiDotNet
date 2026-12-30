using System.Globalization;
using AiDotNet.Attributes;
using AiDotNet.CheckpointManagement;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <summary>
/// Step-level streaming training support (<see cref="ConfigureDataLoader(IStreamingDataLoader{T, TInput, TOutput}, StreamingTrainingOptions{T, TInput, TOutput})"/>): distributed coordinator lifecycle,
/// lazy-layer shape synchronization, gradient accumulation, coordinated Rank-0 auto-checkpointing, cross-world-size
/// checkpoint resume, and synchronized held-out validation.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    internal const string StreamingEpochKey = "streaming.epoch";
    internal const string StreamingBatchInEpochKey = "streaming.batch_in_epoch";
    internal const string StreamingGlobalStepKey = "streaming.global_step";
    internal const string StreamingSeedKey = "streaming.seed";
    internal const string StreamingFitSeedKey = "streaming.fit_seed";
    internal const string StreamingFitBatchSizeKey = "streaming.fit_batch_size";
    internal const string StreamingBatchSizeKey = "streaming.batch_size";
    internal const string StreamingSamplesInEpochKey = "streaming.samples_in_epoch";
    internal const string StreamingGlobalBatchSizeKey = "streaming.global_batch_size";
    internal const string StreamingWorldSizeKey = "streaming.world_size";
    internal const string StreamingRngBaseSeedKey = "rng.base_seed";
    internal const string StreamingRngDrawCountersKey = "rng.draw_counters";
    internal const string StreamingMpScaleKey = "mp.scale";
    internal const string StreamingQatStateKey = "qat.state";

    /// <summary>The streaming QAT session of the run in progress, whose state each checkpoint records.</summary>
    private StreamingQatSession? _activeStreamingQat;

    /// <summary>The QAT state the resumed checkpoint recorded, applied to the run's session once it exists.</summary>
    private string? _resumedStreamingQatState;

    /// <summary>The seed drawn for this run's unseeded stochastic layers, or null when every one has its own seed.</summary>
    private int? _stochasticBaseSeed;

    /// <summary>
    /// The dropout base seed: derived from the configured <paramref name="seed"/>, so two runs with the same seed draw the
    /// same masks (a multiplicative hash keeps it apart from the data-order seed itself), or drawn when none is set.
    /// </summary>
    internal static int DrawStochasticBaseSeed(int? seed)
        => seed is int s
            ? (int)(unchecked((uint)s * 2654435761u) % (uint)(int.MaxValue - 1)) + 1
            : RandomHelper.CreateSecureRandom().Next(1, int.MaxValue);

    /// <summary>
    /// Gives every stochastic layer its per-rank stream (the rank; 0 in a single process) and, for layers without a
    /// RandomSeed, a seed derived from one base seed rank 0 draws and broadcasts. A layer's masks are then a function of
    /// (seed, rank, draw counter), all three of which the checkpoint records, so a resumed run continues the
    /// uninterrupted run's masks; and data-parallel ranks draw different, reproducible masks, as each PyTorch DDP rank
    /// draws from its own generator.
    /// </summary>
    private void ConfigureStochasticStreams(DistributedTraining.ICommunicationBackend<T>? distBackend, int? seed)
    {
        _stochasticBaseSeed = null;
        if (_model is not NeuralNetworks.NeuralNetworkBase<T> neuralNet) return;
        var layers = neuralNet.CollectStochasticLayers();
        int worldSize = distBackend is null ? 1 : Math.Max(1, distBackend.WorldSize);
        int rank = worldSize > 1 ? distBackend!.Rank : 0;
        bool needsSeed = layers.Any(layer => layer.RandomSeed is null || neuralNet.LayerSeedIsUnchosen(layer));
        int baseSeed = 0;
        if (worldSize > 1)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            var plan = new Vector<T>(6);
            if (rank == 0)
            {
                Span<T> w = plan.AsWritableSpan();
                w[0] = numOps.FromDouble(needsSeed ? 1.0 : 0.0);
                WriteIntAsU7Chunks(numOps, w, 1, needsSeed ? DrawStochasticBaseSeed(seed) : 0);
            }
            plan = distBackend!.Broadcast(plan, root: 0);
            needsSeed = numOps.ToDouble(plan.AsSpan()[0]) > 0.0;
            baseSeed = ReadIntFromU7Chunks(numOps, plan.AsSpan(), 1);
        }
        else if (needsSeed)
        {
            baseSeed = DrawStochasticBaseSeed(seed);
        }

        foreach (var layer in layers) layer.StochasticStream = rank;
        if (needsSeed) ApplyStochasticBaseSeed(neuralNet, layers, baseSeed);
    }

    private void ApplyStochasticBaseSeed(NeuralNetworks.NeuralNetworkBase<T> neuralNet, IReadOnlyList<NeuralNetworks.Layers.LayerBase<T>> layers, int baseSeed)
    {
        _stochasticBaseSeed = baseSeed;
        for (int i = 0; i < layers.Count; i++)
        {
            layers[i].StochasticFallbackSeed = layers[i].RandomSeed is null || neuralNet.LayerSeedIsUnchosen(layers[i])
                ? unchecked(baseSeed * 31 + (i + 1) * (int)0x9E3779B1u)
                : null;
        }
    }

    /// <summary>
    /// Adds the random state to a checkpoint: the drawn base seed and every rank's draw counters
    /// ("c,c,...;c,c,..." in rank order). Collective when distributed: every rank must call it for the same save.
    /// </summary>
    private void AddStochasticCheckpointState(Dictionary<string, object> metadata, DistributedTraining.ICommunicationBackend<T>? distBackend)
    {
        if (_model is not NeuralNetworks.NeuralNetworkBase<T> neuralNet) return;
        var layers = neuralNet.CollectStochasticLayers();
        if (layers.Count == 0) return;
        int worldSize = distBackend is null ? 1 : Math.Max(1, distBackend.WorldSize);
        int rank = worldSize > 1 ? distBackend!.Rank : 0;
        var counters = new long[worldSize, layers.Count];
        if (worldSize > 1)
        {
            // Each rank writes its own slots (two 32-bit halves, 7 bits per element) and a sum gathers them exactly.
            var numOps = MathHelper.GetNumericOperations<T>();
            const int PerCounter = 10;
            var gathered = new Vector<T>(checked(worldSize * layers.Count * PerCounter));
            Span<T> w = gathered.AsWritableSpan();
            for (int i = 0; i < layers.Count; i++)
            {
                long c = layers[i].StochasticDrawCounter ?? 0L;
                int at = (rank * layers.Count + i) * PerCounter;
                WriteIntAsU7Chunks(numOps, w, at, unchecked((int)(c >> 32)));
                WriteIntAsU7Chunks(numOps, w, at + 5, unchecked((int)c));
            }
            distBackend!.AllReduce(gathered, DistributedTraining.ReductionOperation.Sum);
            ReadOnlySpan<T> r = gathered.AsSpan();
            for (int k = 0; k < worldSize; k++)
                for (int i = 0; i < layers.Count; i++)
                {
                    int at = (k * layers.Count + i) * PerCounter;
                    long hi = ReadIntFromU7Chunks(numOps, r, at), lo = unchecked((uint)ReadIntFromU7Chunks(numOps, r, at + 5));
                    counters[k, i] = (hi << 32) | lo;
                }
        }
        else
        {
            for (int i = 0; i < layers.Count; i++) counters[0, i] = layers[i].StochasticDrawCounter ?? 0L;
        }

        var text = new System.Text.StringBuilder();
        for (int k = 0; k < worldSize; k++)
        {
            if (k > 0) text.Append(';');
            for (int i = 0; i < layers.Count; i++)
            {
                if (i > 0) text.Append(',');
                text.Append(counters[k, i].ToString(CultureInfo.InvariantCulture));
            }
        }
        metadata[StreamingRngDrawCountersKey] = text.ToString();
        if (_stochasticBaseSeed is int baseSeed) metadata[StreamingRngBaseSeedKey] = baseSeed;
    }

    /// <summary>The QAT state a checkpoint recorded (<see cref="StreamingQatStateKey"/>), or null when it has none.</summary>
    private static string? ReadStreamingQatState(Dictionary<string, object> metadata)
        => metadata.TryGetValue(StreamingQatStateKey, out var state) && state is not null
            ? Convert.ToString(state, CultureInfo.InvariantCulture) is { Length: > 0 } text ? text : null
            : null;

    /// <summary>The random state of a checkpoint as one string ("seed|counters"), for broadcasting from rank 0.</summary>
    private static string ReadStochasticCheckpointState(Dictionary<string, object> metadata)
    {
        string seed = metadata.TryGetValue(StreamingRngBaseSeedKey, out var s) && s is not null
            ? Convert.ToInt32(s, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture)
            : string.Empty;
        string counters = metadata.TryGetValue(StreamingRngDrawCountersKey, out var c) && c is not null
            ? Convert.ToString(c, CultureInfo.InvariantCulture) ?? string.Empty
            : string.Empty;
        return seed + "|" + counters;
    }

    /// <summary>
    /// Restores the state <see cref="ReadStochasticCheckpointState"/> read: the base seed, and this rank's draw counters
    /// (rank r takes the counters rank r saved; a rank the saving run did not have takes rank 0's -- its masks cannot
    /// match a run that never had it, but they continue a real sequence rather than restart one).
    /// </summary>
    /// <remarks>
    /// Must run after the model state is loaded: loading a serialized model rebuilds its layers, and a rebuilt layer
    /// starts at draw counter 0 on stream 0 with no fallback seed. The rank's stream and the run's base seed are
    /// therefore re-applied here before the checkpoint's own values replace them.
    /// </remarks>
    private void RestoreStochasticCheckpointState(string state, int rank, string checkpointId)
    {
        if (_model is not NeuralNetworks.NeuralNetworkBase<T> neuralNet) return;
        var layers = neuralNet.CollectStochasticLayers();
        foreach (var layer in layers) layer.StochasticStream = rank;
        if (_stochasticBaseSeed is int configuredBaseSeed) ApplyStochasticBaseSeed(neuralNet, layers, configuredBaseSeed);
        if (string.IsNullOrEmpty(state)) return;
        int bar = state.IndexOf('|');
        string seedText = bar < 0 ? state : state.Substring(0, bar);
        string countersText = bar < 0 ? string.Empty : state.Substring(bar + 1);
        if (seedText.Length > 0)
            ApplyStochasticBaseSeed(neuralNet, layers, int.Parse(seedText, CultureInfo.InvariantCulture));
        if (seedText.Length == 0 && countersText.Length == 0)
        {
            // A checkpoint written before draw counters were recorded: resume, with the masks restarting their sequence.
            if (layers.Count > 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"Checkpoint '{checkpointId}' records no dropout draw counters (it predates them); the model's "
                    + $"{layers.Count} stochastic layer(s) restart their mask sequence on resume.");
            return;
        }
        if (countersText.Length == 0)
        {
            if (layers.Count > 0)
                throw new InvalidOperationException(
                    $"Cannot resume from checkpoint '{checkpointId}': it records no dropout draw counters, but the model has "
                    + $"{layers.Count} stochastic layer(s); resumed masks would not continue the checkpointed run's.");
            return;
        }
        var ranks = countersText.Split(';');
        var mine = ranks[rank < ranks.Length ? rank : 0].Split(',');
        int restored = layers.Count;
        if (mine.Length != layers.Count)
        {
            // Checkpoints written before off-chain (GetExtraTrainableLayers) stochastic layers were collected record only
            // the on-chain ones, which are the leading entries of the list in the same order: restore those and let the
            // off-chain layers start their sequence, rather than refuse a checkpoint that is otherwise complete.
            int onChain = neuralNet.CollectStochasticLayers(includeExtraRoots: false).Count;
            if (mine.Length != onChain || onChain >= layers.Count)
                throw new InvalidOperationException(
                    $"Cannot resume from checkpoint '{checkpointId}': it records {mine.Length} stochastic layer counter(s) but "
                    + $"the model has {layers.Count}.");
            System.Diagnostics.Trace.TraceWarning(
                $"Checkpoint '{checkpointId}' records draw counters for the model's {onChain} on-chain stochastic layer(s) "
                + $"only (it predates off-chain ones); the other {layers.Count - onChain} restart their mask sequence on resume.");
            restored = onChain;
        }
        for (int i = 0; i < restored; i++)
            layers[i].StochasticDrawCounter = long.Parse(mine[i], CultureInfo.InvariantCulture);
    }
    internal const string StreamingMpGrowthTrackerKey = "mp.growth_tracker";
    internal const string StreamingMpTotalUpdatesKey = "mp.total_updates";
    internal const string StreamingMpSkippedUpdatesKey = "mp.skipped_updates";

    private DistributedTraining.ICommunicationBackend<T>? ResolveStreamingDistributedBackend()
        => _streamingProcesses ?? ResolveConfiguredBackend();

    /// <summary>The backend the caller configured, without the failure exchange of a running build.</summary>
    private DistributedTraining.ICommunicationBackend<T>? ResolveConfiguredBackend()
        => _distributedBackend ?? _distributedConfiguration?.CommunicationBackend;

    /// <summary>
    /// The configuration the build enables: the one passed to ConfigureMixedPrecision, or, when it was called without
    /// one, the safe default for the engine the build trains on (MixedPrecisionAutocast.DefaultConfig).
    /// </summary>
    private AiDotNet.MixedPrecision.MixedPrecisionConfig ResolveMixedPrecisionConfig(AiDotNet.MixedPrecision.MixedPrecisionConfig configured)
        => _mixedPrecisionConfigIsDefault ? AiDotNet.MixedPrecision.MixedPrecisionAutocast.DefaultConfig() : configured;

    private (bool Engaged, string Status) ConfigureStreamingMixedPrecision()
    {
        if (_mixedPrecisionConfig is null)
        {
            return (false, "not requested");
        }

        if (typeof(T) != typeof(float))
        {
            throw new InvalidOperationException(
                $"Mixed-precision training requires T = float, got T = {typeof(T).Name}. " +
                "Use AiModelBuilder<float, ...> to enable mixed-precision training.");
        }

        if (_model is NeuralNetworks.NeuralNetworkBase<T> mpNeuralNet)
        {
            if (mpNeuralNet.IsMixedPrecisionEnabled)
            {
                mpNeuralNet.DisableMixedPrecision();
            }

            var mixedPrecisionConfig = ResolveMixedPrecisionConfig(_mixedPrecisionConfig);
            mpNeuralNet.EnableMixedPrecision(mixedPrecisionConfig);
            return (true, $"engaged: {mixedPrecisionConfig.PrecisionType} on streaming path");
        }

        return (false, $"ignored: {_model?.GetType().Name ?? "null"} does not support mixed precision on the streaming path");
    }

    private async Task InitializeStreamingLazyAndDistributedStateAsync(
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator,
        CancellationToken cancellationToken)
    {
        if (_model is not NeuralNetworks.NeuralNetworkBase<T> neuralNet)
        {
            return;
        }

        if (_optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> gbo)
        {
            InstallTrainingOptimizer(neuralNet, gbo);
        }

        if (distBackend is null || distBackend.WorldSize <= 1)
        {
            // One rank is no backend: with an unfitted pipeline the layers size themselves on the first transformed
            // batch, not here on the raw sample shape.
            bool canWarmupBeforePipelineFit = _streamingTrainingOptions?.ResumeFromLatestCheckpoint == true
                || _preprocessingPipeline is not { IsFitted: false };
            if (canWarmupBeforePipelineFit && neuralNet.HasLazyUninitializedLayers())
            {
                if (!rawLoader.IsLoaded)
                {
                    await rawLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
                }

                await foreach (var (peekInputs, _) in rawLoader.GetBatchesAsync(shuffle: false, cancellationToken: cancellationToken).ConfigureAwait(false))
                {
                    if (peekInputs.Length == 0)
                    {
                        continue;
                    }

                    var candidateInput = _preprocessingPipeline is { IsFitted: true } fittedPipe
                        && fittedPipe.Transform(peekInputs[0]) is TInput transformedInput
                            ? transformedInput
                            : peekInputs[0];
                    if (candidateInput is Tensor<T> sampleTensor)
                    {
                        WarmupLazyModelWithSampleShape(neuralNet, sampleTensor._shape,
                            sampleIsModelInput: _preprocessingPipeline is not { IsFitted: false });
                    }

                    break;
                }

                neuralNet.ActiveMixedPrecisionContext?.ClearFp32SnapshotPool();
            }

            distCoordinator?.EnsureInitialParametersSynchronized(
                neuralNet.CollectTrainableParameters(),
                neuralNet.InvalidateLayerWeightCaches);
            return;
        }

        int localLazy = neuralNet.HasLazyUninitializedLayers() ? 1 : 0;
        var numOps = MathHelper.GetNumericOperations<T>();
        var lazyFlag = new Vector<T>(1);
        lazyFlag.AsWritableSpan()[0] = numOps.FromDouble(localLazy);
        distBackend.AllReduce(lazyFlag, DistributedTraining.ReductionOperation.Max);
        bool anyRankNeedsLazyInit = numOps.ToDouble(lazyFlag.AsSpan()[0]) > 0.0;

        if (anyRankNeedsLazyInit)
        {
            int[]? rank0SampleShape = null;
            // A rank that fails here must not leave the collective sequence alone: its peers would wait in the next
            // collective until it times out. Each rank keeps its error, and all ranks agree on failure before any throws.
            Exception? localInitError = null;
            if (distBackend.Rank == 0)
            {
                if (!rawLoader.IsLoaded)
                {
                    await rawLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
                }

                await foreach (var (peekInputs, _) in rawLoader.GetBatchesAsync(shuffle: false, cancellationToken: cancellationToken).ConfigureAwait(false))
                {
                    if (peekInputs.Length == 0)
                    {
                        continue;
                    }

                    // Transformed by a fitted pipeline, as the single-rank warm-up does: the layers train on the
                    // pipeline's output, and the raw sample can be a different width.
                    try
                    {
                        var candidateInput = _preprocessingPipeline is { IsFitted: true } fittedPipe
                            && fittedPipe.Transform(peekInputs[0]) is TInput transformedInput
                                ? transformedInput
                                : peekInputs[0];
                        if (candidateInput is Tensor<T> sampleTensor)
                        {
                            rank0SampleShape = sampleTensor._shape;
                        }
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
                    {
                        localInitError = ex;
                    }

                    break;
                }
            }

            int[]? sharedShape = BroadcastIntShape(distBackend, rank0SampleShape, root: 0);
            if (localInitError is null && sharedShape is { Length: > 0 } && localLazy == 1)
            {
                try
                {
                    WarmupLazyModelWithSampleShape(neuralNet, sharedShape,
                        sampleIsModelInput: _preprocessingPipeline is not { IsFitted: false });
                }
                catch (InvalidOperationException ex)
                {
                    localInitError = ex;
                }
            }

            var initFailedFlag = new Vector<T>(1);
            initFailedFlag.AsWritableSpan()[0] = numOps.FromDouble(localInitError is null ? 0.0 : 1.0);
            distBackend.AllReduce(initFailedFlag, DistributedTraining.ReductionOperation.Max);
            if (numOps.ToDouble(initFailedFlag.AsSpan()[0]) > 0.0)
            {
                if (localInitError is not null)
                {
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(localInitError).Throw();
                }

                throw new InvalidOperationException(
                    "Streaming lazy layer initialization failed on another rank; that rank's error names the cause.");
            }

            var remainingLazyFlag = new Vector<T>(1);
            remainingLazyFlag.AsWritableSpan()[0] = numOps.FromDouble(neuralNet.HasLazyUninitializedLayers() ? 1.0 : 0.0);
            distBackend.AllReduce(remainingLazyFlag, DistributedTraining.ReductionOperation.Max);
            if (numOps.ToDouble(remainingLazyFlag.AsSpan()[0]) > 0.0)
            {
                throw new InvalidOperationException(
                    $"Distributed lazy layer initialization did not materialize all trainable parameters for {neuralNet.GetType().FullName}. " +
                    "Ensure the streaming data loader yields at least one valid Tensor<T> sample matching the model input shape, or specify eager layer dimensions.");
            }

            neuralNet.ActiveMixedPrecisionContext?.ClearFp32SnapshotPool();
            distCoordinator?.ResetParameterSync();
        }

        distCoordinator?.EnsureInitialParametersSynchronized(
            neuralNet.CollectTrainableParameters(),
            neuralNet.InvalidateLayerWeightCaches);
        distCoordinator?.BroadcastBuffers(neuralNet.CollectRegisteredBuffers(), neuralNet.InvalidateLayerWeightCaches);
        neuralNet.ActiveMixedPrecisionContext?.ClearFp32SnapshotPool();
    }

    /// <summary>
    /// Sizes the network's lazy layers with one forward pass on a zero sample of the given shape.
    /// </summary>
    /// <param name="neuralNet">The network whose lazy layers are sized.</param>
    /// <param name="sampleShape">One sample's shape, without a batch dimension.</param>
    /// <param name="sampleIsModelInput">
    /// True when the sample is what training will feed the model (no preprocessing pipeline, or a fitted one applied to
    /// it); a failed warm-up then fails the build when the sample's width disagrees with the declared input width,
    /// instead of being logged and leaving layers sized for a width no batch has.
    /// </param>
    private void WarmupLazyModelWithSampleShape(NeuralNetworks.NeuralNetworkBase<T> neuralNet, int[] sampleShape, bool sampleIsModelInput)
    {
        if (_model is null || !typeof(TInput).IsAssignableFrom(typeof(Tensor<T>)))
        {
            return;
        }

        var batchShape = new int[sampleShape.Length + 1];
        batchShape[0] = 1;
        Array.Copy(sampleShape, 0, batchShape, 1, sampleShape.Length);
        var dummyInput = new Tensor<T>(batchShape);

        bool wasTraining = neuralNet.IsTrainingMode;
        if (wasTraining)
        {
            neuralNet.SetTrainingMode(false);
        }

        try
        {
            _model.Predict((TInput)(object)dummyInput);
        }
        catch (Exception ex) when (
            sampleIsModelInput
            && ex is not OperationCanceledException
            && ex is not OutOfMemoryException
            && DeclaredInputWidthMismatch(neuralNet, batchShape, ex) is { } widthMismatch)
        {
            throw widthMismatch;
        }
        catch (Exception ex) when (
            ex is not OperationCanceledException
            && ex is not OutOfMemoryException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"Streaming lazy initialization failed for {neuralNet.GetType().FullName}: {ex}");
        }
        finally
        {
            if (wasTraining)
            {
                neuralNet.SetTrainingMode(true);
            }
        }
    }

    private static Dictionary<string, T> StreamingCheckpointMetrics(T trainLoss, bool hasValidationLoss, T? validationLoss)
    {
        var metrics = new Dictionary<string, T> { ["loss"] = trainLoss };
        if (hasValidationLoss && validationLoss is not null)
        {
            metrics["validation_loss"] = validationLoss;
        }

        return metrics;
    }

    private Dictionary<string, object> StreamingCheckpointMetadata(
        int epoch,
        int batchInEpoch,
        long samplesInEpoch,
        long globalStep,
        StreamingTrainingOptions<T, TInput, TOutput>? options,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>? distLoader,
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        int gradientAccumulationSteps,
        int? fitSeed,
        int? fitBatchSize)
    {
        int worldSize = distBackend is not null ? Math.Max(1, distBackend.WorldSize) : 1;
        int baseGlobalBatch = distLoader is not null ? distLoader.GlobalBatchSize : rawLoader.BatchSize;
        int effectiveGlobalBatch = checked(baseGlobalBatch * Math.Max(1, gradientAccumulationSteps));

        var metadata = new Dictionary<string, object>
        {
            [StreamingEpochKey] = epoch,
            [StreamingBatchInEpochKey] = batchInEpoch,
            [StreamingSamplesInEpochKey] = samplesInEpoch,
            [StreamingGlobalStepKey] = globalStep,
            [StreamingBatchSizeKey] = rawLoader.BatchSize,
            [StreamingGlobalBatchSizeKey] = effectiveGlobalBatch,
            [StreamingWorldSizeKey] = worldSize,
        };

        if (options?.Seed is int seed)
        {
            metadata[StreamingSeedKey] = seed;
        }

        if (fitSeed is int resolvedFitSeed)
        {
            metadata[StreamingFitSeedKey] = resolvedFitSeed;
        }

        if (fitBatchSize is int resolvedFitBatchSize && resolvedFitBatchSize > 0)
        {
            metadata[StreamingFitBatchSizeKey] = resolvedFitBatchSize;
        }

        if (TryReadLossScalerState(_model, out double mpScale, out int mpGrowthTracker, out int mpTotalUpdates, out int mpSkippedUpdates))
        {
            metadata[StreamingMpScaleKey] = mpScale;
            metadata[StreamingMpGrowthTrackerKey] = mpGrowthTracker;
            metadata[StreamingMpTotalUpdatesKey] = mpTotalUpdates;
            metadata[StreamingMpSkippedUpdatesKey] = mpSkippedUpdates;
        }

        if (_activeStreamingQat is { } streamingQat)
        {
            metadata[StreamingQatStateKey] = streamingQat.CaptureCheckpointState();
        }

        return metadata;
    }

    private static bool TryReadLossScalerState(
        IFullModel<T, TInput, TOutput>? model,
        out double scale,
        out int growthTracker,
        out int totalUpdates,
        out int skippedUpdates)
    {
        if (model is NeuralNetworks.NeuralNetworkBase<T> { ActiveMixedPrecisionContext.LossScaler: { } scaler })
        {
            (scale, growthTracker, totalUpdates, skippedUpdates) = scaler.CaptureState();
            return true;
        }

        scale = 1.0;
        growthTracker = 0;
        totalUpdates = 0;
        skippedUpdates = 0;
        return false;
    }

    private static void RestoreLossScalerState(
        IFullModel<T, TInput, TOutput>? model,
        bool hasSavedScale,
        double savedScale,
        int savedGrowthTracker,
        int savedTotalUpdates,
        int savedSkippedUpdates)
    {
        if (model is not NeuralNetworks.NeuralNetworkBase<T> nn || nn.ActiveMixedPrecisionContext is not { } mpCtx)
        {
            return;
        }

        mpCtx.ClearFp32SnapshotPool();
        if (hasSavedScale && mpCtx.LossScaler is { } scaler && savedScale > 0.0)
        {
            scaler.RestoreState(savedScale, savedGrowthTracker, savedTotalUpdates, savedSkippedUpdates);
        }
    }

    private (double? MetricValue, bool MinimizeMetric) ResolveAutoCheckpointMetric(Dictionary<string, T> metrics)
    {
        if (_checkpointManager is CheckpointManagerBase<T, TInput, TOutput> managerBase)
        {
            var (metricName, minimizeMetric, saveOnImprovement) = managerBase.GetAutoSaveMetricConfig();
            if (saveOnImprovement && metricName is { Length: > 0 })
            {
                if (metrics.TryGetValue(metricName, out var metricVal))
                {
                    return (ConvertToDoubleScalar(metricVal), minimizeMetric);
                }

                if (string.Equals(metricName, "val_loss", StringComparison.OrdinalIgnoreCase)
                    && metrics.TryGetValue("validation_loss", out var valLoss))
                {
                    return (ConvertToDoubleScalar(valLoss), minimizeMetric);
                }
            }

            return (null, minimizeMetric);
        }

        return (null, true);
    }

    // A checkpoint without the student average or the prior generation cannot resume the same run.
    private CheckpointManagement.CheckpointManager<T, TInput, TOutput> RequireDistillationCheckpointManager()
        => _checkpointManager as CheckpointManagement.CheckpointManager<T, TInput, TOutput>
            ?? throw new InvalidOperationException(
                "Streaming distillation with UseEMA or multiple generations requires CheckpointManager<T, TInput, TOutput> " +
                "to save the distillation state. Configure that manager or omit checkpointing.");

    private bool TryCoordinatedStreamingCheckpoint(
        int epoch,
        int batchInEpoch,
        long samplesInEpoch,
        long globalStep,
        T trainLoss,
        bool hasValidationLoss,
        T? validationLoss,
        StreamingTrainingOptions<T, TInput, TOutput>? streamingOptions,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>? distLoader,
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator,
        int gradientAccumulationSteps,
        bool forceSave,
        int? fitSeed = null,
        int? fitBatchSize = null,
        Action<Stream>? writeTrainingState = null)
    {
        if (_checkpointManager is null || _optimizer is null || _model is null)
        {
            return false;
        }

        int stepInt = checked((int)globalStep);
        var metrics = StreamingCheckpointMetrics(trainLoss, hasValidationLoss, validationLoss);
        var (metricValue, minimizeMetric) = ResolveAutoCheckpointMetric(metrics);
        bool singleProcess = distBackend is null || (distBackend.WorldSize <= 1 && distCoordinator is null);
        // Most steps save nothing. The metadata reads state a compiled step keeps on the device (the loss scaler's), so
        // it is built only for a step that saves; a frequency or interval policy decides that without the metric.
        if (singleProcess && !forceSave
            && _checkpointManager is CheckpointManagement.CheckpointManagerBase<T, TInput, TOutput> { AutoSaveDependsOnMetric: false } manager
            && !manager.ShouldAutoSaveCheckpoint(stepInt))
        {
            return false;
        }
        var metadata = StreamingCheckpointMetadata(
            epoch,
            batchInEpoch,
            samplesInEpoch,
            globalStep,
            streamingOptions,
            rawLoader,
            distLoader,
            distBackend,
            gradientAccumulationSteps,
            fitSeed,
            fitBatchSize);

        void SaveHere()
        {
            if (writeTrainingState is not null)
                RequireDistillationCheckpointManager().SaveWithTrainingState(
                    _model, _optimizer, epoch, stepInt, metrics, metadata, writeTrainingState);
            else
                _checkpointManager.SaveCheckpoint(_model, _optimizer, epoch, stepInt, metrics, metadata);
        }

        if (distBackend is null || singleProcess)
        {
            AddStochasticCheckpointState(metadata, null);
            if (forceSave)
            {
                SaveHere();
                _checkpointManager.UpdateAutoSaveState(stepInt, metricValue, minimizeMetric);
                return true;
            }

            if (writeTrainingState is not null)
                return RequireDistillationCheckpointManager().TryAutoSaveWithTrainingState(
                    _model, _optimizer, epoch, stepInt, metrics, metricValue, minimizeMetric, metadata, writeTrainingState) is not null;
            var checkpointId = _checkpointManager.TryAutoSaveCheckpoint(
                _model,
                _optimizer,
                epoch,
                stepInt,
                metrics,
                metricValue: metricValue,
                shouldMinimize: minimizeMetric,
                metadata: metadata);
            return checkpointId is not null;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var saveDecision = new Vector<T>(1);
        if (distBackend.Rank == 0)
        {
            bool shouldSaveOnRoot = forceSave
                || _checkpointManager.ShouldAutoSaveCheckpoint(stepInt, metricValue, minimizeMetric);
            saveDecision.AsWritableSpan()[0] = numOps.FromDouble(shouldSaveOnRoot ? 1.0 : 0.0);
        }

        saveDecision = distBackend.Broadcast(saveDecision, root: 0);
        bool shouldSave = numOps.ToDouble(saveDecision.AsSpan()[0]) > 0.0;
        if (!shouldSave)
        {
            return false;
        }

        AddStochasticCheckpointState(metadata, distBackend);

        if (distCoordinator is not null
            && _model is NeuralNetworks.NeuralNetworkBase<T> nn
            && _optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> gbo)
        {
            var trainableParams = nn.CollectTrainableParameters();
            byte[] consolidatedOptBytes = distCoordinator.ConsolidateOptimizerStateBytes(gbo, trainableParams);
            bool isShardedStrategy = distCoordinator.Strategy is DistributedStrategy.ZeRO1
                or DistributedStrategy.ZeRO2
                or DistributedStrategy.ZeRO3
                or DistributedStrategy.FSDP;

            if (!isShardedStrategy)
            {
                Exception? rank0Err = null;
                if (distBackend.Rank == 0)
                {
                    try
                    {
                        SaveHere();
                        _checkpointManager.UpdateAutoSaveState(stepInt, metricValue, minimizeMetric);
                    }
                    catch (Exception ex)
                    {
                        rank0Err = ex;
                    }
                }

                PropagateRank0CheckpointError(distBackend, rank0Err);
            }
            else
            {
                var liveOptimizer = _optimizer as GradientBasedOptimizerBase<T, TInput, TOutput>;
                ILearningRateScheduler? liveScheduler = liveOptimizer?.LearningRateScheduler;
                bool liveSchedulerIsRecipes = liveOptimizer?.ScheduleIsRecipes == true;
                Exception? rank0Err = null;
                if (distBackend.Rank == 0)
                {
                    try
                    {
                        _optimizer.Deserialize(consolidatedOptBytes);
                        SaveHere();
                        _checkpointManager.UpdateAutoSaveState(stepInt, metricValue, minimizeMetric);
                    }
                    catch (Exception ex)
                    {
                        rank0Err = ex;
                    }
                }

                PropagateRank0CheckpointError(distBackend, rank0Err);

                distCoordinator.RestoreOptimizerStateFromConsolidatedBytes(
                    gbo,
                    trainableParams,
                    distBackend.Rank == 0 ? consolidatedOptBytes : null);

                if (liveScheduler is not null && _optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> gboSched)
                {
                    gboSched.SetLearningRateScheduler(liveScheduler, liveSchedulerIsRecipes);
                }
            }
        }
        else
        {
            Exception? rank0Err = null;
            if (distBackend.Rank == 0)
            {
                try
                {
                    SaveHere();
                    _checkpointManager.UpdateAutoSaveState(stepInt, metricValue, minimizeMetric);
                }
                catch (Exception ex)
                {
                    rank0Err = ex;
                }
            }

            PropagateRank0CheckpointError(distBackend, rank0Err);
        }

        distBackend.Barrier();
        return true;
    }

    private static void PropagateRank0CheckpointError(
        DistributedTraining.ICommunicationBackend<T> distBackend,
        Exception? rank0Error)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var okVec = new Vector<T>(1);
        if (distBackend.Rank == 0)
        {
            okVec.AsWritableSpan()[0] = numOps.FromDouble(rank0Error is null ? 1.0 : 0.0);
        }

        okVec = distBackend.Broadcast(okVec, root: 0);
        if (numOps.ToDouble(okVec.AsSpan()[0]) <= 0.0)
        {
            if (rank0Error is not null)
            {
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(rank0Error).Throw();
            }

            throw new IOException("Rank 0 failed while writing or reading a distributed checkpoint.");
        }
    }

    /// <summary>
    /// Restores model state, optimizer state (including consolidated cross-world-size moment resharding and the
    /// learning-rate schedule), dynamic loss-scaler state, and the exact global sample cursor from the checkpoint
    /// manager's latest checkpoint. Returns <c>(0, 0, 0, 0, null, null)</c> when there is no checkpoint yet.
    /// </summary>
    private (long GlobalStep, int Epoch, int BatchInEpoch, long SamplesInEpoch, int? SavedFitSeed, int? SavedFitBatchSize) ResumeStreamingFromLatestCheckpoint(
        StreamingTrainingOptions<T, TInput, TOutput> options,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator)
    {
        _resumedStreamingQatState = null;
        _resumedCheckpointId = null;
        if (_checkpointManager is not { } checkpointManager)
        {
            throw new InvalidOperationException(
                "StreamingTrainingOptions.ResumeFromLatestCheckpoint requires ConfigureCheckpointManager.");
        }

        if (_optimizer is not { } optimizer || _model is not { } model)
        {
            throw new InvalidOperationException(
                "StreamingTrainingOptions.ResumeFromLatestCheckpoint requires ConfigureModel and ConfigureOptimizer.");
        }

        if (distBackend is null || distBackend.WorldSize <= 1)
        {
            return ResumeStreamingSingleRank(options, rawLoader, distCoordinator, checkpointManager, model, optimizer);
        }

        return ResumeStreamingDistributed(options, distBackend, distCoordinator, checkpointManager, model, optimizer);
    }

    private (long GlobalStep, int Epoch, int BatchInEpoch, long SamplesInEpoch, int? SavedFitSeed, int? SavedFitBatchSize) ResumeStreamingSingleRank(
        StreamingTrainingOptions<T, TInput, TOutput> options,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator,
        ICheckpointManager<T, TInput, TOutput> checkpointManager,
        IFullModel<T, TInput, TOutput> model,
        IOptimizer<T, TInput, TOutput> optimizer)
    {
        var latest = checkpointManager.LoadLatestCheckpoint();
        if (latest is null)
        {
            return (0L, 0, 0, 0L, null, null);
        }

        var metadata = latest.Metadata;
        long globalStep = ReadStreamingCursor(metadata, StreamingGlobalStepKey, latest.CheckpointId);
        int epoch = checked((int)ReadStreamingCursor(metadata, StreamingEpochKey, latest.CheckpointId));
        int batchInEpoch = checked((int)ReadStreamingCursor(metadata, StreamingBatchInEpochKey, latest.CheckpointId));
        int savedBatchSize = checked((int)ReadStreamingCursor(metadata, StreamingBatchSizeKey, latest.CheckpointId));

        ValidateCheckpointSeed(metadata, options.Seed, latest.CheckpointId);
        int? savedFitSeed = TryReadOptionalIntMetadata(metadata, StreamingFitSeedKey);
        RequireCheckpointedDataOrder(options.Seed, savedFitSeed, latest.CheckpointId);
        int? savedFitBatchSize = TryReadOptionalIntMetadata(metadata, StreamingFitBatchSizeKey) ?? savedBatchSize;

        long samplesInEpoch;
        if (metadata.TryGetValue(StreamingSamplesInEpochKey, out var samplesObj) && samplesObj is not null)
        {
            samplesInEpoch = Convert.ToInt64(samplesObj, CultureInfo.InvariantCulture);
        }
        else
        {
            if (savedBatchSize != rawLoader.BatchSize)
            {
                throw new InvalidOperationException(
                    $"Cannot resume from checkpoint '{latest.CheckpointId}': it was written with batch size " +
                    $"{savedBatchSize} but the loader now uses {rawLoader.BatchSize}.");
            }

            samplesInEpoch = (long)batchInEpoch * savedBatchSize;
        }

        if (checkpointManager is not CheckpointManager<T, TInput, TOutput> typedManager)
        {
            throw new NotSupportedException(
                "Resuming requires CheckpointManager<T, TInput, TOutput>, which stores the model's own state " +
                "(ICheckpointableModel) in a sidecar that can be restored into the configured model.");
        }

        // Capture the caller's configured scheduler BEFORE RestoreModelState: when the model holds a reference
        // to the same optimizer instance, model.LoadState restores the checkpoint's scheduler onto it.
        ILearningRateScheduler? configuredScheduler =
            (optimizer as GradientBasedOptimizerBase<T, TInput, TOutput>)?.LearningRateScheduler;

        if (!typedManager.RestoreModelState(latest.CheckpointId, model))
        {
            throw new InvalidOperationException(
                $"Checkpoint '{latest.CheckpointId}' has no saved model state to resume from.");
        }

        // After the model state: restoring it can rebuild the layers, which would drop draw counters restored earlier.
        RestoreStochasticCheckpointState(ReadStochasticCheckpointState(metadata), rank: 0, latest.CheckpointId);
        _resumedStreamingQatState = ReadStreamingQatState(metadata);
        _resumedCheckpointId = latest.CheckpointId;

        if (model is NeuralNetworks.NeuralNetworkBase<T> restoredNn)
        {
            restoredNn.InvalidateLayerWeightCaches();
            distCoordinator?.ResetParameterSync();
            distCoordinator?.EnsureInitialParametersSynchronized(
                restoredNn.CollectTrainableParameters(),
                restoredNn.InvalidateLayerWeightCaches);
            // A checkpoint restored as a parameter vector carries no buffers; rank 0's are the restored ones.
            distCoordinator?.BroadcastBuffers(restoredNn.CollectRegisteredBuffers(), restoredNn.InvalidateLayerWeightCaches);
        }

        if (distCoordinator is not null)
            RejectOutOfBandFusedStateForDistributedResume(latest);

        if (distCoordinator is not null
            && model is NeuralNetworks.NeuralNetworkBase<T> nnForOpt
            && optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> gbo
            && latest.OptimizerData.Length > 0)
        {
            distCoordinator.RestoreOptimizerStateFromConsolidatedBytes(
                gbo,
                nnForOpt.CollectTrainableParameters(),
                latest.OptimizerData);
        }
        else
        {
            latest.RestoreOptimizer(optimizer);
        }

        ApplyConfiguredSchedulerAfterRestore(options, configuredScheduler, globalStep);

        bool hasMpScale = TryReadMpMetadata(
            metadata,
            out double mpScale,
            out int mpGrowthTracker,
            out int mpTotalUpdates,
            out int mpSkippedUpdates);
        RestoreLossScalerState(model, hasMpScale, mpScale, mpGrowthTracker, mpTotalUpdates, mpSkippedUpdates);

        checkpointManager.UpdateAutoSaveState(checked((int)globalStep));
        return (globalStep, epoch, batchInEpoch, samplesInEpoch, savedFitSeed, savedFitBatchSize);
    }

    private (long GlobalStep, int Epoch, int BatchInEpoch, long SamplesInEpoch, int? SavedFitSeed, int? SavedFitBatchSize) ResumeStreamingDistributed(
        StreamingTrainingOptions<T, TInput, TOutput> options,
        DistributedTraining.ICommunicationBackend<T> distBackend,
        DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator,
        ICheckpointManager<T, TInput, TOutput> checkpointManager,
        IFullModel<T, TInput, TOutput> model,
        IOptimizer<T, TInput, TOutput> optimizer)
    {
        // Capture the caller's configured scheduler BEFORE rank 0 or follower LoadState restores the checkpoint's
        // scheduler onto a shared optimizer instance.
        ILearningRateScheduler? configuredScheduler =
            (optimizer as GradientBasedOptimizerBase<T, TInput, TOutput>)?.LearningRateScheduler;

        int status = 0;
        long globalStep = 0L;
        int epoch = 0;
        int batchInEpoch = 0;
        long samplesInEpoch = 0L;
        bool hasMpScale = false;
        double mpScale = 1.0;
        int mpGrowthTracker = 0;
        int mpTotalUpdates = 0;
        int mpSkippedUpdates = 0;
        int? savedFitSeed = null;
        int? savedFitBatchSize = null;
        byte[]? rank0StateBytes = null;
        byte[]? rank0OptimizerBytes = null;
        byte[]? rank0RngState = null;
        byte[]? rank0QatState = null;
        string rngCheckpointId = string.Empty;
        Exception? rank0Error = null;

        if (distBackend.Rank == 0)
        {
            try
            {
                var latest = checkpointManager.LoadLatestCheckpoint();
                if (latest is not null)
                {
                    var metadata = latest.Metadata;
                    globalStep = ReadStreamingCursor(metadata, StreamingGlobalStepKey, latest.CheckpointId);
                    epoch = checked((int)ReadStreamingCursor(metadata, StreamingEpochKey, latest.CheckpointId));
                    batchInEpoch = checked((int)ReadStreamingCursor(metadata, StreamingBatchInEpochKey, latest.CheckpointId));
                    int savedBatchSize = checked((int)ReadStreamingCursor(metadata, StreamingBatchSizeKey, latest.CheckpointId));

                    ValidateCheckpointSeed(metadata, options.Seed, latest.CheckpointId);
                    savedFitSeed = TryReadOptionalIntMetadata(metadata, StreamingFitSeedKey);
                    RequireCheckpointedDataOrder(options.Seed, savedFitSeed, latest.CheckpointId);
                    savedFitBatchSize = TryReadOptionalIntMetadata(metadata, StreamingFitBatchSizeKey) ?? savedBatchSize;

                    samplesInEpoch = metadata.TryGetValue(StreamingSamplesInEpochKey, out var samplesObj) && samplesObj is not null
                        ? Convert.ToInt64(samplesObj, CultureInfo.InvariantCulture)
                        : (long)batchInEpoch * savedBatchSize;

                    if (checkpointManager is not CheckpointManager<T, TInput, TOutput> typedManager)
                    {
                        throw new NotSupportedException(
                            "Resuming requires CheckpointManager<T, TInput, TOutput>, which stores the model's own state " +
                            "(ICheckpointableModel) in a sidecar that can be restored into the configured model.");
                    }

                    if (!typedManager.RestoreModelState(latest.CheckpointId, model))
                    {
                        throw new InvalidOperationException(
                            $"Checkpoint '{latest.CheckpointId}' has no saved model state to resume from.");
                    }

                    string stateSidecarPath = latest.FilePath is { Length: > 0 } existingPath
                        ? existingPath + ".state"
                        : Path.Combine(checkpointManager.GetCheckpointDirectory(), $"checkpoint_{latest.CheckpointId}.json.state");
                    if (File.Exists(stateSidecarPath))
                    {
                        rank0StateBytes = File.ReadAllBytes(stateSidecarPath);
                    }

                    RejectOutOfBandFusedStateForDistributedResume(latest);
                    rank0OptimizerBytes = latest.OptimizerData;
                    rank0RngState = System.Text.Encoding.UTF8.GetBytes(ReadStochasticCheckpointState(metadata));
                    rank0QatState = System.Text.Encoding.UTF8.GetBytes(ReadStreamingQatState(metadata) ?? string.Empty);
                    rngCheckpointId = latest.CheckpointId;
                    _resumedCheckpointId = latest.CheckpointId;
                    hasMpScale = TryReadMpMetadata(metadata, out mpScale, out mpGrowthTracker, out mpTotalUpdates, out mpSkippedUpdates);
                    status = 1;
                }
            }
            catch (Exception ex)
            {
                status = -1;
                rank0Error = ex;
            }
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var header = new Vector<T>(43);
        if (distBackend.Rank == 0)
        {
            int wireStatus = status < 0 ? 0 : (status == 0 ? 1 : 2);
            Span<T> w = header.AsWritableSpan();
            w[0] = numOps.FromDouble(wireStatus);
            WriteLongAsU7Chunks(numOps, w, 1, globalStep);
            WriteIntAsU7Chunks(numOps, w, 11, epoch);
            WriteIntAsU7Chunks(numOps, w, 16, batchInEpoch);
            WriteLongAsU7Chunks(numOps, w, 21, samplesInEpoch);
            w[31] = numOps.FromDouble(hasMpScale ? 1.0 : 0.0);
            w[32] = numOps.FromDouble(savedFitSeed.HasValue ? 1.0 : 0.0);
            WriteIntAsU7Chunks(numOps, w, 33, savedFitSeed ?? 0);
            WriteIntAsU7Chunks(numOps, w, 38, savedFitBatchSize ?? 0);
        }

        header = distBackend.Broadcast(header, root: 0);
        {
            ReadOnlySpan<T> r = header.AsSpan();
            int wireStatus = (int)Math.Round(numOps.ToDouble(r[0]));
            status = wireStatus <= 0 ? -1 : (wireStatus == 1 ? 0 : 1);
            globalStep = ReadLongFromU7Chunks(numOps, r, 1);
            epoch = ReadIntFromU7Chunks(numOps, r, 11);
            batchInEpoch = ReadIntFromU7Chunks(numOps, r, 16);
            samplesInEpoch = ReadLongFromU7Chunks(numOps, r, 21);
            hasMpScale = numOps.ToDouble(r[31]) > 0.0;
            bool hasFitSeed = numOps.ToDouble(r[32]) > 0.0;
            int fitSeedVal = ReadIntFromU7Chunks(numOps, r, 33);
            int fitBatchVal = ReadIntFromU7Chunks(numOps, r, 38);
            savedFitSeed = hasFitSeed ? fitSeedVal : null;
            savedFitBatchSize = fitBatchVal > 0 ? fitBatchVal : null;
        }

        if (status < 0)
        {
            if (rank0Error is not null)
            {
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(rank0Error).Throw();
            }

            throw new InvalidOperationException("Distributed checkpoint resume failed validation on Rank 0.");
        }

        if (status == 0)
        {
            return (0L, 0, 0, 0L, null, null);
        }

        if (hasMpScale)
        {
            var mpVec = new Vector<T>(25);
            if (distBackend.Rank == 0)
            {
                Span<T> mpW = mpVec.AsWritableSpan();
                WriteLongAsU7Chunks(numOps, mpW, 0, BitConverter.DoubleToInt64Bits(mpScale));
                WriteIntAsU7Chunks(numOps, mpW, 10, mpGrowthTracker);
                WriteIntAsU7Chunks(numOps, mpW, 15, mpTotalUpdates);
                WriteIntAsU7Chunks(numOps, mpW, 20, mpSkippedUpdates);
            }

            mpVec = distBackend.Broadcast(mpVec, root: 0);
            ReadOnlySpan<T> mpR = mpVec.AsSpan();
            mpScale = BitConverter.Int64BitsToDouble(ReadLongFromU7Chunks(numOps, mpR, 0));
            mpGrowthTracker = ReadIntFromU7Chunks(numOps, mpR, 10);
            mpTotalUpdates = ReadIntFromU7Chunks(numOps, mpR, 15);
            mpSkippedUpdates = ReadIntFromU7Chunks(numOps, mpR, 20);
        }

        byte[] sharedRngState = BroadcastByteArray(distBackend, distBackend.Rank == 0 ? rank0RngState : null, root: 0);
        byte[] sharedQatState = BroadcastByteArray(distBackend, distBackend.Rank == 0 ? rank0QatState : null, root: 0);
        _resumedStreamingQatState = sharedQatState.Length > 0 ? System.Text.Encoding.UTF8.GetString(sharedQatState) : null;

        byte[] sharedStateBytes = BroadcastByteArray(distBackend, distBackend.Rank == 0 ? rank0StateBytes : null, root: 0);
        if (sharedStateBytes.Length > 0 && model is ICheckpointableModel checkpointableModel)
        {
            if (distBackend.Rank != 0)
            {
                using var ms = new MemoryStream(sharedStateBytes, writable: false);
                checkpointableModel.LoadState(ms);
            }
        }
        else
        {
            var parameterizable = InterfaceGuard.Parameterizable(model);
            int paramLen = parameterizable.GetParameters().Length;
            Vector<T> fullParams = distBackend.Rank == 0
                ? parameterizable.GetParameters()
                : new Vector<T>(paramLen);
            fullParams = distBackend.Broadcast(fullParams, root: 0);
            if (distBackend.Rank != 0)
            {
                parameterizable.SetParameters(fullParams);
            }
        }

        // After the model state on every rank: LoadState rebuilds the layers, which would drop counters restored earlier.
        RestoreStochasticCheckpointState(System.Text.Encoding.UTF8.GetString(sharedRngState), distBackend.Rank, rngCheckpointId);

        if (model is NeuralNetworks.NeuralNetworkBase<T> restoredNn)
        {
            restoredNn.InvalidateLayerWeightCaches();
            distCoordinator?.ResetParameterSync();
            distCoordinator?.EnsureInitialParametersSynchronized(
                restoredNn.CollectTrainableParameters(),
                restoredNn.InvalidateLayerWeightCaches);
            // A checkpoint restored as a parameter vector carries no buffers; rank 0's are the restored ones.
            distCoordinator?.BroadcastBuffers(restoredNn.CollectRegisteredBuffers(), restoredNn.InvalidateLayerWeightCaches);
        }

        if (distCoordinator is not null
            && model is NeuralNetworks.NeuralNetworkBase<T> nnForOpt
            && optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> gbo)
        {
            distCoordinator.RestoreOptimizerStateFromConsolidatedBytes(
                gbo,
                nnForOpt.CollectTrainableParameters(),
                distBackend.Rank == 0 ? rank0OptimizerBytes : null);
        }
        else
        {
            byte[] optBytes = BroadcastByteArray(distBackend, distBackend.Rank == 0 ? rank0OptimizerBytes : null, root: 0);
            if (optBytes.Length > 0)
            {
                optimizer.Deserialize(optBytes);
            }
        }

        ApplyConfiguredSchedulerAfterRestore(options, configuredScheduler, globalStep);
        RestoreLossScalerState(model, hasMpScale, mpScale, mpGrowthTracker, mpTotalUpdates, mpSkippedUpdates);

        if (distBackend.Rank == 0)
        {
            checkpointManager.UpdateAutoSaveState(checked((int)globalStep));
        }

        distBackend.Barrier();
        return (globalStep, epoch, batchInEpoch, samplesInEpoch, savedFitSeed, savedFitBatchSize);
    }

    private void ApplyConfiguredSchedulerAfterRestore(
        StreamingTrainingOptions<T, TInput, TOutput> options,
        ILearningRateScheduler? configuredScheduler,
        long globalStep)
    {
        if (options.UseConfiguredSchedulerOnResume
            && configuredScheduler is not null
            && _optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> gradientOptimizer)
        {
            int restoredSchedulerStep = gradientOptimizer.LearningRateScheduler is LearningRateSchedulerBase restored
                ? restored.CurrentStep
                : checked((int)globalStep);
            FastForwardScheduler(configuredScheduler, restoredSchedulerStep);
            gradientOptimizer.SetLearningRateScheduler(configuredScheduler);
        }
    }

    // With no configured seed the order is the drawn seed the checkpoint records; one that records none cannot be continued.
    private static void RequireCheckpointedDataOrder(int? configuredSeed, int? savedFitSeed, string checkpointId)
    {
        if (configuredSeed is null && savedFitSeed is null)
            throw new InvalidOperationException(
                $"Cannot resume from checkpoint '{checkpointId}': the run had no Seed and the checkpoint records no drawn " +
                "data-order seed, so the batches skipped on resume would not be the batches already trained on.");
    }

    private static void ValidateCheckpointSeed(Dictionary<string, object> metadata, int? expectedSeed, string checkpointId)
    {
        if (!metadata.TryGetValue(StreamingSeedKey, out var savedSeedObj)
            || savedSeedObj is null
            || expectedSeed is null
            || Convert.ToInt32(savedSeedObj, CultureInfo.InvariantCulture) != expectedSeed.Value)
        {
            if (savedSeedObj is null && expectedSeed is null)
            {
                return;
            }

            throw new InvalidOperationException(
                $"Cannot resume from checkpoint '{checkpointId}': it was written with shuffle seed " +
                $"'{(savedSeedObj ?? "none")}' but this run uses '{(expectedSeed?.ToString(CultureInfo.InvariantCulture) ?? "none")}'. " +
                "A different seed changes the data order, so the skipped batches would not be the batches already trained on.");
        }
    }

    private static int? TryReadOptionalIntMetadata(Dictionary<string, object> metadata, string key)
    {
        if (metadata.TryGetValue(key, out var obj) && obj is not null)
        {
            return Convert.ToInt32(obj, CultureInfo.InvariantCulture);
        }

        return null;
    }

    private static (int FitSeed, int FitBatchSize) ResolveStreamingPipelineFitPlan(
        StreamingTrainingOptions<T, TInput, TOutput>? streamingOptions,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>? distLoader,
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        int? savedFitSeed,
        int? savedFitBatchSize)
    {
        int defaultBatchSize = Math.Max(1, distLoader is not null ? distLoader.GlobalBatchSize : rawLoader.BatchSize);
        int fitBatchSize = savedFitBatchSize is > 0 ? savedFitBatchSize.Value : defaultBatchSize;
        int? seedCandidate = savedFitSeed ?? streamingOptions?.Seed;

        if (distBackend is not { WorldSize: > 1 })
        {
            int localSeed = seedCandidate ?? RandomHelper.CreateSecureRandom().Next(1, int.MaxValue);
            return (localSeed, fitBatchSize);
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var planVec = new Vector<T>(10);
        if (distBackend.Rank == 0)
        {
            int rootSeed = seedCandidate ?? RandomHelper.CreateSecureRandom().Next(1, int.MaxValue);
            Span<T> w = planVec.AsWritableSpan();
            WriteIntAsU7Chunks(numOps, w, 0, rootSeed);
            WriteIntAsU7Chunks(numOps, w, 5, fitBatchSize);
        }

        planVec = distBackend.Broadcast(planVec, root: 0);
        ReadOnlySpan<T> r = planVec.AsSpan();
        int sharedSeed = ReadIntFromU7Chunks(numOps, r, 0);
        int sharedBatchSize = Math.Max(1, ReadIntFromU7Chunks(numOps, r, 5));
        return (sharedSeed, sharedBatchSize);
    }

    /// <summary>The mean of a scalar over all ranks; the value itself when training is not distributed.</summary>
    private static T AverageAcrossRanks(DistributedTraining.ICommunicationBackend<T>? distBackend, T value)
    {
        if (distBackend is not { WorldSize: > 1 })
        {
            return value;
        }

        var shared = new Vector<T>(1);
        shared.AsWritableSpan()[0] = value;
        distBackend.AllReduce(shared, DistributedTraining.ReductionOperation.Average);
        return shared.AsSpan()[0];
    }

    private static bool SynchronizeDistributedStopSignal(
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        bool localStop)
    {
        if (distBackend is not { WorldSize: > 1 })
        {
            return localStop;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var flag = new Vector<T>(1);
        flag.AsWritableSpan()[0] = numOps.FromDouble(localStop ? 1.0 : 0.0);
        distBackend.AllReduce(flag, DistributedTraining.ReductionOperation.Max);
        return numOps.ToDouble(flag.AsSpan()[0]) > 0.0;
    }

    private static bool TryReadMpMetadata(
        Dictionary<string, object> metadata,
        out double scale,
        out int growthTracker,
        out int totalUpdates,
        out int skippedUpdates)
    {
        scale = 1.0;
        growthTracker = 0;
        totalUpdates = 0;
        skippedUpdates = 0;
        if (!metadata.TryGetValue(StreamingMpScaleKey, out var scaleObj) || scaleObj is null)
        {
            return false;
        }

        scale = Convert.ToDouble(scaleObj, CultureInfo.InvariantCulture);
        if (metadata.TryGetValue(StreamingMpGrowthTrackerKey, out var gtObj) && gtObj is not null)
        {
            growthTracker = Convert.ToInt32(gtObj, CultureInfo.InvariantCulture);
        }

        if (metadata.TryGetValue(StreamingMpTotalUpdatesKey, out var tuObj) && tuObj is not null)
        {
            totalUpdates = Convert.ToInt32(tuObj, CultureInfo.InvariantCulture);
        }

        if (metadata.TryGetValue(StreamingMpSkippedUpdatesKey, out var suObj) && suObj is not null)
        {
            skippedUpdates = Convert.ToInt32(suObj, CultureInfo.InvariantCulture);
        }

        return true;
    }

    [AiDotNet.Attributes.ScalarKernel("7-bit chunked 64-bit integer metadata pack")]
    private static void WriteLongAsU7Chunks(INumericOperations<T> numOps, Span<T> dst, int offset, long value)
    {
        ulong u = unchecked((ulong)value);
        for (int i = 0; i < 9; i++)
        {
            dst[offset + i] = numOps.FromDouble((int)((u >> (i * 7)) & 0x7FUL));
        }

        dst[offset + 9] = numOps.FromDouble((int)((u >> 63) & 0x01UL));
    }

    [AiDotNet.Attributes.ScalarKernel("7-bit chunked 64-bit integer metadata unpack")]
    private static long ReadLongFromU7Chunks(INumericOperations<T> numOps, ReadOnlySpan<T> src, int offset)
    {
        ulong u = 0UL;
        for (int i = 0; i < 9; i++)
        {
            ulong chunk = (ulong)((int)Math.Round(numOps.ToDouble(src[offset + i])) & 0x7F);
            u |= chunk << (i * 7);
        }

        ulong top = (ulong)((int)Math.Round(numOps.ToDouble(src[offset + 9])) & 0x01);
        u |= top << 63;
        return unchecked((long)u);
    }

    private static void WriteIntAsU7Chunks(INumericOperations<T> numOps, Span<T> dst, int offset, int value)
    {
        uint u = unchecked((uint)value);
        dst[offset] = numOps.FromDouble((int)(u & 0x7FU));
        dst[offset + 1] = numOps.FromDouble((int)((u >> 7) & 0x7FU));
        dst[offset + 2] = numOps.FromDouble((int)((u >> 14) & 0x7FU));
        dst[offset + 3] = numOps.FromDouble((int)((u >> 21) & 0x7FU));
        dst[offset + 4] = numOps.FromDouble((int)((u >> 28) & 0x0FU));
    }

    private static int ReadIntFromU7Chunks(INumericOperations<T> numOps, ReadOnlySpan<T> src, int offset)
    {
        uint c0 = (uint)((int)Math.Round(numOps.ToDouble(src[offset])) & 0x7F);
        uint c1 = (uint)((int)Math.Round(numOps.ToDouble(src[offset + 1])) & 0x7F);
        uint c2 = (uint)((int)Math.Round(numOps.ToDouble(src[offset + 2])) & 0x7F);
        uint c3 = (uint)((int)Math.Round(numOps.ToDouble(src[offset + 3])) & 0x7F);
        uint c4 = (uint)((int)Math.Round(numOps.ToDouble(src[offset + 4])) & 0x0F);
        return unchecked((int)(c0 | (c1 << 7) | (c2 << 14) | (c3 << 21) | (c4 << 28)));
    }

    [AiDotNet.Attributes.ScalarKernel("One-time lazy layer input shape broadcast")]
    private static int[]? BroadcastIntShape(
        DistributedTraining.ICommunicationBackend<T> backend,
        int[]? rootShape,
        int root)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var lenVec = new Vector<T>(5);
        if (backend.Rank == root)
        {
            WriteIntAsU7Chunks(numOps, lenVec.AsWritableSpan(), 0, rootShape?.Length ?? 0);
        }

        lenVec = backend.Broadcast(lenVec, root);
        int ndim = ReadIntFromU7Chunks(numOps, lenVec.AsSpan(), 0);
        if (ndim <= 0)
        {
            return null;
        }

        var shapeVec = new Vector<T>(ndim * 5);
        if (backend.Rank == root && rootShape is not null)
        {
            Span<T> w = shapeVec.AsWritableSpan();
            for (int i = 0; i < ndim; i++)
            {
                WriteIntAsU7Chunks(numOps, w, i * 5, rootShape[i]);
            }
        }

        shapeVec = backend.Broadcast(shapeVec, root);
        var result = new int[ndim];
        ReadOnlySpan<T> r = shapeVec.AsSpan();
        for (int i = 0; i < ndim; i++)
        {
            result[i] = ReadIntFromU7Chunks(numOps, r, i * 5);
        }

        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Checkpoint sidecar byte-array broadcast")]
    private static byte[] BroadcastByteArray(
        DistributedTraining.ICommunicationBackend<T> backend,
        byte[]? rootBytes,
        int root)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var lenHeader = new Vector<T>(5);
        if (backend.Rank == root)
        {
            WriteIntAsU7Chunks(numOps, lenHeader.AsWritableSpan(), 0, rootBytes?.Length ?? 0);
        }

        lenHeader = backend.Broadcast(lenHeader, root);
        int byteLen = ReadIntFromU7Chunks(numOps, lenHeader.AsSpan(), 0);
        if (byteLen <= 0)
        {
            return Array.Empty<byte>();
        }

        const int maxBytesPerChunk = 512 * 1024;
        var output = backend.Rank == root && rootBytes is not null && rootBytes.Length == byteLen
            ? rootBytes
            : new byte[byteLen];

        int offset = 0;
        while (offset < byteLen)
        {
            int chunkLen = Math.Min(maxBytesPerChunk, byteLen - offset);
            var chunkVec = new Vector<T>(chunkLen * 2);
            if (backend.Rank == root && rootBytes is not null)
            {
                Span<T> w = chunkVec.AsWritableSpan();
                for (int i = 0; i < chunkLen; i++)
                {
                    byte b = rootBytes[offset + i];
                    w[i * 2] = numOps.FromDouble(b & 0x7F);
                    w[(i * 2) + 1] = numOps.FromDouble((b >> 7) & 0x01);
                }
            }

            chunkVec = backend.Broadcast(chunkVec, root);
            if (backend.Rank != root)
            {
                ReadOnlySpan<T> r = chunkVec.AsSpan();
                for (int i = 0; i < chunkLen; i++)
                {
                    int lo = (int)Math.Round(numOps.ToDouble(r[i * 2])) & 0x7F;
                    int hi = (int)Math.Round(numOps.ToDouble(r[(i * 2) + 1])) & 0x01;
                    output[offset + i] = (byte)(lo | (hi << 7));
                }
            }

            offset += chunkLen;
        }

        return output;
    }

    /// <summary>
    /// A distributed resume hands every rank the optimizer payload as one array, which cannot carry optimizer state
    /// blocks stored beside it (fused-plan or moment state over the in-payload limit). Fail with the reason rather than resume without the moments.
    /// </summary>
    private static void RejectOutOfBandFusedStateForDistributedResume(Checkpoint<T, TInput, TOutput> checkpoint)
    {
        if (checkpoint.OutOfBandOptimizerBlocks is { Count: > 0 })
        {
            throw new NotSupportedException(
                $"Checkpoint '{checkpoint.CheckpointId}' keeps optimizer state of " +
                $"{checkpoint.OutOfBandOptimizerBytes:N0} bytes in its own file, which a distributed resume " +
                "cannot yet send to every rank. Resume it on a single process.");
        }
    }

    private static long ReadStreamingCursor(Dictionary<string, object> metadata, string key, string checkpointId)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
        {
            throw new InvalidOperationException(
                $"Cannot resume from checkpoint '{checkpointId}': it has no '{key}' entry, so it was not written by " +
                "the streaming training loop.");
        }

        return Convert.ToInt64(value, CultureInfo.InvariantCulture);
    }

    private static void FastForwardScheduler(ILearningRateScheduler scheduler, int step)
    {
        if (scheduler is LearningRateSchedulerBase schedulerBase)
        {
            schedulerBase.LoadState(new Dictionary<string, object>
            {
                ["current_step"] = step,
                ["current_lr"] = schedulerBase.GetLearningRateAtStep(step),
            });
            return;
        }

        scheduler.Reset();
        for (int i = 0; i < step; i++)
        {
            scheduler.Step();
        }
    }

    private static double ConvertToDoubleScalar(T value)
    {
        return MathHelper.GetNumericOperations<T>().ToDouble(value);
    }

    /// <summary>
    /// Adds a step's loss, still on the device, to a running device sum without reading either: one small kernel. Takes
    /// ownership of <paramref name="loss"/> and of the previous sum.
    /// </summary>
    internal static Tensor<T> AddDeferredLoss(Tensor<T>? sum, Tensor<T> loss)
    {
        if (sum is null) return loss;
        using var noScope = AiDotNet.Tensors.Engines.TensorScope.Suspend();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        Tensor<T> total;
        try
        {
            total = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorAdd(sum, loss);
        }
        catch
        {
            // The previous sum stays the caller's (its slot is unchanged); the incoming loss was handed over, so release it.
            loss.Dispose();
            throw;
        }
        sum.Dispose();
        loss.Dispose();
        return total;
    }

    /// <summary>
    /// <paramref name="total"/> plus the device-held loss sum, read once (the one wait for the device this costs), and
    /// releases the sum. <paramref name="total"/> unchanged when nothing is deferred.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("one read of a one-element device loss sum, once per epoch")]
    internal static T SettleDeferredLoss(T total, ref Tensor<T>? deferredSum)
    {
        if (deferredSum is null) return total;
        var sum = deferredSum;
        deferredSum = null;
        T value;
        try
        {
            value = sum.GetFlat(0);
        }
        finally
        {
            // The slot was cleared above, so a failed read must release the detached sum here.
            sum.Dispose();
        }
        return MathHelper.GetNumericOperations<T>().Add(total, value);
    }

    /// <summary>Runs an action once when disposed: releases an epoch's unsettled device loss sum on any exit.</summary>
    private sealed class DeferredLossRelease : IDisposable
    {
        private Action? _release;

        public DeferredLossRelease(Action release) => _release = release;

        public void Dispose()
        {
            var release = _release;
            _release = null;
            release?.Invoke();
        }
    }

    private static T AddLossScalars(T a, T b)
    {
        return MathHelper.GetNumericOperations<T>().Add(a, b);
    }

    private static T ComputeRunningMeanLoss(T sum, int count)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return count > 0 ? numOps.Divide(sum, numOps.FromDouble(count)) : numOps.Zero;
    }

    private void AppendStreamingMicroBatches(
        TInput[] processedInputs,
        TOutput[] processedOutputs,
        List<(Tensor<T> Input, Tensor<T> Target)> microBatchBuffer)
    {
        if (processedInputs.Length == 0 || processedOutputs.Length == 0)
        {
            return;
        }

        var inputArray = processedInputs.Cast<Tensor<T>>().ToArray();
        var outputArray = processedOutputs.Cast<Tensor<T>>().ToArray();
        if (TryStackTensorBatch(inputArray, out var batchedInput)
            && TryStackTensorBatch(outputArray, out var batchedTarget)
            && batchedInput is not null
            && batchedTarget is not null)
        {
            microBatchBuffer.Add((batchedInput, batchedTarget));
            return;
        }

        for (int i = 0; i < inputArray.Length; i++)
        {
            microBatchBuffer.Add((inputArray[i], outputArray[i]));
        }
    }

    private static void ExecuteAccumulatedStreamingStep(
        NeuralNetworks.NeuralNetworkBase<T> neuralNet,
        List<(Tensor<T> Input, Tensor<T> Target)> microBatchBuffer,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? gboTrain)
    {
        // The accumulated step minimizes the plain prediction error of its micro-batches.
        if (neuralNet.MayTrainOwnObjective)
        {
            string? refusal = microBatchBuffer.Count == 0 ? null
                : neuralNet.DescribeIgnoredObjective(microBatchBuffer[0].Input, microBatchBuffer[0].Target,
                    "gradient accumulation, or a distributed step without the compiled data-parallel update");
            // A process without rows cannot tell, and would wait for the others' gradients: all of them stop together.
            bool accepted = refusal is null;
            if (!(neuralNet.DistributedCoordinator?.AllRanks(accepted) ?? accepted))
                throw new NotSupportedException(refusal
                    ?? $"Another process cannot train {neuralNet.GetType().Name} with this setting; its error names the reason.");
        }

        neuralNet.TrainWithTapeAccumulated(microBatchBuffer, optimizer: gboTrain);
        microBatchBuffer.Clear();
    }

    private async Task<(T EpochLoss, int EpochBatches, long GlobalStep, T? LastValidationLoss, bool HasValidationLoss, long LastCheckpointStep, bool StepBudgetReached)>
        FlushRemainingAccumulatedMicroBatchesAsync(
            NeuralNetworks.NeuralNetworkBase<T> neuralNet,
            StreamingDistillationAccumulator? distillationAccumulator,
            List<(Tensor<T> Input, Tensor<T> Target)>? microBatchBuffer,
            IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? gboTrain,
            int epoch,
            int batchInEpoch,
            long samplesInEpoch,
            T epochLoss,
            int epochBatches,
            long globalStep,
            T? lastValidationLoss,
            bool hasValidationLoss,
            long lastCheckpointStep,
            StreamingTrainingOptions<T, TInput, TOutput>? streamingOptions,
            string? streamingMonitorSessionId,
            IStreamingDataLoader<T, TInput, TOutput> rawLoader,
            Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>? distLoader,
            DistributedTraining.ICommunicationBackend<T>? distBackend,
            DistributedTraining.DistributedTapeCoordinator<T>? distCoordinator,
            int gradientAccumulationSteps,
            int? fitSeed,
            int? fitBatchSize,
            StreamingQatSession? streamingQat = null,
            Action<Stream>? writeTrainingState = null)
    {
        T lastLoss;
        if (distillationAccumulator is not null)
        {
            // An accumulated distillation run buffers its micro-batches (with their teacher targets) in the accumulator.
            // Its step conditions its own update for QAT (CreateStreamingDistillationStep).
            lastLoss = distillationAccumulator.Step();
        }
        else if (microBatchBuffer is not null)
        {
            // The tail update is an optimizer step like any other, so it runs on fake-quantized weights under QAT.
            var model = (IFullModel<T, TInput, TOutput>)(object)neuralNet;
            var qatStep = streamingQat?.BeginStep(model);
            try
            {
                ExecuteAccumulatedStreamingStep(neuralNet, microBatchBuffer, gboTrain);
            }
            finally
            {
                streamingQat?.CommitStep(model, qatStep);
            }

            lastLoss = neuralNet.GetLastLoss();
        }
        else
        {
            throw new InvalidOperationException("An accumulated tail step has neither micro-batches nor a distillation accumulator.");
        }

        epochLoss = AddLossScalars(epochLoss, lastLoss);
        epochBatches++;
        globalStep++;
        T runningEpochLoss = ComputeRunningMeanLoss(epochLoss, epochBatches);

        if (streamingOptions?.ValidationLoader is not null
            && streamingOptions.ValidateEveryNSteps > 0
            && globalStep % streamingOptions.ValidateEveryNSteps == 0)
        {
            lastValidationLoss = await EvaluateStreamingValidationAsync(
                streamingOptions, globalStep, streamingMonitorSessionId).ConfigureAwait(false);
            hasValidationLoss = true;
        }

        if (TryCoordinatedStreamingCheckpoint(
            epoch,
            batchInEpoch,
            samplesInEpoch,
            globalStep,
            runningEpochLoss,
            hasValidationLoss,
            lastValidationLoss,
            streamingOptions,
            rawLoader,
            distLoader,
            distBackend,
            distCoordinator,
            gradientAccumulationSteps,
            forceSave: false,
            fitSeed: fitSeed,
            fitBatchSize: fitBatchSize,
            writeTrainingState: writeTrainingState))
        {
            lastCheckpointStep = globalStep;
        }

        bool stepBudgetReached = streamingOptions?.MaxSteps is long budget && globalStep >= budget;
        return (epochLoss, epochBatches, globalStep, lastValidationLoss, hasValidationLoss, lastCheckpointStep, stepBudgetReached);
    }

    private IFullModel<T, TInput, TOutput> WrapStreamingModelForDistributed(
        IFullModel<T, TInput, TOutput> trainedModel,
        DistributedTraining.ICommunicationBackend<T>? distBackend)
    {
        if (distBackend is null && _distributedConfiguration is null)
        {
            return trainedModel;
        }

        if (trainedModel is DistributedTraining.IShardedModel<T, TInput, TOutput> alreadySharded)
        {
            if (distBackend is { IsInitialized: true })
            {
                alreadySharded.GatherFullParameters();
            }

            return trainedModel;
        }

        var backend = distBackend ?? new DistributedTraining.InMemoryCommunicationBackend<T>(rank: 0, worldSize: 1);
        if (!backend.IsInitialized)
        {
            backend.Initialize();
        }

        var shardingConfig = _distributedConfiguration ?? new DistributedTraining.ShardingConfiguration<T>(backend);

        IFullModel<T, TInput, TOutput> wrapped = _distributedStrategy switch
        {
            DistributedStrategy.DDP or DistributedStrategy.None =>
                new DistributedTraining.DDPModel<T, TInput, TOutput>(trainedModel, shardingConfig),
            DistributedStrategy.FSDP =>
                new DistributedTraining.FSDPModel<T, TInput, TOutput>(trainedModel, shardingConfig),
            DistributedStrategy.ZeRO1 =>
                new DistributedTraining.ZeRO1Model<T, TInput, TOutput>(trainedModel, shardingConfig),
            DistributedStrategy.ZeRO2 =>
                new DistributedTraining.ZeRO2Model<T, TInput, TOutput>(trainedModel, shardingConfig),
            DistributedStrategy.ZeRO3 =>
                new DistributedTraining.ZeRO3Model<T, TInput, TOutput>(trainedModel, shardingConfig),
            DistributedStrategy.PipelineParallel =>
                new DistributedTraining.PipelineParallelModel<T, TInput, TOutput>(
                    trainedModel,
                    shardingConfig,
                    microBatchCount: _pipelineMicroBatchCount,
                    partitionStrategy: _pipelinePartitionStrategy,
                    schedule: _pipelineSchedule,
                    checkpointConfig: _pipelineCheckpointConfig),
            DistributedStrategy.TensorParallel =>
                new DistributedTraining.TensorParallelModel<T, TInput, TOutput>(trainedModel, shardingConfig),
            DistributedStrategy.Hybrid =>
                new DistributedTraining.HybridShardedModel<T, TInput, TOutput>(trainedModel, shardingConfig),
            _ => throw new InvalidOperationException($"Unsupported distributed strategy: {_distributedStrategy}")
        };

        if (wrapped is DistributedTraining.DDPModel<T, TInput, TOutput> ddp)
        {
            // Materialize the replica before returning it. DDP has no remote parameter shards.
            _ = ddp.LocalParameterShard;
        }
        else if (wrapped is DistributedTraining.IShardedModel<T, TInput, TOutput> shardedModel)
        {
            // Gather while all ranks are available for subsequent single-rank inference.
            shardedModel.GatherFullParameters();
        }

        return wrapped;
    }

    private static T ComputeGlobalDistributedValidationMean(
        DistributedTraining.ICommunicationBackend<T> distBackend,
        double localWeightedLossSum,
        long localSampleCount)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var stats = new Vector<T>(2);
        {
            Span<T> w = stats.AsWritableSpan();
            w[0] = numOps.FromDouble(localWeightedLossSum);
            w[1] = numOps.FromDouble(localSampleCount);
        }

        distBackend.AllReduce(stats, DistributedTraining.ReductionOperation.Sum);

        ReadOnlySpan<T> r = stats.AsSpan();
        double globalWeightedLoss = numOps.ToDouble(r[0]);
        double globalSamples = numOps.ToDouble(r[1]);
        return globalSamples > 0.0 ? numOps.FromDouble(globalWeightedLoss / globalSamples) : numOps.Zero;
    }

    /// <summary>
    /// Mean loss of the model on the validation loader (unshuffled, so every evaluation sees the same batches),
    /// logged to the training monitor as <c>validation_loss</c> at <paramref name="globalStep"/>. In distributed
    /// mode (<c>WorldSize &gt; 1</c>), shards validation batches across ranks and reduces the sample-weighted global
    /// loss via <c>AllReduce(Sum)</c>. The model's training mode is restored afterwards.
    /// </summary>
    /// <param name="options">The streaming options with the validation loader.</param>
    /// <param name="globalStep">The optimizer step to log the loss at.</param>
    /// <param name="monitorSessionId">The monitor session, or null to log nothing.</param>
    /// <param name="scored">Gets the targets and predictions of the same batches, for a fitness calculator, or null.</param>
    private async Task<T> EvaluateStreamingValidationAsync(
        StreamingTrainingOptions<T, TInput, TOutput> options,
        long globalStep,
        string? monitorSessionId,
        HeldOutRows? scored = null)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var model = _model ?? throw new InvalidOperationException("Validation requires a configured model.");
        var rawLoader = options.ValidationLoader ?? throw new InvalidOperationException("No validation loader configured.");
        var distBackend = ResolveStreamingDistributedBackend();
        DistributedTraining.ICommunicationBackend<T>? activeDistBackend = distBackend is { WorldSize: > 1 } multiRankBackend
            ? multiRankBackend
            : null;
        IStreamingDataLoader<T, TInput, TOutput> loader = activeDistBackend is not null
            && rawLoader is not Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>
                ? new Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>(rawLoader, activeDistBackend)
                : rawLoader;
        var lossFunction = model.DefaultLossFunction;
        var network = model as NeuralNetworks.NeuralNetworkBase<T>;
        bool wasTraining = network?.IsTrainingMode ?? false;

        if (!loader.IsLoaded)
        {
            await loader.LoadAsync().ConfigureAwait(false);
        }

        var batchLosses = new List<T>();
        int batches = 0;
        double localWeightedLossSum = 0.0;
        long localSampleCount = 0L;
        // A distillation run that averages its student's weights returns the average, so that is what is validated.
        var weightAverage = _studentWeightAverage;
        var trainedWeights = weightAverage?.SwapIn();
        try
        {
            await foreach (var (inputs, outputs) in loader.GetBatchesAsync(shuffle: false).ConfigureAwait(false))
            {
                if (options.ValidationMaxBatches is int maxBatches && batches >= maxBatches)
                {
                    break;
                }

                if (inputs.Length == 0)
                {
                    if (activeDistBackend is not null)
                    {
                        batches++;
                    }

                    continue;
                }

                var processedInputs = new TInput[inputs.Length];
                var processedOutputs = new TOutput[outputs.Length];
                for (int i = 0; i < inputs.Length; i++)
                {
                    processedInputs[i] = _preprocessingPipeline is { IsFitted: true } pipeline
                        && pipeline.Transform(inputs[i]) is TInput transformed ? transformed : inputs[i];
                    processedOutputs[i] = _targetPipeline is { IsFitted: true } targets
                        ? targets.Transform(outputs[i])
                        : outputs[i];
                }

                T batchLoss;
                if (processedInputs[0] is Tensor<T> && processedOutputs[0] is Tensor<T>
                    && TryStackTensorBatch(processedInputs.Cast<Tensor<T>>().ToArray(), out var stackedX)
                    && TryStackTensorBatch(processedOutputs.Cast<Tensor<T>>().ToArray(), out var stackedY)
                    && stackedX is TInput batchX && stackedY is TOutput batchY)
                {
                    batchLoss = SampleLoss(model, lossFunction, batchX, batchY,
                        scored is null ? null : predictions => scored.Add(batchX, batchY, predictions));
                }
                else
                {
                    // Mean of the per-sample losses (each sample is scored in order).
                    var sampleLosses = processedInputs
                        .Select((input, i) => SampleLoss(model, lossFunction, input, processedOutputs[i],
                            scored is null ? null : prediction => scored.Add(input, processedOutputs[i], prediction, oneSample: true)))
                        .ToArray();
                    batchLoss = AiDotNetEngine.Current.TensorMean(Vector<T>.FromArray(sampleLosses).AsTensor());
                }

                batchLosses.Add(batchLoss);
                batches++;
                if (activeDistBackend is not null)
                {
                    localWeightedLossSum += ConvertToDoubleScalar(batchLoss) * inputs.Length;
                    localSampleCount += inputs.Length;
                }
            }
        }
        finally
        {
            if (trainedWeights is not null) weightAverage?.Restore(trainedWeights);
            if (network is not null && wasTraining)
            {
                network.SetTrainingMode(true);
            }
        }

        T mean = activeDistBackend is not null
            ? ComputeGlobalDistributedValidationMean(activeDistBackend, localWeightedLossSum, localSampleCount)
            : (batches > 0 ? AiDotNetEngine.Current.TensorMean(Vector<T>.FromArray(batchLosses.ToArray()).AsTensor()) : numOps.Zero);
        if (_trainingMonitor is not null && monitorSessionId is not null)
        {
            _trainingMonitor.LogMetric(monitorSessionId, "validation_loss", mean, checked((int)globalStep));
        }

        return mean;
    }

    /// <summary>
    /// The held-out loss of one batch: the objective training minimizes. A tensor model is trained on
    /// <see cref="ILossFunction{T}.ComputeTapeLoss"/> over the batch's shapes -- class-index targets
    /// (<c>[B, S, V]</c> logits with <c>[B, S]</c> token ids, as PyTorch's <c>cross_entropy</c>), a per-row
    /// mean -- so validation scores the same tensors the same way. Flattening both to vectors broke both:
    /// class-index targets are shorter than the logits (the vector loss refused them), and a batch of rows
    /// read as one vector is one distribution, not a mean of per-row losses.
    /// </summary>
    /// <param name="model">The model that predicts.</param>
    /// <param name="lossFunction">The loss it is trained on.</param>
    /// <param name="x">The input batch.</param>
    /// <param name="y">Its targets.</param>
    /// <param name="onPrediction">Reads the predictions the loss is computed from, before their buffers are freed: it must
    /// copy what it keeps.</param>
    internal static T SampleLoss(IFullModel<T, TInput, TOutput> model, ILossFunction<T> lossFunction, TInput x, TOutput y,
        Action<TOutput>? onPrediction = null)
    {
        // Decoded labels are not what the loss is defined on.
        if (model is NeuralNetworks.NeuralNetworkBase<T> { PredictsDecodedLabels: true } decoding
            && x is Tensor<T> labelledInput && y is Tensor<T> labels)
        {
            if (onPrediction is not null)
            {
                using var noGrad = new Tensors.Engines.Autodiff.NoGradScope<T>();
                using var labelScope = decoding.ReleasesPredictResults ? Tensors.Engines.TensorScope.Begin() : null;
                onPrediction(model.Predict(x));
            }

            return decoding.EvaluateHeldOutLoss(labelledInput, labels, lossFunction);
        }

        // Only the host scalar leaves this method. On a GPU engine Predict keeps its output on the device and the loss
        // adds more device results ([rows, vocabulary] for an LM head: 805 MB at 4096 x 49152). Without a scope they
        // were freed only when a garbage collection finalized them, and small managed wrappers rarely trigger one:
        // 16 validation batches filled a 12 GB device and every later training step waited on buffer frees.
        // A scope frees every GPU result created inside it, so Predict runs in one only for a model that keeps none of
        // them for a later call; a generation cache or carried state would be freed under the model. A loss that keeps
        // no device result between calls (LossFunctionBase.KeepsResultsBetweenCalls) has results that belong to
        // validation alone, and they are freed. Any other loss may cache one (a basis built on its first call, or a
        // caller's loss nested in a composite), so it runs with every scope suspended: neither a loss scope nor the
        // enclosing predict scope can free what it keeps.
        var releasing = model as NeuralNetworks.NeuralNetworkBase<T> is { ReleasesPredictResults: true } n ? n : null;
        bool lossKeepsNothing = lossFunction is LossFunctions.LossFunctionBase<T> { KeepsResultsBetweenCalls: false };
        // A scope frees GPU results only; host arrays were left to the garbage collector. On the CPU Predict returns a
        // fresh copy of its output and the loss allocates buffers of the same size, outside any arena. For an LM head
        // those are [rows, vocabulary] large-object-heap arrays (402 MB at 2048 x 49152), collected only by a full GC:
        // a 400-step CPU run validating 8 batches every 5 steps held 22.5 GB of heap of which 0.36 GB was live. Under
        // the same condition (only the host scalar leaves this method), the forward and the loss run in one top-level
        // arena with no output copy, and its Dispose returns every buffer to the cross-arena pool for the next batch.
        // Only when no arena is open: a nested arena does not pool, and its per-layer boundaries become copies.
        using var arena = releasing is not null && lossKeepsNothing && x is Tensor<T> && y is Tensor<T>
            && typeof(TOutput) == typeof(Tensor<T>) && Tensors.Helpers.TensorArena.Current is null
            ? Tensors.Helpers.TensorArena.Create()
            : null;
        // A fused readout (an LM head fused with its cross-entropy) gives the loss without forming the readout's output.
        // It runs inside the arena too: when the readout declines the loss it forms its output after all
        // ([rows, outputs]), and outside the arena that buffer was a fresh array every batch (4 MiB per batch at
        // 256 x 4096; 34 MB for 8 batches instead of under one batch's prediction).
        if (onPrediction is null && model is NeuralNetworks.NeuralNetworkBase<T> network && x is Tensor<T> xt && y is Tensor<T> yt
            && network.TryFusedReadoutInferenceLoss(xt, yt, lossFunction, out var fusedLoss))
            return fusedLoss;
        using var predictScope = releasing is not null ? Tensors.Engines.TensorScope.Begin() : null;
        var prediction = arena is not null
            ? (TOutput)(object)releasing!.PredictIntoCallerArena((Tensor<T>)(object)x!, arena)
            : model.Predict(x);
        onPrediction?.Invoke(prediction);
        if (prediction is Tensor<T> predicted && y is Tensor<T> target)
        {
            if (lossKeepsNothing)
            {
                using var lossScope = Tensors.Engines.TensorScope.Begin();
                return lossFunction.ComputeTapeLoss(predicted, target).Data.Span[0];
            }

            using (Tensors.Engines.TensorScope.Suspend())
                return lossFunction.ComputeTapeLoss(predicted, target).Data.Span[0];
        }

        return lossFunction.CalculateLoss(
            ConversionsHelper.ConvertToVector<T, TOutput>(prediction),
            ConversionsHelper.ConvertToVector<T, TOutput>(y));
    }

    private static long CeilDivPositive(long numerator, long denominator)
        => numerator <= 0L ? 0L : ((numerator - 1L) / denominator) + 1L;

    /// <summary>
    /// Computes the planned epoch count reported to callbacks and the monitor: <paramref name="epochs"/>, or fewer
    /// when <see cref="StreamingTrainingOptions{T, TInput, TOutput}.MaxSteps"/> ends the run sooner. Resumed runs
    /// count from the restored cursor (<paramref name="startEpoch"/>, <paramref name="samplesConsumedInStartEpoch"/>,
    /// and <paramref name="startStep"/>) so total epochs never drop below the epoch being trained after a BatchSize change.
    /// </summary>
    private static int ResolveStreamingMonitorEpochCount(
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        bool distributed,
        int gradientAccumulationSteps,
        int epochs,
        StreamingTrainingOptions<T, TInput, TOutput>? streamingOptions,
        int startEpoch = 0,
        long samplesConsumedInStartEpoch = 0L,
        long startStep = 0L)
    {
        if (epochs <= 0 || distributed || streamingOptions?.MaxSteps is not long maxSteps || maxSteps <= 0)
            return epochs;
        if (rawLoader.SampleCount <= 0 || rawLoader.BatchSize <= 0)
            return epochs;

        int clampedStartEpoch = Math.Max(0, startEpoch);
        if (clampedStartEpoch >= epochs)
            return epochs;

        long batchSize = rawLoader.BatchSize;
        long accumulation = Math.Max(1, gradientAccumulationSteps);
        long StepsForSamples(long samples) => CeilDivPositive(CeilDivPositive(samples, batchSize), accumulation);

        long stepsPerEpoch = Math.Max(1L, StepsForSamples(rawLoader.SampleCount));
        long remainingSteps = Math.Max(0L, maxSteps - Math.Max(0L, startStep));
        long leftInStartEpoch = Math.Max(0L, rawLoader.SampleCount - Math.Max(0L, samplesConsumedInStartEpoch));
        long stepsInStartEpoch = StepsForSamples(leftInStartEpoch);
        long laterSteps = Math.Max(0L, remainingSteps - stepsInStartEpoch);
        long laterEpochs = CeilDivPositive(laterSteps, stepsPerEpoch);

        long maxAdditionalEpochs = (long)epochs - 1L - clampedStartEpoch;
        if (laterEpochs >= maxAdditionalEpochs)
            return epochs;

        return (int)(clampedStartEpoch + 1L + laterEpochs);
    }

    /// <summary>
    /// Builds the step-level monitor reporter for a streaming run, or null when no monitor session is open or
    /// <see cref="StreamingTrainingOptions{T, TInput, TOutput}.MonitorEveryNSteps"/> is 0. Also returns an action
    /// that undoes any optimizer setting it changed for the run (the opt-in gradient-norm reduction).
    /// </summary>
    private (TrainingMonitoring.StreamingStepMonitorReporter<T>? Reporter, Action? Restore) CreateStreamingStepReporter(
        StreamingTrainingOptions<T, TInput, TOutput>? streamingOptions,
        string? monitorSessionId,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        bool distributed,
        int gradientAccumulationSteps,
        int epochs,
        long startStep,
        Func<Dictionary<string, T>>? extraIntervalMetricsSource = null,
        int startEpoch = 0,
        long samplesConsumedInStartEpoch = 0L)
    {
        var defaults = streamingOptions ?? new StreamingTrainingOptions<T, TInput, TOutput>();
        if (_trainingMonitor is null || monitorSessionId is null || defaults.MonitorEveryNSteps <= 0)
            return (null, null);

        bool monitorGradNorm = defaults.MonitorGradNorm;
        var network = _model as NeuralNetworks.NeuralNetworkBase<T>;
        var gradientOptimizer = _optimizer as GradientBasedOptimizerBase<T, TInput, TOutput>;
        Action? restore = null;

        // On an eager tape step the network's own global-norm clip (default max norm 1.0) reduces the pre-clip norm:
        // to a host double on a CPU engine (free to read), on the device for a GPU engine (reading it waits for the
        // device, so only with MonitorGradNorm). Without a network clip, the optimizer's clip by norm (or Adam's
        // anomaly guard) reduces it; only when neither does is an extra reduction needed, and only with
        // MonitorGradNorm. A step taken by a fused compiled plan reports the norm the plan's own clip computed, which
        // stays on the device until read, so only with MonitorGradNorm.
        bool networkClips = network is not null
            && (_optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> stepOptimizer
                ? network.StepMaxGradNorm(stepOptimizer)
                : network.EffectiveMaxGradNormValue) > 0.0;
        if (monitorGradNorm && !networkClips && gradientOptimizer is not null && !gradientOptimizer.ComputeGradientNormEveryStep)
        {
            gradientOptimizer.ComputeGradientNormEveryStep = true;
            restore = () => gradientOptimizer.ComputeGradientNormEveryStep = false;
        }

        long lastClipCount = network?.GradientClipCount ?? 0L;
        long lastOptimizerStepCount = gradientOptimizer?.TapeStepCount ?? 0L;
        long lastPlanNormSteps = 0L;
        double? GradNorm()
        {
            // A fused compiled plan that clipped since the last report took the step: its norm is the step's.
            if (network is not null
                && Training.CompiledTapeTrainingStep<T>.TryReadPlanGradientNorm(network, ref lastPlanNormSteps, monitorGradNorm)
                    is double planNorm)
                return planNorm;

            if (network is not null)
            {
                long clipCount = network.GradientClipCount;
                if (clipCount != lastClipCount)
                {
                    lastClipCount = clipCount;
                    // The eager step this clip belonged to is now reported: advance the optimizer baseline too, else a
                    // later compiled step with no readable plan norm would report this step's optimizer norm as its own.
                    if (gradientOptimizer is not null) lastOptimizerStepCount = gradientOptimizer.TapeStepCount;
                    // The optimizer saw the network-clipped gradients, so its norm would not be the step's norm.
                    return network.TryGetLastGradientNorm(allowDeviceRead: monitorGradNorm);
                }
            }

            // Only when the optimizer's tape step ran since the last report: a fused compiled plan steps without it.
            if (gradientOptimizer is not null)
            {
                long stepCount = gradientOptimizer.TapeStepCount;
                if (stepCount != lastOptimizerStepCount)
                {
                    lastOptimizerStepCount = stepCount;
                    return gradientOptimizer.TryGetLastGradientNorm(allowDeviceRead: monitorGradNorm);
                }
            }

            return null;
        }

        long totalSteps = 0L;
        if (!distributed && rawLoader.SampleCount > 0 && rawLoader.BatchSize > 0)
        {
            long batchSize = rawLoader.BatchSize;
            long accumulation = Math.Max(1, gradientAccumulationSteps);
            long StepsForSamples(long samples) => CeilDivPositive(CeilDivPositive(samples, batchSize), accumulation);

            long stepsPerEpoch = StepsForSamples(rawLoader.SampleCount);
            int clampedStartEpoch = Math.Max(0, startEpoch);
            long baseStep = Math.Max(0L, startStep);
            if (epochs <= 0)
            {
                totalSteps = 0L;
            }
            else if (clampedStartEpoch >= epochs)
            {
                totalSteps = baseStep;
            }
            else
            {
                long leftInStartEpoch = Math.Max(0L, rawLoader.SampleCount - Math.Max(0L, samplesConsumedInStartEpoch));
                long stepsInStartEpoch = StepsForSamples(leftInStartEpoch);
                long laterFullEpochs = (long)epochs - 1L - clampedStartEpoch;
                long laterSteps = stepsPerEpoch > 0 && laterFullEpochs > long.MaxValue / stepsPerEpoch
                    ? long.MaxValue
                    : stepsPerEpoch * laterFullEpochs;
                long remainingEpochSteps = stepsInStartEpoch > long.MaxValue - laterSteps
                    ? long.MaxValue
                    : stepsInStartEpoch + laterSteps;
                totalSteps = baseStep > long.MaxValue - remainingEpochSteps
                    ? long.MaxValue
                    : baseStep + remainingEpochSteps;
            }
        }
        if (defaults.MaxSteps is long maxSteps && (totalSteps == 0L || maxSteps < totalSteps))
            totalSteps = maxSteps;

        var reporter = new TrainingMonitoring.StreamingStepMonitorReporter<T>(
            _trainingMonitor,
            monitorSessionId,
            defaults.MonitorEveryNSteps,
            defaults.TokensPerSample,
            defaults.MonitorResourceIntervalSeconds,
            GradNorm,
            startStep,
            totalSteps,
            extraIntervalMetricsSource);
        reporter.TakeResourceBaseline();
        return (reporter, restore);
    }

    /// <summary>The configured optimizer's current learning rate, or NaN when there is none to read.</summary>
    private double CurrentStreamingLearningRate()
    {
        if (_optimizer is IGradientBasedOptimizer<T, TInput, TOutput> gradientOptimizer)
            return gradientOptimizer.GetCurrentLearningRate();
        return _optimizer?.GetOptions().InitialLearningRate ?? double.NaN;
    }

    /// <summary>
    /// Creates a per-epoch / per-step STE QAT session for streaming training and streaming distillation
    /// when a quantizer with <see cref="Deployment.Optimization.Quantization.QuantizationConfiguration.UseQuantizationAwareTraining"/>
    /// is configured, or <c>null</c> otherwise.
    /// </summary>
    private StreamingQatSession? CreateStreamingQatSession(int totalEpochs)
    {
        if (_quantizer is null) return null;

        var config = _quantizer.Configuration;
        if (!config.UseQuantizationAwareTraining
            || config.Mode == QuantizationMode.None
            || config.Mode == QuantizationMode.Float32)
        {
            return null;
        }

        return new StreamingQatSession(config, Math.Max(1, totalEpochs));
    }

    /// <summary>
    /// Collects up to <see cref="Deployment.Optimization.Quantization.QuantizationConfiguration.NumCalibrationSamples"/>
    /// preprocessed inputs from a streaming batch for post-training quantization calibration.
    /// </summary>
    private void CollectStreamingCalibrationSamples(List<TInput>? buffer, TInput[] processedInputs)
    {
        if (buffer is null || _quantizer is null || processedInputs.Length == 0) return;

        int maxSamples = Math.Max(1, _quantizer.Configuration.NumCalibrationSamples);
        for (int i = 0; i < processedInputs.Length && buffer.Count < maxSamples; i++)
        {
            buffer.Add(processedInputs[i]);
        }
    }

    /// <summary>
    /// Applies the configured quantizer to the stream-trained (or stream-distilled) model, mirroring the
    /// in-memory <see cref="BuildSupervisedInternalAsync"/> pipeline.
    /// </summary>
    private (QuantizationInfo? Info, AiDotNet.Diagnostics.QuantizationRetentionReport? RetentionReport, IReadOnlyList<AiDotNet.Diagnostics.RooflineBenchmarkResult>? RooflineReport) ApplyStreamingPostTrainingQuantization(
        OptimizationResult<T, TInput, TOutput> optimizationResult,
        List<TInput>? calibrationSamples,
        bool skipPostTrainingQatSimulation)
    {
        if (_quantizer is null || optimizationResult.BestSolution is null)
        {
            return (null, null, null);
        }

        ValidateQuantizationConfiguration(optimizationResult.BestSolution, _quantizer);
        IEnumerable<TInput>? calibrationData = calibrationSamples is not null && calibrationSamples.Count > 0
            ? calibrationSamples
            : null;

        var (quantizedModel, quantizationInfo, retentionReport, rooflineReport) = ApplyQuantizationIfConfigured(
            optimizationResult.BestSolution,
            _quantizer,
            calibrationData,
            skipPostTrainingQatSimulation: skipPostTrainingQatSimulation);

        if (quantizedModel is not null && quantizationInfo is not null)
        {
            optimizationResult.BestSolution = quantizedModel;
            return (quantizationInfo, retentionReport, rooflineReport);
        }

        return (null, null, null);
    }

    /// <summary>
    /// Manages real per-epoch and per-step straight-through-estimator (STE) fake-quantization conditioning
    /// during streaming training and streaming distillation using existing <see cref="Deployment.Optimization.Quantization.Training.QATTrainingHook{T}"/>
    /// and <see cref="Deployment.Optimization.Quantization.Training.EfficientQATOptimizer{T}"/>.
    /// </summary>
    /// <summary>
    /// One streaming QAT update: the shadow weights, the fake-quantized parameters the update started from, and the
    /// conditioned slices (layer index, offset, length and state key) of the forward pass.
    /// </summary>
    internal sealed class StreamingQatStep
    {
        public StreamingQatStep(
            Vector<T> shadowWeights,
            Vector<T> fakeQuantizedWeights,
            IReadOnlyList<(int LayerIndex, int Offset, int Count, string Key)> slices)
        {
            ShadowWeights = shadowWeights;
            FakeQuantizedWeights = fakeQuantizedWeights;
            Slices = slices;
        }

        public Vector<T> ShadowWeights { get; }
        public Vector<T> FakeQuantizedWeights { get; }
        public IReadOnlyList<(int LayerIndex, int Offset, int Count, string Key)> Slices { get; }
    }

    internal sealed class StreamingQatSession
    {
        private readonly Deployment.Optimization.Quantization.QuantizationConfiguration _config;
        private readonly Deployment.Optimization.Quantization.Training.QATTrainingHook<T>? _qatHook;
        private readonly Deployment.Optimization.Quantization.Training.EfficientQATOptimizer<T>? _efficientQat;
        private readonly int _totalEpochs;

        public StreamingQatSession(Deployment.Optimization.Quantization.QuantizationConfiguration config, int totalEpochs)
        {
            _config = config;
            _totalEpochs = Math.Max(1, totalEpochs);
            if (config.EnableTwoStageScaleInvariantSte || config.QATMethod == QATMethod.EfficientQAT)
            {
                _efficientQat = new Deployment.Optimization.Quantization.Training.EfficientQATOptimizer<T>(config, _totalEpochs);
            }
            else
            {
                _qatHook = new Deployment.Optimization.Quantization.Training.QATTrainingHook<T>(config);
            }
        }

        public int AppliedStepCount { get; private set; }

        /// <summary>The version of the QAT checkpoint state; a checkpoint with any other version is refused.</summary>
        internal const int CheckpointStateVersion = 1;

        /// <summary>
        /// The session's quantization state between two updates (cached ranges, learned scales and LSQ+ offsets,
        /// observer statistics, block scales and frozen codes, the stage, the annealing factor and the step count), as a
        /// base64 string for checkpoint metadata.
        /// </summary>
        public string CaptureCheckpointState()
        {
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                writer.Write(CheckpointStateVersion);
                writer.Write(_efficientQat is not null);
                writer.Write(AppliedStepCount);
                if (_efficientQat is not null)
                {
                    _efficientQat.WriteCheckpointState(writer);
                }
                else
                {
                    _qatHook!.WriteCheckpointState(writer);
                }
            }

            return Convert.ToBase64String(stream.ToArray());
        }

        /// <summary>
        /// Replaces the session's quantization state with the state <see cref="CaptureCheckpointState"/> captured, so the
        /// resumed updates are the updates the uninterrupted run would have taken.
        /// </summary>
        public void RestoreCheckpointState(string state, string checkpointId)
        {
            byte[] bytes;
            try
            {
                bytes = Convert.FromBase64String(state);
            }
            catch (FormatException ex)
            {
                throw new InvalidOperationException($"Checkpoint '{checkpointId}' holds QAT state that is not valid base64.", ex);
            }

            using var stream = new MemoryStream(bytes, writable: false);
            using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8);
            try
            {
                int version = reader.ReadInt32();
                if (version != CheckpointStateVersion)
                {
                    throw new InvalidOperationException(
                        $"Checkpoint '{checkpointId}' holds QAT state version {version}; this build reads version {CheckpointStateVersion} only.");
                }

                bool savedEfficient = reader.ReadBoolean();
                if (savedEfficient != (_efficientQat is not null))
                {
                    throw new InvalidOperationException(
                        $"Checkpoint '{checkpointId}' was trained with {(savedEfficient ? "EfficientQAT or the two-stage STE" : "the standard QAT hook")}, " +
                        "but the configured quantizer uses the other method; resume with the configuration the run was started with.");
                }

                int appliedSteps = reader.ReadInt32();
                if (_efficientQat is not null)
                {
                    _efficientQat.ReadCheckpointState(reader);
                }
                else
                {
                    _qatHook!.ReadCheckpointState(reader);
                }

                if (stream.Position != stream.Length)
                {
                    throw new InvalidOperationException(
                        $"Checkpoint '{checkpointId}' holds QAT state with {stream.Length - stream.Position} unread trailing bytes.");
                }

                AppliedStepCount = appliedSteps;
            }
            catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException)
            {
                throw new InvalidOperationException($"Checkpoint '{checkpointId}' holds truncated or corrupt QAT state.", ex);
            }
        }

        private bool IsQuantizationEnabled =>
            _efficientQat is not null ? _efficientQat.QATHook.IsQuantizationEnabled :
            _qatHook is not null && _qatHook.IsQuantizationEnabled;

        public void OnEpochStart(int epoch)
        {
            if (_efficientQat is not null)
            {
                _efficientQat.OnEpochStart(epoch);
                if (_config.EnableTwoStageScaleInvariantSte && epoch >= _config.QATWarmupEpochs)
                {
                    int postWarmup = epoch - _config.QATWarmupEpochs;
                    int stageOneEpochs = Math.Max(1, (_totalEpochs - _config.QATWarmupEpochs) / 2);
                    _efficientQat.SetQatStage(postWarmup < stageOneEpochs ? 1 : 2);
                }
            }
            else if (_qatHook is not null)
            {
                _qatHook.OnEpochStart(epoch);
            }
        }

        /// <summary>
        /// Whether a run resumed at <paramref name="startEpoch"/>, after <paramref name="batchInEpoch"/> batches and
        /// <paramref name="samplesInEpoch"/> samples of it, had already taken quantized steps, so its quantization state
        /// (cached ranges, learned scales, frozen codes and counters) must come from the checkpoint. A resume inside the
        /// warmup, or at the start of the first quantized epoch, has no such state yet.
        /// </summary>
        public bool ResumesPastQuantizedSteps(int startEpoch, int batchInEpoch, long samplesInEpoch)
        {
            int firstQuantizedEpoch = Math.Max(0, _config.QATWarmupEpochs);
            return startEpoch > firstQuantizedEpoch
                || (startEpoch == firstQuantizedEpoch && (batchInEpoch > 0 || samplesInEpoch > 0));
        }

        /// <summary>
        /// Fake-quantizes the model's parameters for one optimizer update and returns the step's state, or <c>null</c>
        /// when quantization is not active yet.
        /// </summary>
        public StreamingQatStep? BeginStep(IFullModel<T, TInput, TOutput> model)
        {
            if (!IsQuantizationEnabled) return null;

            var paramModel = InterfaceGuard.Parameterizable(model);
            var shadowWeights = paramModel.GetParameters();
            if (shadowWeights.Length == 0) return null;

            var slices = new List<(int LayerIndex, int Offset, int Count, string Key)>();
            Vector<T> fakeQuantized;
            if (_efficientQat is not null)
            {
                fakeQuantized = ConditionPerLayer(
                    model,
                    shadowWeights,
                    _config,
                    _efficientQat.SetLayerBitWidth,
                    _efficientQat.ApplyBlockWiseQuantization,
                    slices);
            }
            else if (_qatHook is not null)
            {
                fakeQuantized = ConditionPerLayer(
                    model,
                    shadowWeights,
                    _config,
                    _qatHook.SetLayerBitWidth,
                    _qatHook.ApplyFakeQuantization,
                    slices);
            }
            else
            {
                return null;
            }

            paramModel.SetParameters(fakeQuantized);
            return new StreamingQatStep(shadowWeights, fakeQuantized, slices);
        }

        /// <summary>
        /// Leaves <paramref name="model"/> with the fake-quantized weights the next update's forward pass would use, or as
        /// it is while quantization is not active yet.
        /// </summary>
        internal void QuantizeWeights(IFullModel<T, TInput, TOutput> model) => _ = BeginStep(model);

        /// <summary>
        /// Runs one optimizer update on fake-quantized weights: <see cref="BeginStep"/>, the update, then
        /// <see cref="CommitStep"/> (also when the update throws).
        /// </summary>
        public TResult RunUpdate<TResult>(IFullModel<T, TInput, TOutput> model, Func<TResult> update)
        {
            var step = BeginStep(model);
            try
            {
                return update();
            }
            finally
            {
                CommitStep(model, step);
            }
        }

        /// <summary>
        /// Maps the update the optimizer applied to the fake-quantized parameters back onto the shadow weights: each
        /// conditioned slice through the straight-through estimator of the state its forward pass used (or, in Stage 1
        /// of the two-stage method, into its log-scale multipliers with the codes frozen), and every other parameter
        /// by its raw update.
        /// </summary>
        public void CommitStep(IFullModel<T, TInput, TOutput> model, StreamingQatStep? step)
        {
            if (step is null) return;

            var paramModel = InterfaceGuard.Parameterizable(model);
            var updated = Deployment.Optimization.Quantization.Strategies.TransformQuantizationHelper.ToDoubles(paramModel.GetParameters());
            var shadow = Deployment.Optimization.Quantization.Strategies.TransformQuantizationHelper.ToDoubles(step.ShadowWeights);
            var fakeQuantized = Deployment.Optimization.Quantization.Strategies.TransformQuantizationHelper.ToDoubles(step.FakeQuantizedWeights);

            double[] next;
            IReadOnlyList<(int LayerIndex, int Offset, int Count, string Key)> slices;
            if (updated.Length == shadow.Length)
            {
                bool changed = false;
                for (int i = 0; i < updated.Length && !changed; i++)
                {
                    changed = updated[i] != fakeQuantized[i];
                }

                if (!changed)
                {
                    paramModel.SetParameters(step.ShadowWeights);
                    return;
                }

                // Parameters outside the conditioned slices were not quantized: they take the raw update.
                next = new double[shadow.Length];
                for (int i = 0; i < next.Length; i++)
                {
                    next[i] = shadow[i] + (updated[i] - fakeQuantized[i]);
                }

                slices = step.Slices;
            }
            else
            {
                // The step changed the parameter layout (a lazily sized layer materialized on its first forward pass):
                // the model keeps its trained values, and each conditioned layer that still sits at the offset and
                // length it had takes its shadow weights back with the update mapped through the estimator.
                next = (double[])updated.Clone();
                slices = SlicesUnchangedIn(model, step.Slices);
            }

            for (int s = 0; s < slices.Count; s++)
            {
                var (_, offset, count, key) = slices[s];
                var delta = new double[count];
                var shadowSlice = new double[count];
                var quantizedSlice = new double[count];
                for (int i = 0; i < count; i++)
                {
                    delta[i] = updated[offset + i] - fakeQuantized[offset + i];
                    shadowSlice[i] = shadow[offset + i];
                    quantizedSlice[i] = fakeQuantized[offset + i];
                }

                if (_efficientQat is not null && _config.EnableTwoStageScaleInvariantSte && _efficientQat.CurrentQatStage == 1)
                {
                    // Stage 1 trains the log-scale multipliers with the codes frozen. The optimizer's update to the
                    // dequantized weights is -lr * (its gradient step), so the multipliers take that same step through
                    // the chain rule dL/dlogMult = sum(g * w_q): pass the negated update as the gradient at rate 1.
                    var negatedUpdate = new double[count];
                    for (int i = 0; i < count; i++) negatedUpdate[i] = -delta[i];
                    _efficientQat.UpdateLogScaleMultipliers(ToVector(negatedUpdate), key, learningRate: 1.0);
                    Array.Copy(shadowSlice, 0, next, offset, count);
                    continue;
                }

                var steDelta = Deployment.Optimization.Quantization.Strategies.TransformQuantizationHelper.ToDoubles(
                    ApplySteToDelta(ToVector(delta), ToVector(quantizedSlice), ToVector(shadowSlice), key));
                for (int i = 0; i < count; i++)
                {
                    next[offset + i] = shadowSlice[i] + steDelta[i];
                }
            }

            paramModel.SetParameters(ToVector(next));
            AppliedStepCount++;
        }

        private static Vector<T> ToVector(double[] values)
            => Deployment.Optimization.Quantization.Strategies.TransformQuantizationHelper.FromPadded<T>(values, values.Length);

        /// <summary>
        /// The conditioned slices whose layer still reports the offset and length it had when the step began.
        /// </summary>
        private static IReadOnlyList<(int LayerIndex, int Offset, int Count, string Key)> SlicesUnchangedIn(
            IFullModel<T, TInput, TOutput> model,
            IReadOnlyList<(int LayerIndex, int Offset, int Count, string Key)> slices)
        {
            if (model is not ILayeredModel<T> layered)
            {
                return Array.Empty<(int, int, int, string)>();
            }

            var infoByIndex = new Dictionary<int, LayerInfo<T>>();
            foreach (var info in layered.GetAllLayerInfo())
            {
                infoByIndex[info.Index] = info;
            }

            var unchanged = new List<(int LayerIndex, int Offset, int Count, string Key)>(slices.Count);
            foreach (var slice in slices)
            {
                if (slice.LayerIndex >= 0
                    && infoByIndex.TryGetValue(slice.LayerIndex, out var current)
                    && current.ParameterOffset == slice.Offset
                    && current.ParameterCount == slice.Count)
                {
                    unchanged.Add(slice);
                }
            }

            return unchanged;
        }

        private Vector<T> ApplySteToDelta(Vector<T> delta, Vector<T> fakeQuantizedWeights, Vector<T> shadowWeights, string key)
        {
            if (_qatHook is not null)
            {
                return _qatHook.StraightThroughEstimator(delta, fakeQuantizedWeights, shadowWeights, key);
            }

            if (_efficientQat is not null && _config.EnableTwoStageScaleInvariantSte)
            {
                // Stage 2: the trust-region bound of each block, from the block scales the forward pass used.
                return _efficientQat.ComputeQuantizationAwareGradient(delta, shadowWeights, key);
            }

            return delta;
        }
    }
}
