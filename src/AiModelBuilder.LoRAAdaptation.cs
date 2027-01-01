using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <content>
/// LoRA adaptation shared by the in-memory and the streaming supervised paths.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Reads the first sample of a streaming loader as the LoRA warm-up input: preprocessed the way training
    /// batches are, with a leading batch dimension of 1.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The loader yields no sample, or the preprocessing pipeline is not fitted, so the shape the layers will
    /// train on is not known.
    /// </exception>
    private async Task<TInput> PeekStreamingLoRAWarmupSampleAsync(
        IStreamingDataLoader<T, TInput, TOutput> loader,
        CancellationToken cancellationToken)
    {
        if (_preprocessingPipeline is { IsFitted: false })
        {
            throw new InvalidOperationException(
                $"{nameof(ConfigureLoRA)} has to size a LoRA target layer on a preprocessed sample, and the " +
                "preprocessing pipeline is not fitted.");
        }

        if (!loader.IsLoaded)
        {
            await loader.LoadAsync(cancellationToken).ConfigureAwait(false);
        }

        await foreach (var (peekInputs, _) in loader.GetBatchesAsync(shuffle: false, cancellationToken: cancellationToken).ConfigureAwait(false))
        {
            if (peekInputs.Length == 0)
            {
                continue;
            }

            TInput sample = _preprocessingPipeline is { IsFitted: true } fittedPipeline
                && fittedPipeline.Transform(peekInputs[0]) is TInput transformed
                    ? transformed
                    : peekInputs[0];
            return sample is Tensor<T> sampleTensor
                && TryStackTensorBatch(new[] { sampleTensor }, out var stacked)
                && stacked is TInput batched
                    ? batched
                    : sample;
        }

        throw new InvalidOperationException(
            $"{nameof(ConfigureLoRA)} needs one sample to size its target layers, and the streaming loader yielded none.");
    }

    /// <summary>
    /// Fits the configured feature and target pipelines for a LoRA warm-up exactly as the streaming loop's fit plan
    /// would: the same seed and batch size (shared across ranks), the same shuffled first batch, stacked when the
    /// samples stack. The configured instances are fitted, once; the loop then finds them fitted and trains on the
    /// same state the adapters were sized from. Returns the plan, which the loop records for checkpoint resume.
    /// </summary>
    /// <remarks>
    /// A run that resumes from a checkpoint fits on the checkpoint's saved plan, as the loop's resume would: rank 0 (or
    /// the only process) reads the saved fit seed and batch size here, ahead of the adapters, and the plan broadcast
    /// shares them with every rank.
    /// </remarks>
    private async Task<(int Seed, int BatchSize)> FitStreamingPipelinesForLoRAWarmupAsync(
        StreamingTrainingOptions<T, TInput, TOutput>? streamingOptions,
        IStreamingDataLoader<T, TInput, TOutput> rawLoader,
        Data.Loaders.DistributedStreamingDataLoader<T, TInput, TOutput>? distLoader,
        DistributedTraining.ICommunicationBackend<T>? distBackend,
        CancellationToken cancellationToken)
    {
        var (savedFitSeed, savedFitBatchSize) = streamingOptions?.ResumeFromLatestCheckpoint == true
            && (distBackend is not { WorldSize: > 1 } || distBackend.Rank == 0)
                ? ReadSavedStreamingFitPlan()
                : ((int?)null, (int?)null);

        if (!rawLoader.IsLoaded)
        {
            await rawLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
        }

        var (seed, batchSize) = ResolveStreamingPipelineFitPlan(
            streamingOptions, rawLoader, distLoader, distBackend, savedFitSeed, savedFitBatchSize);
        int savedBatchSize = rawLoader.BatchSize;
        if (batchSize > 0 && savedBatchSize != batchSize)
        {
            rawLoader.BatchSize = batchSize;
        }

        try
        {
            await foreach (var (inputs, outputs) in rawLoader.GetBatchesAsync(shuffle: true, seed: seed, cancellationToken: cancellationToken).ConfigureAwait(false))
            {
                if (inputs.Length == 0) continue;
                _preprocessingPipeline!.Fit(inputs[0] is Tensor<T> && inputs.Length > 1
                    && TryStackTensorBatch(inputs.Cast<Tensor<T>>().ToArray(), out var stacked)
                    && stacked is TInput typed
                        ? typed
                        : inputs[0]);
                if (_targetPipeline is { IsFitted: false } && outputs.Length > 0)
                {
                    _targetPipeline.Fit(outputs[0] is Tensor<T> && outputs.Length > 1
                        && TryStackTensorBatch(outputs.Cast<Tensor<T>>().ToArray(), out var stackedY)
                        && stackedY is TOutput typedY
                            ? typedY
                            : outputs[0]);
                }

                break;
            }
        }
        finally
        {
            if (rawLoader.BatchSize != savedBatchSize)
            {
                rawLoader.BatchSize = savedBatchSize;
            }
        }

        return (seed, batchSize);
    }

    /// <summary>
    /// The error a failed warm-up forward reports when the cause is that the warm-up sample - the input training will
    /// feed, after preprocessing - is not as wide as the flat input the network's architecture declares; null when the
    /// architecture declares no flat input width or the widths agree.
    /// </summary>
    /// <param name="neuralNet">The network being warmed up.</param>
    /// <param name="sampleShape">The warm-up sample's shape, with its leading batch dimension.</param>
    /// <param name="warmupError">The error the warm-up forward threw.</param>
    private static InvalidOperationException? DeclaredInputWidthMismatch(
        NeuralNetworks.NeuralNetworkBase<T> neuralNet,
        int[] sampleShape,
        Exception warmupError)
    {
        var architecture = neuralNet.Architecture;
        if (architecture is null
            || architecture.InputType != Enums.InputType.OneDimensional
            || architecture.InputSize <= 0
            || sampleShape.Length != 2
            || sampleShape[1] == architecture.InputSize)
        {
            return null;
        }

        int sampleWidth = sampleShape[1];
        return new InvalidOperationException(
            $"{neuralNet.GetType().Name} declares an input width of {architecture.InputSize} (the architecture's " +
            $"inputSize), but the samples it trains on are {sampleWidth} wide after preprocessing. Its layers would be " +
            $"sized for {architecture.InputSize} inputs, so no training batch would fit them. Declare inputSize: " +
            $"{sampleWidth} (the width the preprocessing pipeline outputs), or change the preprocessing so that it " +
            $"outputs {architecture.InputSize} columns.",
            warmupError);
    }

    /// <summary>
    /// The fit seed and batch size the latest checkpoint saved, read the way the streaming resume reads them; both are
    /// null when there is no checkpoint (a fresh run with resume enabled) or no checkpoint manager.
    /// </summary>
    private (int? FitSeed, int? FitBatchSize) ReadSavedStreamingFitPlan()
    {
        var latest = _checkpointManager?.LoadLatestCheckpoint();
        if (latest is null)
        {
            return (null, null);
        }

        var metadata = latest.Metadata;
        int savedBatchSize = checked((int)ReadStreamingCursor(metadata, StreamingBatchSizeKey, latest.CheckpointId));
        return (TryReadOptionalIntMetadata(metadata, StreamingFitSeedKey),
            TryReadOptionalIntMetadata(metadata, StreamingFitBatchSizeKey) ?? savedBatchSize);
    }

    /// <summary>
    /// Swaps the configured LoRA adapters into the network's layers before training, so that only the adapter
    /// weights train. Does nothing when <see cref="ConfigureLoRA"/> was not called or the model is not a neural
    /// network.
    /// </summary>
    /// <param name="warmupSampleFactory">
    /// Supplies one input with a leading batch dimension of 1. It is called only when a LoRA target layer cannot
    /// declare its shape from its constructor arguments and needs one forward pass to size itself.
    /// </param>
    /// <param name="sampleIsModelInput">
    /// True when the warm-up sample is what training will feed the model (preprocessed, if a pipeline is configured).
    /// Only then does a failed warm-up whose sample width disagrees with the declared input width fail the build; a
    /// raw sample in front of a width-changing pipeline is expected to disagree.
    /// </param>
    private async Task ApplyConfiguredLoRAAdaptersAsync(Func<Task<TInput>> warmupSampleFactory, bool sampleIsModelInput)
    {
        if (_loraConfiguration is null || _model is not NeuralNetworks.NeuralNetworkBase<T> neuralNetForLoRA)
        {
            return;
        }

        System.Diagnostics.Trace.TraceInformation("Applying LoRA adapters to neural network layers...");

        // AiDotNet#1370 shape oracle: pre-loop asks every layer to declare its
        // shape from constructor args alone (TryDeclareShape). Layers like
        // MultiHeadAttentionLayer (knows embeddingDim from ctor) and any
        // layer constructed with explicit shape (e.g. LayerNormalizationLayer
        // with the featureSize ctor) return true without needing input.
        // Lazy convs / inferred-shape layers still return false and trigger
        // the existing warmup forward as a fallback.
        // PR #1388 review C7iL5: TryDeclareShape() is a public virtual
        // extension point — a custom layer override can throw arbitrary
        // exceptions. Treat non-fatal failures as "shape not declared"
        // (falls back to the warmup forward below), but let cancellation
        // and OOM propagate so the host can still abort. Trace the
        // failure with the layer type + full exception so the operator
        // can diagnose silently-skipped declarations.
        static bool TryDeclareShapeSafely(NeuralNetworks.Layers.LayerBase<T> layer)
        {
            try
            {
                return layer.TryDeclareShape();
            }
            catch (Exception ex) when (
                ex is not OperationCanceledException
                && ex is not OutOfMemoryException
                && ex is not StackOverflowException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"TryDeclareShape failed for {layer.GetType().FullName} — " +
                    $"treating as 'needs warmup': {ex}");
                return false;
            }
        }

        // PR #1388 review C8mvN: only let LoRA-targeted layers drive the
        // warmup-skip decision. A non-target lazy layer (e.g. a lazy
        // ActivationLayer or DropoutLayer) won't be wrapped by ApplyLoRA
        // anyway — counting it as "needs warmup" forces the warmup
        // forward needlessly on mixed networks. Use the configuration's
        // own non-mutating eligibility predicate when available; for a
        // custom ILoRAConfiguration implementation that doesn't expose
        // one, fall back to "every LayerBase counts" (conservative —
        // may force an unnecessary warmup, but never skips one
        // incorrectly).
        var loraTargetProbe = _loraConfiguration as LoRA.DefaultLoRAConfiguration<T>;

        int declaredCount = 0;
        int needsWarmupCount = 0;
        for (int i = 0; i < neuralNetForLoRA.Layers.Count; i++)
        {
            var layer = neuralNetForLoRA.Layers[i];
            if (layer is not NeuralNetworks.Layers.LayerBase<T> declarable)
            {
                // Non-LayerBase<T> layers (rare, e.g. wrapper adapters from a
                // prior pass) bypass the oracle entirely — the ApplyLoRA call
                // handles its own shape probing.
                continue;
            }
            if (loraTargetProbe is not null && !loraTargetProbe.IsLoRATarget(declarable))
            {
                // Not a LoRA target — its shape doesn't gate the warmup-skip
                // decision. Skip without bumping either counter.
                continue;
            }
            if (TryDeclareShapeSafely(declarable))
                declaredCount++;
            else
                needsWarmupCount++;
        }

        // If every shape-aware layer declared successfully, skip the warmup
        // forward entirely — this is the win that beats PyTorch / HuggingFace
        // PEFT's construction-time shape requirement: we get the zero-warmup
        // behavior when shapes are known, AND still support lazy layers via
        // the warmup fallback below when needed.
        bool skipWarmup = needsWarmupCount == 0;
        if (skipWarmup)
        {
            System.Diagnostics.Trace.TraceInformation(
                $"LoRA warmup forward SKIPPED — all {declaredCount} shape-aware layer(s) " +
                "declared shape from constructor args (AiDotNet#1370 shape oracle).");
        }
        else
        {
            System.Diagnostics.Trace.TraceInformation(
                $"LoRA warmup forward required — {needsWarmupCount} layer(s) still need a forward " +
                $"pass to resolve shape ({declaredCount} declared from ctor).");

            // Warmup forward to materialise lazy-init layers that didn't
            // self-declare. LoRAAdapterBase.CreateLoRALayer needs the
            // layer's input/output dimensions at adapter-construction
            // time; lazy layers that fall through TryDeclareShape report
            // (0, …) until first Forward materialises the shape.
            // Without the warmup, LoRALayer's ctor would throw
            // ArgumentOutOfRangeException("Output size must be positive").
            // Best-effort: if the warmup throws (e.g. the user wired a
            // forward path that requires training mode), the ApplyLoRA-side
            // IsShapeResolved guard silently skips still-unresolved layers
            // so the wrap loop succeeds on the materialised ones.
            // Discovered by AiDotNet#1345 Bucket10 ConfigureLoRA test.
            // Fetched outside the best-effort block below: a caller that cannot supply a sample must fail the
            // build, not be logged and skipped like a warm-up forward that threw.
            TInput warmupProbe = await warmupSampleFactory().ConfigureAwait(false);
            try
            {
                bool prevTrainingMode = neuralNetForLoRA.IsTrainingMode;
                neuralNetForLoRA.SetTrainingMode(false);
                try
                {
                    // One sample is enough to resolve lazy-layer shapes;
                    // a full-dataset forward would do O(N) work and
                    // allocate a full pass of activation tensors just to
                    // shape-resolve. Carve off a 1-row probe.
                    var warmupResult = _model.Predict(warmupProbe);
                    System.GC.KeepAlive(warmupResult);
                }
                finally
                {
                    neuralNetForLoRA.SetTrainingMode(prevTrainingMode);
                }
            }
            catch (OperationCanceledException)
            {
                // Cancellation propagates — caller wants out, not a swallowed warmup.
                throw;
            }
            catch (OutOfMemoryException)
            {
                // Critical: don't mask. The host may need to abort.
                // StackOverflowException is intentionally NOT listed —
                // modern .NET terminates the process on SOE rather than
                // letting it propagate, so a catch clause for it is
                // unreachable (review #1368 C7mpq).
                throw;
            }
            catch (Exception ex) when (
                sampleIsModelInput
                && warmupProbe is Tensor<T> probeTensor
                && DeclaredInputWidthMismatch(neuralNetForLoRA, probeTensor._shape, ex) is { } widthMismatch)
            {
                // The probe is the input training will feed, so a width the architecture does not declare is a
                // misconfiguration, not warm-up variance: the target layers would be sized (and wrapped) for the
                // declared width and the first training batch would fail inside an adapter.
                throw widthMismatch;
            }
            catch (Exception ex)
            {
                // Best-effort warmup: documented forward-mode requirements
                // (e.g. layers that need IsTrainingMode=true) can throw here.
                // The ApplyLoRA-side IsShapeResolved guard silently skips
                // still-unresolved layers so the wrap loop succeeds on
                // materialized ones (review #1368 C6WOG: narrowed to let
                // OperationCanceledException + OutOfMemoryException +
                // StackOverflowException propagate; everything else is
                // genuine warmup variance and stays as a Trace warning).
                // Include ex.ToString() so the trace carries the full
                // stack trace + inner exceptions, not just the top-frame
                // message. Trace.TraceWarning is the only signal an
                // operator has when the warmup fails silently (this PR's
                // review C88M6: ex.Message dropped the origin frame and
                // any chained inner exception, leaving a downstream
                // skipped-lazy-layer mystery if the warmup actually
                // failed inside an unrelated subsystem).
                System.Diagnostics.Trace.TraceWarning(
                    $"LoRA warmup forward failed (proceeding — layers that materialised get wrapped; " +
                    $"lazy ones skipped via IsShapeResolved guard): {ex}");

                // A target layer whose shape is still unknown would be left without its adapter: that is another model
                // than the one configured.
                if (neuralNetForLoRA.Layers.OfType<NeuralNetworks.Layers.LayerBase<T>>().Any(layer =>
                        loraTargetProbe is not null && loraTargetProbe.IsLoRATarget(layer) && !TryDeclareShapeSafely(layer)))
                {
                    throw;
                }
            }
        }

        // Before anything is frozen or wrapped, so that a refused configuration leaves the model as it was.
        if (loraTargetProbe?.TargetModules is { } targetModules
            && !neuralNetForLoRA.Layers.Any(layer => LoRA.LoRAAdapterSlots.In(layer).Any(slot => targetModules.Contains(slot.Module))
                && (layer is not NeuralNetworks.Layers.LayerBase<T> known || TryDeclareShapeSafely(known))))
        {
            throw new InvalidOperationException(
                $"{nameof(ConfigureLoRA)} found none of the target modules ({string.Join(", ", targetModules)}) in " +
                $"{neuralNetForLoRA.GetType().Name}, so nothing would be trained.");
        }

        if (loraTargetProbe is not null)
            foreach (var layer in neuralNetForLoRA.Layers) loraTargetProbe.RequireSameDropout(layer);

        int adaptedCount = 0;
        int skippedLazyCount = 0;
        // A configuration refused after it froze or adapted some layers leaves the model as the caller passed it in.
        var layersBefore = neuralNetForLoRA.Layers.ToList();
        var stateBefore = new LoRA.LoRAAdapterSlots.Snapshot<T>(layersBefore);
        try
        {
            neuralNetForLoRA.WithAdapterSeeds(generation: 0, () =>
            {
                for (int i = 0; i < neuralNetForLoRA.Layers.Count; i++)
                {
                    var originalLayer = neuralNetForLoRA.Layers[i];

                    // AiDotNet#1370: gate on TryDeclareShape() rather than IsShapeResolved.
                    // Layers like MHA that allocate weights from ctor-known dims return true
                    // from TryDeclareShape even when InputShape still has a -1 seq placeholder
                    // — LoRA wraps weight matrices, the seq placeholder doesn't matter.
                    //
                    // PR #1388 follow-up review C9PtZ: only probe TryDeclareShape on
                    // layers that ApplyLoRA would actually wrap. A non-target lazy
                    // layer (e.g. a lazy ActivationLayer or DropoutLayer) would get
                    // its TryDeclareShape called, potentially allocating weights or
                    // emitting a Trace warning, only for ApplyLoRA below to return
                    // it unchanged. Gate on the same IsLoRATarget predicate the
                    // pre-scan loop uses so the side effects of TryDeclareShape
                    // only run for actual adaptation candidates.
                    if (originalLayer is NeuralNetworks.Layers.LayerBase<T> lazyCheck
                        && (loraTargetProbe is null || loraTargetProbe.IsLoRATarget(lazyCheck))
                        && !TryDeclareShapeSafely(lazyCheck))
                    {
                        skippedLazyCount++;
                        continue;
                    }

                    var adaptedLayer = _loraConfiguration.ApplyLoRA(originalLayer);

                    // If the layer was adapted (wrapped with LoRA), update the list
                    if (!ReferenceEquals(originalLayer, adaptedLayer))
                    {
                        neuralNetForLoRA.Layers[i] = adaptedLayer;
                        adaptedCount++;
                    }
                    else if (LoRA.LoRAAdapterSlots.In(adaptedLayer).Any(slot => slot.Get() is ILoRAAdapter<T>
                        && (loraTargetProbe?.TargetModules is not { } wanted || wanted.Contains(slot.Module))))
                    {
                        // A decoder block is adapted in place, one projection at a time. An adapter from an earlier
                        // configuration counts only where this one asks for it.
                        adaptedCount++;
                    }
                }
            });
        }
        catch
        {
            for (int i = 0; i < layersBefore.Count && i < neuralNetForLoRA.Layers.Count; i++)
                neuralNetForLoRA.Layers[i] = layersBefore[i];
            stateBefore.Restore();
            throw;
        }

        if (skippedLazyCount > 0)
        {
            _trainingNotices.Add($"LoRA skipped {skippedLazyCount} layer(s) whose shape is not known before training.");
        }
        System.Diagnostics.Trace.TraceInformation($"LoRA applied to {adaptedCount} layers (rank={_loraConfiguration.Rank}, alpha={_loraConfiguration.Alpha})");
    }
}
