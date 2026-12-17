using System.Collections.Concurrent;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.Inference.PagedAttention;
using AiDotNet.Inference.SpeculativeDecoding;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;

namespace AiDotNet.Serving.ContinuousBatching;

/// <summary>
/// Manages continuous batching for efficient LLM inference serving.
/// </summary>
/// <remarks>
/// <para>
/// Continuous batching allows dynamic addition and removal of sequences from batches
/// at each iteration, maximizing GPU utilization and throughput. Unlike static batching
/// which waits for all sequences to complete, continuous batching can start new requests
/// as soon as others finish.
/// </para>
/// <para><b>For Beginners:</b> Continuous batching is like a well-run restaurant kitchen.
///
/// Traditional batching: Wait for full table, take all orders, prepare all at once, serve all together.
/// Continuous batching: Take orders continuously, cook as capacity allows, serve when ready.
///
/// Benefits:
/// - 2-3x higher throughput (always using full capacity)
/// - Lower latency for short requests (don't wait for long ones)
/// - Better resource utilization
///
/// The batcher coordinates:
/// 1. Receiving new generation requests
/// 2. Scheduling which sequences to process each iteration
/// 3. Running forward passes with the current batch
/// 4. Managing KV-cache for each sequence
/// 5. Detecting completed sequences and returning results
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for tensor computations.</typeparam>
internal class ContinuousBatcher<T> : IDisposable
{
    private readonly ContinuousBatcherConfig _config;
    private readonly BatchScheduler<T> _scheduler;
    private readonly KVCache<T>? _kvCache;
    private readonly Func<Tensor<T>, Tensor<T>>? _model;
    private readonly IDraftModel<T>? _draftModelOverride;

    // Paged incremental-decode path (preferred). When set, each sequence gets an isolated cache sequence in
    // the SHARED PagedKVCache and is decoded incrementally via the model's ForwardWithContext — O(1) per step
    // with real KV caching — instead of the stateless full-context recompute above. Falls back to _model when
    // a model cannot build the paged path.
    private readonly NeuralNetworkBase<T>? _incrementalModel;

    // True when the incremental model has multi-LoRA adapter layers, so per-request adapter selection is
    // possible. When it is, sequences requesting an adapter decode per-sequence (the shared base model's
    // active adapter is a mutable, global-to-the-model setting) rather than co-batching.
    private readonly bool _hasMultiLoRA;
    private readonly PagedKVCache<T>? _pagedCache;
    // RadixAttention prompt-prefix sharing over the shared paged cache (built with the paged path). New
    // prompts fork the longest registered strict prefix copy-on-write and forward only the suffix.
    private readonly RadixPrefixCache<T>? _prefixCache;
    // Number of tokens whose KV is already cached for each active sequence (the next ForwardWithContext
    // position), keyed by SequenceState.SequenceId.
    private readonly ConcurrentDictionary<long, int> _pagedPositions = new();

    // Per-sequence RNG so sampling is reproducible per request and concurrent sequences don't share RNG
    // state (the shared ThreadSafeRandom made batched sampling non-deterministic).
    private readonly ConcurrentDictionary<long, Random> _sequenceRngs = new();

    // Draft-model-free PROMPT-LOOKUP speculation accounting for the paged path (n-gram match against the
    // running token stream; exact for greedy decode). Kept separate from the SpeculativeDecoder<T> path.
    private long _pagedDraftedTokens;
    private long _pagedAcceptedTokens;

    private bool UsePagedPath => _incrementalModel is not null && _pagedCache is not null;

    private SpeculativeDecoder<T>? _speculativeDecoder;
    private readonly object _speculativeLock = new();
    private volatile bool _speculationDisabledDueToFailure;
    private long _speculationDisabledUntilIteration;

    internal bool LastStepUsedSpeculation { get; private set; }
    internal int LastStepSpeculationTokens { get; private set; }
    internal string LastStepSpeculationReason { get; private set; } = string.Empty;

    // Number of leading prompt tokens whose KV was reused from a registered RadixAttention prefix on the
    // most recent paged prefill (0 => no prefix reused). Exposed for prefix-sharing tests/telemetry.
    internal int LastPrefillReusedPrefixTokens { get; private set; }

    // Number of sequences served together in the most recent batched paged decode step (1 or 0 => no
    // batched decode ran this step). Exposed for continuous-batching tests/telemetry.
    internal int LastBatchedDecodeCount { get; private set; }

    // Number of prefill chunk-forwards performed for the most recently started paged prefill. With
    // MaxPrefillChunkTokens <= 0 a prompt is prefilled in a single forward (count 1); with chunking a long
    // prompt spans multiple forwards (count > 1). Exposed for chunked-prefill tests/telemetry.
    internal int LastPrefillChunkCount { get; private set; }

    /// <summary>
    /// Fraction of drafted tokens accepted by the target model, or null when speculative
    /// decoding has not run for this batcher. Exposed for serving-layer telemetry. Covers both the
    /// draft-model path (<see cref="SpeculativeDecoder{T}"/>) and the paged prompt-lookup path.
    /// </summary>
    internal double? SpeculationAcceptanceRate
    {
        get
        {
            if (_pagedDraftedTokens > 0)
            {
                return (double)_pagedAcceptedTokens / _pagedDraftedTokens;
            }
            return _speculativeDecoder?.AcceptanceRate;
        }
    }

    private readonly ConcurrentDictionary<long, TaskCompletionSource<GenerationResult<T>>> _pendingResults;
    private readonly ConcurrentQueue<SequenceState<T>> _incomingRequests;

    // Signals the background run loop that a new request has arrived, so it wakes IMMEDIATELY instead of
    // waiting out its idle poll interval — the difference between ~IdleSleepMs and ~0 first-token latency
    // for a request that arrives while the loop is idle.
    private readonly SemaphoreSlim _workAvailable = new(0);

    private CancellationTokenSource? _cts;
    private Task? _runLoopTask;
    private bool _isRunning;
    private bool _disposed;
    // Serializes request submission against Dispose: a request is either fully enqueued before disposal or
    // rejected with ObjectDisposedException — it can never be inserted into the queues after the run loop
    // and signal have been torn down (which would return a task that never completes).
    private readonly object _lifecycleLock = new();

    // Statistics
    private long _totalTokensGenerated;
    private long _totalRequestsProcessed;
    private long _totalIterations;
    private DateTime _startTime;

    /// <summary>
    /// Gets whether the batcher is currently running.
    /// </summary>
    public bool IsRunning => _isRunning;

    /// <summary>
    /// Gets the number of pending requests.
    /// </summary>
    public int PendingRequestCount => _pendingResults.Count;

    /// <summary>
    /// Gets the batcher configuration.
    /// </summary>
    public ContinuousBatcherConfig Config => _config;

    /// <summary>
    /// Event raised when a sequence completes generation.
    /// </summary>
    public event EventHandler<SequenceCompletedEventArgs<T>>? SequenceCompleted;

    /// <summary>
    /// Event raised when a token is generated (for streaming).
    /// </summary>
    public event EventHandler<TokenGeneratedEventArgs<T>>? TokenGenerated;

    /// <summary>
    /// Creates a new continuous batcher with the specified configuration.
    /// </summary>
    /// <param name="config">Batcher configuration.</param>
    /// <param name="model">Model forward function (input tokens -> logits).</param>
    /// <param name="kvCache">Optional KV-cache for efficient inference.</param>
    public ContinuousBatcher(
        ContinuousBatcherConfig config,
        Func<Tensor<T>, Tensor<T>>? model = null,
        KVCache<T>? kvCache = null,
        IDraftModel<T>? draftModel = null)
    {
        Guard.NotNull(config);
        _config = config;
        _model = model;
        _kvCache = kvCache;
        _draftModelOverride = draftModel;

        _scheduler = new BatchScheduler<T>(config.SchedulerConfig);
        _pendingResults = new ConcurrentDictionary<long, TaskCompletionSource<GenerationResult<T>>>();
        _incomingRequests = new ConcurrentQueue<SequenceState<T>>();
    }

    /// <summary>
    /// Creates a continuous batcher that decodes each sequence incrementally against a SHARED
    /// <see cref="PagedKVCache{T}"/> (paged KV, O(1) per step) using the model's
    /// <see cref="NeuralNetworkBase{T}.PredictWithContext"/>. This is the fast path — concurrent sequences
    /// share one optimized model and one paged cache, isolated by sequence id. Use this whenever the model
    /// supports the paged incremental path; otherwise use the stateless <see cref="Func{T,TResult}"/> ctor.
    /// </summary>
    /// <param name="config">Batcher configuration.</param>
    /// <param name="incrementalModel">The optimized, context-aware model (writes/reads KV per sequence id).</param>
    /// <param name="pagedCache">The shared paged KV cache backing all sequences.</param>
    /// <param name="draftModel">Optional draft model for speculative decoding.</param>
    public ContinuousBatcher(
        ContinuousBatcherConfig config,
        NeuralNetworkBase<T> incrementalModel,
        PagedKVCache<T> pagedCache,
        IDraftModel<T>? draftModel = null)
    {
        Guard.NotNull(config);
        Guard.NotNull(incrementalModel);
        Guard.NotNull(pagedCache);
        _config = config;
        _incrementalModel = incrementalModel;
        _hasMultiLoRA = AiDotNet.LoRA.LoRAAdapterSelection.HasMultiLoRAAdapters(incrementalModel);
        _pagedCache = pagedCache;
        _prefixCache = new RadixPrefixCache<T>(pagedCache);
        _draftModelOverride = draftModel;

        _scheduler = new BatchScheduler<T>(config.SchedulerConfig);
        _pendingResults = new ConcurrentDictionary<long, TaskCompletionSource<GenerationResult<T>>>();
        _incomingRequests = new ConcurrentQueue<SequenceState<T>>();
    }

    /// <summary>
    /// Creates a new continuous batcher with default configuration.
    /// </summary>
    public ContinuousBatcher()
        : this(new ContinuousBatcherConfig())
    {
    }

    /// <summary>
    /// Submits a generation request and returns a task that completes when generation is done.
    /// </summary>
    /// <param name="request">The generation request.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Task that completes with the generation result.</returns>
    public Task<GenerationResult<T>> GenerateAsync(
        GenerationRequest<T> request,
        CancellationToken cancellationToken = default)
    {
        if (request == null)
            throw new ArgumentNullException(nameof(request));

        // Rejected here, before the request can join a batch, so an invalid value fails only this caller.
        float repetitionPenalty = request.RepetitionPenalty;
        if (!(repetitionPenalty > 0f) || float.IsInfinity(repetitionPenalty))
        {
            throw new ArgumentOutOfRangeException(nameof(request), repetitionPenalty,
                "GenerationRequest.RepetitionPenalty must be a positive, finite number.");
        }

        var sequence = new SequenceState<T>(request);
        var tcs = new TaskCompletionSource<GenerationResult<T>>(TaskCreationOptions.RunContinuationsAsynchronously);

        // Register cancellation
        cancellationToken.Register(() =>
        {
            if (_pendingResults.TryRemove(sequence.SequenceId, out _))
            {
                _scheduler.CancelSequence(sequence.SequenceId);
                tcs.TrySetCanceled(cancellationToken);
            }
        });

        // Enqueue + signal under the lifecycle lock so a concurrent Dispose cannot tear down the run loop
        // and signal between our disposal check and the enqueue (which would leave this task never
        // completing). If disposal already happened, reject the request instead of accepting orphaned work.
        lock (_lifecycleLock)
        {
            if (_disposed)
            {
                throw new System.ObjectDisposedException(nameof(ContinuousBatcher<T>),
                    "Cannot submit generation requests after the batcher has been disposed.");
            }
            _pendingResults[sequence.SequenceId] = tcs;
            _incomingRequests.Enqueue(sequence);
            // Wake the run loop now if it is idle-waiting (see _workAvailable). Safe to over-signal: extra
            // permits just cause a spurious no-op Step before the loop settles back to waiting.
            try { _workAvailable.Release(); } catch (System.ObjectDisposedException) { }
        }

        // If running, the run loop will pick this up
        // If not running, start in synchronous mode
        if (!_isRunning && _config.AutoStart)
        {
            Start();
        }

        return tcs.Task;
    }

    /// <summary>
    /// Starts the continuous batching loop.
    /// </summary>
    public void Start()
    {
        if (_isRunning) return;

        _isRunning = true;
        _startTime = DateTime.UtcNow;
        _cts = new CancellationTokenSource();
        _runLoopTask = Task.Run(() => RunLoop(_cts.Token));
    }

    /// <summary>
    /// Stops the continuous batching loop.
    /// </summary>
    public async Task StopAsync()
    {
        if (!_isRunning) return;

        _isRunning = false;
        _cts?.Cancel();

        if (_runLoopTask != null)
        {
            try
            {
                await _runLoopTask.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Expected
            }
        }

        _cts?.Dispose();
        _cts = null;
    }

    /// <summary>
    /// Runs a single iteration of the batching loop (for manual control).
    /// </summary>
    /// <returns>Number of tokens generated in this iteration.</returns>
    public int Step()
    {
        // Process incoming requests
        while (_incomingRequests.TryDequeue(out var sequence))
        {
            _scheduler.AddSequence(sequence);
        }

        // Get next batch
        var batch = _scheduler.ScheduleNextBatch();
        if (batch.Count == 0)
            return 0;

        // Serialize the model forwards below against other models served concurrently in this process: on a
        // shared GPU engine their forwards would race on its process-global scratch/plans (no-op on CPU, and
        // uncontended for a single served model since one loop drives it). Scheduling above stays unserialized.
        using var _gpuGate = AiDotNet.Serving.ServingGpuGate.Enter();

        bool useSpeculation = ShouldUseSpeculativeDecoding(batch, out var speculationReason);
        LastStepUsedSpeculation = useSpeculation;
        LastStepSpeculationTokens = 0;
        LastStepSpeculationReason = speculationReason;

        _totalIterations++;
        int tokensGenerated = 0;

        // Partition the batch: sequences still needing prefill vs. those already decoding.
        // decodeSequences is captured BEFORE prefill flips PrefillComplete, so a sequence
        // prefilled this iteration emits exactly its prefill token now and only starts
        // decoding on subsequent iterations. This honors MaxNewTokens exactly (a fresh
        // sequence no longer both prefills and decodes within the same step).
        var prefillSequences = batch.Where(s => !s.PrefillComplete).ToList();
        var decodeSequences = batch.Where(s => s.PrefillComplete).ToList();

        // Run prefill for new sequences and account for the first generated token. On the paged path with
        // more than one new (non-empty) sequence, prefill them ALL in ONE right-padded batched forward
        // (Phase 2); fall back to per-sequence prefill otherwise or if the batched attempt can't allocate.
        // Batched prefill pads prompts to a common length; a sequence-collapsing model (Flatten head,
        // SupportsBatchedPrefill=false) would see the padded width and diverge from a single-prompt
        // forward, so only batch prefill for models that accept a multi-token forward.
        bool batchedPrefillDone = false;
        if (UsePagedPath && _config.SupportsBatchedPrefill && _config.MaxPrefillChunkTokens <= 0 && prefillSequences.Count > 1)
        {
            var batchedPrefill = RunBatchedPagedPrefill(prefillSequences);
            if (batchedPrefill is not null)
            {
                foreach (var (seq, token) in batchedPrefill)
                {
                    tokensGenerated += AccountForToken(seq, token, useSpeculation);
                }
                batchedPrefillDone = true;
            }
        }
        if (!batchedPrefillDone)
        {
            foreach (var seq in prefillSequences)
            {
                int? firstToken;
                try
                {
                    firstToken = RunPrefill(seq);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    // A prefill forward that throws (e.g. the paged cache failing to allocate a block's storage)
                    // must not leave the sequence stuck Prefilling with a half-built cache slot: AllocateSequence
                    // would reject the retry's id and the request would never complete. Fail it (which frees its
                    // cache blocks) so the caller gets an error result instead of a hung request.
                    FailSequenceWithError(seq, $"Prefill failed: {ex.Message}");
                    continue;
                }
                if (firstToken.HasValue)
                {
                    tokensGenerated += AccountForToken(seq, firstToken.Value, useSpeculation);
                }
            }
        }

        // Run a decode step for sequences that were already generating in prior iterations. When the paged
        // path is active, speculation is off, and more than one sequence is decoding, serve them ALL in ONE
        // batched forward (true continuous batching) instead of one forward per sequence — the Phase 2
        // throughput win. Otherwise decode per sequence (speculation, single-sequence, or stateless path).
        var generating = decodeSequences.Where(s => s.Status == SequenceStatus.Generating).ToList();
        if (UsePagedPath && generating.Count > 1)
        {
            // One batched forward serves the whole decode batch: plain batched decode when speculation is
            // off, and batched speculative verify (grouped by draft length) when it is on.
            foreach (var (seq, tokens) in RunPagedDecodeBatch(generating, useSpeculation))
            {
                foreach (var token in tokens)
                {
                    tokensGenerated += AccountForToken(seq, token, useSpeculation);
                    if (seq.Status == SequenceStatus.Completed) break;
                }
            }
        }
        else
        {
            foreach (var seq in decodeSequences)
            {
                if (seq.Status != SequenceStatus.Generating)
                    continue;

                var newTokens = useSpeculation ? RunDecodeStepSpeculative(seq) : RunDecodeStep(seq);
                foreach (var newToken in newTokens)
                {
                    tokensGenerated += AccountForToken(seq, newToken, useSpeculation);

                    // Stop processing further tokens once the sequence has completed.
                    if (seq.Status == SequenceStatus.Completed)
                        break;
                }
            }
        }

        return tokensGenerated;
    }

    /// <summary>
    /// Records a generated token: updates statistics, raises the streaming notification and
    /// per-token callback, and completes the sequence when a stop condition is reached.
    /// The token must already be appended to the sequence by the prefill/decode step that
    /// produced it.
    /// </summary>
    /// <returns>The number of tokens accounted for (always 1).</returns>
    private int AccountForToken(SequenceState<T> sequence, int tokenId, bool useSpeculation)
    {
        _totalTokensGenerated++;
        if (useSpeculation)
            LastStepSpeculationTokens++;

        // Fire token-generated event (for streaming consumers).
        TokenGenerated?.Invoke(this, new TokenGeneratedEventArgs<T>
        {
            Sequence = sequence,
            TokenId = tokenId
        });

        // Invoke the per-token callback if one was provided.
        sequence.Request.OnTokenGenerated?.Invoke(tokenId);

        // A structured-output request stops when its constraint becomes TERMINAL — the grammar is exhausted
        // and no valid non-EOS continuation remains (e.g. a fixed literal fully emitted). It deliberately
        // does NOT stop the instant the constraint is merely accepting: an extendable match (\d+, or a
        // complete value that could still take insignificant whitespace) still has valid continuations, so
        // stopping there would truncate output to its shortest valid prefix. Such matches end instead when
        // the model emits EOS, which the constraint's mask permits in accepting states (handled below).
        if (sequence.Status != SequenceStatus.Completed && sequence.Request.Constraint is { IsTerminal: true })
        {
            sequence.FinishReason ??= StopReason.StopToken;
            CompleteSequence(sequence);
            return 1;
        }

        // Check for completion after the appended token. EOS is per-request (a shared batcher serves
        // requests with different stop tokens), falling back to the batcher default.
        if (sequence.Status != SequenceStatus.Completed &&
            sequence.ShouldStop(sequence.Request.EosTokenId ?? _config.EosTokenId, sequence.Request.StopTokenIds))
        {
            CompleteSequence(sequence);
        }

        return 1;
    }

    /// <summary>
    /// Gets current batcher statistics.
    /// </summary>
    public BatcherStatistics GetStatistics()
    {
        var schedulerStats = _scheduler.GetStatistics();
        var runtime = DateTime.UtcNow - _startTime;

        return new BatcherStatistics
        {
            TotalTokensGenerated = _totalTokensGenerated,
            TotalRequestsProcessed = _totalRequestsProcessed,
            TotalIterations = _totalIterations,
            TokensPerSecond = runtime.TotalSeconds > 0
                ? _totalTokensGenerated / runtime.TotalSeconds
                : 0,
            RequestsPerSecond = runtime.TotalSeconds > 0
                ? _totalRequestsProcessed / runtime.TotalSeconds
                : 0,
            AverageBatchSize = _totalIterations > 0
                ? (double)_totalTokensGenerated / _totalIterations
                : 0,
            WaitingRequests = schedulerStats.WaitingSequences,
            RunningRequests = schedulerStats.RunningSequences,
            MemoryUtilization = schedulerStats.MemoryUtilization,
            RuntimeSeconds = runtime.TotalSeconds
        };
    }

    private async Task RunLoop(CancellationToken cancellationToken)
    {
        while (!cancellationToken.IsCancellationRequested)
        {
            try
            {
                int tokensGenerated = Step();

                // Nothing to do: block until a new request signals _workAvailable (immediate wake) or the
                // idle interval elapses (fallback re-check). This avoids busy-polling AND the up-to-
                // IdleSleepMs first-token latency a plain Task.Delay would add for a request that arrives
                // right after the loop goes idle.
                if (tokensGenerated == 0 && _scheduler.WaitingCount == 0 && _scheduler.RunningCount == 0
                    && _incomingRequests.IsEmpty)
                {
                    await _workAvailable.WaitAsync(_config.IdleSleepMs, cancellationToken).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (Exception ex)
            {
                // Log error and continue
                System.Diagnostics.Debug.WriteLine($"ContinuousBatcher error: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Processes the full prompt in a single forward pass and emits the first generated token.
    /// The token (if any) is appended to the sequence and returned so the caller can run the
    /// shared per-token accounting; returns null when there is no model or no prompt tokens.
    /// </summary>
    private int? RunPrefill(SequenceState<T> sequence)
    {
        sequence.Status = SequenceStatus.Prefilling;
        sequence.GenerationStartedAt ??= DateTime.UtcNow;

        int? firstToken = null;
        bool complete = true;
        if (UsePagedPath && sequence.TokenIds.Count > 0)
        {
            firstToken = RunPagedPrefill(sequence);
            // Chunked prefill: complete only once the cursor has consumed the whole prompt. A partial
            // chunk (or an allocation retry) leaves the sequence Prefilling for the next step.
            complete = sequence.PrefillCursor >= sequence.PromptLength;
        }
        else if (_model != null && sequence.TokenIds.Count > 0)
        {
            // Stateless full-context prefill (fallback for models without the paged incremental path).
            var inputTokens = CreateInputTensor(sequence.TokenIds);
            var logits = _model(inputTokens);
            int nextToken;
            try
            {
                nextToken = SampleFromLogits(logits, sequence);
            }
            catch (StructuredOutput.StructuredOutputConstraintException ex)
            {
                FailSequenceWithError(sequence, ex.Message);
                return null;
            }
            sequence.AppendToken(nextToken);
            firstToken = nextToken;
        }

        if (complete)
        {
            sequence.PrefillComplete = true;
            sequence.Status = SequenceStatus.Generating;
        }
        return firstToken;
    }

    // Paged prefill (chunk-aware): write the next CHUNK of the prompt's KV into this sequence's paged cache,
    // advancing PrefillCursor. When the cursor reaches the prompt end the prompt is fully cached, so the
    // first token is sampled and returned; otherwise null is returned and the sequence stays Prefilling for
    // its next chunk (interleaving a long prefill with ongoing decode). Chunking (MaxPrefillChunkTokens>0)
    // applies to the batched-prefill path; sequence-collapsing models prefill per-token in one step.
    private int? RunPagedPrefill(SequenceState<T> sequence)
    {
        if (_pagedCache is not { } cache || _incrementalModel is not { } model) return null;

        long seqId = sequence.SequenceId;
        var prompt = sequence.TokenIds;
        int promptLen = prompt.Count;
        string? adapter = AdapterTaskFor(sequence);

        // First chunk: allocate the cache slot and reuse the longest registered STRICT prefix
        // (copy-on-write), which sets the starting cursor. cached < promptLen always.
        if (sequence.PrefillCursor == 0)
        {
            if (!cache.AllocateSequence(seqId, 0)) return null; // cache exhausted / id in use — retry next step
            int cached = _prefixCache is { } prefixCache ? prefixCache.TryForkLongestPrefix(prompt, seqId) : 0;
            if (cached >= promptLen) cached = promptLen - 1;
            LastPrefillReusedPrefixTokens = cached;
            sequence.PrefillCursor = cached;
            LastPrefillChunkCount = 0;
        }

        int start = sequence.PrefillCursor;

        // Forward the next piece of the prompt from `start`. Batched-prefill models take a multi-token
        // chunk in one pass (verified equivalent to per-token); sequence-collapsing (Flatten) models must
        // go one token at a time (a multi-token forward re-fits a shape-dependent head) and aren't chunked.
        Tensor<T> logits;
        if (_config.SupportsBatchedPrefill)
        {
            int remaining = promptLen - start;
            int chunk = _config.MaxPrefillChunkTokens > 0 ? Math.Min(remaining, _config.MaxPrefillChunkTokens) : remaining;
            var piece = new List<int>(chunk);
            for (int i = 0; i < chunk; i++) piece.Add(prompt[start + i]);
            logits = model.PredictWithContext(CreateInputTensor(piece), new InferenceForwardContext(seqId, start) { LoraTask = adapter });
            sequence.PrefillCursor = start + chunk;
            LastPrefillChunkCount++;
        }
        else
        {
            logits = model.PredictWithContext(
                CreateInputTensor(new List<int> { prompt[start] }), new InferenceForwardContext(seqId, start) { LoraTask = adapter });
            for (int i = start + 1; i < promptLen; i++)
            {
                logits = model.PredictWithContext(
                    CreateInputTensor(new List<int> { prompt[i] }), new InferenceForwardContext(seqId, i) { LoraTask = adapter });
            }
            sequence.PrefillCursor = promptLen;
        }
        _pagedPositions[seqId] = sequence.PrefillCursor;

        // More chunks remain: emit no token this step; the sequence stays Prefilling.
        if (sequence.PrefillCursor < promptLen) return null;

        // Prefill complete: register the prompt as a reusable prefix (KV now holds exactly the prompt),
        // then sample the first token.
        _prefixCache?.Register(prompt, seqId);
        int nextToken;
        try
        {
            nextToken = SampleFromLogits(logits, sequence);
        }
        catch (StructuredOutput.StructuredOutputConstraintException ex)
        {
            FailSequenceWithError(sequence, ex.Message);
            return null;
        }
        sequence.AppendToken(nextToken);
        return nextToken;
    }

    /// <summary>
    /// Batched paged prefill (Phase 2): prefill MULTIPLE new sequences in ONE right-padded forward
    /// (<c>[batch, maxPromptLen]</c> input; per-row lengths mask the padded tail), then sample each
    /// sequence's first token from its own last real position. Prefix reuse is skipped for the batched
    /// group (whole prompts are forwarded), which keeps positions uniform (all start at 0). Returns null
    /// when it cannot batch (a cache allocation failed) so the caller falls back to per-sequence prefill.
    /// Per-row output is identical to a single-sequence prefill (verified).
    /// </summary>
    private List<(SequenceState<T> Sequence, int Token)>? RunBatchedPagedPrefill(List<SequenceState<T>> sequences)
    {
        if (_pagedCache is not { } cache || _incrementalModel is not { } model) return null;
        int batch = sequences.Count;
        if (batch == 0) return null;

        // Allocate a fresh cache sequence per row; on any failure, roll back and signal a per-seq fallback.
        var seqIds = new long[batch];
        var promptLens = new int[batch];
        int maxLen = 0;
        for (int i = 0; i < batch; i++)
        {
            int promptLen = sequences[i].TokenIds.Count;
            if (promptLen <= 0) { for (int j = 0; j < i; j++) cache.FreeSequence(seqIds[j]); return null; }
            long seqId = sequences[i].SequenceId;
            if (!cache.AllocateSequence(seqId, 0))
            {
                for (int j = 0; j < i; j++) cache.FreeSequence(seqIds[j]);
                return null;
            }
            seqIds[i] = seqId;
            promptLens[i] = promptLen;
            if (promptLen > maxLen) maxLen = promptLen;
        }

        var positions = new int[batch]; // fresh prefill: every row starts at position 0
        var promptIds = new double[batch * maxLen];
        for (int i = 0; i < batch; i++)
        {
            var seq = sequences[i];
            seq.Status = SequenceStatus.Prefilling;
            seq.GenerationStartedAt = DateTime.UtcNow;
            var toks = seq.TokenIds;
            for (int t = 0; t < promptLens[i]; t++) promptIds[(i * maxLen) + t] = toks[t];
            // Right-padded tail (t >= promptLens[i]) stays 0 and is masked out by RowLengths.
        }
        var input = TokenTensor(promptIds, batch, maxLen);

        var ctx = new InferenceForwardContext(seqIds, positions) { RowLengths = promptLens, LoraTasks = AdapterTasksFor(sequences) };
        Tensor<T> logits;
        try
        {
            logits = model.PredictWithContext(input, ctx);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // The forward failed after every row's cache slot was allocated (e.g. lazy block storage could not
            // be allocated). Fail every row (freeing its blocks) rather than leaving them Prefilling with a slot
            // that AllocateSequence would reject on retry; an empty result marks the batch as handled.
            foreach (var seq in sequences) FailSequenceWithError(seq, $"Prefill failed: {ex.Message}");
            return new List<(SequenceState<T>, int)>();
        }

        var results = new List<(SequenceState<T>, int)>(batch);
        for (int i = 0; i < batch; i++)
        {
            var seq = sequences[i];
            _pagedPositions[seq.SequenceId] = promptLens[i];
            // Register the prompt (TokenIds still holds exactly the prompt) as a reusable prefix.
            _prefixCache?.Register(seq.TokenIds, seq.SequenceId);
            int nextToken;
            try
            {
                nextToken = SampleFromLogits(logits, seq, batchIndex: i, lastPositionOverride: promptLens[i] - 1);
            }
            catch (StructuredOutput.StructuredOutputConstraintException ex)
            {
                // Fail only this row; the other prefilled sequences in the batch still commit their tokens.
                FailSequenceWithError(seq, ex.Message);
                continue;
            }
            seq.AppendToken(nextToken);
            seq.PrefillComplete = true;
            seq.Status = SequenceStatus.Generating;
            results.Add((seq, nextToken));
        }
        return results;
    }

    private IReadOnlyList<int> RunDecodeStep(SequenceState<T> sequence)
    {
        if (UsePagedPath) return RunPagedDecodeStep(sequence);
        if (_model == null) return Array.Empty<int>();

        // Forward the full running sequence (prompt + tokens generated so far) so the model attends
        // to the complete context. The model forward (_model) is stateless — it does not retain KV
        // state across calls — so a last-token-only forward would discard all prior context and
        // produce incorrect logits for any context-dependent model (e.g. a transformer LM). This
        // matches the speculative path's TargetForward, which already forwards the full sequence.
        // (A KV-cached incremental forward is a future optimization that would require a stateful
        // model-forward contract; full-context decode is the correct behavior for a stateless one.)
        var inputTokens = CreateInputTensor(sequence.TokenIds);

        // Run model forward pass
        var logits = _model(inputTokens);

        // Sample next token
        int nextToken;
        try
        {
            nextToken = SampleFromLogits(logits, sequence);
        }
        catch (StructuredOutput.StructuredOutputConstraintException ex)
        {
            FailSequenceWithError(sequence, ex.Message);
            return Array.Empty<int>();
        }
        sequence.AppendToken(nextToken);

        return new[] { nextToken };
    }

    // Paged decode: forward ONLY the last token against the cached KV for this sequence (O(1) per step).
    private IReadOnlyList<int> RunPagedDecodeStep(SequenceState<T> sequence)
    {
        if (_incrementalModel is not { } model) return Array.Empty<int>();

        long seqId = sequence.SequenceId;
        int position = _pagedPositions.TryGetValue(seqId, out var p) ? p : sequence.PromptLength;
        int lastToken = sequence.TokenIds[sequence.TokenIds.Count - 1];

        var input = CreateInputTensor(new List<int> { lastToken });
        var logits = model.PredictWithContext(input, new InferenceForwardContext(seqId, position) { LoraTask = AdapterTaskFor(sequence) });
        _pagedPositions[seqId] = position + 1;

        int nextToken;
        try
        {
            nextToken = SampleFromLogits(logits, sequence);
        }
        catch (StructuredOutput.StructuredOutputConstraintException ex)
        {
            FailSequenceWithError(sequence, ex.Message);
            return Array.Empty<int>();
        }
        sequence.AppendToken(nextToken);
        return new[] { nextToken };
    }

    /// <summary>
    /// Batched paged decode (Phase 2 — true continuous batching): forward the last token of EVERY given
    /// sequence in ONE batched pass ([batch, 1] input, per-row sequence id + position), then sample each
    /// sequence's next token from its own row. One forward serves the whole decode batch instead of one
    /// forward per sequence. Per-row output is byte-identical to a single-sequence decode (verified).
    /// </summary>
    private List<(SequenceState<T> Sequence, int Token)> RunBatchedPagedDecodeStep(List<SequenceState<T>> sequences)
    {
        var results = new List<(SequenceState<T>, int)>(sequences.Count);
        if (_incrementalModel is not { } model || sequences.Count == 0) return results;

        int batch = sequences.Count;
        LastBatchedDecodeCount = batch;
        var seqIds = new long[batch];
        var positions = new int[batch];
        var lastTokens = new double[batch];
        for (int i = 0; i < batch; i++)
        {
            var seq = sequences[i];
            long seqId = seq.SequenceId;
            int position = _pagedPositions.TryGetValue(seqId, out var p) ? p : seq.PromptLength;
            seqIds[i] = seqId;
            positions[i] = position;
            lastTokens[i] = seq.TokenIds[seq.TokenIds.Count - 1];
        }
        var input = TokenTensor(lastTokens, batch, 1);

        var logits = model.PredictWithContext(input, new InferenceForwardContext(seqIds, positions) { LoraTasks = AdapterTasksFor(sequences) });

        for (int i = 0; i < batch; i++)
        {
            var seq = sequences[i];
            int nextToken;
            try
            {
                nextToken = SampleFromLogits(logits, seq, batchIndex: i);
            }
            catch (StructuredOutput.StructuredOutputConstraintException ex)
            {
                // Fail only this row; the rest of the batched decode still commits their tokens.
                FailSequenceWithError(seq, ex.Message);
                continue;
            }
            seq.AppendToken(nextToken);
            _pagedPositions[seq.SequenceId] = positions[i] + 1;
            results.Add((seq, nextToken));
        }
        return results;
    }

    /// <summary>
    /// Greedy-exact prompt-lookup speculative decode over the paged cache. Forwards the last token to get
    /// the target's greedy next token, drafts up to SpeculationDepth tokens by matching the trailing n-gram
    /// against the running stream, verifies them in ONE multi-token forward (per-position logits), accepts
    /// the longest greedy-matching prefix, rolls the paged KV back over rejected drafts, and emits the
    /// correction. Emitted tokens are byte-for-byte identical to plain greedy decode — speculation only
    /// changes how many forwards it takes. Falls back to a single sampled step for non-greedy requests
    /// (prompt-lookup is exact only for greedy) or when no n-gram match exists.
    /// </summary>
    private IReadOnlyList<int> RunPagedDecodeStepSpeculative(SequenceState<T> sequence)
    {
        // Prompt-lookup speculation is exact only for greedy decode; sample normally otherwise.
        if (sequence.Request.Temperature > 0f) return RunPagedDecodeStep(sequence);
        if (_incrementalModel is not { } model) return Array.Empty<int>();

        // Speculation verifies K drafts in ONE multi-token forward, so it needs a model that yields
        // per-position logits. Sequence-collapsing models cannot; decode them one token at a time.
        if (!_config.SupportsBatchedPrefill) return RunPagedDecodeStep(sequence);

        // Per-request draft depth (null => batcher default). 0 disables speculation for this request.
        int depth = sequence.Request.SpeculationDepth ?? _config.SpeculationDepth;
        if (depth <= 0) return RunPagedDecodeStep(sequence);

        long seqId = sequence.SequenceId;
        int remaining = sequence.MaxNewTokens - sequence.GeneratedLength;
        if (remaining <= 0) return Array.Empty<int>();

        int eos = sequence.Request.EosTokenId ?? _config.EosTokenId;
        int p = _pagedPositions.TryGetValue(seqId, out var pos) ? pos : sequence.PromptLength;
        int lastToken = sequence.TokenIds[sequence.TokenIds.Count - 1];

        string? specAdapter = AdapterTaskFor(sequence);

        // 1) Forward the last token -> greedy next token (KV[p] now written; cache length p+1).
        var greedyLogits = model.PredictWithContext(
            CreateInputTensor(new List<int> { lastToken }), new InferenceForwardContext(seqId, p) { LoraTask = specAdapter });
        int greedy = ArgMaxLastPosition(greedyLogits);

        // 2) Draft the next tokens (custom draft model if supplied, else trailing-n-gram prompt lookup).
        int k = Math.Max(1, depth);
        var draft = DraftForSequence(sequence.TokenIds, k);

        var emitted = new List<int>(k + 1);

        if (draft.Count == 0)
        {
            // No match: a single ordinary greedy step. greedy's KV is written when the NEXT step forwards it.
            _pagedPositions[seqId] = p + 1;
            emitted.Add(greedy);
            sequence.AppendToken(greedy);
            return emitted;
        }

        // 3) Verify the K drafts in ONE forward at position p+1 (KV[p+1..p+K]; cache length p+1+K).
        var verifyLogits = model.PredictWithContext(
            CreateInputTensor(draft), new InferenceForwardContext(seqId, p + 1) { LoraTask = specAdapter });
        _pagedDraftedTokens += draft.Count;

        // 4-6) Accept the longest greedy-matching prefix, roll back rejected KV, emit the correction.
        return EmitSpeculativeRow(sequence, greedy, draft, p, verifyLogits, batchRow: 0);
    }

    /// <summary>
    /// Steps 4-6 of greedy-exact speculative decode for ONE sequence, shared by the per-sequence and
    /// batched paths: accept the longest prefix where draft[j] == the target's greedy token
    /// (expected_0 = <paramref name="greedy"/>, expected_{j+1} = argmax of verify row j), emit the accepted
    /// drafts (capped by remaining budget / EOS), roll the paged KV back over the rejected drafts
    /// (<see cref="PagedKVCache{T}.TruncateSequence"/>), and emit the correction. <paramref name="batchRow"/>
    /// selects this sequence's row in a batched verify tensor (0 for a single-sequence forward).
    /// </summary>
    private List<int> EmitSpeculativeRow(
        SequenceState<T> sequence, int greedy, List<int> draft, int p, Tensor<T> verifyLogits, int batchRow)
    {
        long seqId = sequence.SequenceId;
        int eos = sequence.Request.EosTokenId ?? _config.EosTokenId;
        int remaining = sequence.MaxNewTokens - sequence.GeneratedLength;
        var emitted = new List<int>(draft.Count + 1);

        int expected = greedy;
        int nAccept = 0;
        for (int j = 0; j < draft.Count; j++)
        {
            if (draft[j] != expected) break;
            nAccept++;
            expected = ArgMaxAtBatchPosition(verifyLogits, batchRow, j);
        }
        _pagedAcceptedTokens += nAccept;

        for (int j = 0; j < nAccept; j++)
        {
            if (draft[j] == eos) { FinalizePagedSpeculation(seqId, p + 1 + j, sequence, emitted, draft[j]); return emitted; }
            emitted.Add(draft[j]);
            sequence.AppendToken(draft[j]);
            if (emitted.Count >= remaining)
            {
                // Budget reached: the last emitted draft's KV (p+1+j) is real; next write is p+2+j.
                _pagedPositions[seqId] = p + 2 + j;
                return emitted;
            }
        }

        _pagedCache?.TruncateSequence(seqId, p + 1 + nAccept);
        _pagedPositions[seqId] = p + 1 + nAccept;
        if (expected != eos)
        {
            emitted.Add(expected);
            sequence.AppendToken(expected);
        }
        return emitted;
    }

    /// <summary>
    /// Batched greedy-exact speculative decode for a group of sequences that all drafted the SAME number of
    /// tokens K &gt; 0: forward every sequence's last token in ONE batched pass (greedy), verify all K-token
    /// drafts in ONE batched pass, then per-row accept/roll-back/emit. Byte-identical to per-sequence
    /// speculation, which is itself identical to plain greedy — batching only changes the forward count.
    /// </summary>
    private List<(SequenceState<T> Sequence, IReadOnlyList<int> Tokens)> RunBatchedPagedSpeculativeStep(
        List<SequenceState<T>> group, List<List<int>> drafts)
    {
        var results = new List<(SequenceState<T>, IReadOnlyList<int>)>(group.Count);
        if (_incrementalModel is not { } model || group.Count == 0) return results;

        int b = group.Count;
        int k = drafts[0].Count;
        var seqIds = new long[b];
        var greedyPos = new int[b];
        var greedyIds = new double[b];
        for (int i = 0; i < b; i++)
        {
            var seq = group[i];
            long seqId = seq.SequenceId;
            int p = _pagedPositions.TryGetValue(seqId, out var pp) ? pp : seq.PromptLength;
            seqIds[i] = seqId;
            greedyPos[i] = p;
            greedyIds[i] = seq.TokenIds[seq.TokenIds.Count - 1];
        }
        var greedyInput = TokenTensor(greedyIds, b, 1);

        // 1) Batched greedy forward (last token of each @ its own position).
        var specTasks = AdapterTasksFor(group);
        var greedyLogits = model.PredictWithContext(greedyInput, new InferenceForwardContext(seqIds, greedyPos) { LoraTasks = specTasks });

        // 2) Batched verify forward (K drafts of each @ position+1).
        var verifyPos = new int[b];
        var verifyIds = new double[b * k];
        for (int i = 0; i < b; i++)
        {
            verifyPos[i] = greedyPos[i] + 1;
            for (int j = 0; j < k; j++) verifyIds[(i * k) + j] = drafts[i][j];
        }
        var verifyInput = TokenTensor(verifyIds, b, k);
        var verifyLogits = model.PredictWithContext(verifyInput, new InferenceForwardContext(seqIds, verifyPos) { LoraTasks = specTasks });
        _pagedDraftedTokens += (long)b * k;

        // 3) Per-row accept + emit.
        for (int i = 0; i < b; i++)
        {
            int greedy = ArgMaxAtBatchPosition(greedyLogits, i, 0); // [b,1,vocab]: row i, position 0
            var emitted = EmitSpeculativeRow(group[i], greedy, drafts[i], greedyPos[i], verifyLogits, batchRow: i);
            results.Add((group[i], emitted));
        }
        return results;
    }

    /// <summary>
    /// Multi-sequence paged decode step. Without speculation, one batched decode forward serves all
    /// sequences. With speculation, sequences are drafted (prompt-lookup) and partitioned: those with no
    /// draft decode via one batched forward, and those with a draft are grouped by draft length and each
    /// same-length group is verified in one batched speculative forward (singletons decode per-sequence).
    /// </summary>
    private List<(SequenceState<T> Sequence, IReadOnlyList<int> Tokens)> RunPagedDecodeBatch(
        List<SequenceState<T>> generating, bool useSpeculation)
    {
        var results = new List<(SequenceState<T>, IReadOnlyList<int>)>(generating.Count);

        if (!useSpeculation)
        {
            foreach (var (seq, token) in RunBatchedPagedDecodeStep(generating)) results.Add((seq, new[] { token }));
            return results;
        }

        // Speculation on: draft each eligible sequence; batch no-draft/ineligible ones as plain decode, and
        // group drafted ones by draft length for a batched speculative verify.
        var plain = new List<SequenceState<T>>();
        var groups = new Dictionary<int, (List<SequenceState<T>> Seqs, List<List<int>> Drafts)>();
        foreach (var seq in generating)
        {
            int depth = seq.Request.SpeculationDepth ?? _config.SpeculationDepth;
            bool eligible = seq.Request.Temperature <= 0f && _config.SupportsBatchedPrefill && depth > 0
                            && (seq.MaxNewTokens - seq.GeneratedLength) > 0;
            if (!eligible) { plain.Add(seq); continue; }
            var draft = DraftForSequence(seq.TokenIds, Math.Max(1, depth));
            if (draft.Count == 0) { plain.Add(seq); continue; }
            if (!groups.TryGetValue(draft.Count, out var g)) { g = (new List<SequenceState<T>>(), new List<List<int>>()); groups[draft.Count] = g; }
            g.Seqs.Add(seq);
            g.Drafts.Add(draft);
        }

        if (plain.Count > 1)
        {
            foreach (var (seq, token) in RunBatchedPagedDecodeStep(plain)) results.Add((seq, new[] { token }));
        }
        else if (plain.Count == 1)
        {
            results.Add((plain[0], RunPagedDecodeStep(plain[0])));
        }

        foreach (var kv in groups)
        {
            var g = kv.Value;
            if (g.Seqs.Count > 1) results.AddRange(RunBatchedPagedSpeculativeStep(g.Seqs, g.Drafts));
            else results.Add((g.Seqs[0], RunPagedDecodeStepSpeculative(g.Seqs[0])));
        }
        return results;
    }

    // Appends the EOS token and returns; its KV position is irrelevant (generation stops here).
    private void FinalizePagedSpeculation(long seqId, int writePosition, SequenceState<T> sequence, List<int> emitted, int eosToken)
    {
        _pagedPositions[seqId] = writePosition;
        emitted.Add(eosToken);
        sequence.AppendToken(eosToken);
    }

    /// <summary>
    /// Prompt-lookup draft: find the most recent earlier occurrence of the trailing <paramref name="ngram"/>
    /// tokens in the running stream and propose the up-to-<paramref name="k"/> tokens that followed it. Empty
    /// when no match exists. No draft model needed.
    /// </summary>
    private static List<int> PromptLookupDraft(IReadOnlyList<int> tokens, int k, int ngram = 2)
    {
        int n = tokens.Count;
        var draft = new List<int>(k);
        if (n < ngram + 1) return draft;

        for (int start = n - ngram - 1; start >= 0; start--)
        {
            bool match = true;
            for (int g = 0; g < ngram; g++)
            {
                if (tokens[start + g] != tokens[n - ngram + g]) { match = false; break; }
            }
            if (!match) continue;

            int src = start + ngram;
            for (int i = 0; i < k && src + i < n; i++) draft.Add(tokens[src + i]);
            return draft;
        }
        return draft;
    }

    /// <summary>
    /// Produces up to <paramref name="k"/> draft tokens for the greedy-exact speculative decode. When the user
    /// supplied a custom <see cref="IDraftModel{T}"/> (via the batcher ctor) it drives the draft; otherwise the
    /// built-in prompt-lookup draft is used. Greedy-exactness is preserved regardless of draft source because
    /// every drafted token is still verified against the target model's argmax before acceptance.
    /// </summary>
    private List<int> DraftForSequence(IReadOnlyList<int> tokens, int k)
    {
        if (_draftModelOverride is { } draftModel)
        {
            var input = new Vector<int>(tokens.ToArray());

            // Greedy path: temperature 1 keeps the draft model's sampling well-defined (no divide-by-zero);
            // the target-argmax verify below is what guarantees identical output.
            var result = draftModel.GenerateDraft(input, k, MathHelper.GetNumericOperations<T>().One);

            int count = Math.Min(k, result.Tokens.Length);
            return new List<int>(result.Tokens.AsSpan().Slice(0, count).ToArray());
        }
        return PromptLookupDraft(tokens, k);
    }

    // Argmax over the last position of a logits tensor ([1,S,vocab], [S,vocab], [1,vocab], or [vocab]).
    private static int ArgMaxLastPosition(Tensor<T> logits)
    {
        int rank = logits.Shape.Length;
        int vocab = logits.Shape[rank - 1];
        int positions = 1;
        for (int d = 0; d < rank - 1; d++) positions *= logits.Shape[d];
        int baseOffset = (positions - 1) * vocab;
        return ArgMaxRow(logits.AsSpan().Slice(baseOffset, vocab));
    }

    // Argmax over vocab at (batch row, output position) of a per-position logits tensor
    // ([batch, positions, vocab]; batchRow 0 and rank-2 [positions, vocab] also handled).
    private static int ArgMaxAtBatchPosition(Tensor<T> logits, int batchRow, int posIndex)
    {
        int rank = logits.Shape.Length;
        int vocab = logits.Shape[rank - 1];
        int seq = rank >= 3 ? logits.Shape[rank - 2] : 1;
        int baseOffset = (batchRow * seq + posIndex) * vocab;
        return ArgMaxRow(logits.AsSpan().Slice(baseOffset, vocab));
    }

    /// <summary>First index of the largest value in a row, compared after one bulk conversion.</summary>
    private static int ArgMaxRow(ReadOnlySpan<T> row)
    {
        var values = ConversionsHelper.ToDoubles<T>(row);
        int best = 0;
        double bestVal = values[0];
        for (int v = 1; v < values.Length; v++)
        {
            if (values[v] > bestVal) { bestVal = values[v]; best = v; }
        }
        return best;
    }

    private IReadOnlyList<int> RunDecodeStepSpeculative(SequenceState<T> sequence)
    {
        // Paged incremental path: use draft-model-free PROMPT-LOOKUP speculation (n-gram match against the
        // running token stream, verified in one multi-token forward over the paged KV). Exact for greedy.
        if (UsePagedPath) return RunPagedDecodeStepSpeculative(sequence);
        if (_model == null) return Array.Empty<int>();
        if (!ShouldSpeculateForThisIteration()) return RunDecodeStep(sequence);

        int remaining = sequence.MaxNewTokens - sequence.GeneratedLength;
        if (remaining <= 0) return Array.Empty<int>();

        var decoder = EnsureSpeculativeDecoder();
        if (decoder == null) return RunDecodeStep(sequence);

        var numOps = MathHelper.GetNumericOperations<T>();
        T temperature = numOps.FromDouble(sequence.Request.Temperature);

        var inputTokens = new Vector<int>(sequence.TokenIds.ToArray());
        int maxNew = Math.Min(remaining, Math.Max(1, _config.SpeculationDepth + 1));

        SpeculativeResult result;
        try
        {
            result = decoder.Generate(
                inputTokens,
                maxNewTokens: maxNew,
                temperature: temperature,
                eosToken: _config.EosTokenId);
        }
        catch (Exception ex)
        {
            _speculationDisabledDueToFailure = true;
            InferenceDiagnostics.RecordException(
                area: "Serving.ContinuousBatching",
                feature: "SpeculativeDecoding",
                ex: ex,
                reason: "Speculative decoder execution failed; falling back to baseline decode.");
            InferenceDiagnostics.RecordDecision(
                area: "Serving.ContinuousBatching",
                feature: "SpeculativeDecoding",
                enabled: false,
                reason: "DisabledDueToFailure");
            return RunDecodeStep(sequence);
        }

        if (result.NewTokens.Length == 0)
            return Array.Empty<int>();

        var newTokens = result.NewTokens.ToArray();
        var tokens = new List<int>(newTokens.Length);
        for (int i = 0; i < newTokens.Length; i++)
        {
            int token = newTokens[i];
            sequence.AppendToken(token);
            tokens.Add(token);

            // Prevent appending beyond stop conditions (e.g., EOS in the speculative batch).
            if (sequence.ShouldStop(_config.EosTokenId, sequence.Request.StopTokenIds))
            {
                break;
            }
        }

        return tokens;
    }

    private bool ShouldUseSpeculativeDecoding(IReadOnlyCollection<SequenceState<T>> batch, out string reason)
    {
        // Some per-request features are incompatible with the greedy draft/verify path, which picks tokens
        // via argmax and bypasses the per-token sampler:
        //  - a structured-output Constraint (a drafted token could violate the required format),
        //  - IncludeLogProbs (the speculative path never computes the per-token distribution, so logprobs
        //    would be missing for accepted draft tokens), and
        //  - frequency/presence penalties or logit_bias (the draft/verify path selects tokens by raw argmax
        //    and never calls SampleFromLogits, where those adjustments are applied — so a greedy request
        //    using them would produce DIFFERENT output with speculation on vs off).
        // Force plain masked/sampled decode whenever any batched sequence needs them. Overrides even ForceOn.
        foreach (var seq in batch)
        {
            if (seq.Request.Constraint is not null)
            {
                reason = "StructuredOutputConstraint";
                InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
                return false;
            }
            if (seq.Request.IncludeLogProbs)
            {
                reason = "LogProbsRequested";
                InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
                return false;
            }
            if (seq.Request.FrequencyPenalty != 0f || seq.Request.PresencePenalty != 0f || seq.Request.RepetitionPenalty != 1f
                || seq.Request.LogitBias is { Count: > 0 })
            {
                reason = "PenaltyOrLogitBias";
                InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
                return false;
            }
            // A request that selects a LoRA adapter must NOT speculate: the draft model is a separate model
            // that does not carry the target's adapter, so its drafted tokens come from a different
            // distribution than the adapted target — verification would reject nearly everything and, worse,
            // the greedy/verify path would decode from the wrong (unadapted) draft. Force plain decode, where
            // the adapter is resolved per-row from the InferenceForwardContext.
            if (_hasMultiLoRA && seq.Request.AdapterId is not null)
            {
                reason = "LoRAAdapterSelected";
                InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
                return false;
            }
        }

        if (_speculationDisabledDueToFailure)
        {
            reason = "DisabledDueToFailure";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
            return false;
        }

        if (!_config.EnableSpeculativeDecoding)
        {
            reason = "DisabledByConfig";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
            return false;
        }

        if (_config.SpeculationPolicy == AiDotNet.Configuration.SpeculationPolicy.ForceOff)
        {
            reason = "ForceOff";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
            return false;
        }

        if (_config.SpeculationPolicy == AiDotNet.Configuration.SpeculationPolicy.ForceOn)
        {
            reason = "ForceOn";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: true, reason: reason);
            return true;
        }

        if (_config.SpeculationPolicy == AiDotNet.Configuration.SpeculationPolicy.ThroughputFirst)
        {
            // Extremely conservative: only speculate when there is no queue pressure and batches are tiny.
            bool ok = batch.Count == 1 && _scheduler.WaitingCount == 0 && _speculationDisabledUntilIteration <= _totalIterations;
            reason = ok ? "ThroughputFirst(Enabled)" : "ThroughputFirst(Backoff)";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: ok, reason: reason);
            return ok;
        }

        // Auto policy: back off under load and when draft acceptance is too low.
        if (_speculationDisabledUntilIteration > _totalIterations)
        {
            reason = "AutoBackoff(Cooldown)";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
            return false;
        }

        int maxBatchForSpeculation = _config.SchedulerConfig.MaxBatchSize / 2;
        if (_config.SpeculationPolicy == AiDotNet.Configuration.SpeculationPolicy.LatencyFirst)
        {
            // Allow more speculation under load, but still avoid it when the queue is growing.
            maxBatchForSpeculation = Math.Max(1, _config.SchedulerConfig.MaxBatchSize);
        }

        bool enabled = batch.Count <= Math.Max(1, maxBatchForSpeculation) && _scheduler.WaitingCount == 0;
        if (!enabled)
        {
            reason = _config.SpeculationPolicy == AiDotNet.Configuration.SpeculationPolicy.LatencyFirst
                ? "LatencyFirst(Backoff:LoadOrQueue)"
                : "AutoBackoff(LoadOrQueue)";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
            return false;
        }

        // If we have enough evidence that the draft model is low-quality, disable speculation for a short cooldown.
        var decoder = _speculativeDecoder;
        if (decoder != null && decoder.TotalDraftTokens >= 32 && decoder.AcceptanceRate < 0.25)
        {
            _speculationDisabledUntilIteration = _totalIterations + 25;
            reason = $"AutoBackoff(LowAcceptanceRate={decoder.AcceptanceRate:0.00})";
            InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: reason);
            return false;
        }

        reason = "AutoEnabled";
        InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: true, reason: reason);
        return true;
    }

    private bool ShouldSpeculateForThisIteration()
    {
        // Defensive: if speculation is enabled but we don't have a model forward, we can't speculate.
        return !_speculationDisabledDueToFailure &&
               _model != null &&
               _config.EnableSpeculativeDecoding &&
               _config.SpeculationPolicy != AiDotNet.Configuration.SpeculationPolicy.ForceOff;
    }

    private SpeculativeDecoder<T>? EnsureSpeculativeDecoder()
    {
        if (_speculationDisabledDueToFailure)
            return null;

        if (_speculativeDecoder != null)
            return _speculativeDecoder;

        lock (_speculativeLock)
        {
            if (_speculativeDecoder != null)
                return _speculativeDecoder;

            if (_speculationDisabledDueToFailure)
                return null;

            if (_model == null)
                return null;

            int vocabSize;
            try
            {
                vocabSize = DetectVocabSize();
            }
            catch (Exception ex)
            {
                _speculationDisabledDueToFailure = true;
                InferenceDiagnostics.RecordException("Serving.ContinuousBatching", "SpeculativeDecoding", ex, "Vocab size detection failed; disabling speculation.");
                return null;
            }

            if (vocabSize <= 0)
            {
                _speculationDisabledDueToFailure = true;
                InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: false, reason: "DisabledDueToFailure(VocabSizeInvalid)");
                return null;
            }

            IDraftModel<T> draft;
            try
            {
                draft = _draftModelOverride ?? new NGramDraftModel<T>(ngramSize: 3, vocabSize: vocabSize, seed: 42);
            }
            catch (Exception ex)
            {
                _speculationDisabledDueToFailure = true;
                InferenceDiagnostics.RecordException("Serving.ContinuousBatching", "SpeculativeDecoding", ex, "Draft model init failed; disabling speculation.");
                return null;
            }

            Matrix<T> TargetForward(Vector<int> tokens)
            {
                // Run the target model over the full sequence and return per-position probabilities.
                var input = CreateInputTensor(tokens.ToArray());
                var logits = _model(input);

                int seqLen = logits.Shape.Length > 2 ? logits.Shape[^2] : 1;
                int localVocabSize = logits.Shape[^1];

                // Logits converted once; each position's softmax is written into one double buffer.
                var logitValues = ConversionsHelper.ToDoubles<T>(logits.ToArray());
                var probValues = new double[seqLen * localVocabSize];
                for (int pos = 0; pos < seqLen; pos++)
                {
                    // Extract logits for this position
                    var row = new double[localVocabSize];
                    double max = double.NegativeInfinity;
                    for (int v = 0; v < localVocabSize; v++)
                    {
                        double val = logitValues[(logits.Shape.Length > 2 ? pos * localVocabSize : 0) + v];
                        row[v] = val;
                        if (val > max) max = val;
                    }

                    // Softmax
                    double sum = 0.0;
                    for (int v = 0; v < localVocabSize; v++)
                    {
                        row[v] = Math.Exp(row[v] - max);
                        sum += row[v];
                    }
                    if (sum <= 0) sum = 1;

                    for (int v = 0; v < localVocabSize; v++)
                    {
                        probValues[(pos * localVocabSize) + v] = row[v] / sum;
                    }
                }

                var probs = new Matrix<T>(seqLen, localVocabSize);
                ConversionsHelper.FromDoubles<T>(probValues, probs.AsWritableSpan());
                return probs;
            }

            var config = new SpeculativeDecodingConfig<T>
            {
                NumDraftTokens = Math.Max(1, _config.SpeculationDepth),
                Seed = 42,
                AdaptiveDraftLength = _config.SpeculationPolicy == AiDotNet.Configuration.SpeculationPolicy.Auto,
                MinAcceptanceRate = MathHelper.GetNumericOperations<T>().FromDouble(0.5),
                UseTreeSpeculation = _config.UseTreeSpeculation ||
                                    _config.SpeculativeMethod == AiDotNet.Configuration.SpeculativeMethod.Medusa ||
                                    _config.SpeculativeMethod == AiDotNet.Configuration.SpeculativeMethod.Eagle,
                // Honor explicit config values when provided (> 0); otherwise derive sensible defaults.
                TreeBranchFactor = _config.TreeBranchFactor > 0
                    ? _config.TreeBranchFactor
                    : (_config.SpeculativeMethod == AiDotNet.Configuration.SpeculativeMethod.Medusa ? 4 : 2),
                MaxTreeDepth = _config.MaxTreeDepth > 0
                    ? _config.MaxTreeDepth
                    : Math.Max(1, _config.SpeculationDepth)
            };

            try
            {
                _speculativeDecoder = new SpeculativeDecoder<T>(draft, TargetForward, config);
                InferenceDiagnostics.RecordDecision("Serving.ContinuousBatching", "SpeculativeDecoding", enabled: true, reason: "DecoderInitialized");
                return _speculativeDecoder;
            }
            catch (Exception ex)
            {
                _speculationDisabledDueToFailure = true;
                InferenceDiagnostics.RecordException("Serving.ContinuousBatching", "SpeculativeDecoding", ex, "Decoder init failed; disabling speculation.");
                return null;
            }
        }
    }

    private int DetectVocabSize()
    {
        try
        {
            // Probe the model with a minimal input to infer the vocabulary dimension.
            var probe = CreateInputTensor([0]);
            var logits = (_model ?? throw new InvalidOperationException("_model is null where it is required."))(probe);
            return logits.Shape.Length >= 1 ? logits.Shape[^1] : 0;
        }
        catch
        {
            // Let the caller handle vocab detection failure.
            return 0;
        }
    }

    private Tensor<T> CreateInputTensor(IReadOnlyList<int> tokenIds)
    {
        // Create a simple 2D tensor [batch=1, seq_len]. Accepts IReadOnlyList so callers can pass
        // the live token list directly — no per-step ToArray() copy in the decode hot path.
        var ids = new double[tokenIds.Count];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = tokenIds[i];
        }
        return TokenTensor(ids, 1, ids.Length);
    }

    /// <summary>Wraps token ids (row-major) as a [rows, cols] tensor, converted in one call.</summary>
    private static Tensor<T> TokenTensor(double[] ids, int rows, int cols)
        => new Tensor<T>(ConversionsHelper.FromDoubles<T>(ids), new[] { rows, cols });

    private int SampleFromLogits(Tensor<T> logits, SequenceState<T> sequence, int batchIndex = 0, int lastPositionOverride = -1)
    {
        var request = sequence.Request;

        // Get last position logits (shape is typically [batch, seq, vocab]). batchIndex selects the row for
        // a BATCHED forward ([B, seq, vocab] / [B, vocab]); it is 0 for a single-sequence forward.
        // lastPositionOverride (>= 0) picks a specific position instead of the last — used by batched
        // prefill, where each right-padded row's real final token is at rowLength-1, not maxLen-1.
        int vocabSize = logits.Shape[^1];
        int lastPos = logits.Shape.Length > 2
            ? (lastPositionOverride >= 0 ? lastPositionOverride : logits.Shape[^2] - 1)
            : 0;

        // Extract logits for sampling
        var lastLogits = new float[vocabSize];
        var lastRow = logits.Shape.Length > 2
            ? logits.GetSlice(batchIndex).GetSlice(lastPos).ToArray()
            : logits.GetSlice(batchIndex).ToArray();
        MathHelper.GetNumericOperations<T>().ToFloatSpan(lastRow.AsSpan(0, vocabSize), lastLogits);

        // Repetition penalty (Keskar et al. 2019, CTRL; Hugging Face RepetitionPenaltyLogitsProcessor): every token
        // already in the sequence (prompt and generated) has a positive logit divided by the penalty and a negative
        // logit multiplied by it, so a penalty above 1 always makes a repeat less likely. Each token is penalized
        // once however often it appeared. The penalty was validated when the request was submitted. The adjustment is
        // done in double and saturated to the finite float range, so a tiny penalty cannot turn a logit into +inf
        // (whose max subtraction in the softmax below would give NaN).
        if (request.RepetitionPenalty != 1f)
        {
            double penalty = request.RepetitionPenalty;
            var seen = new HashSet<int>();
            foreach (int t in sequence.TokenIds)
            {
                if (t >= 0 && t < vocabSize && seen.Add(t))
                {
                    double adjusted = lastLogits[t] < 0f ? lastLogits[t] * penalty : lastLogits[t] / penalty;
                    lastLogits[t] = (float)Math.Max(-float.MaxValue, Math.Min(float.MaxValue, adjusted));
                }
            }
        }

        // Repetition control (OpenAI frequency_penalty / presence_penalty): reduce a token's logit by
        // presence (once if it has appeared) + frequency × (times it has appeared) in the text so far.
        if (request.FrequencyPenalty != 0f || request.PresencePenalty != 0f)
        {
            var counts = new Dictionary<int, int>();
            foreach (int t in sequence.TokenIds)
            {
                if (t >= 0 && t < vocabSize)
                {
                    counts[t] = counts.TryGetValue(t, out int c) ? c + 1 : 1;
                }
            }
            foreach (var kv in counts)
            {
                lastLogits[kv.Key] -= request.PresencePenalty + request.FrequencyPenalty * kv.Value;
            }
        }

        // Per-token additive logit bias (OpenAI logit_bias): applied first so a structured-output mask can
        // still veto a biased-up token that would break the format, and a -100 ban composes with the mask.
        if (request.LogitBias is { Count: > 0 } bias)
        {
            foreach (var kv in bias)
            {
                if (kv.Key >= 0 && kv.Key < vocabSize)
                {
                    lastLogits[kv.Key] += kv.Value;
                }
            }
        }

        // Structured-output constraint (JSON / regex / grammar / choice): forbid tokens that would break
        // the required format BEFORE greedy/softmax/sampling by setting their logit to -inf. Applied here so
        // it composes with temperature, min-p, top-p, and top-k. Speculation is disabled for constrained
        // requests (see ShouldUseSpeculativeDecoding), so every emitted token passes through this mask.
        var constraint = request.Constraint;
        constraint?.ApplyMask(lastLogits);

        // Log-probabilities (OpenAI logprobs): computed from the post-penalty/bias/mask logits under the
        // effective temperature, BEFORE top-p/top-k/min-p truncation (those are sampling filters, not the
        // model's probability). Captured here so the greedy and sampling branches share the same
        // distribution; recorded for the chosen token in Finalize.
        float[]? logProbDist = null;
        if (request.IncludeLogProbs)
        {
            logProbDist = ComputeLogProbabilities(lastLogits, request.Temperature > 0f ? request.Temperature : 1.0f);
        }

        // Advances the constraint state for the chosen token and returns it — the single exit point so the
        // constraint sees exactly the committed token regardless of which sampling branch produced it.
        int Finalize(int token)
        {
            constraint?.Accept(token);
            if (logProbDist is not null)
            {
                RecordLogProbs(sequence, token, logProbDist, request.TopLogProbs);
            }
            return token;
        }

        // Greedy decoding (temperature <= 0): the argmax — deterministic, and avoids dividing by zero below.
        if (request.Temperature <= 0f)
        {
            int best = 0;
            for (int i = 1; i < vocabSize; i++)
            {
                if (lastLogits[i] > lastLogits[best]) best = i;
            }
            return Finalize(best);
        }

        // Temperature and softmax in double: a large finite logit divided by a temperature below 1 can exceed the float
        // range, and the max subtraction must stay finite. Only the normalized probabilities are narrowed to float.
        double inverseTemperature = 1.0 / request.Temperature;
        double maxScaled = double.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            maxScaled = Math.Max(maxScaled, lastLogits[i] * inverseTemperature);
        }

        var probabilities = new double[vocabSize];
        double sumExp = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            probabilities[i] = Math.Exp(lastLogits[i] * inverseTemperature - maxScaled);
            sumExp += probabilities[i];
        }

        for (int i = 0; i < vocabSize; i++)
        {
            lastLogits[i] = (float)(probabilities[i] / sumExp);
        }

        ApplySamplingFilters(lastLogits, request.TopK, request.TopP, request.MinP);

        // Sample from the per-sequence deterministic RNG (seeded from the request) so identical seeded
        // requests are reproducible and concurrent sequences don't share RNG state.
        var random = GetSequenceRng(sequence);
        float r = (float)random.NextDouble();
        float cumSum = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            cumSum += lastLogits[i];
            if (cumSum >= r)
                return Finalize(i);
        }

        return Finalize(vocabSize - 1); // Fallback to last token
    }

    // Per-sequence deterministic RNG: seeded from the request when a seed is provided (reproducible),
    // otherwise cryptographically secure. Persisted per sequence so draws advance across decode steps.
    private Random GetSequenceRng(SequenceState<T> sequence)
        => _sequenceRngs.GetOrAdd(sequence.SequenceId, _ =>
            sequence.Request.Seed is { } seed
                ? RandomHelper.CreateSeededRandom(seed)
                : RandomHelper.CreateSecureRandom());

    // The sequence's requested LoRA adapter for a single-sequence forward, or null when the model has no
    // multi-LoRA layers or the request named no adapter. Carried on the InferenceForwardContext so the
    // MultiLoRAAdapter layers resolve it per-request (see MultiLoRAAdapter.ForwardWithContext) instead of
    // mutating shared model state — this is what makes concurrent, differently-adapted requests safe.
    private string? AdapterTaskFor(SequenceState<T> sequence)
        => _hasMultiLoRA ? sequence.Request.AdapterId : null;

    // Per-row adapter tasks parallel to a batched forward's sequence rows, or null (fast path) when no row
    // requests an adapter. Lets sequences that requested DIFFERENT adapters co-batch in a single forward:
    // each row's LoRA delta is computed from its own adapter (row b uses tasks[b]; null => default task).
    private string?[]? AdapterTasksFor(IReadOnlyList<SequenceState<T>> sequences)
    {
        if (!_hasMultiLoRA) return null;
        string?[]? tasks = null;
        for (int i = 0; i < sequences.Count; i++)
        {
            var id = sequences[i].Request.AdapterId;
            if (id is not null)
            {
                tasks ??= new string?[sequences.Count];
                tasks[i] = id;
            }
        }
        return tasks;
    }

    // Returns log(softmax(logits / temperature)) as a new array. Masked (-inf) logits map to -inf, so they
    // never appear as candidates and contribute nothing to the normalizer.
    private static float[] ComputeLogProbabilities(float[] logits, float temperature)
    {
        int n = logits.Length;
        var scaled = new float[n];
        float max = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            scaled[i] = logits[i] / temperature;
            if (scaled[i] > max) max = scaled[i];
        }

        double sumExp = 0;
        if (!float.IsNegativeInfinity(max))
        {
            for (int i = 0; i < n; i++)
            {
                if (!float.IsNegativeInfinity(scaled[i]))
                {
                    sumExp += Math.Exp(scaled[i] - max);
                }
            }
        }
        float logSumExp = float.IsNegativeInfinity(max) ? 0f : max + (float)Math.Log(sumExp <= 0 ? 1 : sumExp);

        var logp = new float[n];
        for (int i = 0; i < n; i++)
        {
            logp[i] = float.IsNegativeInfinity(scaled[i]) ? float.NegativeInfinity : scaled[i] - logSumExp;
        }
        return logp;
    }

    // Records the chosen token's log-probability plus the top-K alternatives (highest first) for one position.
    private static void RecordLogProbs(SequenceState<T> sequence, int chosenToken, float[] logp, int topK)
    {
        sequence.LogProbs ??= new List<PositionLogProbs>();
        var entry = new PositionLogProbs
        {
            TokenId = chosenToken,
            LogProb = (chosenToken >= 0 && chosenToken < logp.Length) ? logp[chosenToken] : float.NegativeInfinity
        };

        if (topK > 0)
        {
            // Maintain the top-K by log-prob. `best` is kept ascending so best[0] is the weakest of the K.
            var best = new List<(float lp, int tok)>(topK);
            for (int i = 0; i < logp.Length; i++)
            {
                float lp = logp[i];
                if (float.IsNegativeInfinity(lp)) continue;
                if (best.Count < topK)
                {
                    best.Add((lp, i));
                    if (best.Count == topK) best.Sort((a, b) => a.lp.CompareTo(b.lp));
                }
                else if (lp > best[0].lp)
                {
                    best[0] = (lp, i);
                    best.Sort((a, b) => a.lp.CompareTo(b.lp));
                }
            }
            best.Sort((a, b) => b.lp.CompareTo(a.lp)); // descending for the report
            foreach (var (lp, tok) in best)
            {
                entry.TopLogProbs.Add(new TokenLogProb { TokenId = tok, LogProb = lp });
            }

            // The emitted token must appear in TopLogProbs (PositionLogProbs contract), even when sampling
            // chose a token whose probability falls outside the highest K — otherwise the reported
            // alternatives omit the token that was actually produced.
            bool chosenIncluded = false;
            foreach (var t in entry.TopLogProbs)
            {
                if (t.TokenId == chosenToken) { chosenIncluded = true; break; }
            }
            if (chosenToken >= 0 && !chosenIncluded)
            {
                entry.TopLogProbs.Add(new TokenLogProb { TokenId = chosenToken, LogProb = entry.LogProb });
            }
        }

        sequence.LogProbs.Add(entry);
    }

    /// <summary>
    /// Applies the top-k, top-p and min-p filters to a probability vector in place, in the transformers order.
    /// </summary>
    internal static void ApplySamplingFilters(float[] probs, int topK, float topP, float minP)
    {
        // Filters run in the Hugging Face transformers warper order: top-k, then top-p over the renormalized top-k
        // survivors, then min-p. (Top-p before top-k would measure the nucleus over the full distribution, counting
        // mass outside the top k, and keep more tokens than transformers, vLLM and llama.cpp.)
        if (topK > 0)
        {
            ApplyTopK(probs, topK);
        }

        // Top-p (nucleus): the smallest set of most probable tokens whose mass is at least TopP.
        if (topP < 1.0f)
        {
            ApplyTopP(probs, topP);
        }

        // Min-p: drop tokens below minP × the top token's probability, then renormalize.
        if (minP > 0.0f)
        {
            ApplyMinP(probs, minP);
        }
    }

    private static void ApplyMinP(float[] probs, float minP)
    {
        float max = 0f;
        for (int i = 0; i < probs.Length; i++)
        {
            if (probs[i] > max) max = probs[i];
        }
        float threshold = minP * max;
        float sum = 0f;
        for (int i = 0; i < probs.Length; i++)
        {
            if (probs[i] < threshold) probs[i] = 0f;
            sum += probs[i];
        }
        if (sum > 0f)
        {
            for (int i = 0; i < probs.Length; i++) probs[i] /= sum;
        }
    }

    private static void ApplyTopP(float[] probs, float topP)
    {
        // Sort indices by probability descending
        var indices = Enumerable.Range(0, probs.Length)
            .OrderByDescending(i => probs[i])
            .ToArray();

        float cumSum = 0;
        int cutoff = probs.Length;
        for (int i = 0; i < indices.Length; i++)
        {
            cumSum += probs[indices[i]];
            // Keep the smallest prefix whose mass is at least topP (transformers TopPLogitsWarper removes tokens
            // whose ascending cumulative mass is <= 1 - top_p), so a head summing to exactly topP stops here.
            if (cumSum >= topP)
            {
                cutoff = i + 1;
                break;
            }
        }

        // Zero out probabilities below cutoff
        for (int i = cutoff; i < indices.Length; i++)
        {
            probs[indices[i]] = 0;
        }

        // Renormalize
        float sum = probs.Sum();
        if (sum > 0)
        {
            for (int i = 0; i < probs.Length; i++)
            {
                probs[i] /= sum;
            }
        }
    }

    private static void ApplyTopK(float[] probs, int topK)
    {
        // Sort indices by probability descending
        var indices = Enumerable.Range(0, probs.Length)
            .OrderByDescending(i => probs[i])
            .ToArray();

        // Zero out probabilities outside top-k
        for (int i = topK; i < indices.Length; i++)
        {
            probs[indices[i]] = 0;
        }

        // Renormalize
        float sum = probs.Sum();
        if (sum > 0)
        {
            for (int i = 0; i < probs.Length; i++)
            {
                probs[i] /= sum;
            }
        }
    }

    // Fails a single sequence with an error message and completes it (resolving its pending task with
    // StopReason.Error and the message on the result), WITHOUT disturbing the rest of the batch. Used when a
    // per-sequence operation cannot continue — e.g. a structured-output constraint reaching a non-accepting
    // dead-end, where failing closed is required rather than emitting output that violates the constraint.
    private void FailSequenceWithError(SequenceState<T> sequence, string errorMessage)
    {
        if (sequence.Status is SequenceStatus.Completed or SequenceStatus.Failed)
        {
            return;
        }
        sequence.Fail(errorMessage);
        CompleteSequence(sequence);
    }

    private void CompleteSequence(SequenceState<T> sequence)
    {
        // Release this sequence's paged KV blocks (no-op on the stateless path) and its RNG.
        if (_pagedCache is { } cache)
        {
            cache.FreeSequence(sequence.SequenceId);
            _pagedPositions.TryRemove(sequence.SequenceId, out _);
        }
        _sequenceRngs.TryRemove(sequence.SequenceId, out _);

        sequence.Complete(sequence.FinishReason ?? StopReason.MaxLength);
        _scheduler.CompleteSequence(sequence);
        _totalRequestsProcessed++;

        // Create result
        var result = new GenerationResult<T>
        {
            SequenceId = sequence.SequenceId,
            TokenIds = sequence.TokenIds.ToList(),
            GeneratedTokens = sequence.TokenIds.Skip(sequence.PromptLength).ToList(),
            FinishReason = sequence.FinishReason ?? StopReason.MaxLength,
            GeneratedLength = sequence.GeneratedLength,
            QueueTime = sequence.QueueTime,
            GenerationTime = sequence.GenerationTime,
            TokensPerSecond = sequence.TokensPerSecond,
            LogProbs = sequence.LogProbs,
            Error = sequence.ErrorMessage
        };

        // Complete the pending task
        if (_pendingResults.TryRemove(sequence.SequenceId, out var tcs))
        {
            tcs.TrySetResult(result);
        }

        // Fire event
        SequenceCompleted?.Invoke(this, new SequenceCompletedEventArgs<T>
        {
            Sequence = sequence,
            Result = result
        });
    }

    /// <summary>
    /// Disposes resources used by the batcher.
    /// </summary>
    public void Dispose()
    {
        // Flip _disposed under the same lock GenerateAsync uses, so any in-flight submission either finishes
        // enqueuing first or observes _disposed and is rejected — no request slips into the queues after this.
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            _disposed = true;
        }

        StopAsync().GetAwaiter().GetResult();

        foreach (var tcs in _pendingResults.Values)
        {
            tcs.TrySetCanceled();
        }
        _pendingResults.Clear();
        _workAvailable.Dispose();

        GC.SuppressFinalize(this);
    }
}
