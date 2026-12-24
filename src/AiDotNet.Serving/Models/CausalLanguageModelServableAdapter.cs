using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Helpers;
using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Serving.Models;

/// <summary>
/// Adapts an in-process <see cref="ICausalLanguageModel{T}"/> or
/// <see cref="IIncrementalCausalLanguageModel{T}"/> to <see cref="IServableModel{T}"/> and
/// <see cref="IServableIncrementalGenerativeModel{T}"/> for direct serving in <c>AiDotNet.Serving</c>
/// with zero weight cloning.
/// </summary>
/// <remarks>
/// <para>
/// When the underlying model implements <see cref="IIncrementalCausalLanguageModel{T}"/>, each
/// generation calls <see cref="IIncrementalCausalLanguageModel{T}.ResetCache"/>, primes the KV
/// cache once with <see cref="IIncrementalCausalLanguageModel{T}.StartSequence"/>, and decodes
/// each subsequent token in O(1) via <see cref="IIncrementalCausalLanguageModel{T}.AppendToken"/>.
/// Concurrent requests are serialized safely across the shared KV cache via a per-adapter
/// <see cref="SemaphoreSlim"/>.
/// </para>
/// <para>
/// When the underlying model implements only stateless <see cref="ICausalLanguageModel{T}"/>,
/// <see cref="SupportsIncrementalGeneration"/> is <c>false</c> and <see cref="Forward"/> delegates
/// to <see cref="ICausalLanguageModel{T}.NextTokenLogits"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used by the model.</typeparam>
public sealed class CausalLanguageModelServableAdapter<T> : IServableModel<T>, IServableIncrementalGenerativeModel<T>, IDisposable
{
    private readonly ICausalLanguageModel<T> _model;
    private readonly IIncrementalCausalLanguageModel<T>? _incrementalModel;
    private readonly SemaphoreSlim _sequenceGate = new(1, 1);
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private long _sequenceCounter;
    private int _disposed;

    /// <summary>
    /// Initializes a new servable adapter wrapping an <see cref="ICausalLanguageModel{T}"/>
    /// (automatically enabling KV-cached incremental decoding when it also implements
    /// <see cref="IIncrementalCausalLanguageModel{T}"/>).
    /// </summary>
    /// <param name="modelName">The unique served model identifier.</param>
    /// <param name="model">The underlying causal language model.</param>
    public CausalLanguageModelServableAdapter(string modelName, ICausalLanguageModel<T> model)
    {
        Guard.NotNullOrEmpty(modelName);
        Guard.NotNull(model);
        if (model.VocabularySize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(model), "Model VocabularySize must be positive.");
        }

        ModelName = modelName;
        _model = model;
        _incrementalModel = model as IIncrementalCausalLanguageModel<T>;
    }

    /// <inheritdoc/>
    public string ModelName { get; }

    /// <summary>Gets the model vocabulary size.</summary>
    public int VocabularySize => _model.VocabularySize;

    /// <inheritdoc/>
    public int InputDimension => -1;

    /// <inheritdoc/>
    public int OutputDimension => _model.VocabularySize;

    /// <inheritdoc/>
    public int[] InputShape => new[] { -1 };

    /// <inheritdoc/>
    public int[] OutputShape => new[] { _model.VocabularySize };

    /// <inheritdoc/>
    public bool SupportsGeneration => true;

    /// <inheritdoc/>
    public bool SupportsIncrementalGeneration => _incrementalModel is not null;

    /// <inheritdoc/>
    public bool SupportsBatchedPrefill => true;

    /// <inheritdoc/>
    public double? SpeculationAcceptanceRate => null;

    /// <inheritdoc/>
    public Vector<T> Predict(Vector<T> input)
    {
        Guard.NotNull(input);
        ThrowIfDisposed();
        if (input.Length == 0)
        {
            throw new ArgumentException("Input token sequence must be non-empty.", nameof(input));
        }

        var tokenIds = new int[input.Length];
        for (int i = 0; i < input.Length; i++)
        {
            tokenIds[i] = (int)Math.Round(_numOps.ToDouble(input[i]));
        }

        _sequenceGate.Wait();
        try
        {
            ThrowIfDisposed();
            return _model.NextTokenLogits(tokenIds);
        }
        finally
        {
            _sequenceGate.Release();
        }
    }

    /// <inheritdoc/>
    public Matrix<T> PredictBatch(Matrix<T> inputs)
    {
        Guard.NotNull(inputs);
        ThrowIfDisposed();
        if (inputs.Rows == 0 || inputs.Columns == 0)
        {
            throw new ArgumentException("Input batch matrix must be non-empty.", nameof(inputs));
        }

        var output = new Matrix<T>(inputs.Rows, _model.VocabularySize);
        var tokenIds = new int[inputs.Columns];

        _sequenceGate.Wait();
        try
        {
            ThrowIfDisposed();
            for (int r = 0; r < inputs.Rows; r++)
            {
                for (int c = 0; c < inputs.Columns; c++)
                {
                    tokenIds[c] = (int)Math.Round(_numOps.ToDouble(inputs[r, c]));
                }

                var logits = _model.NextTokenLogits(tokenIds);
                int copyLen = Math.Min(logits.Length, output.Columns);
                for (int j = 0; j < copyLen; j++)
                {
                    output[r, j] = logits[j];
                }
            }
        }
        finally
        {
            _sequenceGate.Release();
        }

        return output;
    }

    /// <inheritdoc/>
    public Tensor<T> Forward(Tensor<T> inputTokenIds)
    {
        Guard.NotNull(inputTokenIds);
        ThrowIfDisposed();

        int length = inputTokenIds.Length;
        if (length == 0)
        {
            throw new ArgumentException("Input token tensor must be non-empty.", nameof(inputTokenIds));
        }

        var tokenIds = new int[length];
        var flat = inputTokenIds.ToArray();
        for (int i = 0; i < length; i++)
        {
            tokenIds[i] = (int)Math.Round(_numOps.ToDouble(flat[i]));
        }

        Vector<T> logits;
        _sequenceGate.Wait();
        try
        {
            ThrowIfDisposed();
            logits = _model.NextTokenLogits(tokenIds);
        }
        finally
        {
            _sequenceGate.Release();
        }

        var result = new Tensor<T>(new[] { 1, logits.Length });
        for (int i = 0; i < logits.Length; i++)
        {
            result[0, i] = logits[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public async Task<GenerationResult<T>> GenerateIncrementalAsync(
        GenerationRequest<T> request,
        CancellationToken cancellationToken = default)
    {
        Guard.NotNull(request);
        ThrowIfDisposed();

        ValidateIncrementalRequest(request);

        long seqId = Interlocked.Increment(ref _sequenceCounter);
        var queueSw = Stopwatch.StartNew();
        await _sequenceGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        var queueTime = queueSw.Elapsed;

        try
        {
            ThrowIfDisposed();
            return await Task.Run(() => RunIncrementalCore(seqId, queueTime, request, cancellationToken), cancellationToken)
                .ConfigureAwait(false);
        }
        finally
        {
            _sequenceGate.Release();
        }
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<int> StreamGenerationAsync(
        GenerationRequest<T> request,
        int eosTokenId,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        Guard.NotNull(request);
        ThrowIfDisposed();

        ValidateIncrementalRequest(request);

        // Limit lookahead so a slow consumer (or one that stops after a match) cannot
        // accumulate a whole unused response while holding the shared cache.
        using var lifetime = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var channel = Channel.CreateBounded<int>(new BoundedChannelOptions(1)
        {
            SingleReader = true,
            SingleWriter = true
        });

        var producerTask = Task.Run(async () =>
        {
            try
            {
                await _sequenceGate.WaitAsync(lifetime.Token).ConfigureAwait(false);
                try
                {
                    ThrowIfDisposed();
                    await ProduceIncrementalTokensAsync(request, eosTokenId, channel.Writer, lifetime.Token)
                        .ConfigureAwait(false);
                }
                finally
                {
                    _sequenceGate.Release();
                }
                channel.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                // Includes cancellation while queued. Never leave the reader waiting.
                channel.Writer.TryComplete(ex);
            }
        });

        try
        {
            await foreach (int token in channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                cancellationToken.ThrowIfCancellationRequested();
                yield return token;
            }
        }
        finally
        {
            lifetime.Cancel();
            await producerTask.ConfigureAwait(false);
        }
    }

    private void ValidateIncrementalRequest(GenerationRequest<T> request)
    {
        if (_incrementalModel is null)
        {
            throw new NotSupportedException($"Model '{ModelName}' does not implement IIncrementalCausalLanguageModel<T>.");
        }

        if (request.PromptTokenIds is null || request.PromptTokenIds.Count == 0)
        {
            throw new ArgumentException("PromptTokenIds must be non-empty.", nameof(request));
        }
    }

    private GenerationResult<T> RunIncrementalCore(
        long sequenceId,
        TimeSpan queueTime,
        GenerationRequest<T> request,
        CancellationToken cancellationToken)
    {
        var incremental = _incrementalModel;
        if (incremental is null)
        {
            throw new NotSupportedException($"Model '{ModelName}' does not support incremental generation.");
        }

        var genSw = Stopwatch.StartNew();
        var prompt = request.PromptTokenIds;
        var allTokens = new List<int>(prompt.Count + Math.Max(0, request.MaxNewTokens));
        allTokens.AddRange(prompt);
        var generated = new List<int>(Math.Max(0, request.MaxNewTokens));
        var logProbs = request.IncludeLogProbs ? new List<PositionLogProbs>(Math.Max(0, request.MaxNewTokens)) : null;

        int eos = request.EosTokenId ?? ContinuousBatcherConfig.DefaultEosTokenId;
        var rng = request.Seed is { } seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        var counts = BuildTokenCounts(prompt);
        var scores = new float[_model.VocabularySize];
        var finishReason = StopReason.MaxLength;

        incremental.ResetCache();
        try
        {
            if (request.MaxNewTokens <= 0)
            {
                return BuildResult(sequenceId, allTokens, generated, logProbs, StopReason.MaxLength, queueTime, genSw.Elapsed);
            }

            cancellationToken.ThrowIfCancellationRequested();
            Vector<T> logits = incremental.StartSequence(prompt);

            for (int step = 0; step < request.MaxNewTokens; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                int nextToken = SampleNextToken(logits, scores, request, counts, rng, out var posLogProbs);

                if (IsStopToken(nextToken, eos, request.StopTokenIds))
                {
                    finishReason = StopReason.EndOfSequence;
                    break;
                }

                generated.Add(nextToken);
                allTokens.Add(nextToken);
                request.OnTokenGenerated?.Invoke(nextToken);

                if (logProbs is not null && posLogProbs is not null)
                {
                    logProbs.Add(posLogProbs);
                }

                if (request.Constraint is not null)
                {
                    request.Constraint.Accept(nextToken);
                    if (request.Constraint.IsTerminal)
                    {
                        finishReason = StopReason.EndOfSequence;
                        break;
                    }
                }

                IncrementCount(counts, nextToken);

                if (step + 1 < request.MaxNewTokens)
                {
                    logits = incremental.AppendToken(nextToken);
                }
            }
        }
        finally
        {
            incremental.ResetCache();
        }

        return BuildResult(sequenceId, allTokens, generated, logProbs, finishReason, queueTime, genSw.Elapsed);
    }

    private async Task ProduceIncrementalTokensAsync(
        GenerationRequest<T> request,
        int eosTokenId,
        ChannelWriter<int> writer,
        CancellationToken cancellationToken)
    {
        var incremental = _incrementalModel;
        if (incremental is null || request.MaxNewTokens <= 0)
        {
            return;
        }

        var prompt = request.PromptTokenIds;
        var rng = request.Seed is { } seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        var counts = BuildTokenCounts(prompt);
        var scores = new float[_model.VocabularySize];

        incremental.ResetCache();
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            Vector<T> logits = incremental.StartSequence(prompt);

            for (int step = 0; step < request.MaxNewTokens; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                int nextToken = SampleNextToken(logits, scores, request, counts, rng, out _);

                if (IsStopToken(nextToken, eosTokenId, request.StopTokenIds))
                {
                    break;
                }

                await writer.WriteAsync(nextToken, cancellationToken).ConfigureAwait(false);
                request.OnTokenGenerated?.Invoke(nextToken);
                cancellationToken.ThrowIfCancellationRequested();

                if (request.Constraint is not null)
                {
                    request.Constraint.Accept(nextToken);
                    if (request.Constraint.IsTerminal)
                    {
                        break;
                    }
                }

                IncrementCount(counts, nextToken);

                if (step + 1 < request.MaxNewTokens)
                {
                    logits = incremental.AppendToken(nextToken);
                }
            }
        }
        finally
        {
            incremental.ResetCache();
        }
    }

    private int SampleNextToken(
        Vector<T> logits,
        float[] scores,
        GenerationRequest<T> request,
        Dictionary<int, int> tokenCounts,
        Random rng,
        out PositionLogProbs? positionLogProbs)
    {
        int vocab = Math.Min(logits.Length, scores.Length);
        for (int i = 0; i < vocab; i++)
        {
            scores[i] = (float)_numOps.ToDouble(logits[i]);
        }

        // Apply repetition / frequency / presence penalties.
        float repPenalty = request.RepetitionPenalty;
        float freqPenalty = request.FrequencyPenalty;
        float presPenalty = request.PresencePenalty;
        if (repPenalty != 1.0f || freqPenalty != 0.0f || presPenalty != 0.0f)
        {
            foreach (var kv in tokenCounts)
            {
                int id = kv.Key;
                if (id < 0 || id >= vocab) continue;
                float s = scores[id];
                if (repPenalty > 0.0f && repPenalty != 1.0f)
                {
                    s = s > 0.0f ? s / repPenalty : s * repPenalty;
                }
                if (freqPenalty != 0.0f)
                {
                    s -= freqPenalty * kv.Value;
                }
                if (presPenalty != 0.0f)
                {
                    s -= presPenalty;
                }
                scores[id] = s;
            }
        }

        // Apply additive logit bias before constraints.
        if (request.LogitBias is { Count: > 0 } bias)
        {
            foreach (var kv in bias)
            {
                if (kv.Key >= 0 && kv.Key < vocab)
                {
                    scores[kv.Key] += kv.Value;
                }
            }
        }

        // Apply structured-output constraint mask in place.
        request.Constraint?.ApplyMask(scores.AsSpan(0, vocab));

        float temperature = request.Temperature;
        int chosen = -1;
        float best = float.NegativeInfinity;
        for (int i = 0; i < vocab; i++)
        {
            if (!float.IsFinite(scores[i]))
            {
                // Keep unusable logits out of both the sampler and log probabilities.
                scores[i] = float.NegativeInfinity;
            }
            else if (scores[i] > best)
            {
                best = scores[i];
                chosen = i;
            }
        }

        if (chosen < 0)
        {
            throw new InvalidOperationException(
                $"Model '{ModelName}' produced no selectable token after penalties, bias, and constraints.");
        }

        if (temperature <= 0.0f)
        {
            positionLogProbs = request.IncludeLogProbs
                ? ComputePositionLogProbs(scores, vocab, chosen, 1.0f, request.TopLogProbs)
                : null;
            return chosen;
        }

        // Temperature-scaled softmax with optional TopK, MinP, TopP filtering.
        var candidates = new List<(int Id, double Prob)>(vocab);
        double sum = 0.0;
        for (int i = 0; i < vocab; i++)
        {
            double p = Math.Exp(((double)scores[i] - best) / temperature);
            if (p > 0.0)
            {
                candidates.Add((i, p));
                sum += p;
            }
        }

        if (candidates.Count == 0 || sum <= 0.0)
        {
            throw new InvalidOperationException($"Model '{ModelName}' produced no selectable token after temperature scaling.");
        }

        if ((request.TopK > 0 && request.TopK < candidates.Count)
            || request.MinP > 0.0f
            || (request.TopP > 0.0f && request.TopP < 1.0f))
        {
            candidates.Sort((a, b) => b.Prob.CompareTo(a.Prob));
        }

        if (request.TopK > 0 && request.TopK < candidates.Count)
        {
            candidates.RemoveRange(request.TopK, candidates.Count - request.TopK);
        }

        if (request.MinP > 0.0f && candidates.Count > 1)
        {
            double threshold = candidates[0].Prob * request.MinP;
            int keep = 1;
            while (keep < candidates.Count && candidates[keep].Prob >= threshold)
            {
                keep++;
            }
            if (keep < candidates.Count)
            {
                candidates.RemoveRange(keep, candidates.Count - keep);
            }
        }

        if (request.TopP > 0.0f && request.TopP < 1.0f && candidates.Count > 1)
        {
            double totalProb = 0.0;
            for (int i = 0; i < candidates.Count; i++) totalProb += candidates[i].Prob;

            double cumulative = 0.0;
            int keep = 0;
            for (int i = 0; i < candidates.Count; i++)
            {
                cumulative += candidates[i].Prob / totalProb;
                keep = i + 1;
                if (cumulative >= request.TopP)
                {
                    break;
                }
            }
            if (keep < candidates.Count)
            {
                candidates.RemoveRange(keep, candidates.Count - keep);
            }
        }

        double filteredSum = 0.0;
        for (int i = 0; i < candidates.Count; i++) filteredSum += candidates[i].Prob;

        double target = rng.NextDouble() * filteredSum;
        double acc = 0.0;
        chosen = candidates[candidates.Count - 1].Id;
        for (int i = 0; i < candidates.Count; i++)
        {
            acc += candidates[i].Prob;
            if (target <= acc)
            {
                chosen = candidates[i].Id;
                break;
            }
        }

        positionLogProbs = request.IncludeLogProbs
            ? ComputePositionLogProbs(scores, vocab, chosen, temperature, request.TopLogProbs)
            : null;
        return chosen;
    }

    private static PositionLogProbs ComputePositionLogProbs(
        float[] scores, int vocab, int chosen, float temperature, int topN)
    {
        double invTemp = temperature > 0.0f ? 1.0 / temperature : 1.0;
        double max = double.NegativeInfinity;
        for (int i = 0; i < vocab; i++)
        {
            double v = scores[i] * invTemp;
            if (v > max) max = v;
        }

        double logSumExp = 0.0;
        for (int i = 0; i < vocab; i++)
        {
            double v = scores[i] * invTemp;
            if (!double.IsNegativeInfinity(v))
            {
                logSumExp += Math.Exp(v - max);
            }
        }
        logSumExp = max + Math.Log(Math.Max(logSumExp, double.Epsilon));

        var record = new PositionLogProbs
        {
            TokenId = chosen,
            LogProb = (float)(scores[chosen] * invTemp - logSumExp)
        };

        if (topN > 0)
        {
            int k = Math.Min(topN, vocab);
            var top = new List<TokenLogProb>(vocab);
            for (int i = 0; i < vocab; i++)
            {
                top.Add(new TokenLogProb
                {
                    TokenId = i,
                    LogProb = (float)(scores[i] * invTemp - logSumExp)
                });
            }
            top.Sort((a, b) => b.LogProb.CompareTo(a.LogProb));
            if (top.Count > k)
            {
                top.RemoveRange(k, top.Count - k);
            }
            record.TopLogProbs = top;
        }

        return record;
    }

    private static GenerationResult<T> BuildResult(
        long sequenceId,
        List<int> allTokens,
        List<int> generated,
        List<PositionLogProbs>? logProbs,
        StopReason finishReason,
        TimeSpan queueTime,
        TimeSpan generationTime)
    {
        double? tps = generationTime.TotalSeconds > 0.0 && generated.Count > 0
            ? generated.Count / generationTime.TotalSeconds
            : null;

        return new GenerationResult<T>
        {
            SequenceId = sequenceId,
            TokenIds = allTokens,
            GeneratedTokens = generated,
            GeneratedLength = generated.Count,
            FinishReason = finishReason,
            QueueTime = queueTime,
            GenerationTime = generationTime,
            TokensPerSecond = tps,
            LogProbs = logProbs
        };
    }

    private static Dictionary<int, int> BuildTokenCounts(IReadOnlyList<int> prompt)
    {
        var counts = new Dictionary<int, int>(prompt.Count);
        for (int i = 0; i < prompt.Count; i++)
        {
            IncrementCount(counts, prompt[i]);
        }
        return counts;
    }

    private static void IncrementCount(Dictionary<int, int> counts, int tokenId)
    {
        counts.TryGetValue(tokenId, out int current);
        counts[tokenId] = current + 1;
    }

    private static bool IsStopToken(int token, int eos, IReadOnlyCollection<int>? stopTokenIds)
        => token == eos || (stopTokenIds is not null && stopTokenIds.Contains(token));

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            throw new ObjectDisposedException(nameof(CausalLanguageModelServableAdapter<T>));
        }
    }

    /// <summary>Rejects new and queued requests while allowing the active request to finish.</summary>
    public void Dispose()
    {
        // We never access AvailableWaitHandle. Let the managed gate drain naturally.
        // Disposing it concurrently could strand waiters and break the active Release.
        Interlocked.Exchange(ref _disposed, 1);
    }
}
