namespace AiDotNet.Audio.Whisper;

/// <summary>
/// An encoder and a decoder that map whole sequences — an exported ONNX pair, or layers the caller supplied — as the
/// network openai-whisper's transcription loop reads. Neither keeps keys and values, so every step decodes all tokens again.
/// </summary>
internal sealed class WhisperLayerBackend<T> : IWhisperNetwork<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Func<Tensor<T>, Tensor<T>> _encode;
    private readonly Func<Tensor<T>, Tensor<T>, Tensor<T>> _decode;

    /// <param name="encode">Maps a log-mel window <c>[1, mels, frames]</c> to features <c>[1, context, width]</c>.</param>
    /// <param name="decode">Maps token ids <c>[1, tokens]</c> and features to logits <c>[1, tokens, vocabulary]</c>.</param>
    public WhisperLayerBackend(IEngine engine, WhisperDimensions dimensions, Func<Tensor<T>, Tensor<T>> encode, Func<Tensor<T>, Tensor<T>, Tensor<T>> decode)
    {
        _constructionEngine = engine;
        Dimensions = dimensions;
        _encode = encode;
        _decode = decode;
    }

    public WhisperDimensions Dimensions { get; }

    public List<(int Layer, int Head)> AlignmentHeads { get; } = new();

    public Tensor<T> Encode(Tensor<T> mel) => _encode(_engine.Reshape(mel, new[] { 1, Dimensions.Mels, mel.Shape[^1] }));

    public Tensor<T> Logits(IReadOnlyList<int> tokens, Tensor<T> audio, OpenAiWhisperNetwork<T>.Cache? cache = null, List<Tensor<T>>? crossScores = null)
    {
        if (cache is null) return Run(tokens, audio, tokens.Count);
        if (cache.Prefixes is not null && cache.Prefixes.Length != 1) throw new InvalidOperationException("The cache holds several beams.");
        cache.Prefixes ??= new[] { new List<int>() };
        cache.Prefixes[0].AddRange(tokens);
        cache.Length += tokens.Count;
        return Run(cache.Prefixes[0], audio, tokens.Count);
    }

    public Tensor<T> BeamLogits(IReadOnlyList<int> tokens, Tensor<T> audio, OpenAiWhisperNetwork<T>.Cache cache)
    {
        if (cache.Prefixes is null || cache.Prefixes.Length != tokens.Count) throw new InvalidOperationException("The cache does not hold these beams.");
        cache.Length++;
        var rows = new Tensor<T>[tokens.Count];
        for (int b = 0; b < rows.Length; b++)
        {
            cache.Prefixes[b].Add(tokens[b]);
            rows[b] = Run(cache.Prefixes[b], audio, 1);
        }
        return rows.Length == 1 ? rows[0] : _engine.TensorConcatenate(rows, 0);
    }

    public Tensor<T> Logits(Tensor<T> tokens, Tensor<T> audio)
    {
        var logits = _decode(_engine.Reshape(tokens, new[] { 1, tokens.Length }), audio);
        return _engine.Reshape(logits, new[] { tokens.Length, logits.Shape[^1] });
    }

    // Only externally supplied decoder layers have a scalar Tensor<T> input contract.
    // Reject any lossy conversion at that boundary before it reaches the layer.
    internal Tensor<T> DecoderInput(Tensor<int> tokens)
    {
        var ids = tokens.Cast<T>();
        if (WhisperRecognizer<T>.NeedsTokenSelectors && !tokens.ToArray().SequenceEqual(ids.Cast<int>().ToArray()))
            throw new NotSupportedException("Whisper decoder token IDs must be exact. Use float or double for the decoder.");
        return ids;
    }

    // The logits of the last `count` positions, [count, vocabulary].
    private Tensor<T> Run(IReadOnlyList<int> tokens, Tensor<T> audio, int count)
    {
        var ids = DecoderInput(new Tensor<int>(tokens.ToArray(), new[] { 1, tokens.Count }));
        var logits = _decode(ids, audio);
        int vocabulary = logits.Shape[^1];
        var all = _engine.Reshape(logits, new[] { tokens.Count, vocabulary });
        return count == tokens.Count ? all : _engine.TensorSlice(all, new[] { tokens.Count - count, 0 }, new[] { count, vocabulary });
    }
}
