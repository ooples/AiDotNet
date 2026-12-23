using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>The sizes of a <see cref="CausalSpeechDecoder{T}"/>.</summary>
internal sealed record CausalSpeechDecoderConfiguration
{
    /// <summary>The vectors' width.</summary>
    public int Width { get; init; } = 1024;

    /// <summary>The number of blocks.</summary>
    public int Layers { get; init; } = 30;

    /// <summary>The attention heads.</summary>
    public int Heads { get; init; } = 16;

    /// <summary>The text tokens, without the begin and end tokens this decoder adds.</summary>
    public int TextTokens { get; init; }

    /// <summary>The audio codes, without the begin and end tokens this decoder adds.</summary>
    public int AudioCodes { get; init; }

    /// <summary>The longest text, without its begin and end tokens.</summary>
    public int MaxTextLength { get; init; }

    /// <summary>The most audio codes, without their begin and end tokens.</summary>
    public int MaxAudioLength { get; init; }
}

/// <summary>The keys and values of every block and the number of positions they cover.</summary>
internal sealed class CausalSpeechDecoderCache<T>
{
    internal List<SpeechAttentionCache<T>> Blocks { get; } = new();
    internal int Length { get; set; }
}

/// <summary>
/// A GPT-2 decoder that reads conditioning vectors and text and writes audio codes (Tortoise, Betker 2023,
/// arXiv:2305.07243, App. B.2; XTTS, arXiv:2406.04904, Sec. 2).
/// </summary>
/// <remarks>
/// The sequence is <c>conditioning, begin text, text, end text, begin audio, codes, end audio</c>. Text and audio have
/// their own tables, learned positions and output layers. The blocks are GPT-2's: normalization before the attention and
/// before the four times wider GELU network, one more normalization at the end, and starting weights of deviation 0.02,
/// divided by the square root of the number of residual layers where a residual layer ends.
/// </remarks>
internal sealed class CausalSpeechDecoder<T>
{
    private sealed record Block(SpeechNorm<T> AttentionNorm, SpeechAttention<T> Attention, SpeechNorm<T> FeedForwardNorm,
        SpeechAffine<T> Widen, SpeechAffine<T> Narrow);

    private const double Deviation = 0.02;
    private readonly IEngine _engine;
    private readonly CausalSpeechDecoderConfiguration _c;
    private readonly BiasFreeLinearLayer<T> _text;
    private readonly BiasFreeLinearLayer<T> _audio;
    private readonly BiasFreeLinearLayer<T> _textPositions;
    private readonly BiasFreeLinearLayer<T> _audioPositions;
    private readonly List<Block> _blocks = new();
    private readonly SpeechNorm<T> _norm;
    private readonly SpeechAffine<T> _textHead;
    private readonly SpeechAffine<T> _audioHead;

    public CausalSpeechDecoder(IEngine engine, List<LayerBase<T>> layers, CausalSpeechDecoderConfiguration configuration, Random random)
    {
        _engine = engine;
        _c = configuration;
        int width = _c.Width;
        double residual = Deviation / Math.Sqrt(2.0 * _c.Layers);
        _text = SpeechParameters<T>.Normal(layers, _c.TextTokens + 2, width, Deviation, random);
        _audio = SpeechParameters<T>.Normal(layers, _c.AudioCodes + 2, width, Deviation, random);
        _textPositions = SpeechParameters<T>.Normal(layers, _c.MaxTextLength + 2, width, Deviation, random);
        _audioPositions = SpeechParameters<T>.Normal(layers, _c.MaxAudioLength + 2, width, Deviation, random);
        for (int i = 0; i < _c.Layers; i++)
            _blocks.Add(new Block(new SpeechNorm<T>(engine, layers, width),
                new SpeechAttention<T>(engine, layers, width, _c.Heads, Deviation, residual, random), new SpeechNorm<T>(engine, layers, width),
                new SpeechAffine<T>(engine, layers, width, 4 * width, Deviation, random),
                new SpeechAffine<T>(engine, layers, 4 * width, width, residual, random)));
        _norm = new SpeechNorm<T>(engine, layers, width);
        _textHead = new SpeechAffine<T>(engine, layers, width, _c.TextTokens + 2, Deviation, random);
        _audioHead = new SpeechAffine<T>(engine, layers, width, _c.AudioCodes + 2, Deviation, random);
    }

    public int BeginText => _c.TextTokens;

    public int EndText => _c.TextTokens + 1;

    public int BeginAudio => _c.AudioCodes;

    public int EndAudio => _c.AudioCodes + 1;

    /// <summary>The text between its begin and end tokens.</summary>
    public int[] WrapText(IReadOnlyList<int> text)
    {
        if (text.Count > _c.MaxTextLength)
            throw new ArgumentException($"The text has {text.Count} tokens; the decoder reads at most {_c.MaxTextLength}.", nameof(text));
        Check(text, _c.TextTokens, "text token");
        return new[] { BeginText }.Concat(text).Concat(new[] { EndText }).ToArray();
    }

    /// <summary>The codes between their begin and end tokens.</summary>
    public int[] WrapAudio(IReadOnlyList<int> codes)
    {
        if (codes.Count > _c.MaxAudioLength)
            throw new ArgumentException($"The recording has {codes.Count} codes; the decoder reads at most {_c.MaxAudioLength}.", nameof(codes));
        Check(codes, _c.AudioCodes, "audio code");
        return new[] { BeginAudio }.Concat(codes).Concat(new[] { EndAudio }).ToArray();
    }

    /// <summary>Embeds text tokens, begin and end included, as <c>[1, tokens, width]</c>.</summary>
    public Tensor<T> EmbedText(int[] tokens) => Embed(_text, _textPositions, tokens, 0);

    /// <summary>Embeds audio codes, begin and end included, whose first one stands at <paramref name="position"/>.</summary>
    public Tensor<T> EmbedAudio(int[] codes, int position = 0) => Embed(_audio, _audioPositions, codes, position);

    /// <summary>The normalized activations <c>[batch, length, width]</c> after the last block.</summary>
    public Tensor<T> Forward(Tensor<T> x, CausalSpeechDecoderCache<T>? cache = null)
    {
        int past = cache?.Length ?? 0, length = x.Shape[1];
        if (cache is not null)
            while (cache.Blocks.Count < _blocks.Count) cache.Blocks.Add(new SpeechAttentionCache<T>());
        var bias = length == 1 ? null : SpeechAttention<T>.CausalBias(past, length);
        for (int i = 0; i < _blocks.Count; i++)
        {
            var block = _blocks[i];
            var y = block.AttentionNorm.Forward(x);
            x = _engine.TensorAdd(x, block.Attention.Forward(y, y, bias, cache?.Blocks[i]));
            x = _engine.TensorAdd(x, block.Narrow.Forward(_engine.GELU(block.Widen.Forward(block.FeedForwardNorm.Forward(x)))));
        }
        if (cache is not null) cache.Length = past + length;
        return _norm.Forward(x);
    }

    public Tensor<T> TextLogits(Tensor<T> hidden) => _textHead.Forward(hidden);

    public Tensor<T> AudioLogits(Tensor<T> hidden) => _audioHead.Forward(hidden);

    private Tensor<T> Embed(BiasFreeLinearLayer<T> table, BiasFreeLinearLayer<T> positions, int[] ids, int first)
    {
        var places = Enumerable.Range(first, ids.Length).ToArray();
        var sum = _engine.TensorAdd(SpeechParameters<T>.Look(_engine, table, ids), SpeechParameters<T>.Look(_engine, positions, places));
        return _engine.Reshape(sum, new[] { 1, ids.Length, _c.Width });
    }

    private static void Check(IReadOnlyList<int> ids, int count, string name)
    {
        for (int i = 0; i < ids.Count; i++)
            if (ids[i] < 0 || ids[i] >= count)
                throw new ArgumentException($"The {name} {ids[i]} at position {i} is outside 0 to {count - 1}.", nameof(ids));
    }
}
