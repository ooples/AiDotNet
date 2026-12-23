using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// The Perceiver Resampler of Flamingo (Alayrac et al. 2022, arXiv:2204.14198, Sec. 2.1 and App. A.1.1): a fixed number
/// of learned vectors reads an input of any length.
/// </summary>
/// <remarks>
/// Each layer lets the learned vectors attend to the input joined with themselves, then applies a feed-forward network,
/// both added to their input. The feed-forward network is four times as wide and uses the squared ReLU (App. B.1.1).
/// Normalizing the input of each step is this library's choice; the paper's pseudo-code doesn't show it.
/// </remarks>
internal sealed class PerceiverResampler<T>
{
    private sealed record Block(SpeechNorm<T> LatentNorm, SpeechNorm<T> SourceNorm, SpeechAttention<T> Attention,
        SpeechNorm<T> FeedForwardNorm, SpeechAffine<T> Widen, SpeechAffine<T> Narrow);

    private const double Deviation = 0.02;
    private readonly IEngine _engine;
    private readonly int _latents;
    private readonly int _width;
    private readonly BiasFreeLinearLayer<T> _queries;
    private readonly List<Block> _blocks = new();

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives the parameters.</param>
    /// <param name="width">The width of the input and output vectors.</param>
    /// <param name="latents">The number of output vectors.</param>
    /// <param name="depth">The number of layers.</param>
    /// <param name="heads">The attention heads.</param>
    /// <param name="random">The stream of the starting weights.</param>
    /// <param name="feedForwardMultiple">The feed-forward network's width as a multiple of <paramref name="width"/>.</param>
    public PerceiverResampler(IEngine engine, List<LayerBase<T>> layers, int width, int latents, int depth, int heads, Random random,
        int feedForwardMultiple = 4)
    {
        if (latents <= 0) throw new ArgumentOutOfRangeException(nameof(latents));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        if (feedForwardMultiple <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardMultiple));
        _engine = engine;
        _latents = latents;
        _width = width;
        _queries = SpeechParameters<T>.Normal(layers, latents, width, Deviation, random);
        for (int i = 0; i < depth; i++)
            _blocks.Add(new Block(new SpeechNorm<T>(engine, layers, width), new SpeechNorm<T>(engine, layers, width),
                new SpeechAttention<T>(engine, layers, width, heads, Deviation, Deviation, random), new SpeechNorm<T>(engine, layers, width),
                new SpeechAffine<T>(engine, layers, width, feedForwardMultiple * width, Deviation, random),
                new SpeechAffine<T>(engine, layers, feedForwardMultiple * width, width, Deviation, random)));
    }

    /// <summary>Turns <c>[batch, length, width]</c> into <c>[batch, latents, width]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> source)
    {
        var x = _engine.TensorBroadcastTo(_engine.Reshape(SpeechParameters<T>.Read(_queries), new[] { 1, _latents, _width }),
            new[] { source.Shape[0], _latents, _width });
        foreach (var block in _blocks)
        {
            var latents = block.LatentNorm.Forward(x);
            var read = _engine.TensorConcatenate(new[] { block.SourceNorm.Forward(source), latents }, 1);
            x = _engine.TensorAdd(x, block.Attention.Forward(latents, read));
            var positive = _engine.ReLU(block.Widen.Forward(block.FeedForwardNorm.Forward(x)));
            x = _engine.TensorAdd(x, block.Narrow.Forward(_engine.TensorMultiply(positive, positive)));
        }
        return x;
    }
}

/// <summary>
/// The conditioning encoder of XTTS (Casanova et al. 2024, arXiv:2406.04904, Sec. 2): attention layers over a mel
/// spectrogram, then a Perceiver Resampler, so that every recording gives the same number of vectors.
/// </summary>
/// <remarks>
/// The paper names attention layers only, so these have no feed-forward network. The projection of the mel bands and the
/// normalization before each layer are this library's choice.
/// </remarks>
internal sealed class SpeechConditioningEncoder<T>
{
    private const double Deviation = 0.02;
    private readonly IEngine _engine;
    private readonly SpeechAffine<T> _input;
    private readonly List<(SpeechNorm<T> Norm, SpeechAttention<T> Attention)> _blocks = new();
    private readonly PerceiverResampler<T> _resampler;

    public SpeechConditioningEncoder(IEngine engine, List<LayerBase<T>> layers, int melChannels, int width, int attentionLayers, int heads,
        int latents, int resamplerDepth, Random random)
    {
        _engine = engine;
        _input = new SpeechAffine<T>(engine, layers, melChannels, width, Deviation, random);
        for (int i = 0; i < attentionLayers; i++)
            _blocks.Add((new SpeechNorm<T>(engine, layers, width), new SpeechAttention<T>(engine, layers, width, heads, Deviation, Deviation, random)));
        _resampler = new PerceiverResampler<T>(engine, layers, width, latents, resamplerDepth, heads, random);
    }

    /// <summary>Turns a mel spectrogram <c>[batch, frames, melChannels]</c> into <c>[batch, latents, width]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> mel)
    {
        var x = _input.Forward(mel);
        foreach (var (norm, attention) in _blocks)
        {
            var y = norm.Forward(x);
            x = _engine.TensorAdd(x, attention.Forward(y, y));
        }
        return _resampler.Forward(x);
    }
}
