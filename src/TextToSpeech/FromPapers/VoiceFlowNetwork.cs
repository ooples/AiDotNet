using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.Classic;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// The parts of VoiceFlow's Fig. 1: text encoder, duration predictor and vector-field estimator, with the ODE solver of
/// Eq. 6. The estimator is Grad-TTS's U-Net, as §3.1 prescribes.
/// </summary>
internal sealed class VoiceFlowNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly T _embeddingScale;
    private readonly EmbeddingLayer<T> _embedding;
    private readonly ResidualConvReluNormLayer<T> _prenet;
    private readonly List<RelativePositionTransformerBlock<T>> _blocks = new();
    private readonly DenseLayer<T> _projection;
    private readonly VariancePredictorLayer<T> _durations;
    private readonly EmbeddingLayer<T>? _speakers;
    private readonly GradTtsScoreEstimator<T> _estimator;

    public VoiceFlowNetwork(IEngine engine, VoiceFlowOptions o)
    {
        _engine = engine;
        _embeddingScale = NumOps.FromDouble(Math.Sqrt(o.HiddenDim));
        _embedding = new EmbeddingLayer<T>(o.VocabSize, o.HiddenDim);
        _prenet = new ResidualConvReluNormLayer<T>(o.HiddenDim, o.PrenetKernelSize, o.PrenetLayers, o.PrenetDropout);
        for (int i = 0; i < o.NumEncoderLayers; i++)
            _blocks.Add(new RelativePositionTransformerBlock<T>(o.HiddenDim, o.NumHeads, o.FeedForwardChannels, o.KernelSize,
                o.DropoutRate, o.RelativeWindow));
        _projection = new DenseLayer<T>(o.MelChannels, new IdentityActivation<T>() as IActivationFunction<T>);
        _durations = new VariancePredictorLayer<T>(o.HiddenDim, o.DurationPredictorChannels, 1, o.KernelSize, o.DropoutRate);
        _speakers = o.NumSpeakers > 1 ? new EmbeddingLayer<T>(o.NumSpeakers, o.HiddenDim) : null;
        _estimator = new GradTtsScoreEstimator<T>(engine, o.EstimatorChannels, o.EstimatorMultipliers, o.TimeScale);

        var encoder = new List<ILayer<T>> { _embedding, _prenet };
        encoder.AddRange(_blocks);
        encoder.Add(_projection);
        EncoderLayers = encoder;
        var components = new List<LayerBase<T>> { _durations };
        if (_speakers is not null) components.Add(_speakers);
        components.AddRange(_estimator.Layers);
        ComponentLayers = components;
    }

    /// <summary>The text encoder, in order.</summary>
    public IReadOnlyList<ILayer<T>> EncoderLayers { get; }

    /// <summary>The layers outside the encoder's chain.</summary>
    public IReadOnlyList<LayerBase<T>> ComponentLayers { get; }

    /// <summary>Encodes phones <c>[phones]</c> into hidden states <c>[phones, hidden]</c> and the latent representation that
    /// conditions the flow, <c>[phones, mel]</c>.</summary>
    public (Tensor<T> Hidden, Tensor<T> Condition) Encode(Tensor<T> tokens, Tensor<T>? speaker)
    {
        var x = _engine.TensorMultiplyScalar(_embedding.Forward(tokens), _embeddingScale);
        x = _prenet.Forward(x);
        foreach (var block in _blocks) x = block.Forward(x);
        if (_speakers is not null)
        {
            if (speaker is null) throw new ArgumentNullException(nameof(speaker), "A model with several speakers needs a speaker id.");
            var row = _engine.Reshape(_speakers.Forward(speaker), new[] { 1, x.Shape[1] });
            x = _engine.TensorAdd(x, _engine.TensorTile(row, new[] { x.Shape[0], 1 }));
        }
        return (x, _projection.Forward(x));
    }

    /// <summary>The logarithm of each phone's duration, <c>[phones]</c>.</summary>
    public Tensor<T> LogDurations(Tensor<T> hidden) => _engine.Reshape(_durations.Forward(hidden), new[] { hidden.Shape[0] });

    /// <summary>The estimated vector field u_θ(x_t, y, t), <c>[frames, mel]</c>.</summary>
    public Tensor<T> Field(Tensor<T> xt, Tensor<T> y, double t, Tensor<T> mask) => _estimator.Estimate(xt, y, t, mask);

    /// <summary>Solves the ODE from t = 0 to 1 with Euler steps (Eq. 6): x ← x + u_θ(x, y, k/N) / N, k = 0 … N − 1.</summary>
    public Tensor<T> Solve(Tensor<T> x0, Tensor<T> y, int steps, Tensor<T> mask)
    {
        var x = x0;
        T step = NumOps.FromDouble(1.0 / steps);
        for (int k = 0; k < steps; k++)
            x = _engine.TensorAdd(x, _engine.TensorMultiplyScalar(Field(x, y, (double)k / steps, mask), step));
        return x;
    }

    /// <summary>Every layer's parameters, one after the other.</summary>
    public Vector<T> CopyParameters()
    {
        var parts = AllLayers().Select(layer => layer.GetParameters().ToArray()).ToArray();
        var all = new T[parts.Sum(p => p.Length)];
        int offset = 0;
        foreach (var part in parts)
        {
            part.AsSpan().CopyTo(all.AsSpan(offset));
            offset += part.Length;
        }
        return new Vector<T>(all);
    }

    /// <summary>Loads what <see cref="CopyParameters"/> returned. The layers must have run once, so that their sizes are
    /// known.</summary>
    public void LoadParameters(Vector<T> parameters)
    {
        var all = parameters.ToArray();
        int offset = 0;
        foreach (var layer in AllLayers())
        {
            int count = layer.GetParameters().Length;
            if (offset + count > all.Length) break;
            layer.SetParameters(new Vector<T>(all.AsSpan(offset, count).ToArray()));
            offset += count;
        }
        if (offset != all.Length || AllLayers().Sum(l => l.GetParameters().Length) != all.Length)
            throw new InvalidOperationException("The stored parameters don't fit this VoiceFlow configuration.");
    }

    private IEnumerable<LayerBase<T>> AllLayers() => EncoderLayers.Cast<LayerBase<T>>().Concat(ComponentLayers);
}
