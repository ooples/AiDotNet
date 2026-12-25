using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.StyleEmotion;

namespace AiDotNet.TextToSpeech.EndToEnd;

/// <summary>The released Kokoro-82M neural graph: shared ALBERT, duration/prosody predictors,
/// phoneme encoder and style-conditioned harmonic iSTFTNet. This model has no style diffusion.</summary>
internal sealed class KokoroCore<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly AlbertNetwork<T> _bert;
    private readonly DenseLayer<T> _bertProjection;
    private readonly StyleTtsTextEncoder<T> _text;
    private readonly StyleTtsProsodyPredictor<T> _prosody;
    private readonly StyleTts2Decoder<T> _decoder;
    private readonly List<LayerBase<T>> _layers = new();
    private readonly Random _random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2294);
    public IReadOnlyList<LayerBase<T>> Layers => _layers;
    internal int? SynthesisSeed { get; set; }

    internal KokoroCore(IEngine engine, bool originalFloat32Buffers = true, KokoroOptions? options = null)
    {
        options ??= new KokoroOptions();
        _constructionEngine = engine;
        _bert = new AlbertNetwork<T>(engine, _layers, new AlbertConfiguration
        {
            VocabSize = 178, EmbeddingSize = 128, Hidden = 768, Layers = 12, Heads = options.NumHeads,
            Intermediate = options.FilterChannels, MaxPositions = 512, Dropout = 0
        });
        _bertProjection = StyleTtsOps.Own(_layers, StyleTtsOps.Linear<T>(512));
        _prosody = new StyleTtsProsodyPredictor<T>(engine, _layers, 128, 512, options.NumDecoderLayers, options.DropoutRate, 50);
        _text = new StyleTtsTextEncoder<T>(engine, _layers, 512, 5, options.NumEncoderLayers, 178);
        _decoder = new StyleTts2Decoder<T>(engine, _layers, StyleTts2DecoderType.IstftNet,
            512, 128, 1024, 64, new[] { 3, 7, 11 }, new[] { 10, 6 }, 512,
            new[] { new[] { 1, 3, 5 }, new[] { 1, 3, 5 }, new[] { 1, 3, 5 } }, new[] { 20, 12 }, 20, 5, 24000);
        _decoder.Generator.Source.UseFloat32NoiseAmplitude = originalFloat32Buffers;
        var window = originalFloat32Buffers ? KokoroSignalBuffers.HannFloat32() : null;
        _decoder.Generator.SourceSpectrumTransform = new KokoroHarmonicStft<T>(window: window).Forward;
        if (window is not null) _decoder.Generator.LoadSynthesisWindow(window);
    }

    internal bool StochasticExcitation
    {
        get => _decoder.Generator.Source.Stochastic;
        set => _decoder.Generator.Source.Stochastic = value;
    }

    internal void SetExcitationDraws(double[] initialPhases, double[] gaussianNoise)
    {
        _decoder.Generator.Source.InitialPhases = initialPhases;
        _decoder.Generator.Source.GaussianNoise = gaussianNoise;
    }

    public (Tensor<T> Audio, int[] Durations, Tensor<T> Bert, Tensor<T> Projected,
        Tensor<T> DurationLogits, Tensor<T> Pitch, Tensor<T> Energy, Tensor<T> Text) Forward(
        IReadOnlyList<int> tokens, Tensor<T> referenceStyle, double speed = 1, bool training = false)
    {
        if (tokens.Count == 0 || tokens.Count > 512 || tokens.Any(token => token < 0 || token >= 178))
            throw new ArgumentException("Kokoro accepts 1–512 phoneme IDs in [0,178).", nameof(tokens));
        if (referenceStyle.Length != 256) throw new ArgumentException("Kokoro requires its 256-value voice style.", nameof(referenceStyle));
        if (double.IsNaN(speed) || double.IsInfinity(speed) || speed <= 0) throw new ArgumentOutOfRangeException(nameof(speed));
        int length = tokens.Count;
        var random = SynthesisSeed is { } seed ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed) : _random;
        var style = _engine.Reshape(referenceStyle, new[] { 1, 256 });
        var acoustic = _engine.TensorSlice(style, new[] { 0, 0 }, new[] { 1, 128 });
        var prosodic = _engine.TensorSlice(style, new[] { 0, 128 }, new[] { 1, 128 });
        var bert = _bert.Encode(tokens, training, random);
        var projected = _bertProjection.Forward(bert);
        var encoded = _prosody.EncodeText(_engine.Reshape(_engine.TensorTranspose(projected),
            new[] { 1, 512, length }), prosodic, training, random);
        var logits = _prosody.Durations(encoded, training, random);
        var probabilities = _engine.Sigmoid(logits);
        var operations = MathHelper.GetNumericOperations<T>();
        var durations = new int[length];
        var binProbabilities = ConversionsHelper.ToDoubles<T>(probabilities.ToArray());
        int width = probabilities.Shape[1];
        for (int i = 0; i < length; i++)
        {
            double sum = 0;
            for (int bin = 0; bin < 50; bin++) sum += binProbabilities[i * width + bin];
            durations[i] = Math.Max(1, checked((int)Math.Round(sum / speed, MidpointRounding.ToEven)));
        }
        int frames = checked(durations.Sum());
        var alignmentValues = new T[length * frames];
        T one = operations.One;
        int frame = 0;
        for (int token = 0; token < length; token++)
            for (int i = 0; i < durations[token]; i++) alignmentValues[token * frames + frame++] = one;
        var alignment = new Tensor<T>(alignmentValues, new[] { length, frames });
        var aligned = _engine.Reshape(_engine.TensorMatMul(_engine.TensorTranspose(encoded), alignment),
            new[] { 1, 640, frames });
        var (pitch, energy) = _prosody.Prosody(aligned, prosodic, training, random);
        var text = _text.Forward(TtsIdTensors.From<T>(tokens), training, random);
        var asr = _engine.Reshape(_engine.TensorMatMul(_engine.Reshape(text, new[] { 512, length }), alignment),
            new[] { 1, 512, frames });
        var audio = _decoder.Forward(asr, pitch, energy, acoustic, training, random);
        return (audio, durations, bert, projected, logits, pitch, energy, text);
    }

    public void LoadTorch(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        _bert.LoadTorchWeights(source, "bert.");
        TorchParameters.Linear(_engine, _bertProjection, 768, 512, source, "bert_encoder.weight", "bert_encoder.bias");
        _prosody.Load(source, "predictor");
        _text.Load(source, "text_encoder");
        _decoder.Load(source, "decoder");
    }
}
