using AiDotNet.ActivationFunctions;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>3D-LLM's network: BLIP-2's querying transformer over a scene's features and Flan-T5. Parameter names are the released
/// checkpoints'.</summary>
internal sealed class ThreeDLlmNetwork<T>
{
    public const int EndToken = 1;

    private readonly IEngine _engine;
    private readonly ThreeDLLMOptions _options;
    private readonly DenseLayer<T> _toLanguage;
    private Tensor<T>? _places;

    public ThreeDLlmNetwork(IEngine engine, List<LayerBase<T>> layers, ThreeDLLMOptions options)
    {
        _engine = engine;
        _options = options;
        Queries = new QFormerNetwork<T>(engine, layers, new QFormerConfiguration
        {
            Queries = options.NumQueries, Hidden = options.QueryDim, Layers = options.QueryLayers, Heads = options.QueryHeads,
            Intermediate = options.QueryFeedForwardDim, EncoderHidden = options.FeatureDim, CrossAttentionFrequency = options.CrossAttentionFrequency,
            Dropout = options.QueryDropoutRate,
        });
        _toLanguage = new DenseLayer<T>(options.DecoderDim, (IActivationFunction<T>)new IdentityActivation<T>());
        layers.Add(_toLanguage);
        TextModel = new T5Seq2Seq<T>(engine, layers, new T5Configuration(options.VocabSize, options.DecoderDim, options.FeedForwardDim, options.KeyValueDim,
            options.NumHeads, options.NumEncoderLayers, options.NumDecoderLayers, Dropout: options.DropoutRate, DecoderStartTokenId: 0, EndTokenId: EndToken,
            GatedGelu: true, TieWordEmbeddings: false, PadTokenId: 0, ExactGelu: true));
        Trained = Queries.OwnLayers.Append(_toLanguage).Append(TextModel.Shared).Append(TextModel.LanguageModelHead ?? throw new InvalidOperationException()).ToList();
    }

    public QFormerNetwork<T> Queries { get; }

    public T5Seq2Seq<T> TextModel { get; }

    /// <summary>The layers training changes: all but the language model between its token table and its head.</summary>
    public IReadOnlyList<LayerBase<T>> Trained { get; }

    /// <summary>The rows <c>[NumQueries, DecoderDim]</c> the language model reads for a scene <c>[points, 3 + FeatureDim]</c>.</summary>
    public Tensor<T> Encode(Tensor<T> scene)
    {
        int points = scene.Shape[0], width = _options.FeatureDim, axis = width / 3;
        var features = _engine.TensorNarrow(scene, 1, 3, width);
        if (axis > 0)
        {
            var parts = Enumerable.Range(0, 3).Select(a => _engine.TensorIndexSelect(Places(axis),
                new Tensor<int>(Along(scene, a), new[] { points }), 0)).ToList();
            // The widths that do not divide by three leave the last features as they are.
            if (width > 3 * axis) parts.Add(new Tensor<T>(new[] { points, width - 3 * axis }));
            features = _engine.TensorAdd(features, _engine.TensorConcatenate(parts.ToArray(), 1));
        }
        var read = Queries.Forward(_engine.Reshape(features, new[] { 1, points, width }));
        return _toLanguage.Forward(_engine.Reshape(read, new[] { _options.NumQueries, _options.QueryDim }));
    }

    // The points' places along an axis, without their fractions.
    private int[] Along(Tensor<T> scene, int axis)
    {
        var values = ConversionsHelper.ToDoubles<T>(_engine.TensorNarrow(scene, 1, axis, 1).ToArray());
        foreach (double value in values)
            if (!(value > -1 && value < _options.GridSize))
                throw new ArgumentException($"A point's place is {value}, outside the grid [0, {_options.GridSize}). Divide the scene into that many steps per axis first.", nameof(scene));
        return Array.ConvertAll(values, value => (int)value);
    }

    // Sines and cosines in turn (the package positional_encodings, PositionalEncoding1D), scaled: [GridSize, width].
    private Tensor<T> Places(int width)
    {
        if (_places is not null) return _places;
        int channels = 2 * ((width + 1) / 2);
        var values = new double[_options.GridSize * width];
        for (int place = 0; place < _options.GridSize; place++)
            for (int i = 0; i < width; i++)
            {
                double angle = place / Math.Pow(10000, (double)(i / 2 * 2) / channels);
                values[place * width + i] = _options.PositionScale * (i % 2 == 0 ? Math.Sin(angle) : Math.Cos(angle));
            }
        return _places = new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { _options.GridSize, width });
    }

    /// <summary>Loads the querying transformer and what follows it.</summary>
    public void LoadQueries(TorchTensorSource source)
    {
        Queries.LoadTorchWeights(source.WithNames(name => QFormerNetwork<T>.LavisNames(name)));
        TorchParameters.Linear(_engine, _toLanguage, _options.QueryDim, _options.DecoderDim, source, "t5_proj.weight", "t5_proj.bias");
    }

    /// <summary>Loads the language model, whose names begin with <c>t5_model.</c>.</summary>
    public void LoadTextModel(TorchTensorSource source) => TextModel.LoadHuggingFaceWeights(source.WithPrefix("t5_model."));

    /// <summary>The untrained weights before the language model: BLIP-2's normal N(0, 0.02²) for the querying transformer and PyTorch's
    /// uniform ±1/√QueryDim for the layer after it.</summary>
    public static TorchTensorSource InitialQueries(ThreeDLLMOptions options, Random random)
    {
        var queries = QFormerNetwork<T>.InitialWeights(random);
        double bound = 1.0 / Math.Sqrt(options.QueryDim);
        var linear = Uniform(random, bound);
        return new Split(name => name.StartsWith("t5_proj.", StringComparison.Ordinal), linear, queries);
    }

    /// <summary>The untrained rows of tokens a published language model does not have, as resizing leaves them: PyTorch's N(0, 1) in
    /// the token table and uniform ±1/√DecoderDim in the head.</summary>
    public static TorchTensorSource InitialTokens(ThreeDLLMOptions options, Random random) => new Split(
        name => name.EndsWith("lm_head.weight", StringComparison.Ordinal), Uniform(random, 1.0 / Math.Sqrt(options.DecoderDim)),
        TorchTensorSource.Generated((_, _, _, values) =>
        {
            for (int i = 0; i < values.Length; i++)
                values[i] = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        }));

    private static TorchTensorSource Uniform(Random random, double bound) => TorchTensorSource.Generated((_, _, _, values) =>
    {
        for (int i = 0; i < values.Length; i++) values[i] = bound * (2 * random.NextDouble() - 1);
    });

    private sealed class Split : TorchTensorSource
    {
        private readonly Func<string, bool> _isFirst;
        private readonly TorchTensorSource _first, _second;

        public Split(Func<string, bool> isFirst, TorchTensorSource first, TorchTensorSource second) => (_isFirst, _first, _second) = (isFirst, first, second);

        protected override string Description => "the initializer";

        public override bool Contains(string name) => true;

        protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink) => (_isFirst(name) ? _first : _second).ReadChunks(name, shape, sink);
    }
}
