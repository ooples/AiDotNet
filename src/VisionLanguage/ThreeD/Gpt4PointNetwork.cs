using AiDotNet.Agentic.Models.Local;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>GPT4Point's network for one stage: the frozen Point-BERT, a projection, the querying transformer, and either the first
/// stage's heads or the second stage's language model.</summary>
/// <remarks>Parameter names are the released checkpoints'.</remarks>
internal sealed class Gpt4PointNetwork<T>
{
    private const double Smoothing = 0.1;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly GPT4PointOptions _options;
    private readonly PointBertEncoder<T> _encoder;
    private readonly BiasFreeLinearLayer<T> _projection;
    private readonly DenseLayer<T>? _toDecoder, _pointHead, _textHead, _matchHead;
    private readonly BiasFreeLinearLayer<T>? _temperature;

    public Gpt4PointNetwork(IEngine engine, List<LayerBase<T>> layers, GPT4PointOptions options)
    {
        _engine = engine;
        _options = options;
        bool aligns = options.Stage == GPT4PointStage.Alignment;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            Trained.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        _encoder = new PointBertEncoder<T>(engine, layers, new PointBertConfiguration
        {
            Channels = 6, Groups = options.PointGroups, GroupSize = options.PointGroupSize, GroupDim = options.PointGroupDim,
            Hidden = options.PointEncoderDim, Layers = options.PointEncoderLayers, Heads = options.PointEncoderHeads,
        });
        _projection = Add(new BiasFreeLinearLayer<T>(options.PointEncoderDim, options.FeatureDim));
        Queries = new QFormerNetwork<T>(engine, layers, new QFormerConfiguration
        {
            Queries = options.NumQueries, Hidden = options.QueryDim, Layers = options.QueryLayers, Heads = options.QueryHeads,
            Intermediate = options.QueryFeedForwardDim, EncoderHidden = options.FeatureDim, CrossAttentionFrequency = options.CrossAttentionFrequency,
            Dropout = options.QueryDropoutRate, VocabSize = aligns ? options.TextVocabSize : 0, IncludeHead = aligns,
        });
        Trained.AddRange(Queries.OwnLayers);
        if (aligns)
        {
            _textHead = Linear(options.EmbeddingDim);
            _pointHead = Linear(options.EmbeddingDim);
            _matchHead = Linear(2);
            _temperature = Add(new BiasFreeLinearLayer<T>(1, 1));
            return;
        }
        _toDecoder = Linear(options.DecoderDim);
        Decoder = new LlamaNetwork<T>(engine, layers, LlamaNetwork<T>.Opt(options.VocabSize, options.DecoderDim, options.NumDecoderLayers,
            options.NumHeads, options.FeedForwardDim, options.MaxSequenceLength, options.DropoutRate));
    }

    public QFormerNetwork<T> Queries { get; }

    /// <summary>The second stage's language model; null in the first stage.</summary>
    public LlamaNetwork<T>? Decoder { get; }

    /// <summary>The layers training changes: all but the point encoder and the language model.</summary>
    public List<LayerBase<T>> Trained { get; } = new();

    /// <summary>Switches dropout; the point encoder always runs on its stored statistics.</summary>
    public void SetTraining(bool training)
    {
        Queries.Training = training;
        if (Decoder is not null) Decoder.Training = training;
        _encoder.Freeze();
    }

    private Tensor<T> Rows(DenseLayer<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        var y = layer.Forward(_engine.Reshape(x, new[] { x.Length / shape[^1], shape[^1] }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    /// <summary>The frozen point encoder's features <c>[B, groups, PointEncoderDim]</c> of clouds <c>[B, points, 6]</c>.</summary>
    public Tensor<T> Encode(Tensor<T> clouds)
    {
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var points = PointBertEncoder<T>.Prepare(clouds, _options.MaxPoints);
        var position = _engine.TensorNarrow(points, 2, 0, 3);
        var second = _options.EncodeColor
            ? _engine.TensorMultiplyScalar(_engine.TensorAddScalar(_engine.TensorNarrow(points, 2, 3, 3), NumOps.FromDouble(-0.5)), NumOps.FromDouble(2))
            : position;
        var features = _encoder.Forward(_engine.TensorConcatenate(new[] { position, second }, 2));
        return _engine.TensorNarrow(features, 1, 1, _options.PointGroups);   // without the class token
    }

    /// <summary>The features as the queries read them, <c>[B, groups, FeatureDim]</c>.</summary>
    public Tensor<T> Project(Tensor<T> features)
    {
        int b = features.Shape[0], n = features.Shape[1];
        return _engine.Reshape(_projection.Forward(_engine.Reshape(features, new[] { b * n, features.Shape[2] })), new[] { b, n, _options.FeatureDim });
    }

    /// <summary>The rows <c>[NumQueries, DecoderDim]</c> the language model reads for one cloud's encoder features.</summary>
    public Tensor<T> ForDecoder(Tensor<T> features) =>
        (_toDecoder ?? throw WrongStage(GPT4PointStage.Understanding)).Forward(
            _engine.Reshape(Queries.Forward(Project(features)), new[] { _options.NumQueries, _options.QueryDim }));

    private static InvalidOperationException WrongStage(GPT4PointStage stage) => new($"This needs a model built with Stage = {stage}.");

    // ---- The first stage ----

    /// <summary>A cloud's embeddings <c>[B, NumQueries, EmbeddingDim]</c> of length one, a row for every query.</summary>
    public Tensor<T> PointEmbeddings(Tensor<T> projected) =>
        Unit(Rows(_pointHead ?? throw WrongStage(GPT4PointStage.Alignment), Queries.Forward(projected)));

    /// <summary>A text's embedding <c>[B, EmbeddingDim]</c> of length one, read from its first token.</summary>
    public Tensor<T> TextEmbeddings(int[,] ids, bool[,] mask)
    {
        var first = _engine.TensorNarrow(Queries.Forward(null, ids, mask), 1, 0, 1);
        return Unit((_textHead ?? throw WrongStage(GPT4PointStage.Alignment)).Forward(_engine.Reshape(first, new[] { ids.GetLength(0), _options.QueryDim })));
    }

    /// <summary>The scores <c>[B, 2]</c> that a text does not or does describe its cloud.</summary>
    public Tensor<T> Matches(Tensor<T> projected, int[,] ids, bool[,] mask)
    {
        int b = ids.GetLength(0), queries = _options.NumQueries;
        var read = _engine.TensorNarrow(Queries.Forward(projected, ids, mask), 1, 0, queries);
        return _engine.ReduceMean(Rows(_matchHead ?? throw WrongStage(GPT4PointStage.Alignment), read), new[] { 1 }, false);
    }

    /// <summary>The similarity <c>[clouds, texts]</c>: the best of a cloud's queries for each text.</summary>
    public Tensor<T> Similarities(Tensor<T> points, Tensor<T> texts)
    {
        int clouds = points.Shape[0], queries = points.Shape[1], count = texts.Shape[0];
        var all = _engine.TensorMatMulTransposed(_engine.Reshape(points, new[] { clouds * queries, points.Shape[2] }), texts);
        return _engine.ReduceMax(_engine.Reshape(all, new[] { clouds, queries, count }), new[] { 1 }, false, out _);
    }

    private Tensor<T> Temperature => LlamaNetwork<T>.Paged((_temperature ?? throw WrongStage(GPT4PointStage.Alignment)).Weights);

    /// <summary>The learned temperature similarities are divided by.</summary>
    public double TemperatureValue => NumOps.ToDouble(Temperature.ToArray()[0]);

    /// <summary>The sum of the first stage's three losses: contrast, matching and captioning.</summary>
    /// <param name="features">The encoder's features <c>[B, groups, PointEncoderDim]</c>.</param>
    /// <param name="ids">The captions <c>[B, L]</c>, begun by <c>[CLS]</c>.</param>
    /// <param name="mask">False for padding.</param>
    /// <param name="start">The token that begins a caption being written, <c>[DEC]</c>.</param>
    /// <param name="draw">Draws one index from weights: the wrong cloud for a text, or the wrong text for a cloud.</param>
    public Tensor<T> AlignmentLoss(Tensor<T> features, int[,] ids, bool[,] mask, int start, Func<double[], int> draw)
    {
        int b = features.Shape[0], l = ids.GetLength(1);
        var projected = Project(features);
        var similarity = Similarities(PointEmbeddings(projected), TextEmbeddings(ids, mask));
        var scaled = _engine.TensorDivide(similarity, _engine.TensorBroadcastTo(Temperature, new[] { b, b }));
        var own = Enumerable.Range(0, b).ToArray();
        var byText = _engine.TensorPermute(scaled, new[] { 1, 0 });
        var contrast = _engine.TensorMultiplyScalar(_engine.TensorAdd(CrossEntropy(scaled, own, Smoothing), CrossEntropy(byText, own, Smoothing)), NumOps.FromDouble(0.5));

        // A wrong cloud for every text and a wrong text for every cloud, the likelier the more similar.
        double[] values = ConversionsHelper.ToDoubles<T>(scaled.ToArray());
        double[] Weights(Func<int, double> score, int self)
        {
            double top = Enumerable.Range(0, b).Where(i => i != self).Max(score);
            return Enumerable.Range(0, b).Select(i => i == self ? 0 : Math.Exp(score(i) - top)).ToArray();
        }
        var clouds = own.Select(text => draw(Weights(cloud => values[cloud * b + text], text))).ToArray();
        var texts = own.Select(cloud => draw(Weights(text => values[cloud * b + text], cloud))).ToArray();
        var allClouds = _engine.TensorIndexSelect(projected, new Tensor<int>(own.Concat(clouds).Concat(own).ToArray(), new[] { 3 * b }), 0);
        var order = own.Concat(own).Concat(texts).ToArray();
        var allIds = new int[3 * b, l];
        var allMask = new bool[3 * b, l];
        for (int i = 0; i < 3 * b; i++)
            for (int j = 0; j < l; j++) (allIds[i, j], allMask[i, j]) = (ids[order[i], j], mask[order[i], j]);
        var matching = CrossEntropy(Matches(allClouds, allIds, allMask), Enumerable.Range(0, 3 * b).Select(i => i < b ? 1 : 0).ToArray(), 0);

        // Writing the captions, each token from the queries and the tokens before it.
        var written = (int[,])ids.Clone();
        for (int i = 0; i < b; i++) written[i, 0] = start;
        var hidden = _engine.TensorNarrow(Queries.Forward(projected, written, mask, writing: true), 1, _options.NumQueries, l);
        var scores = _engine.Reshape(Queries.Scores(hidden), new[] { b * l, _options.TextVocabSize });
        var places = Enumerable.Range(0, b * l).Where(i => i % l < l - 1 && mask[i / l, i % l + 1]).ToArray();
        var writing = CrossEntropy(_engine.TensorIndexSelect(scores, new Tensor<int>(places, new[] { places.Length }), 0),
            places.Select(i => written[i / l, i % l + 1]).ToArray(), Smoothing);
        return _engine.TensorAdd(_engine.TensorAdd(contrast, matching), writing);
    }

    // The mean cross-entropy of rows of scores; with smoothing, that share of the target is spread over all classes.
    private Tensor<T> CrossEntropy(Tensor<T> scores, int[] targets, double smoothing)
    {
        int rows = scores.Shape[0], classes = scores.Shape[1];
        var logs = _engine.TensorLogSoftmax(scores, axis: 1);
        var picks = targets.Select((target, i) => i * classes + target).ToArray();
        var picked = _engine.TensorIndexSelect(_engine.Reshape(logs, new[] { rows * classes, 1 }), new Tensor<int>(picks, new[] { rows }), 0);
        var loss = _engine.TensorMultiplyScalar(_engine.ReduceSum(picked, null), NumOps.FromDouble(-(1 - smoothing) / rows));
        return smoothing == 0 ? loss
            : _engine.TensorAdd(loss, _engine.TensorMultiplyScalar(_engine.ReduceSum(logs, null), NumOps.FromDouble(-smoothing / (rows * (double)classes))));
    }

    private Tensor<T> Unit(Tensor<T> x)
    {
        var norm = _engine.TensorSqrt(_engine.ReduceSum(_engine.TensorMultiply(x, x), new[] { x.Rank - 1 }, true));
        return _engine.TensorDivide(x, _engine.TensorBroadcastTo(_engine.TensorMax(norm, NumOps.FromDouble(1e-12)), x.Shape.ToArray()));
    }

    // ---- Weights ----

    /// <summary>Loads the released names; the point encoder's are read from <paramref name="encoder"/>.</summary>
    public void Load(TorchTensorSource source, TorchTensorSource encoder)
    {
        int width = _options.QueryDim;
        void Linear(DenseLayer<T>? layer, string name, int outputs)
        {
            if (layer is not null) TorchParameters.Linear(_engine, layer, width, outputs, source, $"{name}.weight", $"{name}.bias");
        }
        _encoder.LoadTorchWeights(encoder);
        // A matrix the features are multiplied by from the left, so it is stored the way the layer keeps it.
        var projection = TorchParameters.WeightsToWrite(_projection, _options.PointEncoderDim, _options.FeatureDim);
        source.CopyTo("pc_projection", new[] { _options.PointEncoderDim, _options.FeatureDim }, projection);
        TorchParameters.Commit(_projection, projection);
        Queries.LoadTorchWeights(source.WithNames(name => QFormerNetwork<T>.LavisNames(name)));
        Linear(_toDecoder, "opt_proj", _options.DecoderDim);
        Linear(_textHead, "text_proj", _options.EmbeddingDim);
        Linear(_pointHead, "point_proj", _options.EmbeddingDim);
        Linear(_matchHead, "itm_head", 2);
        if (_temperature is not null) TorchParameters.Linear(_temperature, 1, 1, source, "temp", Array.Empty<int>());
        Decoder?.LoadOptWeights(source, "opt_model.");
    }

    /// <summary>Takes the parts both stages have from a network of the first stage.</summary>
    public void CopyFrom(Gpt4PointNetwork<T> aligned)
    {
        IEnumerable<LayerBase<T>> Shared(Gpt4PointNetwork<T> network) =>
            network._encoder.OwnLayers.Append(network._projection).Concat(network.Queries.QueryLayers);
        foreach (var (from, to) in Shared(aligned).Zip(Shared(this), (from, to) => (from, to)))
        {
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true)) from.Serialize(writer);
            stream.Position = 0;
            using var reader = new BinaryReader(stream);
            to.Deserialize(reader);
        }
    }

    /// <summary>The language-model head's bias of the first stage; null in the second.</summary>
    public Tensor<T>? HeadBias => Queries.HeadBias;

    /// <summary>
    /// The released code's untrained weights: PyTorch's for the point encoder and the linear layers, N(0, 1/FeatureDim) for the
    /// projection, BLIP-2's for the queries and OPT's normal N(0, 0.02²) for the language model.
    /// </summary>
    /// <param name="options">The options.</param>
    /// <param name="random">The random numbers.</param>
    /// <param name="wanted">The names that may start untrained; asking for another one is an error.</param>
    public static TorchTensorSource InitialWeights(GPT4PointOptions options, Random random, Func<string, bool>? wanted = null) =>
        new Untrained(options, random, wanted ?? (_ => true));

    private sealed class Untrained : TorchTensorSource
    {
        private readonly Func<string, bool> _wanted;
        private readonly TorchTensorSource _queries, _language, _linear, _projection;

        public Untrained(GPT4PointOptions options, Random random, Func<string, bool> wanted)
        {
            _wanted = wanted;
            _queries = QFormerNetwork<T>.InitialWeights(random);
            _language = LlamaNetwork<T>.InitialWeights(random);
            _linear = PointBertEncoder<T>.InitialWeights(random);
            _projection = Generated((name, _, _, values) =>
            {
                for (int i = 0; i < values.Length; i++)
                    values[i] = name == "temp" ? 0.07
                        : Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble()) / Math.Sqrt(options.FeatureDim);
            });
        }

        protected override string Description => "the published weights";

        public override bool Contains(string name) => _wanted(name);

        protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink) => (name switch
        {
            "pc_projection" or "temp" => _projection,
            "query_tokens" => _queries,
            _ when name.StartsWith("Qformer.", StringComparison.Ordinal) => _queries,
            _ when name.StartsWith("opt_model.", StringComparison.Ordinal) => _language,
            _ => _linear,
        }).ReadChunks(name, shape, sink);
    }
}
