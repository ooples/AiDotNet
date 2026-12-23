using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>The shape of a querying transformer; the defaults are BLIP-2's.</summary>
internal sealed record QFormerConfiguration
{
    /// <summary>Learned queries, one output each.</summary>
    public int Queries { get; init; } = 32;

    public int Hidden { get; init; } = 768;

    public int Layers { get; init; } = 12;

    public int Heads { get; init; } = 12;

    public int Intermediate { get; init; } = 3072;

    /// <summary>Width of the features the queries read (<c>encoder_hidden_size</c>).</summary>
    public int EncoderHidden { get; init; } = 1408;

    /// <summary>Every how many layers the queries read the features, from the first layer on.</summary>
    public int CrossAttentionFrequency { get; init; } = 2;

    public double LayerNormEpsilon { get; init; } = 1e-12;

    /// <summary>Dropout of BERT's attention and hidden layers, active in training.</summary>
    public double Dropout { get; init; } = 0.1;

    /// <summary>Token vocabulary of the text that runs beside the queries (InstructBLIP's instruction, or the text of BLIP-2's
    /// first stage); 0 for queries alone.</summary>
    public int VocabSize { get; init; }

    public int MaxPositions { get; init; } = 512;

    /// <summary>Whether text gets the masked-language-model head of BERT, tied to the token table, to be written word by
    /// word.</summary>
    public bool IncludeHead { get; init; }
}

/// <summary>
/// BLIP-2's querying transformer, the Q-Former (Li et al. 2023): a BERT whose learned queries read an encoder's features in every
/// other layer. Text can run beside the queries, with feed-forward blocks of its own; it never reads the features directly.
/// </summary>
/// <remarks>Checked against Hugging Face's <c>Blip2QFormerModel</c>, whose parameter names it uses; <see cref="LavisNames"/> reads
/// the names of BLIP-2's own code. The queries are the parameter <c>query_tokens</c>.</remarks>
internal sealed class QFormerNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly List<DropoutLayer<T>> _dropouts = new();
    private readonly List<LayerBase<T>> _owned = new();
    private readonly DropoutLayer<T>? _dropout;
    private readonly LayerNormalizationLayer<T> _embeddingNorm;
    private readonly DenseLayer<T>? _headDense;
    private readonly LayerNormalizationLayer<T>? _headNorm;
    private readonly BiasFreeLinearLayer<T>? _headBias;

    internal sealed record Attention(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output, LayerNormalizationLayer<T> Norm);

    internal sealed record FeedForward(DenseLayer<T> Up, DenseLayer<T> Down, LayerNormalizationLayer<T> Norm);

    internal sealed record Layer(Attention Self, Attention? Cross, FeedForward Query, FeedForward? Text);

    public QFormerNetwork(IEngine engine, List<LayerBase<T>> layers, QFormerConfiguration configuration)
    {
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.Queries <= 0 || c.Layers <= 0 || c.EncoderHidden <= 0 || c.Intermediate <= 0 || c.VocabSize < 0)
            throw new ArgumentException("The Q-Former's sizes must be positive.", nameof(configuration));
        if (c.Heads <= 0 || c.Hidden <= 0 || c.Hidden % c.Heads != 0) throw new ArgumentException("The width must divide by the head count.", nameof(configuration));
        if (c.CrossAttentionFrequency <= 0) throw new ArgumentException("The queries must read the features every so many layers.", nameof(configuration));
        if (!(c.Dropout is >= 0 and < 1)) throw new ArgumentOutOfRangeException(nameof(configuration), "Dropout must be in [0, 1).");
        if (c.IncludeHead && c.VocabSize == 0) throw new ArgumentException("A head needs a vocabulary.", nameof(configuration));
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            _owned.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(c.Hidden, c.LayerNormEpsilon));
        Attention Attend() => new(Linear(c.Hidden), Linear(c.Hidden), Linear(c.Hidden), Linear(c.Hidden), Norm());
        FeedForward Feed() => new(Linear(c.Intermediate), Linear(c.Hidden), Norm());
        Queries = Add(new BiasFreeLinearLayer<T>(1, c.Queries * c.Hidden));
        if (c.VocabSize > 0)
        {
            WordEmbeddings = Add(new BiasFreeLinearLayer<T>(1, c.VocabSize * c.Hidden));
            PositionEmbeddings = Add(new BiasFreeLinearLayer<T>(1, c.MaxPositions * c.Hidden));
        }
        _embeddingNorm = Norm();
        for (int i = 0; i < c.Layers; i++)
            Layers.Add(new Layer(Attend(), i % c.CrossAttentionFrequency == 0 ? Attend() : null, Feed(), c.VocabSize > 0 ? Feed() : null));
        if (c.IncludeHead)
        {
            _headDense = Linear(c.Hidden);
            _headNorm = Norm();
            _headBias = Add(new BiasFreeLinearLayer<T>(1, c.VocabSize));
        }
        if (c.Dropout > 0)
        {
            _dropout = Add(new DropoutLayer<T>(c.Dropout));
            _dropouts.Add(_dropout);
        }
        Training = false;
    }

    public QFormerConfiguration Configuration { get; }

    /// <summary>The learned queries.</summary>
    public BiasFreeLinearLayer<T> Queries { get; }

    /// <summary>The token table; null without text.</summary>
    public BiasFreeLinearLayer<T>? WordEmbeddings { get; }

    /// <summary>The text's positions; null without text.</summary>
    public BiasFreeLinearLayer<T>? PositionEmbeddings { get; }

    public List<Layer> Layers { get; } = new();

    /// <summary>Every layer of the network, to train it.</summary>
    public IReadOnlyList<LayerBase<T>> OwnLayers => _owned;

    /// <summary>Whether dropout is active. A new network starts in inference mode.</summary>
    public bool Training
    {
        get => _training;
        set
        {
            _training = value;
            foreach (var dropout in _dropouts) dropout.SetTrainingMode(value);
        }
    }

    private bool _training;

    private Tensor<T> Drop(Tensor<T> x) => _dropout is null ? x : _dropout.Forward(x);

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private Tensor<T> Table(BiasFreeLinearLayer<T> holder, int rows) =>
        _engine.Reshape(LlamaNetwork<T>.Paged(holder.Weights), new[] { rows, Configuration.Hidden });

    /// <summary>What the queries make of features: <c>[B, Queries, Hidden]</c>.</summary>
    /// <param name="features">The features <c>[B, tokens, EncoderHidden]</c>.</param>
    public Tensor<T> Forward(Tensor<T> features) => Forward(features, text: null);

    /// <summary>
    /// The last hidden states of the queries and the text, in this order: <c>[B, Queries + L, Hidden]</c>, or only the text's
    /// without <paramref name="features"/>.
    /// </summary>
    /// <param name="features">The features <c>[B, tokens, EncoderHidden]</c> the queries read; null to run the text alone.</param>
    /// <param name="text">Token ids <c>[B, L]</c>; null for the queries alone.</param>
    /// <param name="textMask">False where the text is padding; null for no padding.</param>
    /// <param name="writing">True to write text: each token sees the queries and the tokens before it, and the queries see no text.
    /// False lets the queries and the text see each other.</param>
    /// <param name="featureMask">False for features that are padding, <c>[B, tokens]</c>.</param>
    public Tensor<T> Forward(Tensor<T>? features, int[,]? text, bool[,]? textMask = null, bool writing = false, bool[,]? featureMask = null)
    {
        var c = Configuration;
        if (features is null && text is null) throw new ArgumentException("There is neither text nor anything for the queries to read.", nameof(features));
        if (features is not null && (features.Rank != 3 || features.Shape[2] != c.EncoderHidden))
            throw new ArgumentException($"The queries read [batch, tokens, {c.EncoderHidden}]; got [{string.Join(", ", features.Shape.ToArray())}].", nameof(features));
        int b = features?.Shape[0] ?? text?.GetLength(0) ?? 0, queries = features is null ? 0 : c.Queries, l = text?.GetLength(1) ?? 0;
        var parts = new List<Tensor<T>>();
        if (features is not null)
            parts.Add(_engine.TensorBroadcastTo(_engine.Reshape(LlamaNetwork<T>.Paged(Queries.Weights), new[] { 1, queries, c.Hidden }), new[] { b, queries, c.Hidden }));
        if (text is not null) parts.Add(Embed(text, b));
        var x = Drop(Rows(_embeddingNorm, parts.Count == 1 ? parts[0] : _engine.TensorConcatenate(parts.ToArray(), 1)));

        var selfMask = writing || textMask is not null ? SelfMask(b, queries, l, textMask, writing) : null;
        var crossMask = featureMask is null || features is null ? null : Bias(b, queries, features.Shape[1], (i, _, k) => featureMask[i, k]);
        foreach (var layer in Layers)
        {
            x = Attend(layer.Self, x, x, selfMask);
            var read = queries == 0 ? null : l == 0 ? x : _engine.TensorNarrow(x, 1, 0, queries);
            var words = l == 0 ? null : queries == 0 ? x : _engine.TensorNarrow(x, 1, queries, l);
            if (read is not null && features is not null)
            {
                if (layer.Cross is { } cross) read = Attend(cross, read, features, crossMask);
                read = Feed(layer.Query, read);
            }
            if (words is not null) words = Feed(layer.Text ?? throw NoText(), words);
            x = read is null ? words ?? throw NoText() : words is null ? read : _engine.TensorConcatenate(new[] { read, words }, 1);
        }
        return x;
    }

    /// <summary>The scores <c>[B, L, VocabSize]</c> of the token after each of the hidden states <c>[B, L, Hidden]</c>.</summary>
    public Tensor<T> Scores(Tensor<T> hidden)
    {
        var c = Configuration;
        if (_headDense is null || _headNorm is null || _headBias is null || WordEmbeddings is null)
            throw new InvalidOperationException("This Q-Former has no language-model head.");
        var shape = new[] { hidden.Shape[0], hidden.Shape[1], c.VocabSize };
        int rows = shape[0] * shape[1];
        var x = _headNorm.Forward(ActivationHelper.ExactGelu(_headDense.Forward(_engine.Reshape(hidden, new[] { rows, c.Hidden })), _engine));
        var scores = _engine.TensorMatMulTransposed(x, Table(WordEmbeddings, c.VocabSize));
        var bias = _engine.TensorBroadcastTo(_engine.Reshape(LlamaNetwork<T>.Paged(_headBias.Weights), new[] { 1, c.VocabSize }), new[] { rows, c.VocabSize });
        return _engine.Reshape(_engine.TensorAdd(scores, bias), shape);
    }

    private static InvalidOperationException NoText() => new("This Q-Former was built without text: its VocabSize is 0.");

    private Tensor<T> Embed(int[,] text, int batch)
    {
        var c = Configuration;
        if (WordEmbeddings is null || PositionEmbeddings is null) throw NoText();
        int b = text.GetLength(0), l = text.GetLength(1);
        if (b != batch) throw new ArgumentException($"There are {b} texts for {batch} inputs.", nameof(text));
        if (l == 0 || l > c.MaxPositions) throw new ArgumentException($"A text has 1 to {c.MaxPositions} tokens; got {l}.", nameof(text));
        var ids = text.Cast<int>().ToArray();
        if (ids.Any(id => id < 0 || id >= c.VocabSize)) throw new ArgumentOutOfRangeException(nameof(text), $"A token id is outside [0, {c.VocabSize}).");
        var words = _engine.TensorIndexSelect(Table(WordEmbeddings, c.VocabSize), new Tensor<int>(ids, new[] { ids.Length }), 0);
        var places = Enumerable.Range(0, ids.Length).Select(i => i % l).ToArray();
        var positions = _engine.TensorIndexSelect(Table(PositionEmbeddings, c.MaxPositions), new Tensor<int>(places, new[] { ids.Length }), 0);
        return _engine.Reshape(_engine.TensorAdd(words, positions), new[] { b, l, c.Hidden });
    }

    private Tensor<T> SelfMask(int b, int queries, int l, bool[,]? textMask, bool writing) => Bias(b, queries + l, queries + l, (i, q, k) =>
        k < queries || ((textMask is null || textMask[i, k - queries]) && (!writing || (q >= queries && k <= q))));

    // What is added to the scores [B · heads, reading, read]: the lowest number where reading is not allowed.
    private Tensor<T> Bias(int b, int reading, int read, Func<int, int, int, bool> allowed)
    {
        int heads = Configuration.Heads;
        double blocked = typeof(T) == typeof(float) ? float.MinValue : double.MinValue;
        var values = new double[b * heads * reading * read];
        for (int i = 0, at = 0; i < b; i++)
            for (int h = 0; h < heads; h++)
                for (int q = 0; q < reading; q++)
                    for (int k = 0; k < read; k++, at++)
                        if (!allowed(i, q, k)) values[at] = blocked;
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { b * heads, reading, read });
    }

    // BERT's attention with its residual sum before the norm; the keys and values come from memory.
    private Tensor<T> Attend(Attention attention, Tensor<T> x, Tensor<T> memory, Tensor<T>? bias)
    {
        var c = Configuration;
        int b = x.Shape[0], l = x.Shape[1], hd = c.Hidden / c.Heads;
        Tensor<T> Heads(DenseLayer<T> projection, Tensor<T> input) => _engine.Reshape(_engine.TensorPermute(
            _engine.Reshape(Rows(projection, input), new[] { b, input.Shape[1], c.Heads, hd }), new[] { 0, 2, 1, 3 }), new[] { b * c.Heads, input.Shape[1], hd });
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(Heads(attention.Query, x),
            _engine.TensorPermute(Heads(attention.Key, memory), new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        if (bias is not null) scores = _engine.TensorAdd(scores, bias);
        var mixed = _engine.BatchMatMul(Drop(_engine.Softmax(scores, axis: 2)), Heads(attention.Value, memory));
        var context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(mixed, new[] { b, c.Heads, l, hd }), new[] { 0, 2, 1, 3 }), new[] { b, l, c.Hidden });
        return Rows(attention.Norm, _engine.TensorAdd(Drop(Rows(attention.Output, context)), x));
    }

    private Tensor<T> Feed(FeedForward block, Tensor<T> x) =>
        Rows(block.Norm, _engine.TensorAdd(Drop(Rows(block.Down, ActivationHelper.ExactGelu(Rows(block.Up, x), _engine))), x));

    /// <summary>Hugging Face's names as BLIP-2's own code (LAVIS) has them, for <see cref="TorchTensorSource.WithNames"/>.</summary>
    /// <param name="name">A name <see cref="LoadTorchWeights"/> asks for.</param>
    /// <param name="prefix">The Q-Former's name in the checkpoint.</param>
    public static string LavisNames(string name, string prefix = "Qformer.")
    {
        if (name == "query_tokens") return name;
        if (name.StartsWith("cls.", StringComparison.Ordinal)) return prefix + name;
        return prefix + "bert." + name.Replace(".attention.attention.", ".attention.self.").Replace(".crossattention.attention.", ".crossattention.self.")
            .Replace("embeddings.layernorm.", "embeddings.LayerNorm.");
    }

    /// <summary>Loads <c>query_tokens</c> and a <c>Blip2QFormerModel</c>'s or <c>InstructBlipQFormerModel</c>'s state dict.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int h = c.Hidden;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs) =>
            TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Attend(Attention attention, string name, int memory)
        {
            Linear(attention.Query, $"{name}.attention.query", h, h);
            Linear(attention.Key, $"{name}.attention.key", memory, h);
            Linear(attention.Value, $"{name}.attention.value", memory, h);
            Linear(attention.Output, $"{name}.output.dense", h, h);
            Norm(attention.Norm, $"{name}.output.LayerNorm");
        }
        void Feed(FeedForward block, string name, string suffix)
        {
            Linear(block.Up, $"{name}.intermediate{suffix}.dense", h, c.Intermediate);
            Linear(block.Down, $"{name}.output{suffix}.dense", c.Intermediate, h);
            Norm(block.Norm, $"{name}.output{suffix}.LayerNorm");
        }
        TorchParameters.Linear(Queries, 1, c.Queries * h, source, "query_tokens", new[] { 1, c.Queries, h });
        if (WordEmbeddings is not null) TorchParameters.Linear(WordEmbeddings, 1, c.VocabSize * h, source, "embeddings.word_embeddings.weight", new[] { c.VocabSize, h });
        if (PositionEmbeddings is not null)
            TorchParameters.Linear(PositionEmbeddings, 1, c.MaxPositions * h, source, "embeddings.position_embeddings.weight", new[] { c.MaxPositions, h });
        Norm(_embeddingNorm, source.Contains("embeddings.layernorm.weight") ? "embeddings.layernorm" : "layernorm");
        for (int i = 0; i < Layers.Count; i++)
        {
            string n = $"encoder.layer.{i}";
            Attend(Layers[i].Self, $"{n}.attention", h);
            if (Layers[i].Cross is { } cross) Attend(cross, $"{n}.crossattention", c.EncoderHidden);
            Feed(Layers[i].Query, n, "_query");
            if (Layers[i].Text is { } text) Feed(text, n, string.Empty);
        }
        if (_headDense is null || _headNorm is null || _headBias is null) return;
        Linear(_headDense, "cls.predictions.transform.dense", h, h);
        Norm(_headNorm, "cls.predictions.transform.LayerNorm");
        TorchParameters.Linear(_headBias, 1, c.VocabSize, source, "cls.predictions.bias", new[] { c.VocabSize });
    }

    /// <summary>
    /// BLIP-2's untrained weights: weights, embeddings and queries N(0, 0.02²), biases zero and layer norms one. LAVIS starts from
    /// a published BERT and gives the queries' feed-forward blocks the text's weights; so does this when there is text.
    /// </summary>
    public static TorchTensorSource InitialWeights(Random random) => TorchTensorSource.Generated((name, _, _, values) =>
    {
        bool one = name.IndexOf("norm", StringComparison.OrdinalIgnoreCase) >= 0;
        if (name.EndsWith("bias", StringComparison.Ordinal))
        {
            values.Clear();
            return;
        }
        for (int i = 0; i < values.Length; i++)
            values[i] = one ? 1.0 : 0.02 * Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
    });

    /// <summary>Loads <see cref="InitialWeights"/>.</summary>
    public void InitializeLikeReference(Random random)
    {
        LoadTorchWeights(InitialWeights(random));
        foreach (var layer in Layers)
            if (layer.Text is { } text)
            {
                Copy(text.Up, layer.Query.Up);
                Copy(text.Down, layer.Query.Down);
            }
    }

    /// <summary>The bias of the language-model head, which weight decay leaves alone; null without a head.</summary>
    public Tensor<T>? HeadBias => _headBias?.Weights;

    /// <summary>The layers the queries use, without the text's: the same ones in a network with text and in one without.</summary>
    public IEnumerable<LayerBase<T>> QueryLayers => new LayerBase<T>[] { Queries, _embeddingNorm }.Concat(Layers.SelectMany(layer =>
        new[] { layer.Self, layer.Cross }.OfType<Attention>().SelectMany(a => new LayerBase<T>[] { a.Query, a.Key, a.Value, a.Output, a.Norm })
            .Concat(new LayerBase<T>[] { layer.Query.Up, layer.Query.Down, layer.Query.Norm })));

    private static void Copy(DenseLayer<T> from, DenseLayer<T> to) => to.SetParameters(from.GetParameters());
}
