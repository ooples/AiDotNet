using AiDotNet.Helpers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>The shape of a BERT encoder; the defaults are BERT-base (uncased).</summary>
internal sealed record BertConfiguration
{
    public int VocabSize { get; init; } = 30522;

    public int Hidden { get; init; } = 768;

    public int Layers { get; init; } = 12;

    public int Heads { get; init; } = 12;

    public int Intermediate { get; init; } = 3072;

    public int MaxPositions { get; init; } = 512;

    public int TypeVocabSize { get; init; } = 2;

    public double LayerNormEpsilon { get; init; } = 1e-12;

    /// <summary>Hidden-layer dropout (0.1 in BERT); applied only in training mode.</summary>
    public double Dropout { get; init; } = 0.1;

    /// <summary>Dropout on the attention probabilities; null uses <see cref="Dropout"/>.</summary>
    public double? AttentionDropout { get; init; }

    /// <summary>Width of the embeddings when a projection maps them to <see cref="Hidden"/> (ELECTRA-small: 128);
    /// null when they already have that width.</summary>
    public int? EmbeddingSize { get; init; }

    /// <summary>The padding id whose embedding starts at zero, as <c>nn.Embedding(padding_idx)</c> does; null draws every
    /// row.</summary>
    public int? PaddingId { get; init; }

    /// <summary>Whether default positions are counted over the tokens that are not padding and start at
    /// <see cref="PaddingId"/> + 1 (RoBERTa and XLM-R).</summary>
    public bool PositionsFollowPadding { get; init; }

    /// <summary>Whether a learned absolute position is added to each word embedding (DeBERTa has none).</summary>
    public bool AbsolutePositions { get; init; } = true;

    /// <summary>Whether attention also scores relative positions in both directions (DeBERTa, He et al. 2021, eq. 4).</summary>
    public bool DisentangledAttention { get; init; }
}

/// <summary>Tensor naming of a BERT-like checkpoint.</summary>
internal enum BertCheckpointNames
{
    /// <summary><c>encoder.layer.{i}.attention.self.query</c>: BERT, RoBERTa, XLM-R, ELECTRA and DeBERTa.</summary>
    Bert,

    /// <summary><c>transformer.layer.{i}.attention.q_lin</c>: DistilBERT.</summary>
    DistilBert,
}

/// <summary>
/// BERT (Devlin et al. 2019) without its pooler, as Hugging Face's <c>BertModel(add_pooling_layer=False)</c> computes it:
/// word, position and token-type embeddings summed and layer-normalized, then post-norm Transformer layers with exact
/// GELU feed-forward blocks.
/// </summary>
/// <remarks>
/// <para>Grounding DINO's text backbone is this network. It passes its own position ids (restarting at each phrase) and
/// a three-dimensional attention mask (each phrase attends only within itself), so both are inputs here.</para>
/// <para><see cref="BertConfiguration"/> also describes the encoders that changed one part of BERT: RoBERTa and XLM-R
/// (positions after the padding id), DistilBERT (no segments), ELECTRA (narrower embeddings) and DeBERTa (disentangled
/// attention instead of absolute positions).</para>
/// <para>Parameter names follow the Hugging Face checkpoints (<c>embeddings.*</c>, <c>encoder.layer.{i}.*</c>).</para>
/// </remarks>
internal sealed class BertNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly List<LayerBase<T>> _owned = new();
    private readonly List<DropoutLayer<T>> _dropouts = new();

    internal sealed record Layer(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> AttentionOutput,
        LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Intermediate, DenseLayer<T> Output, LayerNormalizationLayer<T> OutputNorm,
        DropoutLayer<T>? AttentionDropout, DropoutLayer<T>? OutputDropout)
    {
        /// <summary>DeBERTa's <c>pos_proj</c>: relative positions as keys.</summary>
        public BiasFreeLinearLayer<T>? PositionKey { get; init; }

        /// <summary>DeBERTa's <c>pos_q_proj</c>: relative positions as queries.</summary>
        public DenseLayer<T>? PositionQuery { get; init; }

        /// <summary>DeBERTa's dropout on the relative-position embeddings.</summary>
        public DropoutLayer<T>? PositionDropout { get; init; }
    }

    /// <param name="engine">The engine every operation runs on.</param>
    /// <param name="layers">Receives the layers that own the weights, in the order they are stored.</param>
    /// <param name="configuration">The encoder's shape.</param>
    /// <param name="initialization">How the projections start; their shapes are then known before the first forward and
    /// their weights allocated at it. Null leaves both to the caller's loader.</param>
    public BertNetwork(IEngine engine, List<LayerBase<T>> layers, BertConfiguration configuration,
        IInitializationStrategy<T>? initialization = null)
    {
        _engine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.Hidden % c.Heads != 0) throw new ArgumentException("The width must divide by the head count.", nameof(configuration));
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            _owned.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int inputs, int outputs, BiasMode bias = BiasMode.Auto)
        {
            var layer = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>(), initialization, bias));
            if (initialization is not null) layer.ResolveShapesOnly(new[] { inputs });
            return layer;
        }
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(c.Hidden, c.LayerNormEpsilon));
        DropoutLayer<T>? Dropout(double? rate = null)
        {
            if ((rate ?? c.Dropout) <= 0) return null;
            var dropout = Add(new DropoutLayer<T>(rate ?? c.Dropout));
            _dropouts.Add(dropout);
            return dropout;
        }

        if (c.PositionsFollowPadding && c.PaddingId is null)
            throw new ArgumentException("Positions that follow the padding need its id.", nameof(configuration));
        int width = EmbeddingWidth;
        WordEmbeddings = Add(new BiasFreeLinearLayer<T>(1, c.VocabSize * width));
        if (c.AbsolutePositions) PositionEmbeddings = Add(new BiasFreeLinearLayer<T>(1, c.MaxPositions * width));
        if (c.TypeVocabSize > 0) TypeEmbeddings = Add(new BiasFreeLinearLayer<T>(1, c.TypeVocabSize * width));
        EmbeddingNorm = Add(new LayerNormalizationLayer<T>(width, c.LayerNormEpsilon));
        EmbeddingDropout = Dropout();
        if (width != c.Hidden) EmbeddingProjection = Linear(width, c.Hidden);
        if (c.DisentangledAttention) RelativeEmbeddings = Add(new BiasFreeLinearLayer<T>(1, 2 * c.MaxPositions * c.Hidden));
        for (int i = 0; i < c.Layers; i++)
            // DeBERTa's keys have no bias.
            Layers.Add(new Layer(Linear(c.Hidden, c.Hidden), Linear(c.Hidden, c.Hidden, c.DisentangledAttention ? BiasMode.Never : BiasMode.Auto),
                Linear(c.Hidden, c.Hidden), Linear(c.Hidden, c.Hidden), Norm(),
                Linear(c.Hidden, c.Intermediate), Linear(c.Intermediate, c.Hidden), Norm(), Dropout(c.AttentionDropout), Dropout())
            {
                PositionKey = c.DisentangledAttention ? Add(new BiasFreeLinearLayer<T>(c.Hidden, c.Hidden)) : null,
                PositionQuery = c.DisentangledAttention ? Linear(c.Hidden, c.Hidden) : null,
                PositionDropout = c.DisentangledAttention ? Dropout() : null,
            });
        Training = false;
    }

    public BertConfiguration Configuration { get; }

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

    private bool _training = true;

    public BiasFreeLinearLayer<T> WordEmbeddings { get; }

    /// <summary>Learned absolute positions, or null without them (DeBERTa).</summary>
    public BiasFreeLinearLayer<T>? PositionEmbeddings { get; }

    /// <summary>Segment embeddings, or null without segments (DistilBERT, DeBERTa).</summary>
    public BiasFreeLinearLayer<T>? TypeEmbeddings { get; }

    private DenseLayer<T>? EmbeddingProjection { get; }

    private BiasFreeLinearLayer<T>? RelativeEmbeddings { get; }

    private int EmbeddingWidth => Configuration.EmbeddingSize ?? Configuration.Hidden;

    public LayerNormalizationLayer<T> EmbeddingNorm { get; }

    private DropoutLayer<T>? EmbeddingDropout { get; }

    public List<Layer> Layers { get; } = new();

    /// <summary>The tables that are not projections, with the row that starts at zero (or null): what
    /// <see cref="InitializeTables"/> draws.</summary>
    private IEnumerable<(BiasFreeLinearLayer<T> Table, int? ZeroRow)> EmbeddingTables()
    {
        yield return (WordEmbeddings, Configuration.PaddingId);
        if (PositionEmbeddings is not null) yield return (PositionEmbeddings, Configuration.PositionsFollowPadding ? Configuration.PaddingId : null);
        if (TypeEmbeddings is not null) yield return (TypeEmbeddings, null);
        if (RelativeEmbeddings is not null) yield return (RelativeEmbeddings, null);
    }

    /// <summary>The weights of the embedding tables, in stored order.</summary>
    public Tensor<T>[] TableWeights() => EmbeddingTables().Select(t => t.Table.Weights).ToArray();

    /// <summary>Draws every embedding table from N(0, 0.02²) and clears the padding rows.</summary>
    public void InitializeTables(Random random)
    {
        foreach (var (table, zeroRow) in EmbeddingTables())
        {
            var span = table.Weights.AsWritableSpan();
            SeededNoiseTensors.WriteStandardNormalPairs(span, random, 0.02);
            int width = ReferenceEquals(table, RelativeEmbeddings) ? Configuration.Hidden : EmbeddingWidth;
            if (zeroRow is int row) span.Slice(row * width, width).Clear();
            table.Weights.IncrementVersion();
            _engine.InvalidatePersistentTensor(table.Weights);
        }
    }

    private Tensor<T> Table(BiasFreeLinearLayer<T> holder, int rows, int width)
        => _engine.Reshape(holder.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }))),
            new[] { rows, width });

    private Tensor<T> Lookup(BiasFreeLinearLayer<T> holder, int rows, int[,] ids)
    {
        int b = ids.GetLength(0), l = ids.GetLength(1);
        var index = new Tensor<int>(new[] { b * l });
        for (int i = 0; i < b; i++)
            for (int j = 0; j < l; j++)
            {
                int id = ids[i, j];
                if (id < 0 || id >= rows) throw new ArgumentOutOfRangeException(nameof(ids), $"Id {id} is outside [0, {rows}).");
                index[i * l + j] = id;
            }
        return _engine.Reshape(_engine.TensorIndexSelect(Table(holder, rows, EmbeddingWidth), index, 0), new[] { b, l, EmbeddingWidth });
    }

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }

    private static Tensor<T> Drop(DropoutLayer<T>? dropout, Tensor<T> x) => dropout is null ? x : dropout.Forward(x);

    /// <summary>
    /// The last hidden states <c>[B, L, Hidden]</c> of token ids <c>[B, L]</c>.
    /// </summary>
    /// <param name="inputIds">Token ids.</param>
    /// <param name="tokenTypeIds">Segment ids, or null for all zeros.</param>
    /// <param name="positionIds">Position ids, or null for 0..L-1.</param>
    /// <param name="attentionMask">1 where a query may attend a key: <c>[B, L]</c> (per key) or <c>[B, L, L]</c> (per
    /// query and key); null attends everywhere.</param>
    /// <param name="prefix">Per-layer key and value prefixes <c>[prefixLength, Hidden]</c> that every query also attends
    /// to, as Hugging Face's <c>past_key_values</c> carry them (P-tuning v2's deep prompts, Liu et al. 2022); the
    /// default positions then start after the prefix, as there.</param>
    /// <param name="layerCount">How many layers to run (null: all): <c>hidden_states[k]</c> of Hugging Face's
    /// <c>output_hidden_states</c> is the output after k layers.</param>
    public Tensor<T> Encode(int[,] inputIds, int[,]? tokenTypeIds = null, int[,]? positionIds = null, bool[,,]? attentionMask = null,
        IReadOnlyList<(Tensor<T> Key, Tensor<T> Value)>? prefix = null, int? layerCount = null)
    {
        var c = Configuration;
        int b = inputIds.GetLength(0), l = inputIds.GetLength(1);
        if (prefix is not null && prefix.Count != c.Layers)
            throw new ArgumentException($"Expected a key and value prefix for each of the {c.Layers} layers.", nameof(prefix));
        int prefixLength = prefix is null ? 0 : prefix[0].Key.Shape[0];
        if (prefix is not null && c.DisentangledAttention)
            throw new NotSupportedException("DeBERTa has no published form of key and value prefixes.");
        // RoBERTa's 514 rows hold 512 positions: the padding id and the ids below it are not used.
        int positions = c.PositionsFollowPadding && c.PaddingId is int skipped ? c.MaxPositions - skipped - 1 : c.MaxPositions;
        if (l + prefixLength > positions) throw new ArgumentException($"At most {positions} positions.", nameof(inputIds));
        var x = Lookup(WordEmbeddings, c.VocabSize, inputIds);
        if (TypeEmbeddings is not null)
            x = _engine.TensorAdd(x, Lookup(TypeEmbeddings, c.TypeVocabSize, tokenTypeIds ?? new int[b, l]));
        else if (tokenTypeIds is not null)
            throw new ArgumentException("This encoder has no segment embeddings.", nameof(tokenTypeIds));
        if (PositionEmbeddings is not null)
            x = _engine.TensorAdd(x, Lookup(PositionEmbeddings, c.MaxPositions, positionIds ?? DefaultPositions(inputIds, prefixLength)));
        else if (positionIds is not null)
            throw new ArgumentException("This encoder has no absolute positions.", nameof(positionIds));
        x = Rows(EmbeddingNorm, x);
        if (c.DisentangledAttention && attentionMask is not null) x = _engine.TensorMultiply(x, Visible(attentionMask, c.Hidden));
        x = Drop(EmbeddingDropout, x);
        if (EmbeddingProjection is not null) x = Rows(EmbeddingProjection, x);

        // HF's extended mask: (1 - m) * finfo.min added to the scores.
        // The prefix positions are always attended to.
        Tensor<T>? bias = null;
        if (attentionMask is not null)
        {
            bias = new Tensor<T>(new[] { b * c.Heads, l, prefixLength + l });
            var blocked = NumOps.FromDouble(typeof(T) == typeof(float) ? float.MinValue : double.MinValue);   // torch.finfo(dtype).min
            for (int i = 0; i < b; i++)
                for (int h = 0; h < c.Heads; h++)
                    for (int q = 0; q < l; q++)
                        for (int k = 0; k < l; k++)
                            if (!attentionMask[i, q, k]) bias[(i * c.Heads) + h, q, prefixLength + k] = blocked;
        }
        return RunLayers(x, bias, prefix, layerCount);
    }

    /// <summary>The last hidden states <c>[B, L, Hidden]</c> of token ids <c>[B, L]</c> held in a tensor of
    /// <typeparamref name="T"/>; tokens with <see cref="BertConfiguration.PaddingId"/> are hidden. Positions and masks
    /// are computed from the ids as recorded operations, so a compiled training step follows each batch's padding.</summary>
    public Tensor<T> Encode(Tensor<T> ids)
    {
        var (x, hidden) = Embed(ids);
        return RunLayers(x, hidden is null ? null : PaddingBias(hidden, x.Shape[1]), null, null);
    }

    /// <summary>The Transformer layers alone, for a caller that builds the sequence and the attention bias
    /// <c>[B * Heads, S, S]</c> itself (LayoutLMv3 joins text and image patches).</summary>
    /// <param name="x">The sequence <c>[B, S, Hidden]</c>.</param>
    /// <param name="bias">Added to every layer's scores, or null.</param>
    /// <param name="extraScores">Given a layer's index and its scaled scores <c>[B * Heads, S, S]</c> without the bias, returns
    /// scores to add to them (LiLT's layout stream); null adds none.</param>
    internal Tensor<T> Attend(Tensor<T> x, Tensor<T>? bias, Func<int, Tensor<T>, Tensor<T>>? extraScores = null) =>
        RunLayers(x, bias, null, null, extraScores);

    /// <summary>The lowest score of <typeparamref name="T"/> where <paramref name="hidden"/> <c>[B, K]</c> is 1, for every
    /// head and each of <paramref name="queries"/> queries: <c>[B * Heads, queries, K]</c>.</summary>
    internal Tensor<T> PaddingBias(Tensor<T> hidden, int queries)
    {
        int b = hidden.Shape[0], keys = hidden.Shape[1], heads = Configuration.Heads;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var blocked = NumOps.FromDouble(typeof(T) == typeof(float) ? float.MinValue : double.MinValue);
            return _engine.Reshape(_engine.TensorTile(_engine.TensorMultiplyScalar(_engine.Reshape(hidden, new[] { b, 1, 1, keys }), blocked),
                new[] { 1, heads, queries, 1 }), new[] { b * heads, queries, keys });
        }
    }

    /// <summary>The embeddings <c>[B, L, Hidden]</c> of token ids <c>[B, L]</c>, and 1 where a token is padding
    /// (null without a padding id).</summary>
    /// <param name="ids">Token ids.</param>
    /// <param name="layout">Embeddings <c>[B * L, width]</c> added to the others before the normalization, such as those of
    /// each token's box; null adds none.</param>
    internal (Tensor<T> Embeddings, Tensor<T>? Hidden) Embed(Tensor<T> ids, Tensor<T>? layout = null)
    {
        var c = Configuration;
        if (ids.Rank != 2) throw new ArgumentException($"Expected token ids [B, L]; got rank {ids.Rank}.", nameof(ids));
        int b = ids.Shape[0], l = ids.Shape[1], w = EmbeddingWidth;
        int positions = c.PositionsFollowPadding && c.PaddingId is int skipped ? c.MaxPositions - skipped - 1 : c.MaxPositions;
        if (!c.DisentangledAttention && l > positions)
            throw new ArgumentException($"The sequence has {l} tokens; this encoder has {positions} positions.", nameof(ids));
        Tensor<T> flat = _engine.Reshape(ids, new[] { b * l });
        Tensor<T>? hidden = null, positionIds = null, visible = null;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            if (c.PaddingId is int pad)
                hidden = _engine.TensorEquals(_engine.TensorRound(_engine.Reshape(ids, new[] { b, l })), NumOps.FromDouble(pad));
            if (PositionEmbeddings is not null) positionIds = PositionIds(hidden, b, l);
            if (hidden is not null && c.DisentangledAttention)
                visible = _engine.TensorTile(_engine.Reshape(_engine.TensorSubtract(Tensor<T>.CreateDefault(new[] { b, l }, NumOps.One), hidden),
                    new[] { b, l, 1 }), new[] { 1, 1, w });
        }
        var x = LookUp(WordEmbeddings, c.VocabSize, w, flat, hidden);
        if (TypeEmbeddings is not null)
            x = _engine.TensorAdd(x, _engine.TensorIndexSelect(Table(TypeEmbeddings, c.TypeVocabSize, w), new Tensor<int>(new[] { b * l }), 0));
        if (PositionEmbeddings is not null && positionIds is not null)
            x = _engine.TensorAdd(x, LookUp(PositionEmbeddings, c.MaxPositions, w, positionIds, c.PositionsFollowPadding ? hidden : null));
        if (layout is not null) x = _engine.TensorAdd(x, layout);
        x = _engine.Reshape(EmbeddingNorm.Forward(x), new[] { b, l, w });
        if (visible is not null) x = _engine.TensorMultiply(x, visible);
        x = Drop(EmbeddingDropout, x);
        if (EmbeddingProjection is not null) x = Rows(EmbeddingProjection, x);
        return (x, hidden);
    }

    /// <summary>The table rows <c>[N, width]</c> of <paramref name="ids"/> <c>[N]</c>. Rows of padding, 1 in
    /// <paramref name="hidden"/>, get no gradient, so a padding row never learns: PyTorch's <c>padding_idx</c>.</summary>
    internal Tensor<T> LookUp(BiasFreeLinearLayer<T> holder, int rows, int width, Tensor<T> ids, Tensor<T>? hidden)
    {
        var values = _engine.TensorEmbeddingLookupFromFloatIndices(Table(holder, rows, width), ids);
        if (hidden is null) return values;
        Tensor<T> keep, padding;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            int n = ids.Length;
            var hide = _engine.TensorTile(_engine.Reshape(hidden, new[] { n, 1 }), new[] { 1, width });
            keep = _engine.TensorSubtract(Tensor<T>.CreateDefault(new[] { n, width }, NumOps.One), hide);
            padding = _engine.TensorMultiply(_engine.TensorEmbeddingLookupFromFloatIndices(Table(holder, rows, width), ids), hide);
        }
        return _engine.TensorAdd(_engine.TensorMultiply(values, keep), padding);
    }

    /// <summary>The position ids <c>[B * L]</c> of a batch whose padding is 1 in <paramref name="hidden"/> <c>[B, L]</c>
    /// (null without padding).</summary>
    internal Tensor<T> PositionIds(Tensor<T>? hidden, int b, int l)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            Tensor<T> each;
            if (Configuration.PositionsFollowPadding && hidden is not null && Configuration.PaddingId is int padding)
            {
                var real = _engine.TensorSubtract(Tensor<T>.CreateDefault(new[] { b, l }, NumOps.One), hidden);
                each = _engine.TensorAddScalar(_engine.TensorMultiply(_engine.TensorCumSum(real, 1), real), NumOps.FromDouble(padding));
            }
            else each = _engine.TensorTile(_engine.Reshape(_engine.TensorArange<T>(0, l), new[] { 1, l }), new[] { b, 1 });
            return _engine.Reshape(each, new[] { b * l });
        }
    }

    private Tensor<T> RunLayers(Tensor<T> x, Tensor<T>? bias, IReadOnlyList<(Tensor<T> Key, Tensor<T> Value)>? prefix, int? layerCount,
        Func<int, Tensor<T>, Tensor<T>>? extraScores = null)
    {
        int l = x.Shape[1];
        int run = layerCount ?? Layers.Count;
        if (run < 0 || run > Layers.Count) throw new ArgumentOutOfRangeException(nameof(layerCount));
        var relative = RelativeEmbeddings is null || run == 0 ? null : RelativePositions(RelativeEmbeddings, l);
        for (int i = 0; i < run; i++)
        {
            int index = i;
            x = Run(Layers[i], x, bias, prefix?[i], relative, extraScores is null ? null : scores => extraScores(index, scores));
        }
        return x;
    }

    // 0, 1, 2, ... after the prefix; RoBERTa counts only real tokens, from the padding id + 1, and gives padding its own id.
    private int[,] DefaultPositions(int[,] ids, int first)
    {
        int b = ids.GetLength(0), l = ids.GetLength(1);
        var positions = new int[b, l];
        int? padding = Configuration.PositionsFollowPadding ? Configuration.PaddingId : null;
        for (int i = 0; i < b; i++)
        {
            int next = first + (padding + 1 ?? 0);
            for (int j = 0; j < l; j++) positions[i, j] = padding is int pad && ids[i, j] == pad ? pad : next++;
        }
        return positions;
    }

    // DeBERTa clears the embeddings of hidden tokens: 1 where a token may be attended to, [B, L, width].
    private Tensor<T> Visible(bool[,,] mask, int width)
    {
        int b = mask.GetLength(0), l = mask.GetLength(2);
        var visible = new double[b * l * width];
        for (int i = 0; i < b; i++)
            for (int k = 0; k < l; k++)
                if (mask[i, k, k]) visible.AsSpan(((i * l) + k) * width, width).Fill(1.0);
        return new Tensor<double>(new[] { b, l, width }, new Vector<double>(visible)).Cast<T>();
    }

    /// <summary>The relative-position embeddings a sentence of a given length reaches, and where each query-key pair
    /// reads its score: <c>FromQuery</c> in a <c>[L, 2·span]</c> table of queries, <c>FromKey</c> in one of keys.</summary>
    private sealed record Relative(Tensor<T> Embeddings, Tensor<int> FromQuery, Tensor<int> FromKey);

    private Relative RelativePositions(BiasFreeLinearLayer<T> holder, int length)
    {
        int max = Configuration.MaxPositions, span = Math.Min(length, max);
        var rows = new int[2 * span];
        for (int i = 0; i < rows.Length; i++) rows[i] = max - span + i;
        int[] fromQuery = new int[length * length], fromKey = new int[length * length];
        for (int q = 0; q < length; q++)
            for (int k = 0; k < length; k++)
            {
                int distance = Math.Max(0, Math.Min((2 * span) - 1, q - k + span));
                fromQuery[(q * length) + k] = (q * 2 * span) + distance;
                fromKey[(q * length) + k] = (k * 2 * span) + distance;
            }
        Tensor<int> Index(int[] values) => new(new[] { values.Length }, new Vector<int>(values));
        return new Relative(_engine.TensorIndexSelect(Table(holder, 2 * max, Configuration.Hidden), Index(rows), 0), Index(fromQuery), Index(fromKey));
    }

    // Content-to-position plus position-to-content scores [B·H, L, L] (He et al. 2021, eq. 4): both share the content
    // score's scale, which the caller applies to the sum.
    private Tensor<T> PositionScores(Layer layer, Relative relative, Tensor<T> query, Tensor<T> key)
    {
        var c = Configuration;
        if (layer.PositionKey is null || layer.PositionQuery is null)
            throw new InvalidOperationException("This layer has no relative-position projections.");
        int blocks = query.Shape[0], l = query.Shape[1], hd = query.Shape[2], distances = relative.Embeddings.Shape[0];
        var embeddings = Drop(layer.PositionDropout, relative.Embeddings);
        Tensor<T> Heads(LayerBase<T> projection)
        {
            // [H, hd, 2·span], repeated for every sentence of the batch.
            var heads = _engine.TensorPermute(_engine.Reshape(Rows(projection, embeddings), new[] { distances, c.Heads, hd }), new[] { 1, 2, 0 });
            return blocks == c.Heads ? heads : _engine.TensorTile(heads, new[] { blocks / c.Heads, 1, 1 });
        }
        Tensor<T> Pick(Tensor<T> scores, Tensor<int> index) => _engine.Reshape(
            _engine.TensorIndexSelect(_engine.Reshape(scores, new[] { blocks, l * distances }), index, 1), new[] { blocks, l, l });
        return _engine.TensorAdd(
            Pick(_engine.BatchMatMul(query, Heads(layer.PositionKey)), relative.FromQuery),
            Pick(_engine.BatchMatMul(key, Heads(layer.PositionQuery)), relative.FromKey));
    }

    /// <summary>A key-padding mask <c>[B, L]</c> expanded to the per-query form <see cref="Encode"/> takes.</summary>
    public static bool[,,] KeyMask(bool[,] keys)
    {
        int b = keys.GetLength(0), l = keys.GetLength(1);
        var mask = new bool[b, l, l];
        for (int i = 0; i < b; i++)
            for (int q = 0; q < l; q++)
                for (int k = 0; k < l; k++) mask[i, q, k] = keys[i, k];
        return mask;
    }

    private Tensor<T> Run(Layer layer, Tensor<T> x, Tensor<T>? bias, (Tensor<T> Key, Tensor<T> Value)? prefix, Relative? relative,
        Func<Tensor<T>, Tensor<T>>? extraScores = null)
    {
        var c = Configuration;
        int b = x.Shape[0], l = x.Shape[1], hd = c.Hidden / c.Heads;
        Tensor<T> Split(Tensor<T> rows, int length) => _engine.Reshape(
            _engine.TensorPermute(_engine.Reshape(rows, new[] { b, length, c.Heads, hd }), new[] { 0, 2, 1, 3 }),
            new[] { b * c.Heads, length, hd });
        Tensor<T> Heads(DenseLayer<T> projection) => Split(Rows(projection, x), l);
        // A prefix [P, Hidden] is shared by every batch row and precedes the keys and values.
        Tensor<T> Prefixed(Tensor<T> heads, Tensor<T> prefixRows)
        {
            int p = prefixRows.Shape[0];
            var tiled = _engine.TensorTile(_engine.Reshape(prefixRows, new[] { 1, p, c.Hidden }), new[] { b, 1, 1 });
            return _engine.TensorConcatenate(new[] { Split(tiled, p), heads }, 1);
        }
        var q = Heads(layer.Query);
        var k = Heads(layer.Key);
        var v = Heads(layer.Value);
        if (prefix is { } kv)
        {
            k = Prefixed(k, kv.Key);
            v = Prefixed(v, kv.Value);
        }
        var scores = _engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 }));
        if (relative is not null) scores = _engine.TensorAdd(scores, PositionScores(layer, relative, q, k));
        // DeBERTa adds three scores and scales by sqrt(3d) instead of sqrt(d).
        scores = _engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1.0 / Math.Sqrt(relative is null ? hd : 3 * hd)));
        if (extraScores is not null) scores = _engine.TensorAdd(scores, extraScores(scores));
        if (bias is not null) scores = _engine.TensorAdd(scores, bias);
        var probabilities = Drop(layer.AttentionDropout, _engine.Softmax(scores, axis: 2));
        var context = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(_engine.BatchMatMul(probabilities, v), new[] { b, c.Heads, l, hd }),
            new[] { 0, 2, 1, 3 }), new[] { b, l, c.Hidden });
        var attended = Rows(layer.AttentionNorm, _engine.TensorAdd(Drop(layer.OutputDropout, Rows(layer.AttentionOutput, context)), x));
        var hidden = ActivationHelper.ExactGelu(Rows(layer.Intermediate, attended), _engine);
        return Rows(layer.OutputNorm, _engine.TensorAdd(Drop(layer.OutputDropout, Rows(layer.Output, hidden)), attended));
    }

    /// <summary>Loads a Hugging Face <c>BertModel</c> state dict (names after an optional <paramref name="prefix"/>).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read, string prefix = "", BertCheckpointNames names = BertCheckpointNames.Bert) =>
        LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read), prefix, names);

    /// <summary>Loads a Hugging Face <c>BertModel</c> state dict straight from <paramref name="source"/>.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string prefix = "",
        BertCheckpointNames names = BertCheckpointNames.Bert)
    {
        var c = Configuration;
        int h = c.Hidden, w = EmbeddingWidth;
        bool distil = names == BertCheckpointNames.DistilBert;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{prefix}{name}.weight", $"{prefix}{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name)
            => TorchParameters.LayerNorm(_engine, norm, source, $"{prefix}{name}.weight", $"{prefix}{name}.bias");
        void Rows(BiasFreeLinearLayer<T>? holder, string name, int rows, int width)
        {
            if (holder is not null) TorchParameters.Linear(holder, 1, rows * width, source, $"{prefix}{name}.weight", new[] { rows, width });
        }
        Rows(WordEmbeddings, "embeddings.word_embeddings", c.VocabSize, w);
        Rows(PositionEmbeddings, "embeddings.position_embeddings", c.MaxPositions, w);
        Rows(TypeEmbeddings, "embeddings.token_type_embeddings", c.TypeVocabSize, w);
        Norm(EmbeddingNorm, "embeddings.LayerNorm");
        if (EmbeddingProjection is not null) Linear(EmbeddingProjection, "embeddings_project", w, h);
        Rows(RelativeEmbeddings, "encoder.rel_embeddings", 2 * c.MaxPositions, h);
        for (int i = 0; i < Layers.Count; i++)
        {
            var layer = Layers[i];
            string n = distil ? $"transformer.layer.{i}" : $"encoder.layer.{i}";
            string self = distil ? $"{n}.attention" : $"{n}.attention.self";
            if (c.DisentangledAttention) LoadJointProjection(layer, source, $"{prefix}{self}");
            else
            {
                Linear(layer.Query, distil ? $"{self}.q_lin" : $"{self}.query", h, h);
                Linear(layer.Key, distil ? $"{self}.k_lin" : $"{self}.key", h, h);
                Linear(layer.Value, distil ? $"{self}.v_lin" : $"{self}.value", h, h);
            }
            if (layer.PositionKey is not null) TorchParameters.Linear(layer.PositionKey, h, h, source, $"{prefix}{self}.pos_proj.weight");
            if (layer.PositionQuery is not null) Linear(layer.PositionQuery, $"{self}.pos_q_proj", h, h);
            Linear(layer.AttentionOutput, distil ? $"{self}.out_lin" : $"{n}.attention.output.dense", h, h);
            Norm(layer.AttentionNorm, distil ? $"{n}.sa_layer_norm" : $"{n}.attention.output.LayerNorm");
            Linear(layer.Intermediate, distil ? $"{n}.ffn.lin1" : $"{n}.intermediate.dense", h, c.Intermediate);
            Linear(layer.Output, distil ? $"{n}.ffn.lin2" : $"{n}.output.dense", c.Intermediate, h);
            Norm(layer.OutputNorm, distil ? $"{n}.output_layer_norm" : $"{n}.output.LayerNorm");
        }
    }

    // DeBERTa stores one matrix [3h, h] whose rows run head by head, each head's query, key and value in turn; only the
    // query and the value have a bias.
    private void LoadJointProjection(Layer layer, AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        int h = Configuration.Hidden, hd = h / Configuration.Heads;
        var joint = source.Read($"{name}.in_proj.weight", new[] { 3 * h, h });
        double[] Part(int part)
        {
            var weight = new double[h * h];
            for (int head = 0; head < Configuration.Heads; head++)
                Array.Copy(joint, ((head * 3) + part) * hd * h, weight, head * hd * h, hd * h);
            return weight;
        }
        TorchParameters.Linear(_engine, layer.Query, h, h, Part(0), source.Read($"{name}.q_bias", new[] { h }));
        TorchParameters.Linear(_engine, layer.Key, h, h, Part(1), null);
        TorchParameters.Linear(_engine, layer.Value, h, h, Part(2), source.Read($"{name}.v_bias", new[] { h }));
    }

    /// <summary>BERT's initialization (Hugging Face <c>_init_weights</c>): N(0, 0.02²) weights and embeddings, zero biases,
    /// unit LayerNorms.</summary>
    public void InitializeLikeReference(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        LoadTorchWeights((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            var values = new double[count];
            if (name.Contains("LayerNorm") || name.Contains("layer_norm"))
            {
                if (name.EndsWith(".weight", StringComparison.Ordinal)) for (int i = 0; i < count; i++) values[i] = 1.0;
                return values;
            }
            if (name.EndsWith(".weight", StringComparison.Ordinal))
                for (int i = 0; i < count; i++) values[i] = 0.02 * Normal();
            // nn.Embedding(padding_idx) starts that row at zero; RoBERTa's position table has one too.
            if (Configuration.PaddingId is int pad && (name.Contains("word_embeddings")
                || (Configuration.PositionsFollowPadding && name.Contains("position_embeddings"))))
                Array.Clear(values, pad * shape[1], shape[1]);
            return values;
        });
    }
}
