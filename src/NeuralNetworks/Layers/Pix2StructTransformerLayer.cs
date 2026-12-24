using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Pix2Struct's network (Lee et al. 2023), which MatCha and DePlot share: an encoder over the patches of a page image and a
/// T5 1.1 decoder that writes text.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Each 16 x 16 patch is projected and gets the embedding of its row and of its column, so pages of any shape fit. Encoder and
/// decoder blocks normalize by root mean square before each part, have no biases, and use gated GELU feed-forward blocks. The
/// decoder adds one relative position bias to every self-attention; its output layer has its own weights.
/// </para>
/// <para><b>For Beginners:</b> The encoder looks at the page as a mosaic of small squares; the decoder then writes the answer one
/// word piece at a time, looking back at the squares.</para>
/// </remarks>
[LayerCategory(LayerCategory.Transformer)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, Cost = ComputeCost.High, TestInputShape = "1, 3, 8, 8",
    TestConstructorArgs = "3, 4, 16, 8, 16, 4, 2, 1, 1, 12, 32, 128, 1e-6, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.Continuous, Role = TensorPortRole.EncoderInput)]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Output)]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class Pix2StructTransformerLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _patchSize;
    private readonly int _positions;
    private readonly int _hidden;
    private readonly int _feedForward;
    private readonly int _headWidth;
    private readonly int _heads;
    private readonly int _encoderLayers;
    private readonly int _decoderLayers;
    private readonly int _vocabularySize;
    private readonly int _numBuckets;
    private readonly int _maxDistance;
    private readonly double _epsilon;
    private readonly double _dropout;

    private readonly List<LayerBase<T>> _parts = new();
    private readonly DenseLayer<T> _patches;
    private readonly DenseLayer<T> _rows;
    private readonly DenseLayer<T> _columns;
    private readonly List<Block> _encoder = new();
    private readonly RMSNormalizationLayer<T> _encoderNorm;
    private readonly DenseLayer<T> _tokens;
    private readonly DenseLayer<T> _relativeBias;
    private readonly List<Block> _decoder = new();
    private readonly RMSNormalizationLayer<T> _decoderNorm;
    private readonly DenseLayer<T> _head;

    private sealed record Attention(RMSNormalizationLayer<T> Norm, DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output);

    private sealed record Block(Attention Self, Attention? Cross, RMSNormalizationLayer<T> Norm, DenseLayer<T> Gate, DenseLayer<T> Linear, DenseLayer<T> Output);

    /// <summary>What attention reads from: keys and values <c>[B, heads, positions, width]</c>.</summary>
    internal sealed record Memory(Tensor<T> Key, Tensor<T> Value);

    /// <summary>What the decoder keeps between generated tokens, so each step computes only the new position.</summary>
    internal sealed class DecoderState
    {
        /// <summary>Pages being written about.</summary>
        internal int Batch { get; init; }

        /// <summary>Tokens read so far.</summary>
        internal int Length { get; set; }

        /// <summary>Per block, the page.</summary>
        internal Memory[] Page { get; init; } = Array.Empty<Memory>();

        /// <summary>Per block, the tokens read so far.</summary>
        internal Memory?[] Text { get; init; } = Array.Empty<Memory?>();
    }

    /// <summary>Builds the network with the official starting weights.</summary>
    /// <param name="channels">Image channels.</param>
    /// <param name="patchSize">Side of a square patch in pixels.</param>
    /// <param name="positions">Rows of the two position tables: a page has fewer patch rows, and fewer columns, than this.</param>
    /// <param name="hidden">Width of encoder and decoder.</param>
    /// <param name="feedForward">Width of the feed-forward blocks.</param>
    /// <param name="headWidth">Width of one attention head.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="encoderLayers">Encoder blocks.</param>
    /// <param name="decoderLayers">Decoder blocks.</param>
    /// <param name="vocabularySize">Word pieces the decoder knows.</param>
    /// <param name="numBuckets">Relative position buckets.</param>
    /// <param name="maxDistance">Distance from which every position shares the last bucket.</param>
    /// <param name="epsilon">Epsilon of the normalizations.</param>
    /// <param name="dropout">Dropout of embeddings, attention weights, feed-forward blocks and block outputs.</param>
    public Pix2StructTransformerLayer([LayerState] int channels, [LayerState] int patchSize, [LayerState] int positions, [LayerState] int hidden,
        [LayerState] int feedForward, [LayerState] int headWidth, [LayerState] int heads, [LayerState] int encoderLayers,
        [LayerState] int decoderLayers, [LayerState] int vocabularySize, [LayerState] int numBuckets, [LayerState] int maxDistance,
        [LayerState] double epsilon, [LayerState] double dropout)
        : base(new[] { channels, -1, -1 }, new[] { 1, vocabularySize })
    {
        Positive(channels, nameof(channels));
        Positive(patchSize, nameof(patchSize));
        if (positions < 2) throw new ArgumentOutOfRangeException(nameof(positions), "Row 0 is padding, so the position tables need at least two rows.");
        Positive(hidden, nameof(hidden));
        Positive(feedForward, nameof(feedForward));
        Positive(headWidth, nameof(headWidth));
        Positive(heads, nameof(heads));
        Positive(encoderLayers, nameof(encoderLayers));
        if (vocabularySize < 2) throw new ArgumentOutOfRangeException(nameof(vocabularySize), "The vocabulary holds at least the start and the end token.");
        Positive(decoderLayers, nameof(decoderLayers));
        if (numBuckets < 2) throw new ArgumentOutOfRangeException(nameof(numBuckets), "Use at least 2.");
        if (maxDistance <= numBuckets / 2) throw new ArgumentOutOfRangeException(nameof(maxDistance), $"Use more than half of the {numBuckets} buckets.");
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(dropout));
        _channels = channels;
        _patchSize = patchSize;
        _positions = positions;
        _hidden = hidden;
        _feedForward = feedForward;
        _headWidth = headWidth;
        _heads = heads;
        _encoderLayers = encoderLayers;
        _vocabularySize = vocabularySize;
        _decoderLayers = decoderLayers;
        _numBuckets = numBuckets;
        _maxDistance = maxDistance;
        _epsilon = epsilon;
        _dropout = dropout;

        // Starting weights of the t5x configuration. Its attention divides queries by sqrt(head width); here, as in the published
        // PyTorch weights, that factor is part of the query projection.
        var fanIn = new TruncatedNormalInitializationStrategy<T>();
        double model = Math.Pow(hidden, -0.5);
        _patches = Own(TextEncoderMath<T>.Dense(channels * patchSize * patchSize, hidden, fanIn, bias: true));
        _rows = Own(TextEncoderMath<T>.Dense(positions, hidden, model, bias: false));
        _columns = Own(TextEncoderMath<T>.Dense(positions, hidden, model, bias: false));
        for (int i = 0; i < encoderLayers; i++) _encoder.Add(CreateBlock(cross: false));
        _encoderNorm = Own(new RMSNormalizationLayer<T>(hidden, epsilon));
        _tokens = Own(TextEncoderMath<T>.Dense(vocabularySize, hidden, 1.0, bias: false));
        _relativeBias = Own(TextEncoderMath<T>.Dense(numBuckets, heads,
            new UniformInitializationStrategy<T>(Math.Sqrt(6.0 / (numBuckets + heads))), bias: false));
        for (int i = 0; i < decoderLayers; i++) _decoder.Add(CreateBlock(cross: true));
        _decoderNorm = Own(new RMSNormalizationLayer<T>(hidden, epsilon));
        _head = Own(TextEncoderMath<T>.Dense(hidden, vocabularySize, fanIn, bias: false));
        foreach (var part in _parts) RegisterSubLayer(part);

        static void Positive(int value, string name)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(name, value, "Use a positive number.");
        }

        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            _parts.Add(layer);
            return layer;
        }

        Block CreateBlock(bool cross)
        {
            var self = CreateAttention();
            var page = cross ? CreateAttention() : null;
            return new Block(self, page, Own(new RMSNormalizationLayer<T>(hidden, epsilon)),
                Own(TextEncoderMath<T>.Dense(hidden, feedForward, fanIn, bias: false)),
                Own(TextEncoderMath<T>.Dense(hidden, feedForward, fanIn, bias: false)),
                Own(TextEncoderMath<T>.Dense(feedForward, hidden, fanIn, bias: false)));
        }

        Attention CreateAttention()
        {
            int inner = checked(heads * headWidth);
            return new Attention(Own(new RMSNormalizationLayer<T>(hidden, epsilon)),
                Own(TextEncoderMath<T>.Dense(hidden, inner, Math.Pow((double)hidden * headWidth, -0.5), bias: false)),
                Own(TextEncoderMath<T>.Dense(hidden, inner, model, bias: false)),
                Own(TextEncoderMath<T>.Dense(hidden, inner, model, bias: false)),
                Own(TextEncoderMath<T>.Dense(inner, hidden, Math.Pow(inner, -0.5), bias: false)));
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>Word pieces the decoder knows.</summary>
    internal int VocabularySize => _vocabularySize;

    /// <inheritdoc />
    protected override void OnRandomSeedAssigned() => PropagateSeedToSubLayers();

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        3 => new[]
        {
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(1)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_vocabularySize)),
        },
        4 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(1)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_vocabularySize)),
        },
        _ => null,
    };

    /// <summary>The scores of the first token of the text, given the page.</summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (3 or 4))
            throw new ArgumentException($"Expected a page image [C, H, W] or [B, C, H, W]; got rank {input.Rank}.", nameof(input));
        var pages = input.Rank == 4 ? input : Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
        var scores = Decode(new Tensor<T>(new[] { pages.Shape[0], 1 }), Encode(pages));
        return input.Rank == 4 ? scores : Engine.Reshape(scores, new[] { 1, _vocabularySize });
    }

    /// <summary>The encoder's output <c>[B, patches, hidden]</c> for page images <c>[B, C, H, W]</c> whose sides are whole
    /// patches.</summary>
    internal Tensor<T> Encode(Tensor<T> pages)
    {
        int batch = pages.Shape[0], rows = pages.Shape[2] / _patchSize, columns = pages.Shape[3] / _patchSize;
        if (pages.Shape[1] != _channels || rows == 0 || columns == 0 || pages.Shape[2] % _patchSize != 0 || pages.Shape[3] % _patchSize != 0)
            throw new ArgumentException(
                $"Expected {_channels} channels and sides that are multiples of {_patchSize}; got [{string.Join(", ", pages.Shape.ToArray())}].", nameof(pages));
        if (Math.Max(rows, columns) >= _positions)
            throw new ArgumentException($"The page has {rows} x {columns} patches; the position tables reach {_positions - 1} rows and columns.", nameof(pages));
        int count = rows * columns;

        // Pixels of a patch in the order row, column, channel.
        var split = Engine.TensorPermute(
            Engine.Reshape(pages, new[] { batch, _channels, rows, _patchSize, columns, _patchSize }), new[] { 0, 2, 4, 3, 5, 1 });
        var x = _patches.Forward(Engine.Reshape(split, new[] { batch * count, _patchSize * _patchSize * _channels }));
        int[] rowIds = new int[batch * count], columnIds = new int[batch * count];
        for (int i = 0; i < rowIds.Length; i++)
        {
            rowIds[i] = (i % count / columns) + 1;
            columnIds[i] = (i % count % columns) + 1;
        }
        x = Engine.TensorAdd(x, TextEncoderMath<T>.Lookup(Engine, _rows, Ids(rowIds)));
        x = Drop(Engine.TensorAdd(x, TextEncoderMath<T>.Lookup(Engine, _columns, Ids(columnIds))));
        foreach (var block in _encoder)
        {
            var normed = block.Self.Norm.Forward(x);
            var patches = new Memory(Heads(block.Self.Key.Forward(normed), batch),
                Heads(block.Self.Value.Forward(normed), batch));
            x = Engine.TensorAdd(x, Drop(Attend(block.Self, normed, patches, batch, null)));
            x = Engine.TensorAdd(x, Drop(FeedForward(block, x)));
        }
        return Engine.Reshape(Drop(_encoderNorm.Forward(x)), new[] { batch, count, _hidden });
    }

    /// <summary>The scores <c>[B, L, vocabulary]</c> of the token after each of the given ones <c>[B, L]</c>.</summary>
    internal Tensor<T> Decode(Tensor<T> tokens, Tensor<T> page) => Step(tokens, StartDecoding(page));

    /// <summary>Prepares the decoder to write about encoded pages <c>[B, patches, hidden]</c>.</summary>
    internal DecoderState StartDecoding(Tensor<T> page)
    {
        int batch = page.Shape[0];
        var flat = Engine.Reshape(page, new[] { batch * page.Shape[1], _hidden });
        return new DecoderState
        {
            Batch = batch,
            Text = new Memory?[_decoderLayers],
            Page = _decoder.Select(block =>
            {
                var cross = block.Cross ?? throw new InvalidOperationException("A decoder block attends to the page.");
                return new Memory(Heads(cross.Key.Forward(flat), batch),
                    Heads(cross.Value.Forward(flat), batch));
            }).ToArray(),
        };
    }

    /// <summary>Reads tokens <c>[B, L]</c> (one at a time after the first call) and scores the token after each.</summary>
    internal Tensor<T> Step(Tensor<T> tokens, DecoderState state)
    {
        if (tokens.Rank != 2 || tokens.Shape[0] != state.Batch || tokens.Shape[1] == 0)
            throw new ArgumentException($"Expected token ids [{state.Batch}, L]; got [{string.Join(", ", tokens.Shape.ToArray())}].", nameof(tokens));
        int batch = state.Batch, length = tokens.Shape[1], read = state.Length;
        if (read > 0 && length != 1) throw new ArgumentException("After the first call the decoder reads one token at a time.", nameof(tokens));

        var x = Drop(TextEncoderMath<T>.Lookup(Engine, _tokens, tokens));   // [B·L, hidden]
        var bias = RelativeBias(read, length);
        for (int i = 0; i < _decoderLayers; i++)
        {
            var block = _decoder[i];
            var cross = block.Cross ?? throw new InvalidOperationException("A decoder block attends to the page.");
            var normed = block.Self.Norm.Forward(x);
            var key = Heads(block.Self.Key.Forward(normed), batch);
            var value = Heads(block.Self.Value.Forward(normed), batch);
            if (state.Text[i] is { } before)
            {
                key = Engine.TensorConcatenate(new[] { before.Key, key }, 2);
                value = Engine.TensorConcatenate(new[] { before.Value, value }, 2);
            }
            var text = new Memory(key, value);
            state.Text[i] = text;
            x = Engine.TensorAdd(x, Drop(Attend(block.Self, normed, text, batch, bias)));
            x = Engine.TensorAdd(x, Drop(Attend(cross, cross.Norm.Forward(x), state.Page[i], batch, null)));
            x = Engine.TensorAdd(x, Drop(FeedForward(block, x)));
        }
        state.Length = read + length;
        return Engine.Reshape(_head.Forward(Drop(_decoderNorm.Forward(x))), new[] { batch, length, _vocabularySize });
    }

    private Tensor<T> Heads(Tensor<T> x, int batch) => Engine.TensorPermute(
        Engine.Reshape(x, new[] { batch, x.Shape[0] / batch, _heads, _headWidth }), new[] { 0, 2, 1, 3 });

    // softmax(q kᵀ + bias) v. T5 has no 1/sqrt(width) here: the starting weights of the queries carry it.
    private Tensor<T> Attend(Attention attention, Tensor<T> normed, Memory memory, int batch, Tensor<T>? bias)
    {
        var query = Heads(attention.Query.Forward(normed), batch);
        var scores = Engine.TensorMatMul(query, Engine.TensorPermute(memory.Key, new[] { 0, 1, 3, 2 }));
        if (bias is not null) scores = Engine.TensorAdd(TextEncoderMath<T>.BoundMaskedLogits(Engine, scores), bias);
        var context = Engine.TensorMatMul(Drop(Engine.TensorSoftmax(scores, axis: 3)), memory.Value);
        return attention.Output.Forward(Engine.Reshape(Engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { normed.Shape[0], _heads * _headWidth }));
    }

    private Tensor<T> FeedForward(Block block, Tensor<T> x)
    {
        var normed = block.Norm.Forward(x);
        return block.Output.Forward(Drop(Engine.TensorMultiply(Engine.GELU(block.Gate.Forward(normed)), block.Linear.Forward(normed))));
    }

    // [1, heads, length, read + length]: the bias of each distance, and a large negative number for later tokens.
    private Tensor<T> RelativeBias(int read, int length)
    {
        int keys = read + length;
        var buckets = new int[length * keys];
        for (int i = 0; i < length; i++)
            for (int j = 0; j < keys; j++)
                buckets[(i * keys) + j] = T5RelativePosition.Bucket(j - read - i, false, _numBuckets, _maxDistance);
        var bias = Engine.TensorPermute(
            Engine.Reshape(TextEncoderMath<T>.Lookup(Engine, _relativeBias, Ids(buckets)), new[] { length, keys, _heads }), new[] { 2, 0, 1 });
        if (length > 1) bias = Engine.TensorAdd(bias, TextEncoderMath<T>.CausalBias(length));
        return Engine.Reshape(bias, new[] { 1, _heads, length, keys });
    }

    private static Tensor<T> Ids(int[] values) => new Tensor<int>(values, new[] { values.Length }).Cast<T>();

    private Tensor<T> Drop(Tensor<T> x) => TextEncoderMath<T>.Dropout(Engine, x, IsTrainingMode ? _dropout : 0.0, Random);

    /// <summary>Loads a published network; <paramref name="source"/> holds its tensors under the names of Hugging Face's
    /// <c>Pix2StructForConditionalGeneration</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        TextEncoderMath<T>.LoadLinear(Engine, _patches, _channels * _patchSize * _patchSize, _hidden, source, "encoder.embeddings.patch_projection");
        TextEncoderMath<T>.LoadTable(Engine, _rows, _positions, _hidden, source, "encoder.embeddings.row_embedder.weight");
        TextEncoderMath<T>.LoadTable(Engine, _columns, _positions, _hidden, source, "encoder.embeddings.column_embedder.weight");
        for (int i = 0; i < _encoderLayers; i++)
        {
            string name = $"encoder.encoder.layer.{i}";
            Load(_encoder[i].Self, $"{name}.attention", $"{name}.pre_attention_layer_norm");
            LoadFeedForward(_encoder[i], $"{name}.mlp", $"{name}.pre_mlp_layer_norm");
        }
        Norm(_encoderNorm, "encoder.layernorm");
        TextEncoderMath<T>.LoadTable(Engine, _tokens, _vocabularySize, _hidden, source, "decoder.embed_tokens.weight");
        TextEncoderMath<T>.LoadTable(Engine, _relativeBias, _numBuckets, _heads, source,
            "decoder.layer.0.self_attention.attention.relative_attention_bias.weight");
        for (int i = 0; i < _decoderLayers; i++)
        {
            string name = $"decoder.layer.{i}";
            var cross = _decoder[i].Cross ?? throw new InvalidOperationException("A decoder block attends to the page.");
            Load(_decoder[i].Self, $"{name}.self_attention.attention", $"{name}.self_attention.layer_norm");
            Load(cross, $"{name}.encoder_decoder_attention.attention", $"{name}.encoder_decoder_attention.layer_norm");
            LoadFeedForward(_decoder[i], $"{name}.mlp.DenseReluDense", $"{name}.mlp.layer_norm");
        }
        Norm(_decoderNorm, "decoder.final_layer_norm");
        Linear(_head, _hidden, _vocabularySize, "decoder.lm_head");

        void Linear(DenseLayer<T> layer, int inputs, int outputs, string name) => TextEncoderMath<T>.LoadLinear(Engine, layer, inputs, outputs, source, name);
        void Norm(RMSNormalizationLayer<T> norm, string name)
        {
            var gain = norm.GetGammaTensor();
            source.CopyTo($"{name}.weight", new[] { _hidden }, gain);
            Engine.InvalidatePersistentTensor(gain);
        }
        void Load(Attention attention, string name, string norm)
        {
            int inner = _heads * _headWidth;
            Norm(attention.Norm, norm);
            Linear(attention.Query, _hidden, inner, $"{name}.query");
            Linear(attention.Key, _hidden, inner, $"{name}.key");
            Linear(attention.Value, _hidden, inner, $"{name}.value");
            Linear(attention.Output, inner, _hidden, $"{name}.output");
        }
        void LoadFeedForward(Block block, string name, string norm)
        {
            Norm(block.Norm, norm);
            Linear(block.Gate, _hidden, _feedForward, $"{name}.wi_0");
            Linear(block.Linear, _hidden, _feedForward, $"{name}.wi_1");
            Linear(block.Output, _feedForward, _hidden, $"{name}.wo");
        }
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var part in _parts) part.ResetState();
    }
}
