using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Donut's network (Kim et al. 2022), which Nougat shares: a Swin Transformer that encodes a page image and an mBART decoder that
/// writes text.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The encoder is Swin's stages without the last normalization. The decoder adds a learned embedding of each position to the word
/// piece's embedding, which is scaled by the square root of the width, normalizes the sum, and runs blocks that normalize before
/// self-attention, attention to the page and the feed-forward part, with one more normalization at the end.
/// </para>
/// <para><b>For Beginners:</b> The encoder looks at the page in small windows and passes on ever coarser summaries; the decoder then
/// writes the text one word piece at a time, looking back at the last summary.</para>
/// </remarks>
[LayerCategory(LayerCategory.Transformer)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, Cost = ComputeCost.High, TestInputShape = "1, 3, 8, 8",
    TestConstructorArgs = "3, 2, 8, new[] { 1, 1 }, new[] { 1, 2 }, 2, 2.0, 0.0, 12, 24, 2, 1, 16, 8, 0, 1, false, 1e-5, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.Continuous, Role = TensorPortRole.EncoderInput)]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Output)]
[TensorLayout(TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DonutTransformerLayer<T> : LayerBase<T>, IShapeContract, IPageToTextNetwork<T>
{
    /// <summary>mBART's position table starts two rows late.</summary>
    private const int PositionOffset = 2;

    /// <summary>Standard deviation of every starting weight.</summary>
    private const double Deviation = 0.02;

    private readonly int _channels;
    private readonly int _patchSize;
    private readonly int _embedDim;
    private readonly int[] _depths;
    private readonly int[] _encoderHeads;
    private readonly int _windowSize;
    private readonly double _mlpRatio;
    private readonly double _dropPath;
    private readonly int _hidden;
    private readonly int _feedForward;
    private readonly int _heads;
    private readonly int _decoderLayers;
    private readonly int _vocabularySize;
    private readonly int _positions;
    private readonly int _startToken;
    private readonly int _padToken;
    private readonly bool _tieWords;
    private readonly double _epsilon;
    private readonly double _dropout;

    private readonly List<LayerBase<T>> _parts = new();
    private readonly SwinNetwork<T> _encoder;
    private readonly DenseLayer<T>? _bridge;
    private readonly DenseLayer<T> _words;
    private readonly DenseLayer<T> _places;
    private readonly LayerNormalizationLayer<T> _embeddingNorm;
    private readonly List<Block> _decoder = new();
    private readonly LayerNormalizationLayer<T> _decoderNorm;
    private readonly DenseLayer<T>? _head;

    private sealed record Attention(LayerNormalizationLayer<T> Norm, DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output);

    private sealed record Block(Attention Self, Attention Cross, LayerNormalizationLayer<T> Norm, DenseLayer<T> Expand, DenseLayer<T> Shrink);

    /// <summary>Builds the network with the starting weights of the published classes.</summary>
    /// <param name="channels">Image channels.</param>
    /// <param name="patchSize">Side of a square patch in pixels.</param>
    /// <param name="embedDim">Width of the encoder's first stage; each further stage doubles it.</param>
    /// <param name="depths">Blocks of each encoder stage.</param>
    /// <param name="encoderHeads">Attention heads of each encoder stage.</param>
    /// <param name="windowSize">Side of an attention window in patches.</param>
    /// <param name="mlpRatio">Width of the encoder's feed-forward blocks, as a multiple of the stage's width.</param>
    /// <param name="dropPath">Chance that training skips the last encoder block; it rises from 0 at the first.</param>
    /// <param name="hidden">Width of the decoder. If the encoder ends at another width, a linear layer joins them.</param>
    /// <param name="feedForward">Width of the decoder's feed-forward blocks.</param>
    /// <param name="heads">Attention heads of the decoder.</param>
    /// <param name="decoderLayers">Decoder blocks.</param>
    /// <param name="vocabularySize">Word pieces the decoder knows.</param>
    /// <param name="positions">Most tokens the decoder can read.</param>
    /// <param name="startToken">Id a text starts with.</param>
    /// <param name="padToken">Id that pads texts; its embedding starts at zero.</param>
    /// <param name="tieWords">Whether the output layer reuses the word embeddings.</param>
    /// <param name="epsilon">Epsilon of the normalizations.</param>
    /// <param name="dropout">Dropout of the decoder's embeddings and block outputs.</param>
    public DonutTransformerLayer([LayerState] int channels, [LayerState] int patchSize, [LayerState] int embedDim, [LayerState] int[] depths,
        [LayerState] int[] encoderHeads, [LayerState] int windowSize, [LayerState] double mlpRatio, [LayerState] double dropPath,
        [LayerState] int hidden, [LayerState] int feedForward, [LayerState] int heads, [LayerState] int decoderLayers,
        [LayerState] int vocabularySize, [LayerState] int positions, [LayerState] int startToken, [LayerState] int padToken,
        [LayerState] bool tieWords, [LayerState] double epsilon, [LayerState] double dropout)
        : base(new[] { channels, -1, -1 }, new[] { 1, vocabularySize })
    {
        Positive(channels, nameof(channels));
        Positive(patchSize, nameof(patchSize));
        Positive(embedDim, nameof(embedDim));
        if (depths is null || depths.Length == 0 || depths.Any(depth => depth <= 0))
            throw new ArgumentException("Give every encoder stage at least one block.", nameof(depths));
        if (encoderHeads is null || encoderHeads.Length != depths.Length || encoderHeads.Where((count, stage) => count <= 0 || (embedDim << stage) % count != 0).Any())
            throw new ArgumentException("Give each encoder stage a number of heads that divides its width.", nameof(encoderHeads));
        Positive(windowSize, nameof(windowSize));
        if (!(mlpRatio * embedDim >= 1)) throw new ArgumentOutOfRangeException(nameof(mlpRatio));
        if (!(dropPath >= 0 && dropPath < 1)) throw new ArgumentOutOfRangeException(nameof(dropPath));
        Positive(hidden, nameof(hidden));
        Positive(feedForward, nameof(feedForward));
        Positive(heads, nameof(heads));
        if (hidden % heads != 0) throw new ArgumentException($"{heads} heads do not divide the decoder's width of {hidden}.", nameof(heads));
        Positive(decoderLayers, nameof(decoderLayers));
        Positive(vocabularySize, nameof(vocabularySize));
        Positive(positions, nameof(positions));
        if (startToken < 0 || startToken >= vocabularySize) throw new ArgumentOutOfRangeException(nameof(startToken));
        if (padToken < 0 || padToken >= vocabularySize) throw new ArgumentOutOfRangeException(nameof(padToken));
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(dropout));
        _channels = channels;
        _patchSize = patchSize;
        _embedDim = embedDim;
        _depths = (int[])depths.Clone();
        _encoderHeads = (int[])encoderHeads.Clone();
        _windowSize = windowSize;
        _mlpRatio = mlpRatio;
        _dropPath = dropPath;
        _hidden = hidden;
        _feedForward = feedForward;
        _heads = heads;
        _decoderLayers = decoderLayers;
        _vocabularySize = vocabularySize;
        _positions = positions;
        _startToken = startToken;
        _padToken = padToken;
        _tieWords = tieWords;
        _epsilon = epsilon;
        _dropout = dropout;

        _encoder = new SwinNetwork<T>(Engine, _parts, new SwinConfiguration
        {
            Channels = channels, PatchSize = patchSize, EmbedDim = embedDim, Depths = _depths, Heads = _encoderHeads, WindowSize = windowSize,
            MlpRatio = mlpRatio, LayerNormEpsilon = epsilon, DropPathRate = dropPath, OutStages = Array.Empty<int>(),
            InitializerRange = Deviation, AlwaysShift = false,
        });
        if (EncoderWidth != hidden) _bridge = Linear(EncoderWidth, hidden);
        _words = Own(TextEncoderMath<T>.Dense(vocabularySize, hidden, new WordTableStart(padToken), bias: false));
        _places = Own(TextEncoderMath<T>.Dense(positions + PositionOffset, hidden, Deviation, bias: false));
        _embeddingNorm = Norm();
        for (int i = 0; i < decoderLayers; i++)
            _decoder.Add(new Block(CreateAttention(), CreateAttention(), Norm(), Linear(hidden, feedForward), Linear(feedForward, hidden)));
        _decoderNorm = Norm();
        if (!tieWords) _head = Own(TextEncoderMath<T>.Dense(hidden, vocabularySize, Deviation, bias: false));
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

        DenseLayer<T> Linear(int inputs, int outputs) => Own(TextEncoderMath<T>.Dense(inputs, outputs, Deviation, bias: true));

        LayerNormalizationLayer<T> Norm() => Own(new LayerNormalizationLayer<T>(hidden, epsilon));

        Attention CreateAttention() => new(Norm(), Linear(hidden, hidden), Linear(hidden, hidden), Linear(hidden, hidden), Linear(hidden, hidden));
    }

    // Normal starting weights with a row of zeros for the padding token.
    private sealed class WordTableStart : InitializationStrategyBase<T>
    {
        private readonly int _padToken;

        public WordTableStart(int padToken) => _padToken = padToken;

        public override bool IsLazy => false;

        public override bool LoadFromExternal => false;

        public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
        {
            new NormalInitializationStrategy<T>(Random, 0.0, Deviation).InitializeWeights(weights, inputSize, outputSize);
            weights.AsWritableSpan().Slice(_padToken * outputSize, outputSize).Clear();
        }

        public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);
    }

    private int EncoderWidth => _embedDim << (_depths.Length - 1);

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public int VocabularySize => _vocabularySize;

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

    /// <summary>The scores of the token after the start token, given the page.</summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (3 or 4))
            throw new ArgumentException($"Expected a page image [C, H, W] or [B, C, H, W]; got rank {input.Rank}.", nameof(input));
        var pages = input.Rank == 4 ? input : Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] });
        var scores = this.Decode(Tensor<T>.CreateDefault(new[] { pages.Shape[0], 1 }, NumOps.FromDouble(_startToken)), Encode(pages));
        return input.Rank == 4 ? scores : Engine.Reshape(scores, new[] { 1, _vocabularySize });
    }

    /// <inheritdoc />
    /// <returns><c>[B, positions, width of the encoder's last stage]</c>.</returns>
    public Tensor<T> Encode(Tensor<T> pages)
    {
        if (pages.Rank != 4 || pages.Shape[1] != _channels)
            throw new ArgumentException($"Expected page images [B, {_channels}, H, W]; got [{string.Join(", ", pages.Shape.ToArray())}].", nameof(pages));
        _encoder.Training = IsTrainingMode;
        if (IsTrainingMode && _dropPath > 0) _encoder.SeedDropPath(Random);
        return _encoder.Encode(pages);
    }

    /// <inheritdoc />
    public PageDecoderState<T> StartDecoding(Tensor<T> page)
    {
        int batch = page.Shape[0];
        var flat = Engine.Reshape(page, new[] { batch * page.Shape[1], page.Shape[2] });
        if (_bridge is not null) flat = _bridge.Forward(flat);
        return new PageDecoderState<T>
        {
            Batch = batch,
            Text = new AttentionMemory<T>?[_decoderLayers],
            Page = _decoder.Select(block => Remember(block.Cross, flat, batch)).ToArray(),
        };
    }

    /// <inheritdoc />
    public Tensor<T> Step(Tensor<T> tokens, PageDecoderState<T> state)
    {
        int batch = state.Batch, length = state.Accept(tokens), read = state.Length;
        if (read + length > _positions)
            throw new ArgumentException($"The decoder can read {_positions} tokens; this would be number {read + length}.", nameof(tokens));

        var places = new int[batch * length];
        for (int i = 0; i < places.Length; i++) places[i] = read + (i % length) + PositionOffset;
        var x = Engine.TensorMultiplyScalar(TextEncoderMath<T>.Lookup(Engine, _words, tokens), NumOps.FromDouble(Math.Sqrt(_hidden)));
        x = Engine.TensorAdd(x, TextEncoderMath<T>.Lookup(Engine, _places, new Tensor<int>(places, new[] { places.Length }).Cast<T>()));
        x = Drop(_embeddingNorm.Forward(x));   // [B·L, hidden]
        var causal = length == 1 ? null : Engine.Reshape(TextEncoderMath<T>.CausalBias(length), new[] { 1, 1, length, length });
        for (int i = 0; i < _decoderLayers; i++)
        {
            var block = _decoder[i];
            var normed = block.Self.Norm.Forward(x);
            var added = Remember(block.Self, normed, batch);
            var text = state.Extend(Engine, i, added.Key, added.Value);
            x = Engine.TensorAdd(x, Drop(Attend(block.Self, normed, text, batch, causal)));
            x = Engine.TensorAdd(x, Drop(Attend(block.Cross, block.Cross.Norm.Forward(x), state.Page[i], batch, null)));
            x = Engine.TensorAdd(x, Drop(block.Shrink.Forward(ActivationHelper.ExactGelu(block.Expand.Forward(block.Norm.Forward(x)), Engine))));
        }
        state.Length = read + length;
        x = _decoderNorm.Forward(x);
        var scores = _head is null ? Engine.TensorMatMul(x, Engine.TensorTranspose(_words.GetWeights())) : _head.Forward(x);
        return Engine.Reshape(scores, new[] { batch, length, _vocabularySize });
    }

    private AttentionMemory<T> Remember(Attention attention, Tensor<T> x, int batch) => new(
        TextEncoderMath<T>.SplitHeads(Engine, attention.Key.Forward(x), batch, _heads),
        TextEncoderMath<T>.SplitHeads(Engine, attention.Value.Forward(x), batch, _heads));

    private Tensor<T> Attend(Attention attention, Tensor<T> normed, AttentionMemory<T> memory, int batch, Tensor<T>? bias) =>
        attention.Output.Forward(TextEncoderMath<T>.AttendTo(Engine, TextEncoderMath<T>.SplitHeads(Engine, attention.Query.Forward(normed), batch, _heads),
            memory, 1.0 / Math.Sqrt((double)_hidden / _heads), bias, 0.0, Random));

    private Tensor<T> Drop(Tensor<T> x) => TextEncoderMath<T>.Dropout(Engine, x, IsTrainingMode ? _dropout : 0.0, Random);

    /// <summary>Loads a published network; <paramref name="source"/> holds its tensors under the names of Hugging Face's
    /// <c>VisionEncoderDecoderModel</c> with a <c>DonutSwin</c> encoder and an <c>MBart</c> decoder.</summary>
    /// <remarks>Rows of the word tables that the checkpoint does not have, for word pieces added since, keep their starting weights.</remarks>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        _encoder.LoadTorchWeights(source.WithNames(EncoderName));
        if (_bridge is not null) TextEncoderMath<T>.LoadLinear(Engine, _bridge, EncoderWidth, _hidden, source, "enc_to_dec_proj");

        const string Decoder = "decoder.model.decoder", Words = Decoder + ".embed_tokens.weight", Head = "decoder.lm_head.weight";
        int stored = source.ShapeOf(Words) is { Length: 2 } shape ? checked((int)shape[0]) : _vocabularySize;
        if (stored > _vocabularySize)
            throw new InvalidDataException($"The checkpoint knows {stored} word pieces, more than the vocabulary of {_vocabularySize}. Set VocabSize to {stored}.");
        source.CopyTo(Words, new[] { stored, _hidden }, _words.GetWeights());
        Engine.InvalidatePersistentTensor(_words.GetWeights());
        string output = source.Contains(Head) ? Head : Words;
        if (_head is null)
        {
            if (output == Head && !HoldsWords()) throw new InvalidDataException(
                "The checkpoint's output layer is not its word embeddings. Set TieWordEmbeddings to false.");
        }
        else if (stored == _vocabularySize) TextEncoderMath<T>.LoadLinear(Engine, _head, _hidden, _vocabularySize, source, output.Substring(0, output.Length - ".weight".Length));
        else
        {
            var known = new Tensor<T>(new[] { _hidden, stored });
            source.CopyTransposedTo(output, stored, _hidden, known);
            var weights = _head.GetWeights();   // [hidden, vocabulary]
            for (int i = 0; i < _hidden; i++) known.AsSpan().Slice(i * stored, stored).CopyTo(weights.AsWritableSpan().Slice(i * _vocabularySize, stored));
            weights.IncrementVersion();
            Engine.InvalidatePersistentTensor(weights);
        }

        LoadPlaces(source, $"{Decoder}.embed_positions.weight");
        Norm(_embeddingNorm, $"{Decoder}.layernorm_embedding");
        for (int i = 0; i < _decoderLayers; i++)
        {
            string name = $"{Decoder}.layers.{i}";
            Load(_decoder[i].Self, $"{name}.self_attn");
            Load(_decoder[i].Cross, $"{name}.encoder_attn");
            Norm(_decoder[i].Norm, $"{name}.final_layer_norm");
            TextEncoderMath<T>.LoadLinear(Engine, _decoder[i].Expand, _hidden, _feedForward, source, $"{name}.fc1");
            TextEncoderMath<T>.LoadLinear(Engine, _decoder[i].Shrink, _feedForward, _hidden, source, $"{name}.fc2");
        }
        Norm(_decoderNorm, $"{Decoder}.layer_norm");

        void Norm(LayerNormalizationLayer<T> norm, string name) =>
            TextToSpeech.CodecBased.TorchParameters.LayerNorm(Engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Load(Attention attention, string name)
        {
            Norm(attention.Norm, $"{name}_layer_norm");
            TextEncoderMath<T>.LoadLinear(Engine, attention.Query, _hidden, _hidden, source, $"{name}.q_proj");
            TextEncoderMath<T>.LoadLinear(Engine, attention.Key, _hidden, _hidden, source, $"{name}.k_proj");
            TextEncoderMath<T>.LoadLinear(Engine, attention.Value, _hidden, _hidden, source, $"{name}.v_proj");
            TextEncoderMath<T>.LoadLinear(Engine, attention.Output, _hidden, _hidden, source, $"{name}.out_proj");
        }
        bool HoldsWords()
        {
            var head = new Tensor<T>(new[] { stored, _hidden });
            source.CopyTo(Head, new[] { stored, _hidden }, head);
            var words = _words.GetWeights().AsSpan();
            var scores = head.AsSpan();
            var same = EqualityComparer<T>.Default;
            for (int i = 0; i < scores.Length; i++)
                if (!same.Equals(scores[i], words[i])) return false;
            return true;
        }
    }

    // A table for longer texts is cut, one for shorter texts is stretched, as the authors do when they change the text length.
    private void LoadPlaces(TorchTensorSource source, string name)
    {
        int rows = _positions + PositionOffset;
        int stored = source.ShapeOf(name) is { Length: 2 } shape ? checked((int)shape[0]) : rows;
        if (stored == rows)
        {
            TextEncoderMath<T>.LoadTable(Engine, _places, rows, _hidden, source, name);
            return;
        }
        double[] table = source.Read(name, new[] { stored, _hidden });
        if (stored < rows)
        {
            var longer = new double[rows * _hidden];
            for (int row = 0; row < rows; row++)
            {
                double at = Math.Max(0.0, ((row + 0.5) * stored / rows) - 0.5);
                int below = Math.Min((int)at, stored - 1), above = Math.Min(below + 1, stored - 1);
                for (int i = 0; i < _hidden; i++)
                    longer[(row * _hidden) + i] = ((1 - (at - below)) * table[(below * _hidden) + i]) + ((at - below) * table[(above * _hidden) + i]);
            }
            table = longer;
        }
        var weights = _places.GetWeights();
        ConversionsHelper.FromDoubles<T>(table.AsSpan(0, rows * _hidden), weights.AsWritableSpan());
        weights.IncrementVersion();
        Engine.InvalidatePersistentTensor(weights);
    }

    // SwinNetwork asks for the names of the newest SwinBackbone; Donut's checkpoints keep the older ones.
    internal static string EncoderName(string name)
    {
        name = "encoder." + name.Substring("swin.".Length);
        foreach (var (asked, stored) in EncoderNames)
            if (name.Contains(asked)) return name.Replace(asked, stored);
        return name;
    }

    private static readonly (string Asked, string Stored)[] EncoderNames =
    {
        (".attention.q_proj.", ".attention.self.query."),
        (".attention.k_proj.", ".attention.self.key."),
        (".attention.v_proj.", ".attention.self.value."),
        (".attention.o_proj.", ".attention.output.dense."),
        (".attention.relative_position_bias.", ".attention.self."),
        (".mlp.fc1.", ".intermediate.dense."),
        (".mlp.fc2.", ".output.dense."),
    };

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var part in _parts) part.ResetState();
    }
}
