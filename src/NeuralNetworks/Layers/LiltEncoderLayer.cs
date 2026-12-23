using AiDotNet.Attributes;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// LiLT (Wang et al. 2022) from a page to its text hidden states: a RoBERTa-like text Transformer and a narrow layout
/// Transformer side by side, each of which adds the other's attention scores to its own (BiACM, Section 3.3).
/// </summary>
/// <remarks>
/// <para>Reads tokens as (id, left, top, right, bottom) in <c>[B, L, 5]</c> or <c>[L, 5]</c> and returns
/// <c>[B, L, hidden]</c> or <c>[L, hidden]</c>. Tokens with the padding id are hidden from attention.</para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.High, TestInputShape = "1, 3, 5",
    TestConstructorArgs = "16, 8, 16, 2, 2, 12, 16, 1, 2, 1, 2, 1e-5, 0.0, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class LiltEncoderLayer<T> : LayerBase<T>, IShapeContract, ILayoutEncoder
{
    private const int RowWidth = 5;

    private readonly int _vocabularySize;
    private readonly int _maxPositions;
    private readonly int _coordinateRows;
    private readonly int _coordinateSize;
    private readonly int _shapeSize;
    private readonly int _hidden;
    private readonly int _intermediate;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _paddingId;
    private readonly int _shrinkRatio;
    private readonly double _epsilon;
    private readonly double _dropout;
    private readonly double _attentionDropout;

    private readonly List<LayerBase<T>> _parts = new();
    private readonly List<DropoutLayer<T>> _dropouts = new();
    private readonly BertNetwork<T> _network;
    private readonly LayoutBoxEmbeddings<T> _boxes;
    private readonly DenseLayer<T> _boxProjection;
    private readonly BiasFreeLinearLayer<T> _boxPositions;
    private readonly LayerNormalizationLayer<T> _boxNorm;
    private readonly DropoutLayer<T>? _boxDropout;
    private readonly List<LayoutBlock> _blocks = new();

    private sealed record LayoutBlock(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> AttentionOutput,
        LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Intermediate, DenseLayer<T> Output, LayerNormalizationLayer<T> OutputNorm,
        DropoutLayer<T>? AttentionDropout, DropoutLayer<T>? OutputDropout);

    /// <param name="vocabularySize">Rows of the word embedding.</param>
    /// <param name="maxPositions">Rows of both position embeddings (514: two are RoBERTa's reserved ids).</param>
    /// <param name="coordinateRows">Rows of the box embeddings (1024).</param>
    /// <param name="coordinateSize">Width of each of the four coordinate embeddings.</param>
    /// <param name="shapeSize">Width of the height and width embeddings.</param>
    /// <param name="hidden">Width of the text stream; equals 4 * coordinateSize + 2 * shapeSize.</param>
    /// <param name="intermediate">Width of the text stream's feed-forward blocks.</param>
    /// <param name="numLayers">Transformer layers.</param>
    /// <param name="numHeads">Attention heads of both streams.</param>
    /// <param name="paddingId">Id of the padding token.</param>
    /// <param name="shrinkRatio">How many times narrower the layout stream is (4).</param>
    /// <param name="epsilon">Epsilon of the layer normalizations.</param>
    /// <param name="dropout">Hidden-state dropout.</param>
    /// <param name="attentionDropout">Dropout on attention probabilities.</param>
    public LiltEncoderLayer([LayerState] int vocabularySize, [LayerState] int maxPositions, [LayerState] int coordinateRows,
        [LayerState] int coordinateSize, [LayerState] int shapeSize, [LayerState] int hidden, [LayerState] int intermediate,
        [LayerState] int numLayers, [LayerState] int numHeads, [LayerState] int paddingId, [LayerState] int shrinkRatio,
        [LayerState] double epsilon, [LayerState] double dropout, [LayerState] double attentionDropout)
        : base(new[] { -1, RowWidth }, new[] { -1, hidden })
    {
        void Positive(int value, string name)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(name, $"{name} must be positive; got {value}.");
        }
        Positive(vocabularySize, nameof(vocabularySize));
        Positive(coordinateRows, nameof(coordinateRows));
        Positive(coordinateSize, nameof(coordinateSize));
        Positive(shapeSize, nameof(shapeSize));
        Positive(numLayers, nameof(numLayers));
        Positive(numHeads, nameof(numHeads));
        Positive(shrinkRatio, nameof(shrinkRatio));
        if (hidden <= 0 || hidden % shrinkRatio != 0 || hidden / shrinkRatio % numHeads != 0)
            throw new ArgumentException($"The width ({hidden}) divided by the shrink ratio ({shrinkRatio}) must be a positive multiple of the head count ({numHeads}).", nameof(hidden));
        if (intermediate < shrinkRatio) throw new ArgumentOutOfRangeException(nameof(intermediate));
        if ((4 * coordinateSize) + (2 * shapeSize) != hidden)
            throw new ArgumentException(
                $"Four coordinate embeddings of {coordinateSize} and two shape embeddings of {shapeSize} are {(4 * coordinateSize) + (2 * shapeSize)} wide together; the hidden width is {hidden}.",
                nameof(coordinateSize));
        if (paddingId < 0 || paddingId >= vocabularySize) throw new ArgumentOutOfRangeException(nameof(paddingId));
        if (paddingId > maxPositions - 2) throw new ArgumentOutOfRangeException(nameof(maxPositions), "Positions start after the padding id, so the table needs a row beyond it.");
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(dropout));
        if (!(attentionDropout >= 0 && attentionDropout < 1)) throw new ArgumentOutOfRangeException(nameof(attentionDropout));

        _vocabularySize = vocabularySize;
        _maxPositions = maxPositions;
        _coordinateRows = coordinateRows;
        _coordinateSize = coordinateSize;
        _shapeSize = shapeSize;
        _hidden = hidden;
        _intermediate = intermediate;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _paddingId = paddingId;
        _shrinkRatio = shrinkRatio;
        _epsilon = epsilon;
        _dropout = dropout;
        _attentionDropout = attentionDropout;

        var normal = new NormalInitializationStrategy<T>(0.0, 0.02);
        _network = new BertNetwork<T>(Engine, _parts, new BertConfiguration
        {
            VocabSize = vocabularySize,
            MaxPositions = maxPositions,
            Hidden = hidden,
            Intermediate = intermediate,
            Layers = numLayers,
            Heads = numHeads,
            TypeVocabSize = 1,
            PaddingId = paddingId,
            PositionsFollowPadding = true,
            LayerNormEpsilon = epsilon,
            Dropout = dropout,
            AttentionDropout = attentionDropout,
        }, normal);
        _boxes = new LayoutBoxEmbeddings<T>(Engine, _parts, coordinateRows, coordinateSize, shapeSize);
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            _parts.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int inputs, int outputs)
        {
            var layer = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new ActivationFunctions.IdentityActivation<T>(), normal));
            layer.ResolveShapesOnly(new[] { inputs });
            return layer;
        }
        DropoutLayer<T>? Dropout(double rate)
        {
            if (rate <= 0) return null;
            var layer = Add(new DropoutLayer<T>(rate));
            _dropouts.Add(layer);
            return layer;
        }
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(LayoutWidth, epsilon));
        _boxProjection = Linear(hidden, LayoutWidth);
        _boxPositions = Add(new BiasFreeLinearLayer<T>(1, maxPositions * LayoutWidth));
        _boxNorm = Norm();
        _boxDropout = Dropout(dropout);
        for (int i = 0; i < numLayers; i++)
            _blocks.Add(new LayoutBlock(Linear(LayoutWidth, LayoutWidth), Linear(LayoutWidth, LayoutWidth), Linear(LayoutWidth, LayoutWidth),
                Linear(LayoutWidth, LayoutWidth), Norm(), Linear(LayoutWidth, LayoutIntermediate), Linear(LayoutIntermediate, LayoutWidth), Norm(),
                Dropout(attentionDropout), Dropout(dropout)));
        foreach (var dropoutLayer in _dropouts) dropoutLayer.SetTrainingMode(false);
        foreach (var part in _parts) RegisterSubLayer(part);
        InitializeTables(Random);
        NoteConstructorInitialization(DrawnWeights());
    }

    private int LayoutWidth => _hidden / _shrinkRatio;

    private int LayoutIntermediate => _intermediate / _shrinkRatio;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    private Tensor<T>[] DrawnWeights() => _network.TableWeights().Concat(_boxes.Tables.Select(t => t.Weights)).Append(_boxPositions.Weights).ToArray();

    // The official _init_weights: every table from N(0, 0.02²), with a zero row for padding.
    private void InitializeTables(Random random)
    {
        _network.InitializeTables(random);
        foreach (var table in _boxes.Tables.Append(_boxPositions))
        {
            var weights = table.Weights.AsWritableSpan();
            SeededNoiseTensors.WriteStandardNormalPairs(weights, random, 0.02);
            if (ReferenceEquals(table, _boxPositions)) weights.Slice(_paddingId * LayoutWidth, LayoutWidth).Clear();
            table.Weights.IncrementVersion();
            Engine.InvalidatePersistentTensor(table.Weights);
        }
    }

    /// <inheritdoc />
    protected override void OnRandomSeedAssigned()
    {
        // Inside a seed scope the base constructor assigns the seed; this constructor then draws from it.
        if (_network is null) return;
        var drawn = DrawnWeights();
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            InitializeTables(random);
            CompleteSeededReinitialization(drawn);
        }
        PropagateSeedToSubLayers();
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _network.Training = isTraining;
        foreach (var dropout in _dropouts) dropout.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        }
        : null;

    /// <inheritdoc />
    public int TokenCount(int[] shape) => shape.Length is 2 or 3 && shape[shape.Length - 1] == RowWidth
        ? shape[shape.Length - 2]
        : throw new ArgumentException($"The encoder reads token rows [B, L, {RowWidth}] or [L, {RowWidth}]; got [{string.Join(", ", shape)}].");

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int tokens = TokenCount(input.Shape.ToArray()), batch = input.Rank == 2 ? 1 : input.Shape[0];
        var rows = Engine.Reshape(input, new[] { batch, tokens, RowWidth });
        var ids = Engine.Reshape(Engine.TensorSlice(rows, new[] { 0, 0, 0 }, new[] { batch, tokens, 1 }), new[] { batch, tokens });
        var boxes = Engine.Reshape(Engine.TensorSlice(rows, new[] { 0, 0, 1 }, new[] { batch, tokens, 4 }), new[] { batch * tokens, 4 });
        var (text, hidden) = _network.Embed(ids);
        var padding = hidden is null ? null : _network.PaddingBias(hidden, tokens);

        var positions = Engine.Reshape(_boxPositions.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }))),
            new[] { _maxPositions, LayoutWidth });
        var layout = _boxNorm.Forward(Engine.TensorAdd(_boxProjection.Forward(_boxes.Embed(boxes)),
            Engine.TensorEmbeddingLookupFromFloatIndices(positions, _network.PositionIds(hidden, batch, tokens))));
        layout = Drop(_boxDropout, layout);

        // Each layer's text scores drive the layout stream, whose own scores go back into the text stream.
        text = _network.Attend(text, padding, (index, textScores) =>
        {
            var block = _blocks[index];
            int head = LayoutWidth / _numHeads;
            Tensor<T> Heads(DenseLayer<T> projection) => Engine.Reshape(Engine.TensorPermute(
                Engine.Reshape(projection.Forward(layout), new[] { batch, tokens, _numHeads, head }), new[] { 0, 2, 1, 3 }),
                new[] { batch * _numHeads, tokens, head });
            var scores = Engine.TensorMultiplyScalar(Engine.BatchMatMul(Heads(block.Query), Engine.TensorPermute(Heads(block.Key), new[] { 0, 2, 1 })),
                NumOps.FromDouble(1.0 / Math.Sqrt(head)));
            var joint = Engine.TensorAdd(scores, textScores);
            if (padding is not null) joint = Engine.TensorAdd(joint, padding);
            var context = Engine.BatchMatMul(Drop(block.AttentionDropout, Engine.Softmax(joint, axis: 2)), Heads(block.Value));
            var merged = Engine.Reshape(Engine.TensorPermute(Engine.Reshape(context, new[] { batch, _numHeads, tokens, head }), new[] { 0, 2, 1, 3 }),
                new[] { batch * tokens, LayoutWidth });
            var attended = block.AttentionNorm.Forward(Engine.TensorAdd(Drop(block.OutputDropout, block.AttentionOutput.Forward(merged)), layout));
            var wide = ActivationHelper.ExactGelu(block.Intermediate.Forward(attended), Engine);
            layout = block.OutputNorm.Forward(Engine.TensorAdd(Drop(block.OutputDropout, block.Output.Forward(wide)), attended));
            return scores;
        });
        return input.Rank == 2 ? Engine.Reshape(text, new[] { tokens, _hidden }) : text;
    }

    private static Tensor<T> Drop(DropoutLayer<T>? dropout, Tensor<T> x) => dropout is null ? x : dropout.Forward(x);

    /// <summary>Loads the published encoder; <paramref name="source"/> holds its tensors under their names in Hugging Face's
    /// <c>LiltModel</c>.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        _network.LoadTorchWeights(source);
        foreach (var (table, name, width) in _boxes.Tables.Zip(new[] { ("x", _coordinateSize), ("y", _coordinateSize), ("h", _shapeSize), ("w", _shapeSize) },
            (table, part) => (table, part.Item1, part.Item2)))
            TorchParameters.Linear(table, 1, _coordinateRows * width, source, $"layout_embeddings.{name}_position_embeddings.weight", new[] { _coordinateRows, width });
        void Linear(DenseLayer<T> layer, int inputs, int outputs, string name) =>
            TorchParameters.Linear(Engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> layer, string name) => TorchParameters.LayerNorm(Engine, layer, source, $"{name}.weight", $"{name}.bias");
        Linear(_boxProjection, _hidden, LayoutWidth, "layout_embeddings.box_linear_embeddings");
        TorchParameters.Linear(_boxPositions, 1, _maxPositions * LayoutWidth, source, "layout_embeddings.box_position_embeddings.weight", new[] { _maxPositions, LayoutWidth });
        Norm(_boxNorm, "layout_embeddings.LayerNorm");
        for (int i = 0; i < _blocks.Count; i++)
        {
            string at = $"encoder.layer.{i}.";
            var block = _blocks[i];
            Linear(block.Query, LayoutWidth, LayoutWidth, at + "attention.self.layout_query");
            Linear(block.Key, LayoutWidth, LayoutWidth, at + "attention.self.layout_key");
            Linear(block.Value, LayoutWidth, LayoutWidth, at + "attention.self.layout_value");
            Linear(block.AttentionOutput, LayoutWidth, LayoutWidth, at + "attention.layout_output.dense");
            Norm(block.AttentionNorm, at + "attention.layout_output.LayerNorm");
            Linear(block.Intermediate, LayoutWidth, LayoutIntermediate, at + "layout_intermediate.dense");
            Linear(block.Output, LayoutIntermediate, LayoutWidth, at + "layout_output.dense");
            Norm(block.OutputNorm, at + "layout_output.LayerNorm");
        }
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var part in _parts) part.ResetState();
    }
}
