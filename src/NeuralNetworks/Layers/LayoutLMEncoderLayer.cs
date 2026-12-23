using AiDotNet.Attributes;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// LayoutLM (Xu et al. 2020) from a page to its hidden states: BERT whose token embeddings also carry the token's box.
/// </summary>
/// <remarks>
/// <para>Reads tokens as (id, left, top, right, bottom) in <c>[B, L, 5]</c> or <c>[L, 5]</c> and returns
/// <c>[B, L, hidden]</c> or <c>[L, hidden]</c>. Tokens with the padding id are hidden from attention.</para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 3, Cost = ComputeCost.High, TestInputShape = "1, 3, 5",
    TestConstructorArgs = "16, 8, 16, 12, 16, 1, 2, 0, 2, 1e-12, 0.0, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class LayoutLMEncoderLayer<T> : LayerBase<T>, IShapeContract, ILayoutEncoder
{
    private const int RowWidth = 5;

    private readonly int _vocabularySize;
    private readonly int _maxPositions;
    private readonly int _coordinateRows;
    private readonly int _hidden;
    private readonly int _intermediate;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _paddingId;
    private readonly int _segments;
    private readonly double _epsilon;
    private readonly double _dropout;
    private readonly double _attentionDropout;

    private readonly List<LayerBase<T>> _parts = new();
    private readonly BertNetwork<T> _network;
    private readonly LayoutBoxEmbeddings<T> _boxes;

    /// <param name="vocabularySize">Rows of the word embedding.</param>
    /// <param name="maxPositions">Rows of the position embedding (512).</param>
    /// <param name="coordinateRows">Rows of the box embeddings (1024).</param>
    /// <param name="hidden">Width of the hidden states and of every embedding.</param>
    /// <param name="intermediate">Width of the feed-forward blocks.</param>
    /// <param name="numLayers">Transformer layers.</param>
    /// <param name="numHeads">Attention heads.</param>
    /// <param name="paddingId">Id of the padding token.</param>
    /// <param name="segments">Rows of the segment embedding (2); every token is in segment 0.</param>
    /// <param name="epsilon">Epsilon of the layer normalizations.</param>
    /// <param name="dropout">Hidden-state dropout.</param>
    /// <param name="attentionDropout">Dropout on attention probabilities.</param>
    public LayoutLMEncoderLayer([LayerState] int vocabularySize, [LayerState] int maxPositions, [LayerState] int coordinateRows,
        [LayerState] int hidden, [LayerState] int intermediate, [LayerState] int numLayers, [LayerState] int numHeads,
        [LayerState] int paddingId, [LayerState] int segments, [LayerState] double epsilon, [LayerState] double dropout,
        [LayerState] double attentionDropout)
        : base(new[] { -1, RowWidth }, new[] { -1, hidden })
    {
        void Positive(int value, string name)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(name, $"{name} must be positive; got {value}.");
        }
        Positive(vocabularySize, nameof(vocabularySize));
        Positive(maxPositions, nameof(maxPositions));
        Positive(coordinateRows, nameof(coordinateRows));
        Positive(intermediate, nameof(intermediate));
        Positive(numLayers, nameof(numLayers));
        Positive(numHeads, nameof(numHeads));
        Positive(segments, nameof(segments));
        if (hidden <= 0 || hidden % numHeads != 0)
            throw new ArgumentException($"The width ({hidden}) must be a positive multiple of the head count ({numHeads}).", nameof(hidden));
        if (paddingId < 0 || paddingId >= vocabularySize) throw new ArgumentOutOfRangeException(nameof(paddingId));
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(dropout));
        if (!(attentionDropout >= 0 && attentionDropout < 1)) throw new ArgumentOutOfRangeException(nameof(attentionDropout));

        _vocabularySize = vocabularySize;
        _maxPositions = maxPositions;
        _coordinateRows = coordinateRows;
        _hidden = hidden;
        _intermediate = intermediate;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _paddingId = paddingId;
        _segments = segments;
        _epsilon = epsilon;
        _dropout = dropout;
        _attentionDropout = attentionDropout;

        _network = new BertNetwork<T>(Engine, _parts, new BertConfiguration
        {
            VocabSize = vocabularySize,
            MaxPositions = maxPositions,
            Hidden = hidden,
            Intermediate = intermediate,
            Layers = numLayers,
            Heads = numHeads,
            TypeVocabSize = segments,
            PaddingId = paddingId,
            LayerNormEpsilon = epsilon,
            Dropout = dropout,
            AttentionDropout = attentionDropout,
        }, new NormalInitializationStrategy<T>(0.0, 0.02));
        _boxes = new LayoutBoxEmbeddings<T>(Engine, _parts, coordinateRows, hidden, hidden);
        foreach (var part in _parts) RegisterSubLayer(part);
        InitializeTables(Random);
        NoteConstructorInitialization(DrawnWeights());
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    private Tensor<T>[] DrawnWeights() => _network.TableWeights().Concat(_boxes.Tables.Select(t => t.Weights)).ToArray();

    // The official _init_weights: every table from N(0, 0.02²); the padding word starts at zero.
    private void InitializeTables(Random random)
    {
        _network.InitializeTables(random);
        foreach (var table in _boxes.Tables)
        {
            SeededNoiseTensors.WriteStandardNormalPairs(table.Weights.AsWritableSpan(), random, 0.02);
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
        var (text, hidden) = _network.Embed(ids, _boxes.Sum(boxes));
        text = _network.Attend(text, hidden is null ? null : _network.PaddingBias(hidden, tokens));
        return input.Rank == 2 ? Engine.Reshape(text, new[] { tokens, _hidden }) : text;
    }

    /// <summary>Loads the published encoder; <paramref name="source"/> holds its tensors under their names in Hugging Face's
    /// <c>LayoutLMModel</c>.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        _network.LoadTorchWeights(source);
        foreach (var (table, name) in _boxes.Tables.Zip(new[] { "x", "y", "h", "w" }, (table, name) => (table, name)))
            TorchParameters.Linear(table, 1, _coordinateRows * _hidden, source, $"embeddings.{name}_position_embeddings.weight", new[] { _coordinateRows, _hidden });
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var part in _parts) part.ResetState();
    }
}
