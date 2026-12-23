using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A BERT-family text encoder as one layer: token ids <c>[L]</c> or <c>[B, L]</c> in, hidden states out.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The computation is <see cref="BertNetwork{T}"/>, so BERT, RoBERTa, XLM-R, DistilBERT, ELECTRA and DeBERTa differ
/// only in the arguments. Tokens equal to the padding id are hidden from attention.</para>
/// <para><b>For Beginners:</b> The encoder reads a sentence as a row of numbers, one per word piece, and returns a
/// vector for each of them that depends on the whole sentence.</para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 2, Cost = ComputeCost.High, TestInputShape = "1, 4",
    TestConstructorArgs = "16, 8, 8, 16, 1, 2, 2, 8, 0, false, false, 1e-12, 0.0, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.IntegerIndices, Role = TensorPortRole.TokenIds, MaxExclusiveMember = "_vocabularySize")]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BertTextEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _vocabularySize;
    private readonly int _maxPositions;
    private readonly int _hidden;
    private readonly int _intermediate;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _typeVocabularySize;
    private readonly int _embeddingSize;
    private readonly int _paddingId;
    private readonly bool _positionsFollowPadding;
    private readonly bool _disentangled;
    private readonly double _epsilon;
    private readonly double _dropout;
    private readonly double _attentionDropout;

    private readonly List<LayerBase<T>> _parts = new();
    private readonly BertNetwork<T> _network;

    /// <summary>Builds an encoder with fresh weights: N(0, 0.02²), zero biases and a zero padding embedding.</summary>
    /// <param name="vocabularySize">Token ids.</param>
    /// <param name="maxPositions">Position rows (514 in RoBERTa, whose first two hold no position); the largest relative
    /// distance with disentangled attention.</param>
    /// <param name="hidden">Width.</param>
    /// <param name="intermediate">Feed-forward width.</param>
    /// <param name="numLayers">Encoder layers.</param>
    /// <param name="numHeads">Attention heads.</param>
    /// <param name="typeVocabularySize">Segment ids; 0 for an encoder without segments.</param>
    /// <param name="embeddingSize">Embedding width, projected to <paramref name="hidden"/> when it differs.</param>
    /// <param name="paddingId">The id of the padding token.</param>
    /// <param name="positionsFollowPadding">Whether positions count real tokens from the padding id + 1 (RoBERTa).</param>
    /// <param name="disentangled">Whether attention scores relative positions and no absolute position is added (DeBERTa).</param>
    /// <param name="epsilon">LayerNorm epsilon.</param>
    /// <param name="dropout">Dropout on embeddings and on each block's output.</param>
    /// <param name="attentionDropout">Dropout on the attention probabilities.</param>
    public BertTextEncoderLayer([LayerState] int vocabularySize, [LayerState] int maxPositions, [LayerState] int hidden,
        [LayerState] int intermediate, [LayerState] int numLayers, [LayerState] int numHeads, [LayerState] int typeVocabularySize,
        [LayerState] int embeddingSize, [LayerState] int paddingId, [LayerState] bool positionsFollowPadding,
        [LayerState] bool disentangled, [LayerState] double epsilon, [LayerState] double dropout, [LayerState] double attentionDropout)
        : base(new[] { -1 }, new[] { -1, hidden })
    {
        if (vocabularySize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabularySize));
        if (maxPositions <= 0) throw new ArgumentOutOfRangeException(nameof(maxPositions));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (intermediate <= 0) throw new ArgumentOutOfRangeException(nameof(intermediate));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (numHeads <= 0 || hidden % numHeads != 0)
            throw new ArgumentException($"The width ({hidden}) must be a positive multiple of the head count ({numHeads}).", nameof(numHeads));
        if (typeVocabularySize < 0) throw new ArgumentOutOfRangeException(nameof(typeVocabularySize));
        if (embeddingSize <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingSize));
        if (paddingId < 0 || paddingId >= vocabularySize) throw new ArgumentOutOfRangeException(nameof(paddingId));
        if (positionsFollowPadding && paddingId > maxPositions - 2)
            throw new ArgumentOutOfRangeException(nameof(paddingId), "Positions start after the padding id, so the table needs a row beyond it.");
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(dropout));
        if (!(attentionDropout >= 0 && attentionDropout < 1)) throw new ArgumentOutOfRangeException(nameof(attentionDropout));
        _vocabularySize = vocabularySize;
        _maxPositions = maxPositions;
        _hidden = hidden;
        _intermediate = intermediate;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _typeVocabularySize = typeVocabularySize;
        _embeddingSize = embeddingSize;
        _paddingId = paddingId;
        _positionsFollowPadding = positionsFollowPadding;
        _disentangled = disentangled;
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
            TypeVocabSize = typeVocabularySize,
            EmbeddingSize = embeddingSize,
            PaddingId = paddingId,
            PositionsFollowPadding = positionsFollowPadding,
            DisentangledAttention = disentangled,
            AbsolutePositions = !disentangled,
            LayerNormEpsilon = epsilon,
            Dropout = dropout,
            AttentionDropout = attentionDropout,
        }, new NormalInitializationStrategy<T>(0.0, 0.02));
        foreach (var part in _parts) RegisterSubLayer(part);
        _network.InitializeTables(Random);
        NoteConstructorInitialization(_network.TableWeights());
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override void OnRandomSeedAssigned()
    {
        // Inside a seed scope the base constructor assigns the seed; this constructor then draws from it.
        if (_network is null) return;
        var drawn = _network.TableWeights();
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            _network.InitializeTables(random);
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
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        1 => new[]
        {
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        },
        2 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        },
        _ => null,
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (1 or 2))
            throw new ArgumentException($"The encoder reads token ids [L] or [B, L]; got rank {input.Rank}.", nameof(input));
        int length = input.Shape[input.Rank - 1];
        var hidden = _network.Encode(input.Rank == 2 ? input : Engine.Reshape(input, new[] { 1, length }));
        return input.Rank == 2 ? hidden : Engine.Reshape(hidden, new[] { length, _hidden });
    }

    /// <summary>Loads a published encoder; <paramref name="source"/> holds its tensors under their names in Hugging Face's
    /// base model.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, BertCheckpointNames names) => _network.LoadTorchWeights(source, "", names);

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var part in _parts) part.ResetState();
    }
}
