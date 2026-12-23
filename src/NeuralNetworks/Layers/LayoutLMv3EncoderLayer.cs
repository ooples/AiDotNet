using AiDotNet.Attributes;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// LayoutLMv3 (Huang et al. 2022) from a page to its hidden states: text with boxes and image patches in one RoBERTa-like
/// Transformer whose attention also scores relative positions and relative boxes.
/// </summary>
/// <remarks>
/// <para>What it reads, told apart by shape:</para>
/// <list type="bullet">
/// <item><c>[B, L, 5]</c> or <c>[L, 5]</c>: tokens as (id, left, top, right, bottom), without an image.</item>
/// <item><c>[B, C, S, S]</c>: a prepared page image, without text.</item>
/// <item><c>[B, 5L + CSS]</c>: both, the token rows followed by the image, so that a page is one tensor.</item>
/// </list>
/// <para>The output is <c>[B, L + V, hidden]</c>: the tokens, then (with an image) the image's [CLS] and its patches. Rows
/// <c>[L, 5]</c> give <c>[L, hidden]</c>.</para>
/// <para>Tokens with the padding id are hidden from attention.</para>
/// </remarks>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 4, Cost = ComputeCost.High, TestInputShape = "1, 1, 4, 4",
    TestConstructorArgs = "16, 8, 16, 2, 2, 12, 16, 1, 2, 1, 4, 2, 1, 8, 16, 8, 16, 1e-5, 0.0, 0.0, false")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "Token rows (id, left, top, right, bottom).")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class LayoutLMv3EncoderLayer<T> : LayerBase<T>, IShapeContract, ILayoutEncoder
{
    /// <summary>Values per token row: id, left, top, right, bottom.</summary>
    internal const int RowWidth = 5;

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
    private readonly int _imageSize;
    private readonly int _patchSize;
    private readonly int _channels;
    private readonly int _positionBuckets;
    private readonly int _maxPositionDistance;
    private readonly int _boxBuckets;
    private readonly int _maxBoxDistance;
    private readonly double _epsilon;
    private readonly double _dropout;
    private readonly double _attentionDropout;
    private readonly bool _trainAttentionBias;

    private readonly List<LayerBase<T>> _parts = new();
    private readonly BertNetwork<T> _network;
    private readonly LayoutBoxEmbeddings<T> _boxes;
    private readonly DenseLayer<T> _patches;
    private readonly BiasFreeLinearLayer<T> _imageStart;
    private readonly BiasFreeLinearLayer<T> _imagePositions;
    private readonly LayerNormalizationLayer<T> _imageNorm;
    private readonly LayerNormalizationLayer<T> _jointNorm;
    private readonly DropoutLayer<T>? _jointDropout;
    private readonly BiasFreeLinearLayer<T> _positionBias;
    private readonly BiasFreeLinearLayer<T> _xBias;
    private readonly BiasFreeLinearLayer<T> _yBias;

    /// <param name="vocabularySize">Rows of the word embedding.</param>
    /// <param name="maxPositions">Rows of the position embedding (514: two are RoBERTa's reserved ids).</param>
    /// <param name="coordinateRows">Rows of the box embeddings (1024).</param>
    /// <param name="coordinateSize">Width of each of the four coordinate embeddings.</param>
    /// <param name="shapeSize">Width of the height and width embeddings.</param>
    /// <param name="hidden">Width of the hidden states; equals 4 * coordinateSize + 2 * shapeSize.</param>
    /// <param name="intermediate">Width of the feed-forward blocks.</param>
    /// <param name="numLayers">Transformer layers.</param>
    /// <param name="numHeads">Attention heads.</param>
    /// <param name="paddingId">Id of the padding token.</param>
    /// <param name="imageSize">Side of the prepared page image.</param>
    /// <param name="patchSize">Side of an image patch.</param>
    /// <param name="channels">Image channels.</param>
    /// <param name="positionBuckets">Buckets of relative positions.</param>
    /// <param name="maxPositionDistance">Distance from which relative positions share the last bucket.</param>
    /// <param name="boxBuckets">Buckets of relative box coordinates.</param>
    /// <param name="maxBoxDistance">Distance from which relative coordinates share the last bucket.</param>
    /// <param name="epsilon">Epsilon of the layer normalizations; the image's own is 1e-6.</param>
    /// <param name="dropout">Hidden-state dropout.</param>
    /// <param name="attentionDropout">Dropout on attention probabilities.</param>
    /// <param name="trainAttentionBias">Whether the relative-position scores learn. The official fine-tuning code keeps them fixed.</param>
    public LayoutLMv3EncoderLayer([LayerState] int vocabularySize, [LayerState] int maxPositions, [LayerState] int coordinateRows,
        [LayerState] int coordinateSize, [LayerState] int shapeSize, [LayerState] int hidden, [LayerState] int intermediate,
        [LayerState] int numLayers, [LayerState] int numHeads, [LayerState] int paddingId, [LayerState] int imageSize,
        [LayerState] int patchSize, [LayerState] int channels, [LayerState] int positionBuckets, [LayerState] int maxPositionDistance,
        [LayerState] int boxBuckets, [LayerState] int maxBoxDistance, [LayerState] double epsilon, [LayerState] double dropout,
        [LayerState] double attentionDropout, [LayerState] bool trainAttentionBias)
        : base(new[] { -1 }, new[] { -1, hidden })
    {
        void Positive(int value, string name)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(name, $"{name} must be positive; got {value}.");
        }
        Positive(vocabularySize, nameof(vocabularySize));
        Positive(coordinateRows, nameof(coordinateRows));
        Positive(coordinateSize, nameof(coordinateSize));
        Positive(shapeSize, nameof(shapeSize));
        Positive(intermediate, nameof(intermediate));
        Positive(numLayers, nameof(numLayers));
        Positive(numHeads, nameof(numHeads));
        Positive(patchSize, nameof(patchSize));
        Positive(channels, nameof(channels));
        if (hidden <= 0 || hidden % numHeads != 0)
            throw new ArgumentException($"The width ({hidden}) must be a positive multiple of the head count ({numHeads}).", nameof(hidden));
        if ((4 * coordinateSize) + (2 * shapeSize) != hidden)
            throw new ArgumentException(
                $"Four coordinate embeddings of {coordinateSize} and two shape embeddings of {shapeSize} are {(4 * coordinateSize) + (2 * shapeSize)} wide together; the hidden width is {hidden}.",
                nameof(coordinateSize));
        if (paddingId < 0 || paddingId >= vocabularySize) throw new ArgumentOutOfRangeException(nameof(paddingId));
        if (paddingId > maxPositions - 2) throw new ArgumentOutOfRangeException(nameof(maxPositions), "Positions start after the padding id, so the table needs a row beyond it.");
        if (channels * imageSize * imageSize <= RowWidth) throw new ArgumentOutOfRangeException(nameof(imageSize), "The image is smaller than one token row.");
        if (imageSize < patchSize || imageSize % patchSize != 0)
            throw new ArgumentException($"The image side ({imageSize}) must be a multiple of the patch side ({patchSize}).", nameof(imageSize));
        if (positionBuckets < 4 || positionBuckets % 4 != 0) throw new ArgumentOutOfRangeException(nameof(positionBuckets), "Buckets must be a multiple of 4.");
        if (boxBuckets < 4 || boxBuckets % 4 != 0) throw new ArgumentOutOfRangeException(nameof(boxBuckets), "Buckets must be a multiple of 4.");
        if (maxPositionDistance <= positionBuckets / 4) throw new ArgumentOutOfRangeException(nameof(maxPositionDistance));
        if (maxBoxDistance <= boxBuckets / 4) throw new ArgumentOutOfRangeException(nameof(maxBoxDistance));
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
        _imageSize = imageSize;
        _patchSize = patchSize;
        _channels = channels;
        _positionBuckets = positionBuckets;
        _maxPositionDistance = maxPositionDistance;
        _boxBuckets = boxBuckets;
        _maxBoxDistance = maxBoxDistance;
        _epsilon = epsilon;
        _dropout = dropout;
        _attentionDropout = attentionDropout;
        _trainAttentionBias = trainAttentionBias;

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
        _patches = Add(new DenseLayer<T>(hidden, (IActivationFunction<T>)new ActivationFunctions.IdentityActivation<T>(), normal));
        _patches.ResolveShapesOnly(new[] { channels * patchSize * patchSize });
        _imageStart = Add(new BiasFreeLinearLayer<T>(1, hidden));
        _imagePositions = Add(new BiasFreeLinearLayer<T>(1, (PatchCount + 1) * hidden));
        _imageNorm = Add(new LayerNormalizationLayer<T>(hidden, 1e-6));
        _jointNorm = Add(new LayerNormalizationLayer<T>(hidden, epsilon));
        _jointDropout = dropout > 0 ? Add(new DropoutLayer<T>(dropout)) : null;
        _positionBias = Add(new BiasFreeLinearLayer<T>(positionBuckets, numHeads));
        _xBias = Add(new BiasFreeLinearLayer<T>(boxBuckets, numHeads));
        _yBias = Add(new BiasFreeLinearLayer<T>(boxBuckets, numHeads));
        foreach (var part in _parts) RegisterSubLayer(part);
        InitializeTables(Random);
        NoteConstructorInitialization(DrawnWeights());
    }

    /// <summary>Patches of a page image.</summary>
    internal int PatchCount => (_imageSize / _patchSize) * (_imageSize / _patchSize);

    /// <summary>Values of a prepared page image.</summary>
    internal int ImageLength => _channels * _imageSize * _imageSize;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    private Tensor<T>[] DrawnWeights() => _network.TableWeights()
        .Concat(_boxes.Tables.Select(t => t.Weights))
        .Concat(new[] { _imageStart.Weights, _imagePositions.Weights, _positionBias.Weights, _xBias.Weights, _yBias.Weights }).ToArray();

    // The official _init_weights: every table from N(0, 0.02²), the image's [CLS] and positions zero.
    private void InitializeTables(Random random)
    {
        _network.InitializeTables(random);
        void Draw(BiasFreeLinearLayer<T> table)
        {
            SeededNoiseTensors.WriteStandardNormalPairs(table.Weights.AsWritableSpan(), random, 0.02);
            Changed(table);
        }
        void Clear(BiasFreeLinearLayer<T> table)
        {
            table.Weights.AsWritableSpan().Clear();
            Changed(table);
        }
        void Changed(BiasFreeLinearLayer<T> table)
        {
            table.Weights.IncrementVersion();
            Engine.InvalidatePersistentTensor(table.Weights);
        }
        foreach (var table in _boxes.Tables) Draw(table);
        Clear(_imageStart);
        Clear(_imagePositions);
        Draw(_positionBias);
        Draw(_xBias);
        Draw(_yBias);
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
        _jointDropout?.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        3 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        },
        4 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(PatchCount + 1)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        },
        _ => null,
    };

    /// <summary>How many tokens an input of this shape holds.</summary>
    public int TokenCount(int[] shape) => shape.Length switch
    {
        3 when shape[2] == RowWidth => shape[1],
        4 => 0,
        2 when shape[1] == RowWidth => shape[0],
        2 when shape[1] >= ImageLength && (shape[1] - ImageLength) % RowWidth == 0 => (shape[1] - ImageLength) / RowWidth,
        _ => throw new ArgumentException(
            $"The encoder reads token rows [B, L, {RowWidth}], an image [B, {_channels}, {_imageSize}, {_imageSize}] or both as [B, {RowWidth}L + {ImageLength}]; got [{string.Join(", ", shape)}]."),
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank == 2 && input.Shape[1] == RowWidth)
        {
            var single = Encode(Engine.Reshape(input, new[] { 1, input.Shape[0], RowWidth }));
            return Engine.Reshape(single, new[] { input.Shape[0], _hidden });
        }
        return Encode(input);
    }

    private Tensor<T> Encode(Tensor<T> input)
    {
        int[] shape = input.Shape.ToArray();
        int batch = shape[0], tokens = TokenCount(shape);
        if (shape.Length == 4 && (shape[1] != _channels || shape[2] != _imageSize || shape[3] != _imageSize))
            throw new ArgumentException($"The encoder reads images [B, {_channels}, {_imageSize}, {_imageSize}]; got [{string.Join(", ", shape)}].", nameof(input));
        Tensor<T>? rows = shape.Length == 4 || tokens == 0 ? null
            : shape.Length == 3 ? input
            : Engine.Reshape(Engine.TensorSlice(input, new[] { 0, 0 }, new[] { batch, tokens * RowWidth }), new[] { batch, tokens, RowWidth });
        Tensor<T>? image = shape.Length == 3 ? null
            : shape.Length == 4 ? input
            : Engine.TensorSlice(input, new[] { 0, tokens * RowWidth }, new[] { batch, ImageLength });

        Tensor<T>? text = null, hidden = null, boxes = null;
        if (rows is not null)
        {
            var ids = Engine.Reshape(Engine.TensorSlice(rows, new[] { 0, 0, 0 }, new[] { batch, tokens, 1 }), new[] { batch, tokens });
            boxes = Engine.TensorSlice(rows, new[] { 0, 0, 1 }, new[] { batch, tokens, 4 });
            (text, hidden) = _network.Embed(ids, _boxes.Embed(Engine.Reshape(boxes, new[] { batch * tokens, 4 })));
        }
        Tensor<T> sequence;
        if (image is null) sequence = text ?? throw new ArgumentException("The page has neither text nor an image.", nameof(input));
        else
        {
            var visual = EmbedImage(image, batch);
            sequence = text is null ? visual : Engine.TensorConcatenate(new[] { text, visual }, 1);
            int joint = sequence.Shape[1];
            sequence = Engine.Reshape(_jointNorm.Forward(Engine.Reshape(sequence, new[] { batch * joint, _hidden })), new[] { batch, joint, _hidden });
            if (_jointDropout is not null) sequence = _jointDropout.Forward(sequence);
        }
        int length = sequence.Shape[1];
        var bias = RelativeBias(boxes, batch, tokens, length);
        if (hidden is not null)
        {
            // Image patches are never hidden.
            var all = length == tokens ? hidden : Engine.TensorConcatenate(new[] { hidden, new Tensor<T>(new[] { batch, length - tokens }) }, 1);
            bias = Engine.TensorAdd(bias, _network.PaddingBias(all, length));
        }
        return _network.Attend(sequence, bias);
    }

    private Tensor<T> One() => new(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }));

    // [CLS] and the patches with their positions, [B, V, hidden].
    private Tensor<T> EmbedImage(Tensor<T> image, int batch)
    {
        int grid = _imageSize / _patchSize, values = _channels * _patchSize * _patchSize;
        var patches = Engine.Reshape(Engine.TensorPermute(
            Engine.Reshape(image, new[] { batch, _channels, grid, _patchSize, grid, _patchSize }), new[] { 0, 2, 4, 1, 3, 5 }),
            new[] { batch * grid * grid, values });
        var embedded = Engine.Reshape(_patches.Forward(patches), new[] { batch, grid * grid, _hidden });
        var start = Engine.TensorTile(Engine.Reshape(_imageStart.Forward(One()), new[] { 1, 1, _hidden }), new[] { batch, 1, 1 });
        var positions = Engine.TensorTile(Engine.Reshape(_imagePositions.Forward(One()), new[] { 1, PatchCount + 1, _hidden }), new[] { batch, 1, 1 });
        var visual = Engine.TensorAdd(Engine.TensorConcatenate(new[] { start, embedded }, 1), positions);
        return Engine.Reshape(_imageNorm.Forward(Engine.Reshape(visual, new[] { batch * (PatchCount + 1), _hidden })),
            new[] { batch, PatchCount + 1, _hidden });
    }

    // The scores of relative positions and relative boxes, divided by sqrt(d) like the dot products: [B * heads, S, S].
    private Tensor<T> RelativeBias(Tensor<T>? boxes, int batch, int tokens, int length)
    {
        if (_trainAttentionBias) return Scores();
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>()) return Scores();

        Tensor<T> Scores()
        {
            var (left, bottom) = VisualBoxes();
            var sum = Engine.TensorAdd(PositionScores(batch, tokens, length),
                Engine.TensorAdd(BoxScores(_xBias, Along(boxes, 0, left, batch, tokens, length), batch, length),
                    BoxScores(_yBias, Along(boxes, 3, bottom, batch, tokens, length), batch, length)));
            return Engine.TensorMultiplyScalar(Engine.Reshape(Engine.TensorPermute(sum, new[] { 0, 3, 1, 2 }),
                new[] { batch * _numHeads, length, length }), NumOps.FromDouble(1.0 / Math.Sqrt((double)_hidden / _numHeads)));
        }
    }

    // Text and image each count from 0. The distances depend only on the lengths, so they are plain constants.
    private Tensor<T> PositionScores(int batch, int tokens, int length)
    {
        var bucket = new int[length * length];
        int Position(int i) => i < tokens ? i : i - tokens;
        for (int i = 0; i < length; i++)
            for (int j = 0; j < length; j++)
                bucket[(i * length) + j] = LayoutSpatialAttentionBias.Bucket(Position(j) - Position(i), _positionBuckets, _maxPositionDistance);
        var scores = Engine.TensorIndexSelect(Table(_positionBias, _positionBuckets), new Tensor<int>(bucket, new[] { length * length }), 0);
        return Engine.TensorTile(Engine.Reshape(scores, new[] { 1, length, length, _numHeads }), new[] { batch, 1, 1, 1 });
    }

    // [B, S, S, heads]: every distance from -(rows - 1) to rows - 1 gets its bucket's score first, so the distances
    // themselves can index the result.
    private Tensor<T> BoxScores(BiasFreeLinearLayer<T> table, Tensor<T> at, int batch, int length)
    {
        // The boxes of image patches reach 1000 whatever the size of the tables.
        int reach = Math.Max(_coordinateRows - 1, 1000);
        var bucket = new int[(2 * reach) + 1];
        for (int i = 0; i < bucket.Length; i++) bucket[i] = LayoutSpatialAttentionBias.Bucket(i - reach, _boxBuckets, _maxBoxDistance);
        var byDistance = Engine.TensorIndexSelect(Table(table, _boxBuckets), new Tensor<int>(bucket, new[] { bucket.Length }), 0);
        var keys = Engine.TensorTile(Engine.Reshape(at, new[] { batch, 1, length }), new[] { 1, length, 1 });
        var queries = Engine.TensorTile(Engine.Reshape(at, new[] { batch, length, 1 }), new[] { 1, 1, length });
        var distance = Engine.TensorAddScalar(Engine.TensorSubtract(keys, queries), NumOps.FromDouble(reach));
        return Engine.Reshape(Engine.TensorEmbeddingLookupFromFloatIndices(byDistance, Engine.Reshape(distance, new[] { batch * length * length })),
            new[] { batch, length, length, _numHeads });
    }

    // One box coordinate of the whole sequence, [B, S].
    private Tensor<T> Along(Tensor<T>? boxes, int column, double[] visual, int batch, int tokens, int length)
    {
        Tensor<T>? text = boxes is null ? null
            : Engine.Reshape(Engine.TensorSlice(boxes, new[] { 0, 0, column }, new[] { batch, tokens, 1 }), new[] { batch, tokens });
        if (text is not null && length == tokens) return text;
        var image = Engine.TensorTile(new Tensor<double>(visual, new[] { 1, visual.Length }).Cast<T>(), new[] { batch, 1 });
        return text is null ? image : Engine.TensorConcatenate(new[] { text, image }, 1);
    }

    // Left and bottom of [CLS] (the whole page) and of every patch, on the page's 0 to 1000 grid.
    private (double[] Left, double[] Bottom) VisualBoxes()
    {
        int grid = _imageSize / _patchSize;
        var (left, bottom) = LayoutSpatialAttentionBias.VisualBoxes(grid, grid);
        return (left.Select(v => (double)v).Prepend(1.0).ToArray(), bottom.Select(v => (double)v).Prepend(999.0).ToArray());
    }

    private Tensor<T> Table(BiasFreeLinearLayer<T> holder, int rows)
    {
        var identity = new double[rows * rows];
        for (int i = 0; i < rows; i++) identity[(i * rows) + i] = 1.0;
        return holder.Forward(new Tensor<double>(identity, new[] { rows, rows }).Cast<T>());
    }

    /// <summary>Loads the published encoder; <paramref name="source"/> holds its tensors under their names in Hugging Face's
    /// <c>LayoutLMv3Model</c>.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        _network.LoadTorchWeights(source);
        foreach (var (table, name, width) in _boxes.Tables.Zip(new[] { ("x", _coordinateSize), ("y", _coordinateSize), ("h", _shapeSize), ("w", _shapeSize) },
            (table, part) => (table, part.Item1, part.Item2)))
            TorchParameters.Linear(table, 1, _coordinateRows * width, source, $"embeddings.{name}_position_embeddings.weight", new[] { _coordinateRows, width });
        int values = _channels * _patchSize * _patchSize;
        TorchParameters.Linear(Engine, _patches, values, _hidden,
            source.Read("patch_embed.proj.weight", new[] { _hidden, _channels, _patchSize, _patchSize }), source.Read("patch_embed.proj.bias", new[] { _hidden }));
        TorchParameters.Linear(_imageStart, 1, _hidden, source, "cls_token", new[] { 1, 1, _hidden });
        TorchParameters.Linear(_imagePositions, 1, (PatchCount + 1) * _hidden, source, "pos_embed", new[] { 1, PatchCount + 1, _hidden });
        TorchParameters.LayerNorm(Engine, _imageNorm, source, "norm.weight", "norm.bias");
        TorchParameters.LayerNorm(Engine, _jointNorm, source, "LayerNorm.weight", "LayerNorm.bias");
        TorchParameters.Linear(_positionBias, _positionBuckets, _numHeads, source, "encoder.rel_pos_bias.weight");
        TorchParameters.Linear(_xBias, _boxBuckets, _numHeads, source, "encoder.rel_pos_x_bias.weight");
        TorchParameters.Linear(_yBias, _boxBuckets, _numHeads, source, "encoder.rel_pos_y_bias.weight");
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var part in _parts) part.ResetState();
    }
}
