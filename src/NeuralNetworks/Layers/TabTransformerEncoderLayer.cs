using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The part of TabTransformer below its head: the categorical columns of a row become vectors that a transformer refines
/// with each other, and the numeric columns are normalized and appended.
/// </summary>
/// <remarks>
/// <para>
/// Huang et al. 2020, "TabTransformer: Tabular Data Modeling Using Contextual Embeddings", section 2. The output holds the
/// vectors of the categorical columns one after the other, then the numeric columns.
/// </para>
/// <para>
/// <b>For Beginners:</b> "Sales" means something different next to "New York" than next to "Farm". The transformer lets the
/// vector of each category change with the other categories of the same row.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "4, 3",
    TestConstructorArgs = "3")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabTransformerEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly int _embeddingDimension;
    private readonly int _numHeads;
    private readonly int _numLayers;
    private readonly int _feedForwardDimension;
    private readonly TabularFeedForwardActivation _feedForwardActivation;
    private readonly bool _normalizeFirst;
    private readonly int _headDimension;
    private readonly bool _useProjectionBias;
    private readonly double _attentionDropoutRate;
    private readonly double _feedForwardDropoutRate;
    private readonly double _residualDropoutRate;
    private readonly double _layerNormEpsilon;
    private readonly TabularColumnEmbedding _columnEmbedding;
    private readonly int _columnEmbeddingDivisor;
    private readonly double _categoryInitScale;
    private readonly double _columnInitScale;
    private readonly bool _normalizeNumbers;
    private readonly int _outputWidth;
    private readonly TabularColumnLayout<T> _layout;

    [TrainableParameter]
    private readonly Tensor<T>? _categoryVectors;
    [TrainableParameter]
    private readonly Tensor<T>? _columnVectors;
    private readonly TabularTransformerBlockLayer<T>[] _blocks;
    private readonly LayerNormalizationLayer<T>? _numberNorm;

    /// <summary>Creates the encoder.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">
    /// The number of vectors of each categorical column, with the one for missing values if there is one; null for no
    /// categorical columns.
    /// </param>
    /// <param name="embeddingDimension">The length of a column's vector.</param>
    /// <param name="numHeads">The number of attention heads.</param>
    /// <param name="numLayers">The number of transformer blocks.</param>
    /// <param name="feedForwardDimension">The feed-forward width after the activation.</param>
    /// <param name="feedForwardActivation">The feed-forward activation.</param>
    /// <param name="normalizeFirst">True to normalize what each part of a block reads, false for its sum with the input.</param>
    /// <param name="headDimension">The width of each head, or 0 for the vector's length divided by the number of heads.</param>
    /// <param name="useProjectionBias">Whether the query, key and value projections have a bias.</param>
    /// <param name="attentionDropoutRate">Dropout on the attention weights.</param>
    /// <param name="feedForwardDropoutRate">Dropout after the feed-forward activation.</param>
    /// <param name="residualDropoutRate">Dropout on what each part of a block adds to its input.</param>
    /// <param name="layerNormEpsilon">The epsilon of the layer norms.</param>
    /// <param name="columnEmbedding">How a vector shows which column it belongs to.</param>
    /// <param name="columnEmbeddingDivisor">The part of a concatenated vector that the whole column shares: one n-th.</param>
    /// <param name="categoryInitScale">The standard deviation of the initial category vectors.</param>
    /// <param name="columnInitScale">The standard deviation of the initial column vectors.</param>
    /// <param name="normalizeNumbers">Whether the numeric columns are layer-normalized, if there are several.</param>
    public TabTransformerEncoderLayer(
        [LayerState] int columnCount,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] int embeddingDimension = 32,
        [LayerState] int numHeads = 8,
        [LayerState] int numLayers = 6,
        [LayerState] int feedForwardDimension = 128,
        [LayerState] TabularFeedForwardActivation feedForwardActivation = TabularFeedForwardActivation.ReLU,
        [LayerState] bool normalizeFirst = false,
        [LayerState] int headDimension = 0,
        [LayerState] bool useProjectionBias = true,
        [LayerState] double attentionDropoutRate = 0.0,
        [LayerState] double feedForwardDropoutRate = 0.0,
        [LayerState] double residualDropoutRate = 0.0,
        [LayerState] double layerNormEpsilon = 1e-5,
        [LayerState] TabularColumnEmbedding columnEmbedding = TabularColumnEmbedding.Concatenate,
        [LayerState] int columnEmbeddingDivisor = 8,
        [LayerState] double categoryInitScale = 1.0,
        [LayerState] double columnInitScale = 0.02,
        [LayerState] bool normalizeNumbers = true)
        : base(new[] { columnCount }, new[] { OutputWidth(columnCount, categoricalCardinalities, embeddingDimension) })
    {
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        int columnWidth = columnEmbedding switch
        {
            TabularColumnEmbedding.None => 0,
            TabularColumnEmbedding.Add => embeddingDimension,
            _ when columnEmbeddingDivisor >= 2 && embeddingDimension / columnEmbeddingDivisor > 0 => embeddingDimension / columnEmbeddingDivisor,
            _ => throw new ArgumentOutOfRangeException(nameof(columnEmbeddingDivisor), columnEmbeddingDivisor,
                $"Must be from 2 to the embedding dimension ({embeddingDimension})."),
        };
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities);
        _columnCount = columnCount;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();
        _embeddingDimension = embeddingDimension;
        _numHeads = numHeads;
        _numLayers = numLayers;
        _feedForwardDimension = feedForwardDimension;
        _feedForwardActivation = feedForwardActivation;
        _normalizeFirst = normalizeFirst;
        _headDimension = headDimension;
        _useProjectionBias = useProjectionBias;
        _attentionDropoutRate = attentionDropoutRate;
        _feedForwardDropoutRate = feedForwardDropoutRate;
        _residualDropoutRate = residualDropoutRate;
        _layerNormEpsilon = layerNormEpsilon;
        _columnEmbedding = columnEmbedding;
        _columnEmbeddingDivisor = columnEmbeddingDivisor;
        _categoryInitScale = categoryInitScale;
        _columnInitScale = columnInitScale;
        _normalizeNumbers = normalizeNumbers;
        _outputWidth = OutputWidth(columnCount, categoricalCardinalities, embeddingDimension);

        int columns = _layout.CategoricalColumns.Length;
        if (columns > 0)
        {
            var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
            int ownWidth = columnEmbedding == TabularColumnEmbedding.Concatenate ? embeddingDimension - columnWidth : embeddingDimension;
            _categoryVectors = new Tensor<T>(new[] { _layout.CategoryCount, ownWidth });
            Engine.TensorNormalInPlace(_categoryVectors, 0.0, categoryInitScale, random.Next());
            RegisterTrainableParameter(_categoryVectors, PersistentTensorRole.Weights);
            if (columnWidth > 0)
            {
                _columnVectors = new Tensor<T>(new[] { columns, columnWidth });
                Engine.TensorNormalInPlace(_columnVectors, 0.0, columnInitScale, random.Next());
                RegisterTrainableParameter(_columnVectors, PersistentTensorRole.Weights);
            }
        }

        _blocks = Enumerable.Range(0, columns > 0 ? numLayers : 0).Select(_ => new TabularTransformerBlockLayer<T>(
            embeddingDimension, numHeads, feedForwardDimension, feedForwardActivation, normalizeAttentionInput: true,
            attentionDropoutRate, feedForwardDropoutRate, residualDropoutRate, layerNormEpsilon, normalizeFirst: normalizeFirst,
            headDimension: headDimension, useProjectionBias: useProjectionBias, zeroAttentionBias: false)).ToArray();
        foreach (var block in _blocks) RegisterSubLayer(block);
        // Layer-normalizing a single value always gives 0, which would erase the column.
        if (normalizeNumbers && _layout.NumericalColumns.Length > 1)
        {
            _numberNorm = new LayerNormalizationLayer<T>(_layout.NumericalColumns.Length, layerNormEpsilon);
            RegisterSubLayer(_numberNorm);
        }
    }

    private static int OutputWidth(int columnCount, int[]? cardinalities, int embeddingDimension)
    {
        int categorical = cardinalities?.Length ?? 0;
        return Math.Max(0, columnCount - categorical) + categorical * embeddingDimension;
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The categorical columns, in the order of their vectors.</summary>
    internal int[] CategoricalColumns => _layout.CategoricalColumns;

    /// <summary>What <see cref="Contextualize"/> trains: the vectors and the transformer blocks.</summary>
    internal IReadOnlyList<Tensor<T>> ContextParameters()
        => new[] { _categoryVectors, _columnVectors }.OfType<Tensor<T>>()
            .Concat(Training.TapeTrainingStep<T>.CollectParameters(_blocks, -1)).ToArray();

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputWidth)),
            };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var parts = new List<Tensor<T>>();
        if (_blocks.Length > 0)
            parts.Add(Engine.Reshape(Contextualize(rows), new[] { rows.Shape[0], _layout.CategoricalColumns.Length * _embeddingDimension }));
        var numbers = _layout.Numerical(Engine, rows);
        if (numbers is not null) parts.Add(_numberNorm is null ? numbers : _numberNorm.Forward(numbers));
        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), axis: 1);
    }

    /// <summary>The refined vectors of the categorical columns, <c>[rows, categorical columns, width]</c>.</summary>
    /// <param name="rows">The table.</param>
    /// <param name="attentions">Receives each block's attention weights, <c>[rows * heads, columns, columns]</c>.</param>
    internal Tensor<T> Contextualize(Tensor<T> rows, List<Tensor<T>>? attentions = null)
    {
        var categories = _layout.CategoryIndices(Engine, rows);
        if (categories is null || _categoryVectors is null)
            throw new InvalidOperationException("The table has no categorical columns.");
        int count = rows.Shape[0], columns = categories.Shape[1];
        var x = Engine.Reshape(TabularColumnLayout<T>.Lookup(Engine, _categoryVectors, categories),
            new[] { count, columns, _categoryVectors.Shape[1] });
        if (_columnVectors is not null)
        {
            var column = Engine.Reshape(_columnVectors, new[] { 1, columns, _columnVectors.Shape[1] });
            x = _columnEmbedding == TabularColumnEmbedding.Add
                ? Engine.TensorAdd(x, column)
                : Engine.TensorConcatenate(new[] { x, Engine.TensorTile(column, new[] { count, 1, 1 }) }, axis: 2);
        }

        foreach (var block in _blocks)
        {
            x = block.ForwardWithAttention(x, out var attention);
            attentions?.Add(attention);
        }
        return x;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
