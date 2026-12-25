using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Turns the rows of a table into one feature vector each: the numeric columns, optionally batch-normalized, followed by a
/// trained vector for each categorical column.
/// </summary>
/// <remarks>
/// <para>
/// The input part of pytorch_tabular's networks (<c>Embedding1dLayer</c>). The vectors start normal with deviation 1.
/// </para>
/// <para>
/// <b>For Beginners:</b> A network can't calculate with "red" or "blue". This layer replaces each category by a few numbers
/// that it learns, so similar categories end up with similar numbers.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, TestInputShape = "4, 3", TestConstructorArgs = "3")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabularFeatureEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly int[]? _embeddingDimensions;
    private readonly bool _normalizeNumbers;
    private readonly int _virtualBatchSize;
    private readonly double _dropoutRate;
    private readonly int _outputWidth;
    private readonly TabularColumnLayout<T> _layout;

    private readonly Tensor<T>[] _embeddings;
    private readonly LayerBase<T>? _norm;
    private readonly DropoutLayer<T>? _dropout;

    /// <summary>Creates the encoder.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">The number of categories of each categorical column, or null for none.</param>
    /// <param name="embeddingDimensions">
    /// The length of each categorical column's vector, or null for half its number of categories rounded up, at most 50.
    /// </param>
    /// <param name="normalizeNumbers">Whether the numeric columns are normalized over the batch.</param>
    /// <param name="virtualBatchSize">
    /// The number of rows normalized together in training (ghost batch norm), or 0 for the whole batch.
    /// </param>
    /// <param name="dropoutRate">Dropout on the feature vector.</param>
    public TabularFeatureEncoderLayer(
        [LayerState] int columnCount,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] int[]? embeddingDimensions = null,
        [LayerState] bool normalizeNumbers = true,
        [LayerState] int virtualBatchSize = 0,
        [LayerState] double dropoutRate = 0.0)
        : base(new[] { columnCount }, new[]
        {
            Math.Max(0, columnCount - (categoricalCardinalities?.Length ?? 0))
            + ResolveEmbeddingDimensions(categoricalCardinalities, embeddingDimensions).Sum(),
        })
    {
        if (!(dropoutRate >= 0 && dropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(dropoutRate), dropoutRate, "A dropout rate is at least 0 and below 1.");
        if (virtualBatchSize < 0) throw new ArgumentOutOfRangeException(nameof(virtualBatchSize));
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities);
        var widths = ResolveEmbeddingDimensions(categoricalCardinalities, embeddingDimensions);
        int numeric = _layout.NumericalColumns.Length;
        _columnCount = columnCount;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();
        _embeddingDimensions = embeddingDimensions?.ToArray();
        _normalizeNumbers = normalizeNumbers;
        _virtualBatchSize = virtualBatchSize;
        _dropoutRate = dropoutRate;
        _outputWidth = numeric + widths.Sum();
        FeatureColumns = _layout.NumericalColumns
            .Concat(_layout.CategoricalColumns.SelectMany((column, i) => Enumerable.Repeat(column, widths[i]))).ToArray();

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        _embeddings = widths.Select((width, i) => new Tensor<T>(new[] { _layout.Cardinalities[i], width })).ToArray();
        foreach (var table in _embeddings)
        {
            Engine.TensorNormalInPlace(table, 0.0, 1.0, random.Next());
            RegisterTrainableParameter(table, PersistentTensorRole.Weights);
        }
        if (normalizeNumbers && numeric > 0)
        {
            _norm = virtualBatchSize > 0
                ? new GhostBatchNormalization<T>(numeric, virtualBatchSize, momentum: 0.1)
                : new BatchNormalizationLayer<T>(numeric, 1e-5, 0.9);
            RegisterSubLayer(_norm);
        }
        if (dropoutRate > 0)
        {
            _dropout = new DropoutLayer<T>(dropoutRate);
            RegisterSubLayer(_dropout);
        }
    }

    /// <summary>The length of each categorical column's vector.</summary>
    /// <exception cref="ArgumentException">The lengths don't fit the columns, or one is not positive.</exception>
    internal static int[] ResolveEmbeddingDimensions(int[]? cardinalities, int[]? embeddingDimensions)
    {
        int columns = cardinalities?.Length ?? 0;
        if (embeddingDimensions is null) return (cardinalities ?? Array.Empty<int>()).Select(count => Math.Min(50, (count + 1) / 2)).ToArray();
        if (embeddingDimensions.Length != columns)
            throw new ArgumentException($"There are {embeddingDimensions.Length} embedding dimensions for {columns} categorical columns.");
        if (embeddingDimensions.Any(width => width <= 0)) throw new ArgumentException("Every embedding dimension must be positive.");
        return embeddingDimensions;
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The table column each value of the feature vector comes from.</summary>
    internal int[] FeatureColumns { get; }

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
        var numbers = _layout.Numerical(Engine, rows);
        if (numbers is not null) parts.Add(_norm is null ? numbers : _norm.Forward(numbers));
        parts.AddRange(_layout.Embed(Engine, rows, _embeddings));
        var features = parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), axis: 1);
        return _dropout is null ? features : _dropout.Forward(features);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
