using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// SAINT's embedding of a table row: a [CLS] token, a token for each categorical column and one for each numeric column.
/// </summary>
/// <remarks>
/// <para>
/// <c>embed_data_mask</c> of the authors' code (github.com/somepago/saint, augmentations.py): [CLS] and every
/// category have a trained vector, and each numeric column has a small network of its own, 1 to 100 to the token's width with
/// a ReLU between. A missing value, NaN here, gives the trained "missing" token of its column.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SaintTokenizerLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int _embeddingDimension;
    private readonly int _numberHidden;
    private readonly int[]? _categoricalCardinalities;
    private readonly double _embeddingScale;
    private readonly TabularColumnLayout<T> _layout;

    [TrainableParameter]
    private Tensor<T> _classToken;
    // The categories of all columns, one after another.
    [TrainableParameter]
    private Tensor<T>? _categoryEmbeddings;
    // One token per column, in the order of the tokens.
    [TrainableParameter]
    private Tensor<T> _missing;
    [TrainableParameter]
    private Tensor<T>? _numberInWeights;
    [TrainableParameter]
    private Tensor<T>? _numberInBias;
    [TrainableParameter]
    private Tensor<T>? _numberOutWeights;
    [TrainableParameter]
    private Tensor<T>? _numberOutBias;

    /// <summary>Creates the embedding.</summary>
    /// <param name="columnCount">The number of columns of the table; the categorical ones come last.</param>
    /// <param name="embeddingDimension">The width of a token.</param>
    /// <param name="numberHidden">The hidden width of each numeric column's network.</param>
    /// <param name="categoricalCardinalities">The number of categories of each categorical column, or null for none.</param>
    /// <param name="embeddingScale">The standard deviation of the initial embeddings.</param>
    public SaintTokenizerLayer(
        [LayerState] int columnCount,
        [LayerState] int embeddingDimension,
        [LayerState] int numberHidden = 100,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] double embeddingScale = 1.0)
        : base([columnCount], [columnCount + 1, embeddingDimension])
    {
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (numberHidden <= 0) throw new ArgumentOutOfRangeException(nameof(numberHidden));
        if (!(embeddingScale > 0) || double.IsInfinity(embeddingScale)) throw new ArgumentOutOfRangeException(nameof(embeddingScale));
        _layout = new TabularColumnLayout<T>(columnCount, null, categoricalCardinalities);
        _columnCount = columnCount;
        _embeddingDimension = embeddingDimension;
        _numberHidden = numberHidden;
        _categoricalCardinalities = _layout.Cardinalities.Length > 0 ? _layout.Cardinalities : null;
        _embeddingScale = embeddingScale;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        _classToken = Normal([1, embeddingDimension]);
        if (_layout.CategoryCount > 0) _categoryEmbeddings = Normal([_layout.CategoryCount, embeddingDimension]);
        _missing = Normal([columnCount, embeddingDimension]);
        RegisterTrainableParameter(_classToken, PersistentTensorRole.Weights);
        if (_categoryEmbeddings is not null) RegisterTrainableParameter(_categoryEmbeddings, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_missing, PersistentTensorRole.Weights);

        int numbers = _layout.NumericalColumns.Length;
        if (numbers == 0) return;
        // torch's default for linear layers with 1 and numberHidden inputs.
        double bound = 1.0 / Math.Sqrt(numberHidden);
        _numberInWeights = Uniform([numbers, 1, numberHidden], 1.0);
        _numberInBias = Uniform([numbers, 1, numberHidden], 1.0);
        _numberOutWeights = Uniform([numbers, numberHidden, embeddingDimension], bound);
        _numberOutBias = Uniform([numbers, 1, embeddingDimension], bound);
        RegisterTrainableParameter(_numberInWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_numberInBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_numberOutWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_numberOutBias, PersistentTensorRole.Biases);

        Tensor<T> Normal(int[] shape)
        {
            var tensor = new Tensor<T>(shape);
            Engine.TensorNormalInPlace(tensor, 0.0, embeddingScale, random.Next());
            return tensor;
        }

        Tensor<T> Uniform(int[] shape, double limit)
        {
            var tensor = new Tensor<T>(shape);
            Engine.TensorUniformInPlace(tensor, -limit, limit, random.Next());
            return tensor;
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            :
            [
                new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new(TensorAxis.Time, AxisRelation.Fixed(_columnCount + 1)),
                new(TensorAxis.Features, AxisRelation.Fixed(_embeddingDimension)),
            ];

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, [1, input.Shape[0]]) : input;
        int count = rows.Shape[0], width = _embeddingDimension;
        // A NaN is the only value that differs from itself.
        var present = Engine.TensorEquals(rows, rows);
        var known = Engine.TensorWhere(present, rows, new Tensor<T>(rows._shape));

        var columns = new List<Tensor<T>>();
        var presence = new List<Tensor<T>>();
        if (_categoryEmbeddings is not null && _layout.CategoryIndices(Engine, known) is { } categories)
        {
            columns.Add(Engine.Reshape(
                TabularColumnLayout<T>.Lookup(Engine, _categoryEmbeddings, categories), [count, categories.Shape[1], width]));
            presence.Add(_layout.Categorical(Engine, present));
        }
        if (_layout.Numerical(Engine, known) is { } numbers && _layout.Numerical(Engine, present) is { } numbersPresent
            && _numberInWeights is not null && _numberInBias is not null && _numberOutWeights is not null && _numberOutBias is not null)
        {
            var byColumn = Engine.Reshape(Engine.TensorPermute(numbers, [1, 0]).Contiguous(), [numbers.Shape[1], count, 1]);
            var hidden = Engine.ReLU(Engine.TensorAdd(Engine.TensorMultiply(byColumn, _numberInWeights), _numberInBias));
            var embedded = Engine.TensorAdd(Engine.BatchMatMul(hidden, _numberOutWeights), _numberOutBias);
            columns.Add(Engine.TensorPermute(embedded, [1, 0, 2]).Contiguous());
            presence.Add(numbersPresent);
        }

        int[] shape = [count, _columnCount, width];
        var values = Join(columns);
        var mask = Engine.TensorBroadcastTo(Engine.Reshape(Join(presence), [count, _columnCount, 1]), shape);
        var missing = Engine.TensorBroadcastTo(Engine.Reshape(_missing, [1, _columnCount, width]), shape);
        var classToken = Engine.TensorBroadcastTo(Engine.Reshape(_classToken, [1, 1, width]), [count, 1, width]);
        return Engine.TensorConcatenate([classToken, Engine.TensorWhere(mask, values, missing)], axis: 1);

        Tensor<T> Join(List<Tensor<T>> parts) => parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), axis: 1);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        // Stateless between calls.
    }
}
