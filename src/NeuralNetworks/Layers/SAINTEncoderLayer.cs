using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The part of SAINT below its head: every cell of a table becomes a vector, which attention between the columns of a row and
/// between the rows of the batch refines. Returns the vector of each row's [CLS] token.
/// </summary>
/// <remarks>
/// <para>
/// Somepalli et al. 2021, "SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training",
/// section 3, as in the authors' code. A numeric column has a small network of its own that turns its number into a vector, a
/// categorical column has a vector per category, and both have one for missing values. For the attention between rows, the
/// vectors of a row are joined to one long vector.
/// </para>
/// <para>
/// A numeric cell is missing when it is NaN, a categorical one when it holds the column's number of categories.
/// </para>
/// <para>
/// <b>For Beginners:</b> With attention between rows, the result for a row depends on the rows it comes with, during prediction
/// too.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "4, 3",
    TestConstructorArgs = "3, null, null, 8, 2, 1")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class SAINTEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly int _embeddingDimension;
    private readonly int _numHeads;
    private readonly int _numLayers;
    private readonly TabularAttention _attention;
    private readonly int _headDimension;
    private readonly int _rowHeadDimension;
    private readonly double _feedForwardMultiplier;
    private readonly TabularFeedForwardActivation _feedForwardActivation;
    private readonly bool _useProjectionBias;
    private readonly bool _addNormalizedInput;
    private readonly double _attentionDropoutRate;
    private readonly double _feedForwardDropoutRate;
    private readonly double _residualDropoutRate;
    private readonly double _layerNormEpsilon;
    private readonly int _numericalHiddenDimension;
    private readonly double _embeddingInitScale;
    private readonly TabularColumnLayout<T> _layout;

    [TrainableParameter]
    private readonly Tensor<T> _classVector;
    [TrainableParameter]
    private readonly Tensor<T>? _categoryVectors;
    [TrainableParameter]
    private readonly Tensor<T>? _missingNumberVectors;
    [TrainableParameter]
    private readonly Tensor<T>? _numberInputWeights;
    [TrainableParameter]
    private readonly Tensor<T>? _numberInputBias;
    [TrainableParameter]
    private readonly Tensor<T>? _numberOutputWeights;
    [TrainableParameter]
    private readonly Tensor<T>? _numberOutputBias;
    private readonly TabularTransformerBlockLayer<T>[] _blocks;

    /// <summary>Creates the encoder.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">
    /// The number of categories of each categorical column, without the one for missing values; null for no categorical columns.
    /// </param>
    /// <param name="embeddingDimension">The length of a cell's vector.</param>
    /// <param name="numHeads">The number of attention heads.</param>
    /// <param name="numLayers">The number of stages. A stage with both kinds of attention has two blocks.</param>
    /// <param name="attention">What the cells look at.</param>
    /// <param name="headDimension">The width of each head of the attention between columns.</param>
    /// <param name="rowHeadDimension">The width of each head of the attention between rows.</param>
    /// <param name="feedForwardMultiplier">The feed-forward width as a multiple of the width of what the block refines.</param>
    /// <param name="feedForwardActivation">The feed-forward activation.</param>
    /// <param name="useProjectionBias">Whether the query, key and value projections have a bias.</param>
    /// <param name="addNormalizedInput">Whether each part of a block is added to its normalized input.</param>
    /// <param name="attentionDropoutRate">Dropout on the attention weights.</param>
    /// <param name="feedForwardDropoutRate">Dropout after the feed-forward activation.</param>
    /// <param name="residualDropoutRate">Dropout on what each part of a block adds to its input.</param>
    /// <param name="layerNormEpsilon">The epsilon of the layer norms.</param>
    /// <param name="numericalHiddenDimension">The hidden width of the small network of each numeric column.</param>
    /// <param name="embeddingInitScale">
    /// The standard deviation of the initial vectors of the categories, the missing values and [CLS].
    /// </param>
    public SAINTEncoderLayer(
        [LayerState] int columnCount,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] int embeddingDimension = 32,
        [LayerState] int numHeads = 8,
        [LayerState] int numLayers = 1,
        [LayerState] TabularAttention attention = TabularAttention.ColumnsAndRows,
        [LayerState] int headDimension = 16,
        [LayerState] int rowHeadDimension = 64,
        [LayerState] double feedForwardMultiplier = 4.0,
        [LayerState] TabularFeedForwardActivation feedForwardActivation = TabularFeedForwardActivation.GEGLU,
        [LayerState] bool useProjectionBias = false,
        [LayerState] bool addNormalizedInput = true,
        [LayerState] double attentionDropoutRate = 0.0,
        [LayerState] double feedForwardDropoutRate = 0.0,
        [LayerState] double residualDropoutRate = 0.0,
        [LayerState] double layerNormEpsilon = 1e-5,
        [LayerState] int numericalHiddenDimension = 100,
        [LayerState] double embeddingInitScale = 1.0)
        : base(new[] { columnCount }, new[] { embeddingDimension })
    {
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (headDimension <= 0) throw new ArgumentOutOfRangeException(nameof(headDimension));
        if (rowHeadDimension <= 0) throw new ArgumentOutOfRangeException(nameof(rowHeadDimension));
        if (numericalHiddenDimension <= 0) throw new ArgumentOutOfRangeException(nameof(numericalHiddenDimension));
        // Each table of vectors has one entry more per column, for missing values.
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities?.Select(count => checked(count + 1)).ToArray());
        _columnCount = columnCount;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();
        _embeddingDimension = embeddingDimension;
        _numHeads = numHeads;
        _numLayers = numLayers;
        _attention = attention;
        _headDimension = headDimension;
        _rowHeadDimension = rowHeadDimension;
        _feedForwardMultiplier = feedForwardMultiplier;
        _feedForwardActivation = feedForwardActivation;
        _useProjectionBias = useProjectionBias;
        _addNormalizedInput = addNormalizedInput;
        _attentionDropoutRate = attentionDropoutRate;
        _feedForwardDropoutRate = feedForwardDropoutRate;
        _residualDropoutRate = residualDropoutRate;
        _layerNormEpsilon = layerNormEpsilon;
        _numericalHiddenDimension = numericalHiddenDimension;
        _embeddingInitScale = embeddingInitScale;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        _classVector = Normal(1);
        if (_layout.CategoryCount > 0) _categoryVectors = Normal(_layout.CategoryCount);
        int numbers = _layout.NumericalColumns.Length;
        if (numbers > 0)
        {
            _missingNumberVectors = Normal(numbers);
            // torch's linear layers start uniform within 1 / sqrt(inputs), which is one input for the first layer.
            double bound = 1.0 / Math.Sqrt(numericalHiddenDimension);
            _numberInputWeights = Uniform(1.0, numbers, numericalHiddenDimension);
            _numberInputBias = Uniform(1.0, numbers, numericalHiddenDimension);
            _numberOutputWeights = Uniform(bound, numbers, numericalHiddenDimension, embeddingDimension);
            _numberOutputBias = Uniform(bound, numbers, embeddingDimension);
        }
        foreach (var parameter in Embedding()) RegisterTrainableParameter(parameter, PersistentTensorRole.Weights);

        var blocks = new List<TabularTransformerBlockLayer<T>>();
        for (int i = 0; i < numLayers; i++)
        {
            if (attention != TabularAttention.Rows) blocks.Add(Block(embeddingDimension, headDimension));
            if (attention != TabularAttention.Columns) blocks.Add(Block(checked((columnCount + 1) * embeddingDimension), rowHeadDimension));
        }
        _blocks = blocks.ToArray();
        foreach (var block in _blocks) RegisterSubLayer(block);

        Tensor<T> Normal(int rows)
        {
            var values = new Tensor<T>(new[] { rows, embeddingDimension });
            Engine.TensorNormalInPlace(values, 0.0, embeddingInitScale, random.Next());
            return values;
        }

        Tensor<T> Uniform(double limit, params int[] shape)
        {
            var values = new Tensor<T>(shape);
            Engine.TensorUniformInPlace(values, -limit, limit, random.Next());
            return values;
        }

        TabularTransformerBlockLayer<T> Block(int width, int widthOfHead) => new(
            width, numHeads, (int)(width * feedForwardMultiplier), feedForwardActivation, normalizeAttentionInput: true,
            attentionDropoutRate, feedForwardDropoutRate, residualDropoutRate, layerNormEpsilon, headDimension: widthOfHead,
            useProjectionBias: useProjectionBias, zeroAttentionBias: false, addNormalizedInput: addNormalizedInput);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The column of each token after [CLS]: the categorical columns, then the numeric ones.</summary>
    internal int[] TokenColumns => _layout.CategoricalColumns.Concat(_layout.NumericalColumns).ToArray();

    /// <summary>The number of categorical columns, whose tokens come first after [CLS].</summary>
    internal int CategoricalCount => _layout.CategoricalColumns.Length;

    private IEnumerable<Tensor<T>> Embedding()
        => new[]
        {
            _classVector, _categoryVectors, _missingNumberVectors, _numberInputWeights, _numberInputBias, _numberOutputWeights,
            _numberOutputBias,
        }.OfType<Tensor<T>>();

    /// <summary>All weights of the encoder.</summary>
    internal IReadOnlyList<Tensor<T>> EncoderParameters()
        => Embedding().Concat(Training.TapeTrainingStep<T>.CollectParameters(_blocks, -1)).ToArray();

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_embeddingDimension)),
            };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var refined = Refine(Embed(rows));
        var token = Engine.TensorSlice(refined, new[] { 0, 0, 0 }, new[] { rows.Shape[0], 1, _embeddingDimension });
        return Engine.Reshape(token, new[] { rows.Shape[0], _embeddingDimension });
    }

    /// <summary>
    /// The vectors of [CLS], the categorical and the numeric cells of each row, <c>[rows, columns + 1, width]</c>.
    /// </summary>
    internal Tensor<T> Embed(Tensor<T> rows)
    {
        int count = rows.Shape[0], width = _embeddingDimension;
        var tokens = new List<Tensor<T>> { Engine.TensorTile(Engine.Reshape(_classVector, new[] { 1, 1, width }), new[] { count, 1, 1 }) };
        var categories = _layout.CategoryIndices(Engine, rows);
        if (categories is not null && _categoryVectors is not null)
            tokens.Add(Engine.Reshape(TabularColumnLayout<T>.Lookup(Engine, _categoryVectors, categories),
                new[] { count, categories.Shape[1], width }));
        var numbers = _layout.Numerical(Engine, rows);
        if (numbers is not null) tokens.Add(EmbedNumbers(numbers));
        return tokens.Count == 1 ? tokens[0] : Engine.TensorConcatenate(tokens.ToArray(), axis: 1);
    }

    private Tensor<T> EmbedNumbers(Tensor<T> numbers)
    {
        if (_missingNumberVectors is null || _numberInputWeights is null || _numberInputBias is null || _numberOutputWeights is null
            || _numberOutputBias is null)
            throw new InvalidOperationException("The encoder was built without numeric columns.");
        int count = numbers.Shape[0], columns = numbers.Shape[1], hidden = _numericalHiddenDimension, width = _embeddingDimension;
        var known = Engine.TensorNanToNum(numbers, 0.0, double.PositiveInfinity, double.NegativeInfinity);
        // One small network per column at once: x -> relu(x * w1 + b1) -> h * w2 + b2.
        var h = Engine.ReLU(Engine.TensorAdd(
            Engine.TensorMultiply(Engine.Reshape(known, new[] { count, columns, 1 }), Engine.Reshape(_numberInputWeights, new[] { 1, columns, hidden })),
            Engine.Reshape(_numberInputBias, new[] { 1, columns, hidden })));
        var byColumn = Engine.BatchMatMul(Engine.TensorPermute(h, new[] { 1, 0, 2 }).Contiguous(), _numberOutputWeights);
        var embedded = Engine.TensorAdd(Engine.TensorPermute(byColumn, new[] { 1, 0, 2 }).Contiguous(),
            Engine.Reshape(_numberOutputBias, new[] { 1, columns, width }));
        // NaN is the only value that doesn't equal itself.
        var present = Engine.Reshape(Engine.TensorEquals(numbers, numbers), new[] { count, columns, 1 });
        var missing = Engine.TensorAddScalar(Engine.TensorNegate(present), NumOps.One);
        return Engine.TensorAdd(
            Engine.TensorMultiply(embedded, present),
            Engine.TensorMultiply(missing, Engine.Reshape(_missingNumberVectors, new[] { 1, columns, width })));
    }

    /// <summary>Runs the attention blocks on the vectors of <see cref="Embed"/>.</summary>
    /// <param name="tokens">The vectors, <c>[rows, columns + 1, width]</c>.</param>
    /// <param name="columnAttentions">
    /// Receives the weights of each block between columns, <c>[rows * heads, columns + 1, columns + 1]</c>.
    /// </param>
    internal Tensor<T> Refine(Tensor<T> tokens, List<Tensor<T>>? columnAttentions = null)
    {
        int count = tokens.Shape[0], width = tokens.Shape[1] * tokens.Shape[2];
        var shape = new[] { count, tokens.Shape[1], tokens.Shape[2] };
        for (int i = 0; i < _blocks.Length; i++)
        {
            bool betweenRows = _attention == TabularAttention.Rows || (_attention == TabularAttention.ColumnsAndRows && i % 2 == 1);
            if (betweenRows)
            {
                tokens = Engine.Reshape(_blocks[i].Forward(Engine.Reshape(tokens, new[] { 1, count, width })), shape);
                continue;
            }
            tokens = _blocks[i].ForwardWithAttention(tokens, out var weights);
            columnAttentions?.Add(weights);
        }
        return tokens;
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
