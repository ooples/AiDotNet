using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Turns every column of a table, numeric or categorical, into a token a transformer can attend over.
/// </summary>
/// <remarks>
/// <para>
/// The feature tokenizer of FT-Transformer (Gorishniy et al. 2021, section 3.3): a numeric column <c>j</c> gives
/// <c>x[j] * W[j] + b[j]</c>, a categorical column the embedding of its category plus <c>b[j]</c>. The tokens are ordered
/// as in the authors' <c>rtdl_revisiting_models</c> package: the optional [CLS] token, the numeric columns, the categorical
/// columns. Every weight starts uniform in <c>[-1/sqrt(d), 1/sqrt(d)]</c> unless a normal distribution is chosen.
/// </para>
/// <para>
/// <b>For Beginners:</b> A transformer works on a list of vectors. This layer makes one vector per column, so the network
/// can learn how the columns relate. A category such as "red" is passed as its number (0, 1, 2, ...) and gets a vector of
/// its own; a number that is not a valid category gives an error.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4", TestConstructorArgs = "4, 8")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "One token per column, after the optional [CLS] token; the last axis is the token width.")]
[AutoParameters]
public partial class TabularTokenizerLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int _embeddingDimension;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly bool _prependClassToken;
    private readonly bool _useNumericalBias;
    private readonly bool _useCategoricalBias;
    private readonly double _initializationScale;
    private readonly bool _normalInitialization;
    private readonly TabularColumnLayout<T> _layout;

    [TrainableParameter]
    private readonly Tensor<T>? _classToken;
    [TrainableParameter]
    private readonly Tensor<T>? _numericalWeights;
    [TrainableParameter]
    private readonly Tensor<T>? _numericalBias;
    [TrainableParameter]
    private readonly Tensor<T>? _categoryEmbeddings;
    [TrainableParameter]
    private readonly Tensor<T>? _categoricalBias;

    /// <summary>Creates the tokenizer.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="embeddingDimension">The width of a token.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">The number of categories of each categorical column, or null for none.</param>
    /// <param name="prependClassToken">Whether a trainable [CLS] token comes first.</param>
    /// <param name="useNumericalBias">Whether a numeric column adds its own trainable vector.</param>
    /// <param name="useCategoricalBias">Whether a categorical column adds its own trainable vector.</param>
    /// <param name="initializationScale">
    /// Multiplies the initial range <c>1/sqrt(embeddingDimension)</c>; the standard deviation with <paramref name="normalInitialization"/>.
    /// </param>
    /// <param name="normalInitialization">Whether the initial weights are normal around 0 instead of uniform.</param>
    public TabularTokenizerLayer(
        [LayerState] int columnCount,
        [LayerState] int embeddingDimension,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] bool prependClassToken = false,
        [LayerState] bool useNumericalBias = true,
        [LayerState] bool useCategoricalBias = true,
        [LayerState] double initializationScale = 1.0,
        [LayerState] bool normalInitialization = false)
        : base(new[] { columnCount }, new[] { columnCount + (prependClassToken ? 1 : 0), embeddingDimension })
    {
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (!(initializationScale > 0) || double.IsInfinity(initializationScale))
            throw new ArgumentOutOfRangeException(nameof(initializationScale), initializationScale, "Must be positive and finite.");
        _layout = new TabularColumnLayout<T>(columnCount, categoricalColumns, categoricalCardinalities);
        _columnCount = columnCount;
        _embeddingDimension = embeddingDimension;
        _categoricalColumns = _layout.CategoricalColumns.Length > 0 ? _layout.CategoricalColumns : null;
        _categoricalCardinalities = _layout.Cardinalities.Length > 0 ? _layout.Cardinalities : null;
        _prependClassToken = prependClassToken;
        _useNumericalBias = useNumericalBias;
        _useCategoricalBias = useCategoricalBias;
        _initializationScale = initializationScale;
        _normalInitialization = normalInitialization;

        int numerical = _layout.NumericalColumns.Length, categorical = _layout.CategoricalColumns.Length;
        if (prependClassToken) _classToken = Allocate(1);
        if (numerical > 0) _numericalWeights = Allocate(numerical);
        if (numerical > 0 && useNumericalBias) _numericalBias = Allocate(numerical);
        if (categorical > 0) _categoryEmbeddings = Allocate(_layout.CategoryCount);
        if (categorical > 0 && useCategoricalBias) _categoricalBias = Allocate(categorical);
        Initialize();
        foreach (var parameter in Parameters())
            RegisterTrainableParameter(parameter, PersistentTensorRole.Weights);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The columns in the order of their tokens, without the [CLS] token.</summary>
    internal int[] TokenColumns => _layout.NumericalColumns.Concat(_layout.CategoricalColumns).ToArray();

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_columnCount + (_prependClassToken ? 1 : 0))),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_embeddingDimension)),
            };

    private Tensor<T> Allocate(int rows) => new(new[] { rows, _embeddingDimension });

    private IEnumerable<Tensor<T>> Parameters()
        => new[] { _classToken, _numericalWeights, _numericalBias, _categoryEmbeddings, _categoricalBias }.OfType<Tensor<T>>();

    private void Initialize()
    {
        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        double bound = _initializationScale / Math.Sqrt(_embeddingDimension);
        foreach (var parameter in Parameters())
        {
            if (_normalInitialization) Engine.TensorNormalInPlace(parameter, 0.0, _initializationScale, random.Next());
            else Engine.TensorUniformInPlace(parameter, -bound, bound, random.Next());
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var tokens = new List<Tensor<T>>();
        var numbers = _layout.Numerical(Engine, rows);
        var categories = _layout.CategoryIndices(Engine, rows);
        int count = rows.Shape[0];

        if (_classToken is not null)
            tokens.Add(Engine.TensorTile(Engine.Reshape(_classToken, new[] { 1, 1, _embeddingDimension }), new[] { count, 1, 1 }));
        if (numbers is not null && _numericalWeights is not null)
        {
            int columns = numbers.Shape[1];
            var scaled = Engine.TensorMultiply(
                Engine.Reshape(numbers, new[] { count, columns, 1 }),
                Engine.Reshape(_numericalWeights, new[] { 1, columns, _embeddingDimension }));
            tokens.Add(AddBias(scaled, _numericalBias));
        }
        if (categories is not null && _categoryEmbeddings is not null)
        {
            var embedded = Engine.Reshape(Lookup(_categoryEmbeddings, categories),
                new[] { count, categories.Shape[1], _embeddingDimension });
            tokens.Add(AddBias(embedded, _categoricalBias));
        }
        return tokens.Count == 1 ? tokens[0] : Engine.TensorConcatenate(tokens.ToArray(), axis: 1);
    }

    private Tensor<T> AddBias(Tensor<T> tokens, Tensor<T>? bias)
        => bias is null
            ? tokens
            : Engine.TensorAdd(tokens, Engine.Reshape(bias, new[] { 1, tokens.Shape[1], _embeddingDimension }));

    private Tensor<T> Lookup(Tensor<T> table, Tensor<T> indices)
    {
        // A recorded step replays with new rows, so the indices must stay part of the recording.
        if (GraphMode.IsActive) return Engine.TensorEmbeddingLookupFromFloatIndices(table, indices);
        Tensor<int> codes;
        using (new NoGradScope<T>()) codes = indices.Cast<int>();
        return Engine.TensorEmbeddingLookup<T, int>(table, codes);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
