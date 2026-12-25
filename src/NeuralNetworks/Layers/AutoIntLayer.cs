using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The whole AutoInt model from table rows to raw scores: embedded columns, interacting layers and a linear output, with an
/// optional feed-forward network beside them (AutoInt+) and an optional linear term.
/// </summary>
/// <remarks>
/// <para>
/// Song et al. 2019, "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks", as in the authors'
/// code. A numeric column is its value times a trained vector, a categorical column the vector of its category. The parts run
/// side by side on the same columns and their scores are added.
/// </para>
/// <para>
/// <b>For Beginners:</b> The interacting layers find combinations of columns that matter. The feed-forward network, if you
/// switch it on, finds patterns that aren't clear combinations; the linear term lets a column count on its own.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 4", TestConstructorArgs = "4, 2, 8, embeddingInitScale: 1.0")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class AutoIntLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _columnCount;
    private readonly int _outputCount;
    private readonly int _embeddingDimension;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _attentionDimension;
    private readonly int[]? _categoricalColumns;
    private readonly int[]? _categoricalCardinalities;
    private readonly bool _useResidual;
    private readonly double _attentionDropoutRate;
    private readonly double _embeddingDropoutRate;
    private readonly double _embeddingInitScale;
    private readonly bool _useFirstOrderTerm;
    private readonly int[]? _deepHiddenDimensions;
    private readonly double _deepDropoutRate;
    private readonly double _deepBatchNormDecay;

    private readonly TabularTokenizerLayer<T> _embedding;
    private readonly InteractingLayer<T>[] _interactions;
    private readonly DenseLayer<T> _output;
    private readonly TabularTokenizerLayer<T>? _firstOrder;
    private readonly DenseLayer<T>[] _deepLayers;
    private readonly BatchNormalizationLayer<T>[] _deepNorms;
    private readonly DenseLayer<T>? _deepOutput;
    private readonly DropoutLayer<T>? _embeddingDropout;
    private readonly DropoutLayer<T>? _deepDropout;

    /// <summary>Creates the layer.</summary>
    /// <param name="columnCount">The number of columns of the table.</param>
    /// <param name="outputCount">The number of scores per row.</param>
    /// <param name="embeddingDimension">The width of an embedded column.</param>
    /// <param name="numLayers">The number of interacting layers.</param>
    /// <param name="numHeads">The number of attention heads.</param>
    /// <param name="attentionDimension">The attention width of one head.</param>
    /// <param name="categoricalColumns">The indexes of the categorical columns, or null for the last ones.</param>
    /// <param name="categoricalCardinalities">The number of categories of each categorical column, or null for none.</param>
    /// <param name="useResidual">Whether every interacting layer adds its projected input.</param>
    /// <param name="attentionDropoutRate">Dropout on the attention weights.</param>
    /// <param name="embeddingDropoutRate">Dropout on the embedded columns.</param>
    /// <param name="embeddingInitScale">The standard deviation of the initial embeddings.</param>
    /// <param name="useFirstOrderTerm">Whether to add a linear term of the columns.</param>
    /// <param name="deepHiddenDimensions">The hidden widths of the feed-forward network, or null for none.</param>
    /// <param name="deepDropoutRate">Dropout after every hidden layer of the feed-forward network.</param>
    /// <param name="deepBatchNormDecay">
    /// How much of the running statistics the batch norm of the feed-forward network keeps per step, or 0 for no batch norm.
    /// </param>
    public AutoIntLayer(
        [LayerState] int columnCount,
        [LayerState] int outputCount,
        [LayerState] int embeddingDimension = 16,
        [LayerState] int numLayers = 3,
        [LayerState] int numHeads = 2,
        [LayerState] int attentionDimension = 32,
        [LayerState] int[]? categoricalColumns = null,
        [LayerState] int[]? categoricalCardinalities = null,
        [LayerState] bool useResidual = true,
        [LayerState] double attentionDropoutRate = 0.0,
        [LayerState] double embeddingDropoutRate = 0.0,
        [LayerState] double embeddingInitScale = 0.01,
        [LayerState] bool useFirstOrderTerm = false,
        [LayerState] int[]? deepHiddenDimensions = null,
        [LayerState] double deepDropoutRate = 0.5,
        [LayerState] double deepBatchNormDecay = 0.0)
        : base(new[] { columnCount }, new[] { outputCount })
    {
        if (columnCount <= 0) throw new ArgumentOutOfRangeException(nameof(columnCount));
        if (outputCount <= 0) throw new ArgumentOutOfRangeException(nameof(outputCount));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (attentionDimension <= 0) throw new ArgumentOutOfRangeException(nameof(attentionDimension));
        if (!(embeddingDropoutRate >= 0 && embeddingDropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(embeddingDropoutRate), embeddingDropoutRate, "A dropout rate is at least 0 and below 1.");
        if (!(deepDropoutRate >= 0 && deepDropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(deepDropoutRate), deepDropoutRate, "A dropout rate is at least 0 and below 1.");
        if (!(deepBatchNormDecay >= 0 && deepBatchNormDecay < 1))
            throw new ArgumentOutOfRangeException(nameof(deepBatchNormDecay), deepBatchNormDecay, "Must be at least 0 and below 1.");

        _columnCount = columnCount;
        _outputCount = outputCount;
        _embeddingDimension = embeddingDimension;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _attentionDimension = attentionDimension;
        _useResidual = useResidual;
        _attentionDropoutRate = attentionDropoutRate;
        _embeddingDropoutRate = embeddingDropoutRate;
        _embeddingInitScale = embeddingInitScale;
        _useFirstOrderTerm = useFirstOrderTerm;
        _deepHiddenDimensions = deepHiddenDimensions is { Length: > 0 } ? deepHiddenDimensions.ToArray() : null;
        _deepDropoutRate = deepDropoutRate;
        _deepBatchNormDecay = deepBatchNormDecay;
        _categoricalColumns = categoricalColumns?.ToArray();
        _categoricalCardinalities = categoricalCardinalities?.ToArray();

        _embedding = Embedding(embeddingDimension, embeddingInitScale);
        int width = numHeads * attentionDimension;
        _interactions = new InteractingLayer<T>[numLayers];
        for (int i = 0; i < numLayers; i++)
            _interactions[i] = new InteractingLayer<T>(i == 0 ? embeddingDimension : width, numHeads, width, useResidual, attentionDropoutRate);
        _output = Linear(columnCount * width, outputCount, biasDeviation: 1.0);
        if (useFirstOrderTerm) _firstOrder = Embedding(outputCount, 0.001);

        var hidden = _deepHiddenDimensions ?? Array.Empty<int>();
        _deepLayers = new DenseLayer<T>[hidden.Length];
        _deepNorms = new BatchNormalizationLayer<T>[deepBatchNormDecay > 0 ? hidden.Length : 0];
        int inputs = columnCount * embeddingDimension;
        for (int i = 0; i < hidden.Length; i++)
        {
            if (hidden[i] <= 0) throw new ArgumentOutOfRangeException(nameof(deepHiddenDimensions), hidden[i], "Every width must be positive.");
            _deepLayers[i] = Linear(inputs, hidden[i]);
            if (_deepNorms.Length > 0) _deepNorms[i] = new BatchNormalizationLayer<T>(hidden[i], 1e-3, deepBatchNormDecay);
            inputs = hidden[i];
        }
        if (hidden.Length > 0)
        {
            _deepOutput = Linear(inputs, outputCount, biasDeviation: 1.0);
            if (deepDropoutRate > 0) _deepDropout = new DropoutLayer<T>(deepDropoutRate);
        }
        if (embeddingDropoutRate > 0) _embeddingDropout = new DropoutLayer<T>(embeddingDropoutRate);

        RegisterSubLayer(_embedding);
        foreach (var layer in _interactions) RegisterSubLayer(layer);
        RegisterSubLayer(_output);
        if (_firstOrder is not null) RegisterSubLayer(_firstOrder);
        for (int i = 0; i < _deepLayers.Length; i++)
        {
            RegisterSubLayer(_deepLayers[i]);
            if (_deepNorms.Length > 0) RegisterSubLayer(_deepNorms[i]);
        }
        if (_deepOutput is not null) RegisterSubLayer(_deepOutput);
        if (_embeddingDropout is not null) RegisterSubLayer(_embeddingDropout);
        if (_deepDropout is not null) RegisterSubLayer(_deepDropout);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputCount)),
            };

    private TabularTokenizerLayer<T> Embedding(int width, double deviation)
        => new(_columnCount, width, _categoricalColumns, _categoricalCardinalities, prependClassToken: false,
            useNumericalBias: false, useCategoricalBias: false, deviation, normalInitialization: true);

    private static DenseLayer<T> Linear(int inputs, int outputs, double? biasDeviation = null)
    {
        var layer = new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>(),
            new GlorotNormalInitializationStrategy<T>(biasDeviation), BiasMode.Always);
        layer.ResolveFromShape(new[] { inputs });
        return layer;
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var rows = input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input;
        var columns = _embedding.Forward(rows);
        if (_embeddingDropout is not null) columns = _embeddingDropout.Forward(columns);

        var x = columns;
        foreach (var layer in _interactions) x = layer.Forward(x);
        var scores = _output.Forward(Flatten(x));

        if (_firstOrder is not null)
            scores = Engine.TensorAdd(scores, Engine.ReduceSum(_firstOrder.Forward(rows), new[] { 1 }, keepDims: false));
        if (_deepOutput is not null)
        {
            var hidden = Flatten(columns);
            for (int i = 0; i < _deepLayers.Length; i++)
            {
                hidden = _deepLayers[i].Forward(hidden);
                if (_deepNorms.Length > 0) hidden = _deepNorms[i].Forward(hidden);
                hidden = Engine.ReLU(hidden);
                if (_deepDropout is not null) hidden = _deepDropout.Forward(hidden);
            }
            scores = Engine.TensorAdd(scores, _deepOutput.Forward(hidden));
        }
        return scores;
    }

    private Tensor<T> Flatten(Tensor<T> x) => Engine.Reshape(x, new[] { x.Shape[0], x.Shape[1] * x.Shape[2] });

    /// <summary>
    /// The attention of every interacting layer averaged over rows and heads, <c>[columns, columns]</c> in table order.
    /// </summary>
    internal Tensor<T>[] AttentionMaps(Tensor<T> rows)
    {
        var order = _embedding.TokenColumns;
        var position = Enumerable.Range(0, order.Length).OrderBy(token => order[token]).ToArray();
        var tableOrder = new Tensor<int>(new[] { position.Length }, new Vector<int>(position));
        var x = _embedding.Forward(rows);
        return _interactions.Select(layer =>
        {
            x = layer.ForwardWithAttention(x, out var attention);
            var mean = Engine.ReduceMean(attention, new[] { 0 }, keepDims: false);
            return Engine.TensorIndexSelect(Engine.TensorIndexSelect(mean, tableOrder, 0), tableOrder, 1);
        }).ToArray();
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
