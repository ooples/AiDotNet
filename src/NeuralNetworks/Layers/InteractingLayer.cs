using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The interacting layer of AutoInt: multi-head self-attention over the columns of a table, which builds combinations of them.
/// </summary>
/// <remarks>
/// <para>
/// Song et al. 2019, "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks", section 4.4, as in
/// the authors' code: queries, keys, values and the residual are each a linear map followed by ReLU, the mixed values plus the
/// residual go through ReLU again and then a layer norm. Weights start Glorot uniform, biases at zero.
/// </para>
/// <para>
/// <b>For Beginners:</b> Each column looks at all the others and takes in those that matter to it. After one layer a column
/// can stand for a pair such as "age and product"; each further layer combines the results of the one before.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 3, 4", TestConstructorArgs = "4, 2, 6")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "Embedded columns: the middle axis is the columns of the table, which have no order.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class InteractingLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _embeddingDim;
    private readonly int _numHeads;
    private readonly int _attentionDim;
    private readonly bool _useResidual;
    private readonly double _dropoutRate;

    [SubLayerInput("_embeddingDim")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("_embeddingDim")]
    private readonly DenseLayer<T> _key;
    [SubLayerInput("_embeddingDim")]
    private readonly DenseLayer<T> _value;
    [SubLayerInput("_embeddingDim")]
    private readonly DenseLayer<T>? _residual;
    [SubLayerInput("_attentionDim")]
    private readonly LayerNormalizationLayer<T> _norm;
    private readonly DropoutLayer<T>? _dropout;

    /// <summary>Creates the layer.</summary>
    /// <param name="embeddingDim">The width of an embedded column.</param>
    /// <param name="numHeads">The number of attention heads.</param>
    /// <param name="attentionDim">The output width, all heads together; a multiple of <paramref name="numHeads"/>.</param>
    /// <param name="useResidual">Whether the projected input is added to the result.</param>
    /// <param name="dropoutRate">Dropout on the attention weights.</param>
    public InteractingLayer(
        [LayerState] int embeddingDim,
        [LayerState] int numHeads,
        [LayerState] int attentionDim,
        [LayerState] bool useResidual = true,
        [LayerState] double dropoutRate = 0.0)
        : base(new[] { -1, embeddingDim }, new[] { -1, attentionDim })
    {
        if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim));
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (attentionDim <= 0 || attentionDim % numHeads != 0)
            throw new ArgumentException(
                $"The attention width ({attentionDim}) must be a positive multiple of the number of heads ({numHeads}).",
                nameof(attentionDim));
        if (!(dropoutRate >= 0 && dropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(dropoutRate), dropoutRate, "A dropout rate is at least 0 and below 1.");

        _embeddingDim = embeddingDim;
        _numHeads = numHeads;
        _attentionDim = attentionDim;
        _useResidual = useResidual;
        _dropoutRate = dropoutRate;
        _query = Projection();
        _key = Projection();
        _value = Projection();
        if (useResidual) _residual = Projection();
        _norm = new LayerNormalizationLayer<T>(attentionDim, 1e-8);
        if (dropoutRate > 0) _dropout = new DropoutLayer<T>(dropoutRate);
        foreach (var child in new LayerBase<T>?[] { _query, _key, _value, _residual, _norm, _dropout })
        {
            if (child is not null) RegisterSubLayer(child);
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Other, AxisRelation.Same(TensorAxis.Other)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_attentionDim)),
            };

    private DenseLayer<T> Projection()
        => new(_attentionDim, (IActivationFunction<T>)new ReLUActivation<T>(), new GlorotUniformInitializationStrategy<T>(), BiasMode.Always);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => ForwardWithAttention(input, out _);

    /// <summary>Runs the layer and also returns its attention weights, <c>[rows * heads, columns, columns]</c>.</summary>
    internal Tensor<T> ForwardWithAttention(Tensor<T> input, out Tensor<T> attention)
    {
        if (input.Rank != 3 || input.Shape[2] != _embeddingDim)
            throw new ArgumentException(
                $"Expected embedded columns of shape [rows, columns, {_embeddingDim}]; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        var mixed = TokenAttention.Attend(Engine, _query.Forward(input), _key.Forward(input), _value.Forward(input), _numHeads,
            _dropout, out attention);
        if (_residual is not null) mixed = Engine.TensorAdd(mixed, _residual.Forward(input));
        return _norm.Forward(Engine.ReLU(mixed));
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
