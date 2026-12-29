using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// The Conformer block of Gulati et al. 2020 (section 2, Equation 1) over <c>[B, L, C]</c> or <c>[L, C]</c>, as NeMo's
/// <c>ConformerLayer</c> builds it: half a feed-forward network, self-attention with Transformer-XL relative positions, a
/// convolution module and the other half, each in a residual branch, then a layer normalization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Each branch starts with a layer normalization and ends with dropout. The feed-forward networks are linear, Swish, dropout,
/// linear; the convolution module is pointwise, GLU, depthwise, batch normalization, Swish, pointwise. Weights start from
/// PyTorch's defaults, which are also the bounds of NeMo's <c>reset_parameters_ff</c> and <c>reset_parameters_conv</c>.
/// </para>
/// <para><b>For Beginners:</b> Attention relates distant parts of the sound, and the convolution looks at close neighbors.
/// Speech needs both: sentences are long and consonants are short.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class RelativeConformerLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _heads;
    private readonly int _feedForwardUnits;
    private readonly int _kernelSize;
    private readonly double _dropoutRate;
    private readonly int _chunkSize;
    private readonly int _leftChunks;
    private readonly bool _causal;
    private readonly bool _causalConvolution;

    private readonly LayerNormalizationLayer<T>[] _norms;
    // The first network's two layers, then the second's.
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _expandFirst;
    [SubLayerInput("1, 1, _feedForwardUnits")]
    private readonly DenseLayer<T> _reduceFirst;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _expandLast;
    [SubLayerInput("1, 1, _feedForwardUnits")]
    private readonly DenseLayer<T> _reduceLast;
    [SubLayerInput("1, 1, _channels")]
    private readonly RelativePositionAttentionLayer<T> _attention;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _convolutionIn;
    private readonly DepthwiseConv1DLayer<T> _depthwise;
    private readonly BatchNormalizationLayer<T> _batchNorm;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _convolutionOut;
    private readonly DropoutLayer<T>[] _dropout;

    /// <summary>Initializes the block.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="heads">Attention heads, which divide the channels.</param>
    /// <param name="feedForwardUnits">Hidden units of each feed-forward network.</param>
    /// <param name="kernelSize">Width of the depthwise convolution; an even one looks one position further ahead than back.</param>
    /// <param name="dropoutRate">Dropout inside the feed-forward networks, on the attention weights and at the end of each branch.</param>
    /// <param name="chunkSize">Positions per attention chunk; zero attends over the whole sequence.</param>
    /// <param name="leftChunks">Chunks before its own that a position also attends to.</param>
    /// <param name="causal">Whether attention and convolution see only the past.</param>
    /// <param name="causalConvolution">Whether the convolution alone sees only the past.</param>
    public RelativeConformerLayer([LayerState] int channels, [LayerState] int heads, [LayerState] int feedForwardUnits, [LayerState] int kernelSize,
        [LayerState] double dropoutRate = 0.0, [LayerState] int chunkSize = 0, [LayerState] int leftChunks = 0, [LayerState] bool causal = false,
        [LayerState] bool causalConvolution = false)
        : base(new[] { -1, channels }, new[] { -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (feedForwardUnits <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardUnits));
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize));
        _channels = channels;
        _heads = heads;
        _feedForwardUnits = feedForwardUnits;
        _kernelSize = kernelSize;
        _dropoutRate = dropoutRate;
        _chunkSize = chunkSize;
        _leftChunks = leftChunks;
        _causal = causal;
        _causalConvolution = causalConvolution;

        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>,
            new TorchDefaultInitializationStrategy<T>(), BiasMode.Always);
        _norms = Enumerable.Range(0, 5).Select(_ => new LayerNormalizationLayer<T>(channels, 1e-5)).ToArray();
        _expandFirst = Linear(feedForwardUnits);
        _reduceFirst = Linear(channels);
        _expandLast = Linear(feedForwardUnits);
        _reduceLast = Linear(channels);
        _attention = new RelativePositionAttentionLayer<T>(channels, heads, dropoutRate, chunkSize, leftChunks, causal);
        _convolutionIn = Linear(2 * channels);
        _depthwise = new DepthwiseConv1DLayer<T>(channels, kernelSize, padding: 0, initializationStrategy: new TorchDefaultInitializationStrategy<T>());
        _batchNorm = new BatchNormalizationLayer<T>(channels, epsilon: 1e-5, momentum: 0.9) { Layout = BatchNormDataLayout.ChannelsFirst };
        _convolutionOut = Linear(channels);
        _dropout = Enumerable.Range(0, 6).Select(_ => new DropoutLayer<T>(dropoutRate)).ToArray();
    }

    /// <summary>The norms before the first network, the attention, the convolution and the second network, then the final one.</summary>
    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;

    /// <summary>The feed-forward and pointwise layers in the order of the forward pass.</summary>
    internal IReadOnlyList<DenseLayer<T>> Linears => [_expandFirst, _reduceFirst, _convolutionIn, _convolutionOut, _expandLast, _reduceLast];
    internal RelativePositionAttentionLayer<T> Attention => _attention;
    internal DepthwiseConv1DLayer<T> Depthwise => _depthwise;
    internal BatchNormalizationLayer<T> BatchNorm => _batchNorm;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        2 => [new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)), new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features))],
        3 =>
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ],
        _ => null,
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _channels)
            throw new ArgumentException($"Expected [length, {_channels}] or [batch, length, {_channels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var x = input.Rank == 3 ? input : Engine.Reshape(input, new[] { 1, input.Shape[0], _channels });
        x = Engine.TensorAdd(x, FeedForward(_norms[0].Forward(x), _expandFirst, _reduceFirst, 0));
        x = Engine.TensorAdd(x, _dropout[2].Forward(_attention.Forward(_norms[1].Forward(x))));
        x = Engine.TensorAdd(x, _dropout[3].Forward(Convolve(_norms[2].Forward(x))));
        x = Engine.TensorAdd(x, FeedForward(_norms[3].Forward(x), _expandLast, _reduceLast, 4));
        x = _norms[4].Forward(x);
        return input.Rank == 3 ? x : Engine.Reshape(x, new[] { input.Shape[0], _channels });
    }

    // Half a step: the residual adds half of the network's output.
    private Tensor<T> FeedForward(Tensor<T> x, DenseLayer<T> expand, DenseLayer<T> reduce, int dropout)
        => Engine.TensorMultiplyScalar(
            _dropout[dropout + 1].Forward(reduce.Forward(_dropout[dropout].Forward(Engine.Swish(expand.Forward(x))))), NumOps.FromDouble(0.5));

    private Tensor<T> Convolve(Tensor<T> x)
    {
        var half = new[] { x.Shape[0], x.Shape[1], _channels };
        var h = _convolutionIn.Forward(x);
        h = Engine.TensorMultiply(Engine.TensorSlice(h, new[] { 0, 0, 0 }, half), Engine.Sigmoid(Engine.TensorSlice(h, new[] { 0, 0, _channels }, half)));
        int before = _causal || _causalConvolution ? _kernelSize - 1 : (_kernelSize - 1) / 2;
        h = Engine.TensorPermute(h, new[] { 0, 2, 1 }).Contiguous();
        if (_kernelSize > 1)
        {
            // Joining zeros on costs a fraction of TensorConstantPad, which visits the values one by one.
            Tensor<T> Silence(int width) => new(new[] { x.Shape[0], _channels, width });
            int after = _kernelSize - 1 - before;
            h = Engine.TensorConcatenate(
                before == 0 ? new[] { h, Silence(after) } : after == 0 ? new[] { Silence(before), h } : new[] { Silence(before), h, Silence(after) }, 2);
        }
        h = Engine.Swish(_batchNorm.Forward(_depthwise.Forward(h)));
        return _convolutionOut.Forward(Engine.TensorPermute(h, new[] { 0, 2, 1 }).Contiguous());
    }

    private IEnumerable<LayerBase<T>> Children()
        => ((IEnumerable<LayerBase<T>>)_norms).Concat(Linears).Append(_attention).Append(_depthwise).Append(_batchNorm).Concat(_dropout);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Children()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Children()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["FeedForwardUnits"] = _feedForwardUnits.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["ChunkSize"] = _chunkSize.ToString(culture);
        metadata["LeftChunks"] = _leftChunks.ToString(culture);
        metadata["Causal"] = _causal.ToString(culture);
        metadata["CausalConvolution"] = _causalConvolution.ToString(culture);
        return metadata;
    }
}
