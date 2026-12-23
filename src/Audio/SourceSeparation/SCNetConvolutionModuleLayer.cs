using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// SCNet's convolution module (Tong et al. 2024, Sec. 2.2) over the frames of one frequency band, <c>[N, C, T]</c>: residual
/// branches of a gated convolution, a depthwise convolution and a pointwise convolution, as in a Conformer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> This part looks at how one group of pitches changes from moment to moment. Low pitches carry
/// the most music, so they get more of these branches than high ones.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SCNetConvolutionModuleLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _hidden;
    private readonly int _kernelSize;
    private readonly int _depth;

    private readonly GroupNormalizationLayer<T>[] _inputNorms;
    private readonly NormedConv1DLayer<T>[] _gated;
    private readonly NormedConv1DLayer<T>[] _depthwise;
    private readonly GroupNormalizationLayer<T>[] _hiddenNorms;
    private readonly NormedConv1DLayer<T>[] _pointwise;

    /// <summary>Initializes the module.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="hidden">Channels inside each branch.</param>
    /// <param name="kernelSize">Odd kernel width over time.</param>
    /// <param name="depth">Residual branches in a row.</param>
    public SCNetConvolutionModuleLayer(
        [LayerState] int channels, [LayerState] int hidden, [LayerState] int kernelSize, [LayerState] int depth)
        : base(new[] { channels, -1 }, new[] { channels, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        if (kernelSize <= 0 || kernelSize % 2 == 0)
            throw new ArgumentException("The kernel must be odd, so that padding keeps the length.", nameof(kernelSize));
        _channels = channels;
        _hidden = hidden;
        _kernelSize = kernelSize;
        _depth = depth;

        NormedConv1DLayer<T> Conv(int input, int output, int kernel, int groups) => new(input, output, kernel, stride: 1,
            dilation: 1, groups: groups, padding: kernel / 2, transposed: false, ConvolutionNormalization.None, useBias: true);
        _inputNorms = Repeat(() => new GroupNormalizationLayer<T>(1, channels, 1e-5));
        _gated = Repeat(() => Conv(channels, 2 * hidden, kernelSize, 1));
        _depthwise = Repeat(() => Conv(hidden, hidden, kernelSize, hidden));
        _hiddenNorms = Repeat(() => new GroupNormalizationLayer<T>(1, hidden, 1e-5));
        _pointwise = Repeat(() => Conv(hidden, channels, 1, 1));
    }

    private TLayer[] Repeat<TLayer>(Func<TLayer> create) => Enumerable.Range(0, _depth).Select(_ => create()).ToArray();

    /// <summary>The weighted layers in the authors' state-dict order.</summary>
    internal IEnumerable<LayerBase<T>> WeightedLayers()
    {
        for (int d = 0; d < _depth; d++)
        {
            yield return _inputNorms[d];
            yield return _gated[d];
            yield return _depthwise[d];
            yield return _hiddenNorms[d];
            yield return _pointwise[d];
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_channels)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], time = input.Shape[2];
        var x = input;
        for (int d = 0; d < _depth; d++)
        {
            var h = _gated[d].Forward(Normalize(_inputNorms[d], x));
            var half = new[] { batch, _hidden, time };
            h = Engine.TensorMultiply(Engine.TensorSlice(h, new[] { 0, 0, 0 }, half),
                Engine.Sigmoid(Engine.TensorSlice(h, new[] { 0, _hidden, 0 }, half)));
            h = Normalize(_hiddenNorms[d], _depthwise[d].Forward(h));
            h = Engine.TensorMultiply(h, Engine.Sigmoid(h));   // Swish
            x = Engine.TensorAdd(x, _pointwise[d].Forward(h));
        }

        return x;
    }

    // The group normalization layer reads a rank-3 tensor as one unbatched image, so the items get a unit axis.
    private Tensor<T> Normalize(GroupNormalizationLayer<T> norm, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        return Engine.Reshape(norm.Forward(Engine.Reshape(x, new[] { shape[0], shape[1], 1, shape[2] })), shape);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in WeightedLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Depth"] = _depth.ToString(culture);
        return metadata;
    }
}
