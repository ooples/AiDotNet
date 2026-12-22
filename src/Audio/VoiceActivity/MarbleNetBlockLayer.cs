using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.VoiceActivity;

/// <summary>
/// A MarbleNet block (Jia et al. 2021, Fig. 1; NeMo's <c>JasperBlock</c>) over <c>[B, C, T]</c>: repeated 1-D time-channel
/// separable convolutions with batch normalization, ReLU and dropout, and an optional residual through a 1x1 convolution
/// added before the last ReLU. TitaNet's blocks (Koluguri et al. 2022) also scale the channels by squeeze-and-excitation
/// over the whole recording before that sum.
/// </summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class MarbleNetBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelSize;
    private readonly int _repeat;
    private readonly int _dilation;
    private readonly bool _separable;
    private readonly bool _residual;
    private readonly double _dropoutRate;
    private readonly bool _poolTime;
    private readonly int _squeezeReduction;

    private readonly NormedConv1DLayer<T>[] _depthwise;
    private readonly NormedConv1DLayer<T>[] _pointwise;
    private readonly BatchNormalizationLayer<T>[] _norms;
    private readonly NormedConv1DLayer<T>? _shortcut;
    private readonly BatchNormalizationLayer<T>? _shortcutNorm;
    private readonly DropoutLayer<T>? _dropout;
    private readonly NormedConv1DLayer<T>? _squeeze;
    private readonly NormedConv1DLayer<T>? _excite;

    /// <param name="inputChannels">Channels in.</param>
    /// <param name="outputChannels">Filters.</param>
    /// <param name="kernelSize">Odd kernel width over time.</param>
    /// <param name="repeat">Sub-blocks (the paper's R).</param>
    /// <param name="dilation">Kernel dilation.</param>
    /// <param name="separable">Depthwise then pointwise, rather than one full convolution.</param>
    /// <param name="residual">Whether to add the 1x1-projected input.</param>
    /// <param name="dropoutRate">Dropout after each ReLU.</param>
    /// <param name="poolTime">Whether to average over time and return <c>[B, C]</c>, for the classifier.</param>
    /// <param name="squeezeReduction">How many times narrower the squeeze-and-excitation bottleneck is; 0 for none.</param>
    public MarbleNetBlockLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int kernelSize,
        [LayerState] int repeat = 1,
        [LayerState] int dilation = 1,
        [LayerState] bool separable = true,
        [LayerState] bool residual = false,
        [LayerState] double dropoutRate = 0.0,
        [LayerState] bool poolTime = false,
        [LayerState] int squeezeReduction = 0)
        : base(new[] { inputChannels, -1 }, poolTime ? new[] { outputChannels } : new[] { outputChannels, -1 },
            (IActivationFunction<T>)new IdentityActivation<T>())
    {
        if (repeat <= 0) throw new ArgumentOutOfRangeException(nameof(repeat));
        if (squeezeReduction < 0) throw new ArgumentOutOfRangeException(nameof(squeezeReduction));
        if (kernelSize % 2 == 0) throw new ArgumentException("MarbleNet's kernels are odd, so that padding keeps the length.", nameof(kernelSize));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _repeat = repeat;
        _dilation = dilation;
        _separable = separable;
        _residual = residual;
        _dropoutRate = dropoutRate;
        _poolTime = poolTime;
        _squeezeReduction = squeezeReduction;

        // jasper.py: no convolution has a bias, and batch normalization adds 1e-3 to the variance.
        int padding = dilation * (kernelSize - 1) / 2;
        NormedConv1DLayer<T> Conv(int input, int output, int kernel, int groups)
            => new(input, output, kernel, stride: 1, dilation: kernel == 1 ? 1 : dilation, groups: groups,
                padding: kernel == 1 ? 0 : padding, transposed: false, ConvolutionNormalization.None, useBias: false);
        BatchNormalizationLayer<T> Norm() => new(outputChannels, epsilon: 1e-3) { Layout = BatchNormDataLayout.ChannelsFirst };

        _depthwise = new NormedConv1DLayer<T>[separable ? repeat : 0];
        _pointwise = new NormedConv1DLayer<T>[repeat];
        _norms = new BatchNormalizationLayer<T>[repeat];
        for (int r = 0, channels = inputChannels; r < repeat; r++, channels = outputChannels)
        {
            if (separable) _depthwise[r] = Conv(channels, channels, kernelSize, channels);
            _pointwise[r] = Conv(channels, outputChannels, separable ? 1 : kernelSize, 1);
            _norms[r] = Norm();
        }

        if (squeezeReduction > 0)
        {
            int bottleneck = Math.Max(1, outputChannels / squeezeReduction);
            _squeeze = Conv(outputChannels, bottleneck, 1, 1);
            _excite = Conv(bottleneck, outputChannels, 1, 1);
        }

        if (residual)
        {
            _shortcut = Conv(inputChannels, outputChannels, 1, 1);
            _shortcutNorm = Norm();
        }

        _dropout = dropoutRate > 0 ? new DropoutLayer<T>(dropoutRate) : null;
    }

    /// <summary>The block's weighted layers in NeMo's state-dict order: the sub-blocks, the squeeze-and-excitation, then the shortcut.</summary>
    internal IEnumerable<LayerBase<T>> WeightedLayers()
    {
        for (int r = 0; r < _repeat; r++)
        {
            if (_separable) yield return _depthwise[r];
            yield return _pointwise[r];
            yield return _norms[r];
        }

        if (_squeeze is not null) yield return _squeeze;
        if (_excite is not null) yield return _excite;
        if (_shortcut is null || _shortcutNorm is null) yield break;
        yield return _shortcut;
        yield return _shortcutNorm;
    }

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3) return null;
        var batch = new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch));
        return _poolTime
            ? [batch, new(TensorAxis.Features, AxisRelation.Fixed(_outputChannels))]
            : [batch, new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
               new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time))];
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);

        var h = input;
        for (int r = 0; r < _repeat; r++)
        {
            if (_separable) h = _depthwise[r].Forward(h);
            h = _norms[r].Forward(_pointwise[r].Forward(h));
            if (r < _repeat - 1) h = Activate(h);
        }

        if (_squeeze is not null && _excite is not null)
        {
            var gate = _squeeze.Forward(Engine.ReduceMean(h, new[] { 2 }, keepDims: true));
            gate = Engine.Sigmoid(_excite.Forward(Engine.ReLU(gate)));
            h = Engine.TensorMultiply(h, Engine.TensorBroadcastTo(gate, h.Shape.ToArray()));
        }

        if (_shortcut is not null && _shortcutNorm is not null)
            h = Engine.TensorAdd(h, _shortcutNorm.Forward(_shortcut.Forward(input)));
        h = Activate(h);
        return _poolTime ? Engine.ReduceMean(h, new[] { 2 }, keepDims: false) : h;
    }

    private Tensor<T> Activate(Tensor<T> x)
    {
        x = Engine.ReLU(x);
        return _dropout is null ? x : _dropout.Forward(x);
    }

    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in WeightedLayers()) layer.UpdateParameters(learningRate);
    }

    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers()) layer.SetTrainingMode(isTraining);
        _dropout?.SetTrainingMode(isTraining);
    }

    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
        _dropout?.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(GetSubLayers(), GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["OutputChannels"] = _outputChannels.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Repeat"] = _repeat.ToString(culture);
        metadata["Dilation"] = _dilation.ToString(culture);
        metadata["Separable"] = _separable.ToString(culture);
        metadata["Residual"] = _residual.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["PoolTime"] = _poolTime.ToString(culture);
        metadata["SqueezeReduction"] = _squeezeReduction.ToString(culture);
        return metadata;
    }
}
