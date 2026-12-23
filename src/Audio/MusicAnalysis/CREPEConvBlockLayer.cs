using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// One of CREPE's six blocks (Kim et al. 2018, §2.1; <c>crepe/core.py</c>): convolution over time, ReLU, batch
/// normalization, max pooling by two and dropout, over <c>[B, C, T]</c>.
/// </summary>
/// <remarks>
/// The published weights come from Keras, whose "same" padding puts the odd sample on the right of an even kernel and
/// whose batch normalization adds 1e-3 to the variance; both are kept so those weights give the published activations.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class CREPEConvBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelSize;
    private readonly int _stride;
    private readonly double _dropoutRate;
    private readonly bool _flatten;

    private readonly Conv1DLayer<T> _conv;
    private readonly BatchNormalizationLayer<T> _norm;
    private readonly DropoutLayer<T>? _dropout;

    /// <param name="inputChannels">Channels in; 1 for the first block, which takes the waveform <c>[N]</c> or <c>[B, N]</c>.</param>
    /// <param name="outputChannels">Filters.</param>
    /// <param name="kernelSize">Filter width in samples.</param>
    /// <param name="stride">Convolution stride.</param>
    /// <param name="dropoutRate">Dropout after pooling.</param>
    /// <param name="flatten">Whether to return <c>[B, T·C]</c>, time first, for the classifier.</param>
    public CREPEConvBlockLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int kernelSize,
        [LayerState] int stride = 1,
        [LayerState] double dropoutRate = 0.0,
        [LayerState] bool flatten = false)
        : base(new[] { inputChannels, -1 }, flatten ? new[] { -1 } : new[] { outputChannels, -1 },
            (IActivationFunction<T>)new IdentityActivation<T>())
    {
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelSize = kernelSize;
        _stride = stride;
        _dropoutRate = dropoutRate;
        _flatten = flatten;
        _conv = new Conv1DLayer<T>(inputChannels, outputChannels, kernelSize: kernelSize, dilation: 1, stride: stride,
            padding: 0, activation: new IdentityActivation<T>());
        _norm = new BatchNormalizationLayer<T>(outputChannels, epsilon: 1e-3, momentum: 0.99) { Layout = BatchNormDataLayout.ChannelsFirst };
        _dropout = dropoutRate > 0 ? new DropoutLayer<T>(dropoutRate) : null;
    }

    internal Conv1DLayer<T> Convolution => _conv;

    internal BatchNormalizationLayer<T> Normalization => _norm;

    public override bool SupportsTraining => true;

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3 && !(inputRank == 2 && _inputChannels == 1)) return null;

        // floor(ceil(T / stride) / 2): "same" padding, then pooling by two.
        var time = AxisRelation.Window(TensorAxis.Time, kernel: _stride + 1, stride: 2 * _stride, padding: 0);
        var batch = new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch));
        return _flatten
            ? [batch, new(TensorAxis.Features, AxisRelation.ProductOf(AxisRelation.Fixed(_outputChannels), time))]
            : [batch, new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)), new(TensorAxis.Time, time)];
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        bool waveform = _inputChannels == 1 && input.Rank < 3;
        bool batched = waveform ? input.Rank == 2 : input.Rank == 3;
        int length = input.Shape[input.Rank - 1];
        var h = input.Rank == 3 ? input
            : Engine.Reshape(input, new[] { waveform && batched ? input.Shape[0] : 1, _inputChannels, length });
        int batch = h.Shape[0];

        int total = Math.Max((((length + _stride - 1) / _stride) - 1) * _stride + _kernelSize - length, 0);
        if (total > 0) h = Engine.TensorConstantPad(h, new[] { total / 2, total - (total / 2) }, NumOps.Zero);
        h = _norm.Forward(Engine.ReLU(_conv.Forward(h)));

        int pooled = h.Shape[2] / 2;
        if (pooled == 0)
            throw new ArgumentException($"A frame of {length} samples is too short for CREPE's pooling at this block.", nameof(input));
        if (h.Shape[2] % 2 != 0) h = Engine.TensorSlice(h, new[] { 0, 0, 0 }, new[] { batch, _outputChannels, pooled * 2 });
        h = Engine.ReduceMax(Engine.Reshape(h, new[] { batch, _outputChannels, pooled, 2 }), new[] { 3 }, keepDims: false, out _);
        if (_dropout is not null) h = _dropout.Forward(h);

        if (!_flatten) return batched ? h : Engine.Reshape(h, new[] { _outputChannels, pooled });
        h = Engine.TensorPermute(h, new[] { 0, 2, 1 });
        return Engine.Reshape(h, batched ? new[] { batch, pooled * _outputChannels } : new[] { pooled * _outputChannels });
    }

    public override void UpdateParameters(T learningRate)
    {
        _conv.UpdateParameters(learningRate);
        _norm.UpdateParameters(learningRate);
    }

    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _conv.SetTrainingMode(isTraining);
        _norm.SetTrainingMode(isTraining);
        _dropout?.SetTrainingMode(isTraining);
    }

    public override void ResetState()
    {
        _conv.ResetState();
        _norm.ResetState();
        _dropout?.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["OutputChannels"] = _outputChannels.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["Flatten"] = _flatten.ToString(culture);
        return metadata;
    }
}
