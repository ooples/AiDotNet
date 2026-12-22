using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// A convolution of CMGAN's and MP-SENet's encoders and decoders over <c>[B, C, T, F]</c>. It sees no later frames, can double
/// the frequencies by interleaving two sets of filters, and is followed by instance normalization and a parametric ReLU
/// unless it writes an output.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class EnhancementConvLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelTime;
    private readonly int _kernelFrequency;
    private readonly int _dilation;
    private readonly int _stride;
    private readonly int _padding;
    private readonly int _repeat;
    private readonly bool _activated;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    [TrainableParameter(Role = PersistentTensorRole.Weights, Condition = nameof(Activated))]
    private Tensor<T> _slope;

    // One when activated, none otherwise.
    private readonly InstanceNormalizationLayer<T>[] _norm;

    /// <summary>Initializes the layer.</summary>
    /// <param name="inputChannels">Channels in.</param>
    /// <param name="outputChannels">Channels out.</param>
    /// <param name="kernelTime">Frames a filter spans: this one and earlier ones.</param>
    /// <param name="kernelFrequency">Frequencies a filter spans.</param>
    /// <param name="dilation">Frames between a filter's frames.</param>
    /// <param name="stride">Frequencies per step.</param>
    /// <param name="padding">Zeros on both sides of the frequencies.</param>
    /// <param name="repeat">Outputs per frequency, 2 to double them.</param>
    /// <param name="activated">Whether normalization and the activation follow.</param>
    public EnhancementConvLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int kernelTime,
        [LayerState] int kernelFrequency,
        [LayerState] int dilation,
        [LayerState] int stride,
        [LayerState] int padding,
        [LayerState] int repeat,
        [LayerState] bool activated)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelTime <= 0) throw new ArgumentOutOfRangeException(nameof(kernelTime));
        if (kernelFrequency <= 0) throw new ArgumentOutOfRangeException(nameof(kernelFrequency));
        if (dilation <= 0) throw new ArgumentOutOfRangeException(nameof(dilation));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding));
        if (repeat <= 0) throw new ArgumentOutOfRangeException(nameof(repeat));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelTime = kernelTime;
        _kernelFrequency = kernelFrequency;
        _dilation = dilation;
        _stride = stride;
        _padding = padding;
        _repeat = repeat;
        _activated = activated;

        // Torch's default initialization, which the authors keep.
        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        int filters = outputChannels * repeat, fanIn = inputChannels * kernelTime * kernelFrequency;
        double bound = 1.0 / Math.Sqrt(fanIn);
        double[] Uniform(int count) => Enumerable.Range(0, count).Select(_ => ((2 * random.NextDouble()) - 1) * bound).ToArray();
        _kernel = new Tensor<double>(Uniform(filters * fanIn), new[] { filters, inputChannels, kernelTime, kernelFrequency }).Cast<T>();
        _bias = new Tensor<double>(Uniform(filters), new[] { filters }).Cast<T>();
        _slope = new Tensor<double>(Enumerable.Repeat(0.25, outputChannels).ToArray(), new[] { outputChannels }).Cast<T>();
        _norm = activated ? new[] { new InstanceNormalizationLayer<T>(outputChannels, 1e-5) } : Array.Empty<InstanceNormalizationLayer<T>>();
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        if (activated) RegisterTrainableParameter(_slope, PersistentTensorRole.Weights);
    }

    /// <summary>Whether normalization and the activation follow the convolution.</summary>
    internal bool Activated => _activated;
    internal Tensor<T> Kernel => _kernel;
    internal Tensor<T> Bias => _bias;
    internal Tensor<T> Slope => _slope;
    internal InstanceNormalizationLayer<T>? Norm => _norm.Length > 0 ? _norm[0] : null;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 || _repeat != 1 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, kernel: _kernelFrequency, stride: _stride, padding: _padding)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, time, frequency], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int before = (_kernelTime - 1) * _dilation;
        var x = before == 0 ? input : Engine.TensorConstantPad(input, new[] { 0, 0, before, 0 }, NumOps.Zero);
        x = Engine.Conv2D(x, _kernel, new[] { 1, _stride }, new[] { 0, _padding }, new[] { _dilation, 1 });
        x = Engine.TensorAdd(x, PerChannel(_bias, x));
        if (_repeat > 1)
        {
            int batch = x.Shape[0], frames = x.Shape[2], bins = x.Shape[3];
            x = Engine.TensorPermute(Engine.Reshape(x, new[] { batch, _repeat, _outputChannels, frames, bins }), new[] { 0, 2, 3, 4, 1 }).Contiguous();
            x = Engine.Reshape(x, new[] { batch, _outputChannels, frames, bins * _repeat });
        }

        if (!_activated) return x;
        x = _norm[0].Forward(x);
        return Engine.TensorSubtract(Engine.ReLU(x), Engine.TensorMultiply(PerChannel(_slope, x), Engine.ReLU(Engine.TensorNegate(x))));
    }

    private Tensor<T> PerChannel(Tensor<T> values, Tensor<T> like)
        => Engine.TensorBroadcastTo(Engine.Reshape(values, new[] { 1, values.Length, 1, 1 }), like.Shape.ToArray());

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in _norm) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in _norm) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["InputChannels"] = _inputChannels.ToString(culture);
        metadata["OutputChannels"] = _outputChannels.ToString(culture);
        metadata["KernelTime"] = _kernelTime.ToString(culture);
        metadata["KernelFrequency"] = _kernelFrequency.ToString(culture);
        metadata["Dilation"] = _dilation.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["Padding"] = _padding.ToString(culture);
        metadata["Repeat"] = _repeat.ToString(culture);
        metadata["Activated"] = _activated.ToString();
        return metadata;
    }
}
