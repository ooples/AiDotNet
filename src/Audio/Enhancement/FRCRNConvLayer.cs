using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// A complex convolution of FRCRN over <c>[B, 2 x C, F, T]</c>, the real parts of every channel before the imaginary ones. It halves
/// the frequencies or, transposed, doubles them, followed by batch normalization and a leaky ReLU unless it writes the mask.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FRCRNConvLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelFrequency;
    private readonly bool _transposed;
    private readonly bool _hidden;

    // [out, in, F, T], or [in, out, F, T] when transposed, as torch keeps them.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _real;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _imaginary;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _realBias;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _imaginaryBias;

    // One in a hidden layer, none in the last.
    private readonly BatchNormalizationLayer<T>[] _norm;

    /// <summary>Initializes the layer.</summary>
    /// <param name="inputChannels">Complex channels in.</param>
    /// <param name="outputChannels">Complex channels out.</param>
    /// <param name="kernelFrequency">Frequencies a filter spans.</param>
    /// <param name="transposed">Whether it doubles the frequencies.</param>
    /// <param name="hidden">Whether it spans two frames and two frequencies per step and is normalized, rather than a 1 x 1 output.</param>
    public FRCRNConvLayer(
        [LayerState] int inputChannels, [LayerState] int outputChannels, [LayerState] int kernelFrequency, [LayerState] bool transposed, [LayerState] bool hidden)
        : base(new[] { 2 * inputChannels, -1, -1 }, new[] { 2 * outputChannels, -1, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelFrequency <= 0) throw new ArgumentOutOfRangeException(nameof(kernelFrequency));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelFrequency = kernelFrequency;
        _transposed = transposed;
        _hidden = hidden;

        // Torch's default initialization, which the authors keep; its fan-in is a kernel's second axis.
        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var shape = transposed
            ? new[] { inputChannels, outputChannels, kernelFrequency, hidden ? 2 : 1 }
            : new[] { outputChannels, inputChannels, kernelFrequency, hidden ? 2 : 1 };
        double bound = 1.0 / Math.Sqrt(shape[1] * shape[2] * shape[3]);
        Tensor<T> Uniform(params int[] size)
        {
            var values = new double[size.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
            return new Tensor<double>(values, size).Cast<T>();
        }

        _real = Uniform(shape);
        _imaginary = Uniform(shape);
        _realBias = Uniform(outputChannels);
        _imaginaryBias = Uniform(outputChannels);
        _norm = hidden
            ? new[] { new BatchNormalizationLayer<T>(2 * outputChannels, epsilon: 1e-5, momentum: 0.9) { Layout = BatchNormDataLayout.ChannelsFirst } }
            : Array.Empty<BatchNormalizationLayer<T>>();
        RegisterTrainableParameter(_real, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_imaginary, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_realBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_imaginaryBias, PersistentTensorRole.Biases);
    }

    /// <summary>Real kernel, imaginary kernel and their biases.</summary>
    internal IReadOnlyList<Tensor<T>> Weights => [_real, _imaginary, _realBias, _imaginaryBias];
    internal BatchNormalizationLayer<T>? Norm => _norm.Length > 0 ? _norm[0] : null;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 || _transposed ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(2 * _outputChannels)),
            new(TensorAxis.Height, AxisRelation.Window(TensorAxis.Height, kernel: _kernelFrequency, stride: _hidden ? 2 : 1, padding: 0)),
            new(TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, kernel: _hidden ? 2 : 1, stride: 1, padding: _hidden ? 1 : 0)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 2 * _inputChannels)
            throw new ArgumentException($"Expected [batch, {2 * _inputChannels}, frequency, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));

        // (re + i im)(x + i y) is one real convolution with the kernel [[re, -im], [im, re]]. A transposed one keeps inputs first.
        var negative = Engine.TensorNegate(_imaginary);
        Tensor<T> Joined(int axis, Tensor<T> a, Tensor<T> b) => Engine.TensorConcatenate(new[] { a, b }, axis);
        var kernel = _transposed
            ? Joined(0, Joined(1, _real, _imaginary), Joined(1, negative, _real))
            : Joined(0, Joined(1, _real, negative), Joined(1, _imaginary, _real));
        int[] stride = _hidden ? new[] { 2, 1 } : new[] { 1, 1 }, padding = _hidden ? new[] { 0, 1 } : new[] { 0, 0 };
        var x = _transposed
            ? Engine.ConvTranspose2D(input, kernel, stride, padding, new[] { 0, 0 })
            : Engine.Conv2D(input, kernel, stride, padding, new[] { 1, 1 });
        // Each real convolution of the pair adds its own bias.
        var bias = Joined(0, Engine.TensorSubtract(_realBias, _imaginaryBias), Engine.TensorAdd(_realBias, _imaginaryBias));
        x = Engine.TensorAdd(x, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { 1, 2 * _outputChannels, 1, 1 }), x.Shape.ToArray()));
        return _hidden ? Engine.LeakyReLU(_norm[0].Forward(x), NumOps.FromDouble(0.01)) : x;
    }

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
        metadata["KernelFrequency"] = _kernelFrequency.ToString(culture);
        metadata["Transposed"] = _transposed.ToString();
        metadata["Hidden"] = _hidden.ToString();
        return metadata;
    }
}
