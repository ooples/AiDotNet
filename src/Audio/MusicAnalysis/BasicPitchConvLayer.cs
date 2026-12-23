using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// One of Basic Pitch's convolutions: Keras "same" padding, an optional stride over frequency, and kernels of unit norm.
/// </summary>
/// <remarks>
/// Spotify's <c>basic_pitch/models.py</c> builds every convolution with <c>VarianceScaling(2, fan_avg, uniform)</c>,
/// zero biases and a <c>UnitNorm(axis=[0, 1, 2])</c> constraint, which Keras applies after each optimizer step.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BasicPitchConvLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputChannels;
    private readonly int _outputChannels;
    private readonly int _kernelTime;
    private readonly int _kernelFrequency;
    private readonly int _strideFrequency;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    /// <param name="inputChannels">Channels in.</param>
    /// <param name="outputChannels">Filters.</param>
    /// <param name="kernelTime">Odd kernel height, over frames.</param>
    /// <param name="kernelFrequency">Kernel width, over frequency bins.</param>
    /// <param name="strideFrequency">Bins per step.</param>
    public BasicPitchConvLayer(
        [LayerState] int inputChannels,
        [LayerState] int outputChannels,
        [LayerState] int kernelTime,
        [LayerState] int kernelFrequency,
        [LayerState] int strideFrequency = 1)
        : base(new[] { inputChannels, -1, -1 }, new[] { outputChannels, -1, -1 })
    {
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (outputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(outputChannels));
        if (kernelTime <= 0 || kernelTime % 2 == 0) throw new ArgumentOutOfRangeException(nameof(kernelTime), "The kernel must span an odd number of frames.");
        if (kernelFrequency <= 0) throw new ArgumentOutOfRangeException(nameof(kernelFrequency));
        if (strideFrequency <= 0) throw new ArgumentOutOfRangeException(nameof(strideFrequency));
        _inputChannels = inputChannels;
        _outputChannels = outputChannels;
        _kernelTime = kernelTime;
        _kernelFrequency = kernelFrequency;
        _strideFrequency = strideFrequency;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        double bound = Math.Sqrt(12.0 / ((inputChannels + outputChannels) * (double)kernelTime * kernelFrequency));
        var values = new double[outputChannels * inputChannels * kernelTime * kernelFrequency];
        for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
        _kernel = new Tensor<double>(values, new[] { outputChannels, inputChannels, kernelTime, kernelFrequency }).Cast<T>();
        _bias = new Tensor<T>(new[] { outputChannels });
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
    }

    /// <summary>The kernel <c>[filters, channels in, frames, bins]</c>.</summary>
    internal Tensor<T> Kernel => _kernel;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_outputChannels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            // ceil(bins / stride)
            new(TensorAxis.Width, AxisRelation.Window(TensorAxis.Width, kernel: 1, stride: _strideFrequency, padding: 0)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputChannels)
            throw new ArgumentException($"Expected [batch, {_inputChannels}, time, frequency], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int bins = input.Shape[3];
        int total = Math.Max((((bins + _strideFrequency - 1) / _strideFrequency) - 1) * _strideFrequency + _kernelFrequency - bins, 0);
        int before = total / 2, after = total - before;
        // "Same" padding puts the odd bin at the end; the engine's own padding is symmetric.
        var x = after == before ? input : Engine.TensorConstantPad(input, new[] { 0, after - before }, NumOps.Zero);
        var y = Engine.Conv2D(x, _kernel, new[] { 1, _strideFrequency }, new[] { _kernelTime / 2, before }, new[] { 1, 1 });
        if (y.Shape[3] > (bins + _strideFrequency - 1) / _strideFrequency)
            y = Engine.TensorSlice(y, new[] { 0, 0, 0, 0 }, new[] { y.Shape[0], _outputChannels, y.Shape[2], (bins + _strideFrequency - 1) / _strideFrequency });
        return Engine.TensorAdd(y, Engine.TensorBroadcastTo(Engine.Reshape(_bias, new[] { 1, _outputChannels, 1, 1 }), y.Shape.ToArray()));
    }

    /// <summary>Keras's <c>UnitNorm</c>: divides each filter's kernel by its Euclidean norm.</summary>
    internal void NormalizeKernels()
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var rows = Engine.Reshape(_kernel, new[] { _outputChannels, _kernel.Length / _outputChannels });
        var norms = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(rows, rows), new[] { 1 }, keepDims: true));
        var scaled = Engine.TensorDivide(rows, Engine.TensorBroadcastTo(Engine.TensorAddScalar(norms, NumOps.FromDouble(1e-7)), rows.Shape.ToArray()));
        scaled.AsSpan().CopyTo(_kernel.AsWritableSpan());
        Engine.InvalidatePersistentTensor(_kernel);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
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
        metadata["StrideFrequency"] = _strideFrequency.ToString(culture);
        return metadata;
    }
}
