using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Fingerprinting;

/// <summary>
/// Half of a separable convolution of the neural audio fingerprinter (Chang et al. 2021): three steps along one axis of <c>[B, C, F, T]</c>, an ELU,
/// and a layer normalization over the whole map.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The edges are filled up as TensorFlow's SAME padding does: with a stride of two, an even length gets its one zero at the end. Every place
/// in the map has its own gain and offset, so the layer takes one size of map only.</para>
/// <para><b>For Beginners:</b> One of these looks along time, the next along pitch. In pairs they shrink a second of sound to a single point.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FingerprintConvLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Kernel = 3;
    private const double Epsilon = 1e-3;
    private readonly int _inputs;
    private readonly int _outputs;
    private readonly int _height;
    private readonly int _width;
    private readonly bool _alongTime;
    private readonly int _stride;
    private readonly int[] _map;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _kernel;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _gain;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _offset;

    /// <summary>Initializes the layer.</summary>
    /// <param name="inputs">Channels of the input.</param>
    /// <param name="outputs">Channels of the output.</param>
    /// <param name="height">Bands of the input.</param>
    /// <param name="width">Steps in time of the input.</param>
    /// <param name="alongTime">Whether the kernel lies along time rather than along the bands.</param>
    /// <param name="stride">Its stride.</param>
    public FingerprintConvLayer([LayerState] int inputs, [LayerState] int outputs, [LayerState] int height, [LayerState] int width,
        [LayerState] bool alongTime, [LayerState] int stride)
        : base(new[] { inputs, height, width }, Map(outputs, height, width, alongTime, stride))
    {
        _inputs = inputs;
        _outputs = outputs;
        _height = height;
        _width = width;
        _alongTime = alongTime;
        _stride = stride;
        _map = Map(outputs, height, width, alongTime, stride);

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        // Glorot's uniform range, as Keras starts a convolution.
        double bound = Math.Sqrt(6.0 / (Kernel * (inputs + outputs)));
        var values = new double[outputs * inputs * Kernel];
        for (int i = 0; i < values.Length; i++) values[i] = ((2 * random.NextDouble()) - 1) * bound;
        _kernel = new Tensor<double>(values, alongTime ? new[] { outputs, inputs, 1, Kernel } : new[] { outputs, inputs, Kernel, 1 }).Cast<T>();
        _bias = new Tensor<T>(new[] { outputs });
        _gain = Tensor<T>.CreateDefault(_map, NumOps.One);
        _offset = new Tensor<T>(_map);
        RegisterTrainableParameter(_kernel, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_gain, PersistentTensorRole.NormalizationParams);
        RegisterTrainableParameter(_offset, PersistentTensorRole.NormalizationParams);
    }

    private static int[] Map(int outputs, int height, int width, bool alongTime, int stride)
    {
        if (outputs <= 0) throw new ArgumentOutOfRangeException(nameof(outputs));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        int Reduced(int length) => (length + stride - 1) / stride;
        return new[] { outputs, alongTime ? height : Reduced(height), alongTime ? Reduced(width) : width };
    }

    /// <summary>Channels, bands and steps in time of the output.</summary>
    internal IReadOnlyList<int> OutputMap => _map;

    internal Tensor<T> Weights => _kernel;
    internal Tensor<T> Bias => _bias;
    internal Tensor<T> Gain => _gain;
    internal Tensor<T> Offset => _offset;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_map[0])),
            new(TensorAxis.Height, AxisRelation.Fixed(_map[1])),
            new(TensorAxis.Width, AxisRelation.Fixed(_map[2])),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != _inputs || input.Shape[2] != _height || input.Shape[3] != _width)
            throw new ArgumentException($"Expected [batch, {_inputs}, {_height}, {_width}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int length = _alongTime ? _width : _height, reduced = _alongTime ? _map[2] : _map[1];
        int padding = Math.Max(0, ((reduced - 1) * _stride) + Kernel - length), before = padding / 2, after = padding - before;
        var x = Engine.PadNd(input, _alongTime ? new[] { before, after, 0, 0 } : new[] { 0, 0, before, after }, AiDotNet.Tensors.Engines.PadMode.Constant, NumOps.Zero);
        x = Engine.Conv2D(x, _kernel, _alongTime ? new[] { 1, _stride } : new[] { _stride, 1 }, new[] { 0, 0 }, new[] { 1, 1 });
        x = Engine.ELU(AiDotNet.Audio.SourceSeparation.DemucsOperations<T>.AddPerChannel(x, _bias), 1.0);

        Tensor<T> Wide(Tensor<T> value) => Engine.TensorBroadcastTo(value, x._shape);
        var axes = new[] { 1, 2, 3 };
        var centered = Engine.TensorSubtract(x, Wide(Engine.ReduceMean(x, axes, keepDims: true)));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), axes, keepDims: true);
        x = Engine.TensorDivide(centered, Wide(Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(Epsilon)))));
        var place = new[] { 1, _map[0], _map[1], _map[2] };
        return Engine.TensorAdd(Engine.TensorMultiply(x, Wide(Engine.Reshape(_gain, place))), Wide(Engine.Reshape(_offset, place)));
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
        metadata["Inputs"] = _inputs.ToString(culture);
        metadata["Outputs"] = _outputs.ToString(culture);
        metadata["Height"] = _height.ToString(culture);
        metadata["Width"] = _width.ToString(culture);
        metadata["AlongTime"] = _alongTime.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        return metadata;
    }
}
