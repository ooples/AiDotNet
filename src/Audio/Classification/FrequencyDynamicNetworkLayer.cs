using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// The network of FDY-SED (Nam et al. 2022, Sec. 3): scaled mel spectrograms <c>[B, 1, T, F]</c> to <c>[B, T', 2 x classes]</c>. The first half
/// scores every event in every frame, the second half says how much a frame counts for the whole clip.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The first block has an ordinary convolution, all later ones have kernels that depend on the frequency.</para>
/// <para><b>For Beginners:</b> Convolutions find the shapes of sounds, recurrent layers follow them through time, and the last layer
/// names them.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FrequencyDynamicNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    private const double LeastShare = 1e-7;

    private readonly int _bins;
    private readonly int[] _channels;
    private readonly int _kernels;
    private readonly double _temperature;
    private readonly int _timePoolings;
    private readonly int _units;
    private readonly int _recurrentLayers;
    private readonly int _classes;
    private readonly double _dropoutRate;

    private readonly FrequencyDynamicBlockLayer<T>[] _blocks;
    private readonly BidirectionalGruLayer<T>[] _gru;
    private readonly DropoutLayer<T>[] _dropout;
    // The events' scores, then the frames' shares.
    private readonly DenseLayer<T>[] _heads;

    /// <summary>Initializes the network.</summary>
    /// <param name="bins">Mel bands. Every block halves them.</param>
    /// <param name="channels">Channels of the blocks.</param>
    /// <param name="kernels">Basis kernels of the frequency dynamic convolutions.</param>
    /// <param name="temperature">What the basis kernels' scores are divided by.</param>
    /// <param name="timePoolings">Blocks, from the first on, that halve the frames too.</param>
    /// <param name="units">Units of the recurrent layers in each direction.</param>
    /// <param name="recurrentLayers">Recurrent layers after each other.</param>
    /// <param name="classes">Events.</param>
    /// <param name="dropoutRate">Dropout in the blocks and before the last layer.</param>
    public FrequencyDynamicNetworkLayer([LayerState] int bins, [LayerState] int[] channels, [LayerState] int kernels, [LayerState] double temperature,
        [LayerState] int timePoolings, [LayerState] int units, [LayerState] int recurrentLayers, [LayerState] int classes, [LayerState] double dropoutRate)
        : base(new[] { 1, -1, bins }, new[] { -1, 2 * classes })
    {
        if (bins <= 0) throw new ArgumentOutOfRangeException(nameof(bins));
        if (channels is null || channels.Length == 0) throw new ArgumentException("The network needs at least one block.", nameof(channels));
        if (kernels <= 0) throw new ArgumentOutOfRangeException(nameof(kernels));
        if (timePoolings < 0 || timePoolings > channels.Length) throw new ArgumentOutOfRangeException(nameof(timePoolings));
        if (recurrentLayers <= 0) throw new ArgumentOutOfRangeException(nameof(recurrentLayers));
        if (classes <= 0) throw new ArgumentOutOfRangeException(nameof(classes));
        _bins = bins;
        _channels = (int[])channels.Clone();
        _kernels = kernels;
        _temperature = temperature;
        _timePoolings = timePoolings;
        _units = units;
        _recurrentLayers = recurrentLayers;
        _classes = classes;
        _dropoutRate = dropoutRate;

        _blocks = channels.Select((outputs, i) => new FrequencyDynamicBlockLayer<T>(i == 0 ? 1 : channels[i - 1], outputs, i == 0 ? 0 : kernels,
            temperature, i < timePoolings, dropoutRate)).ToArray();
        int left = bins;
        for (int i = 0; i < channels.Length; i++) left = Math.Max(1, left / 2);
        _gru = Enumerable.Range(0, recurrentLayers).Select(i => new BidirectionalGruLayer<T>(i == 0 ? channels[^1] * left : 2 * units, units)).ToArray();
        _dropout = dropoutRate > 0 ? new[] { new DropoutLayer<T>(dropoutRate) } : Array.Empty<DropoutLayer<T>>();
        _heads = Enumerable.Range(0, 2).Select(_ => new DenseLayer<T>(classes, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
    }

    /// <inheritdoc />
    protected override void OnRandomSeedAssigned() => PropagateSeedToSubLayers();

    internal IReadOnlyList<FrequencyDynamicBlockLayer<T>> Blocks => _blocks;
    internal IReadOnlyList<BidirectionalGruLayer<T>> Gru => _gru;
    internal IReadOnlyList<DenseLayer<T>> Heads => _heads;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    /// <remarks>Pooling leaves a number of frames that no relation between axes describes.</remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <summary>Every event's score in every frame, <c>[B, T', classes]</c>, before the sigmoid.</summary>
    internal static Tensor<T> Frames(Tensor<T> output) => Half(output, 0);

    /// <summary>The probabilities that an event occurs in a clip and that it does not, <c>[B, classes]</c> each.</summary>
    internal static (Tensor<T> Present, Tensor<T> Absent) Clip(Tensor<T> output)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        // A frame shares its weight among the events, so silence counts little for any one of them.
        var shares = engine.TensorClamp(engine.Softmax(Half(output, 1), -1), ops.FromDouble(LeastShare), ops.One);
        var time = new[] { 1 };
        var sum = engine.ReduceSum(shares, time, keepDims: false);
        Tensor<T> Mean(Tensor<T> scores) => engine.TensorDivide(engine.ReduceSum(engine.TensorMultiply(engine.Sigmoid(scores), shares), time, keepDims: false), sum);
        var frames = Half(output, 0);
        return (Mean(frames), Mean(engine.TensorNegate(frames)));
    }

    private static Tensor<T> Half(Tensor<T> output, int half)
    {
        int classes = output.Shape[2] / 2;
        return AiDotNetEngine.Current.TensorSlice(output, new[] { 0, 0, half * classes }, new[] { output.Shape[0], output.Shape[1], classes });
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 1 || input.Shape[2] == 0 || input.Shape[3] != _bins)
            throw new ArgumentException($"Expected [batch, 1, time, {_bins}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0];
        var x = input;
        foreach (var block in _blocks) x = block.Forward(x);
        x = Engine.TensorPermute(x, new[] { 0, 2, 1, 3 }).Contiguous();
        x = Engine.Reshape(x, new[] { batch, x.Shape[1], x.Shape[2] * x.Shape[3] });
        foreach (var gru in _gru) x = gru.Forward(x);
        if (_dropout.Length > 0) x = _dropout[0].Forward(x);
        return Engine.TensorConcatenate(new[] { _heads[0].Forward(x), _heads[1].Forward(x) }, 2);
    }

    private IEnumerable<LayerBase<T>> Parts => _blocks.Concat<LayerBase<T>>(_gru).Concat(_dropout).Concat(_heads);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Parts) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(Parts, GetType().Name);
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
        metadata["Bins"] = _bins.ToString(culture);
        metadata["Channels"] = string.Join(",", _channels.Select(c => c.ToString(culture)));
        metadata["Kernels"] = _kernels.ToString(culture);
        metadata["Temperature"] = _temperature.ToString("R", culture);
        metadata["TimePoolings"] = _timePoolings.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        metadata["RecurrentLayers"] = _recurrentLayers.ToString(culture);
        metadata["Classes"] = _classes.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
