using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// pyannote's segmentation network: SincNet filters over the waveform, two convolutions, bidirectional LSTMs and dense layers, from
/// <c>[B, samples]</c> to the log probabilities of the powerset classes, <c>[B, frames, classes]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The first layer learns only where each of its band-pass filters starts and how wide it is (Ravanelli and Bengio 2018), each as
/// an even and an odd filter. At 16 kHz a frame sees 991 samples and the next starts 270 samples later.</para>
/// <para><b>For Beginners:</b> The network listens through a set of tunable pitch filters, reads the result forward and backward,
/// and says about 60 times a second who is talking.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class PyanNetLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>Samples a frame sees.</summary>
    internal const int FrameLength = 991;
    /// <summary>Samples from one frame to the next.</summary>
    internal const int FrameStep = 270;
    private const int FilterLength = 251;
    private const int FilterStride = 10;
    private const int Width = 60;
    private const double LowestHz = 50;
    private const double NarrowestHz = 50;
    private const double Slope = 0.01;

    private readonly int _sampleRate;
    private readonly int _filters;
    private readonly int _hidden;
    private readonly int _recurrentLayers;
    private readonly int _denseWidth;
    private readonly int _classes;
    private readonly double _dropoutRate;
    // Half a Hamming window over the time in radians per Hz, and those times, [1, 125].
    private readonly Tensor<T> _halfWindow;
    private readonly Tensor<T> _times;

    // Where the filters start and how wide they are, in Hz above the least they may be, [filters / 2, 1].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _lows;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _bands;
    // Of the waveform and after each convolution.
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private readonly Tensor<T>[] _gains;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private readonly Tensor<T>[] _offsets;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _kernels;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _kernelBiases;
    // Per layer ahead and behind; input gate, forget gate, candidate and output gate stacked, as torch orders them.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _inputs;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _recurrents;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _inputBiases;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _recurrentBiases;
    // Two hidden layers and the classifier, [out, in].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly Tensor<T>[] _dense;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T>[] _denseBiases;
    private readonly DropoutLayer<T>? _dropout;

    /// <summary>Initializes the network.</summary>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="filters">SincNet filters, an even number.</param>
    /// <param name="hidden">Units of an LSTM in each direction.</param>
    /// <param name="recurrentLayers">Bidirectional LSTMs.</param>
    /// <param name="denseWidth">Units of the dense layers.</param>
    /// <param name="classes">Classes.</param>
    /// <param name="dropoutRate">Dropout between the LSTMs.</param>
    public PyanNetLayer([LayerState] int sampleRate, [LayerState] int filters, [LayerState] int hidden, [LayerState] int recurrentLayers,
        [LayerState] int denseWidth, [LayerState] int classes, [LayerState] double dropoutRate)
        : base(new[] { -1 }, new[] { -1, classes })
    {
        if (sampleRate < 1000) throw new ArgumentOutOfRangeException(nameof(sampleRate), sampleRate, "The filters need at least 1000 samples per second.");
        if (filters <= 0 || filters % 2 != 0) throw new ArgumentOutOfRangeException(nameof(filters), filters, "The filters come in pairs.");
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (recurrentLayers <= 0) throw new ArgumentOutOfRangeException(nameof(recurrentLayers));
        if (denseWidth <= 0) throw new ArgumentOutOfRangeException(nameof(denseWidth));
        if (classes <= 1) throw new ArgumentOutOfRangeException(nameof(classes));
        if (!(dropoutRate >= 0 && dropoutRate < 1)) throw new ArgumentOutOfRangeException(nameof(dropoutRate));
        _sampleRate = sampleRate;
        _filters = filters;
        _hidden = hidden;
        _recurrentLayers = recurrentLayers;
        _denseWidth = denseWidth;
        _classes = classes;
        _dropoutRate = dropoutRate;

        static Tensor<T> Of(IEnumerable<double> values, params int[] shape) => new Tensor<double>(values.ToArray(), shape).Cast<T>();
        const int half = FilterLength / 2;
        var times = Enumerable.Range(0, half).Select(i => 2 * Math.PI * (i - half) / sampleRate).ToArray();
        _times = Of(times, 1, half);
        _halfWindow = Of(times.Select((t, i) => (0.54 - (0.46 * Math.Cos(2 * Math.PI * i / (FilterLength - 1)))) / (t / 2)), 1, half);

        // Bands that are equally wide on the mel scale.
        static double Mel(double hz) => 2595 * Math.Log10(1 + (hz / 700));
        double from = Mel(30), to = Mel((sampleRate / 2.0) - LowestHz - NarrowestHz);
        var edges = Enumerable.Range(0, (filters / 2) + 1).Select(i => 700 * (Math.Pow(10, (from + ((to - from) * i / (filters / 2))) / 2595) - 1)).ToArray();
        _lows = Of(edges.Take(filters / 2), filters / 2, 1);
        _bands = Of(edges.Skip(1).Select((e, i) => e - edges[i]), filters / 2, 1);

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        Tensor<T> Uniform(int fan, params int[] shape)
            => Of(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => ((2 * random.NextDouble()) - 1) / Math.Sqrt(fan)), shape);

        var norms = new[] { 1, filters, Width, Width };
        _gains = norms.Select(n => Of(Enumerable.Repeat(1.0, n), n)).ToArray();
        _offsets = norms.Select(n => new Tensor<T>(new[] { n })).ToArray();
        _kernels = new[] { Uniform(5 * filters, Width, filters, 5), Uniform(5 * Width, Width, Width, 5) };
        _kernelBiases = new[] { Uniform(5 * filters, Width), Uniform(5 * Width, Width) };
        var directions = Enumerable.Range(0, 2 * recurrentLayers).ToArray();
        _inputs = directions.Select(d => Uniform(hidden, 4 * hidden, d < 2 ? Width : 2 * hidden)).ToArray();
        _recurrents = directions.Select(_ => Uniform(hidden, 4 * hidden, hidden)).ToArray();
        _inputBiases = directions.Select(_ => Uniform(hidden, 4 * hidden)).ToArray();
        _recurrentBiases = directions.Select(_ => Uniform(hidden, 4 * hidden)).ToArray();
        var widths = new[] { 2 * hidden, denseWidth, denseWidth, classes };
        _dense = Enumerable.Range(0, 3).Select(i => Uniform(widths[i], widths[i + 1], widths[i])).ToArray();
        _denseBiases = Enumerable.Range(0, 3).Select(i => Uniform(widths[i], widths[i + 1])).ToArray();

        RegisterTrainableParameter(_lows, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bands, PersistentTensorRole.Weights);
        foreach (var x in _gains.Concat(_offsets)) RegisterTrainableParameter(x, PersistentTensorRole.NormalizationParams);
        foreach (var x in _kernels) RegisterTrainableParameter(x, PersistentTensorRole.Weights);
        foreach (var x in _kernelBiases) RegisterTrainableParameter(x, PersistentTensorRole.Biases);
        foreach (var x in _inputs.Concat(_recurrents)) RegisterTrainableParameter(x, PersistentTensorRole.Weights);
        foreach (var x in _inputBiases.Concat(_recurrentBiases)) RegisterTrainableParameter(x, PersistentTensorRole.Biases);
        foreach (var x in _dense) RegisterTrainableParameter(x, PersistentTensorRole.Weights);
        foreach (var x in _denseBiases) RegisterTrainableParameter(x, PersistentTensorRole.Biases);
        if (dropoutRate > 0 && recurrentLayers > 1)
        {
            _dropout = new DropoutLayer<T>(dropoutRate);
            RegisterSubLayer(_dropout);
        }
    }

    /// <summary>Frames of a recording.</summary>
    internal static int Frames(int samples) => samples < FrameLength ? 0 : ((samples - FrameLength) / FrameStep) + 1;

    /// <summary>Fills the network from the authors' <c>PyanNet</c>.</summary>
    internal void LoadTorchWeights(TorchStateDictLoader<T> loader)
    {
        loader.Tensor(_lows, "sincnet.conv1d.0.filterbank.low_hz_");
        loader.Tensor(_bands, "sincnet.conv1d.0.filterbank.band_hz_");
        for (int i = 0; i < 4; i++)
        {
            string norm = i == 0 ? "sincnet.wav_norm1d" : $"sincnet.norm1d.{i - 1}";
            loader.Tensor(_gains[i], norm + ".weight");
            loader.Tensor(_offsets[i], norm + ".bias");
        }

        for (int i = 0; i < 2; i++)
        {
            loader.Tensor(_kernels[i], $"sincnet.conv1d.{i + 1}.weight");
            loader.Tensor(_kernelBiases[i], $"sincnet.conv1d.{i + 1}.bias");
        }

        for (int i = 0; i < _inputs.Length; i++)
        {
            string name = $"l{i / 2}{(i % 2 == 0 ? "" : "_reverse")}";
            loader.Tensor(_inputs[i], "lstm.weight_ih_" + name);
            loader.Tensor(_recurrents[i], "lstm.weight_hh_" + name);
            loader.Tensor(_inputBiases[i], "lstm.bias_ih_" + name);
            loader.Tensor(_recurrentBiases[i], "lstm.bias_hh_" + name);
        }

        for (int i = 0; i < 3; i++)
        {
            string name = i == 2 ? "classifier" : $"linear.{i}";
            loader.Tensor(_dense[i], name + ".weight");
            loader.Tensor(_denseBiases[i], name + ".bias");
        }
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] < FrameLength)
            throw new ArgumentException($"Expected [batch, samples] with at least {FrameLength} samples, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0];
        var x = Normalized(Engine.Reshape(input, new[] { batch, 1, input.Shape[1] }), 0);
        x = Pooled(Engine.TensorAbs(Engine.Conv1D(x, Filters(), FilterStride)), 1);
        for (int i = 0; i < 2; i++)
        {
            x = Engine.Conv1D(x, _kernels[i]);
            x = Pooled(Engine.TensorAdd(x, Engine.TensorBroadcastTo(Engine.Reshape(_kernelBiases[i], new[] { 1, Width, 1 }), x._shape)), i + 2);
        }

        x = Engine.TensorPermute(x, new[] { 0, 2, 1 }).Contiguous();
        int frames = x.Shape[1];
        var time = new[] { 1 };
        for (int layer = 0; layer < _recurrentLayers; layer++)
        {
            if (layer > 0 && _dropout is not null) x = _dropout.Forward(x);
            Tensor<T> Run(Tensor<T> sequence, int i)
                => Engine.LstmSequenceForward(sequence, null, null, _inputs[i], _recurrents[i], _inputBiases[i], _recurrentBiases[i], returnSequences: true);
            x = Engine.TensorConcatenate(new[] { Run(x, 2 * layer), Engine.TensorFlip(Run(Engine.TensorFlip(x, time), (2 * layer) + 1), time) }, 2);
        }

        x = Engine.Reshape(x, new[] { batch * frames, 2 * _hidden });
        for (int i = 0; i < 3; i++)
        {
            x = Engine.TensorMatMul(x, Engine.TensorTranspose(_dense[i]));
            x = Engine.TensorAdd(x, Engine.TensorBroadcastTo(Engine.Reshape(_denseBiases[i], new[] { 1, x.Shape[1] }), x._shape));
            if (i < 2) x = Engine.LeakyReLU(x, NumOps.FromDouble(Slope));
        }

        return Engine.Reshape(Engine.TensorLogSoftmax(x, 1), new[] { batch, frames, _classes });
    }

    /// <summary>The band-pass filters, the even ones and then the odd ones, <c>[filters, 1, 251]</c>.</summary>
    internal Tensor<T> Filters()
    {
        int pairs = _filters / 2, half = FilterLength / 2;
        var low = Engine.TensorAddScalar(Engine.TensorAbs(_lows), NumOps.FromDouble(LowestHz));
        var high = Engine.TensorClamp(Engine.TensorAddScalar(Engine.TensorAdd(low, Engine.TensorAbs(_bands)), NumOps.FromDouble(NarrowestHz)),
            NumOps.FromDouble(LowestHz), NumOps.FromDouble(_sampleRate / 2.0));
        var width = Engine.TensorMultiplyScalar(Engine.TensorSubtract(high, low), NumOps.FromDouble(2));
        var from = Engine.TensorMatMul(low, _times);
        var to = Engine.TensorMatMul(high, _times);
        var scale = Engine.TensorDivide(Engine.TensorBroadcastTo(_halfWindow, from._shape), Engine.TensorBroadcastTo(width, from._shape));
        var even = Engine.TensorMultiply(Engine.TensorSubtract(Engine.TensorSin(to), Engine.TensorSin(from)), scale);
        var odd = Engine.TensorMultiply(Engine.TensorSubtract(Engine.TensorCos(from), Engine.TensorCos(to)), scale);
        var middle = new Tensor<double>(Enumerable.Repeat(1.0, pairs).ToArray(), new[] { pairs, 1 }).Cast<T>();
        var back = new[] { 1 };
        var filters = Engine.TensorConcatenate(new[]
        {
            Engine.TensorConcatenate(new[] { even, middle, Engine.TensorFlip(even, back) }, 1),
            Engine.TensorConcatenate(new[] { odd, new Tensor<T>(new[] { pairs, 1 }), Engine.TensorNegate(Engine.TensorFlip(odd, back)) }, 1),
        }, 0);
        return Engine.Reshape(filters, new[] { _filters, 1, (2 * half) + 1 });
    }

    // Every channel of every recording to mean 0 and deviation 1.
    private Tensor<T> Normalized(Tensor<T> x, int at)
    {
        var shape = x._shape;
        var y = Engine.GroupNorm(Engine.Reshape(x, new[] { shape[0], shape[1], shape[2], 1 }), shape[1], _gains[at], _offsets[at], 1e-5, out _, out _);
        return Engine.Reshape(y, shape);
    }

    // The largest of every three, normalized and rectified.
    private Tensor<T> Pooled(Tensor<T> x, int norm)
    {
        int batch = x.Shape[0], channels = x.Shape[1], length = x.Shape[2] / 3;
        if (x.Shape[2] != 3 * length) x = Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, channels, 3 * length });
        x = Engine.ReduceMax(Engine.Reshape(x, new[] { batch, channels, length, 3 }), new[] { 3 }, keepDims: false);
        return Engine.LeakyReLU(Normalized(x, norm), NumOps.FromDouble(Slope));
    }

    /// <inheritdoc />
    public override void ResetState() => _dropout?.ResetState();

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["SampleRate"] = _sampleRate.ToString(culture);
        metadata["Filters"] = _filters.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["RecurrentLayers"] = _recurrentLayers.ToString(culture);
        metadata["DenseWidth"] = _denseWidth.ToString(culture);
        metadata["Classes"] = _classes.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
