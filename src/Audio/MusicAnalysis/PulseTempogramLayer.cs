using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// The Fourier tempogram of Grosche and Müller (2011, Sec. III): recordings <c>[B, samples]</c> to how strong every tempo is on average,
/// <c>[B, tempos]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Rises of the compressed spectrogram make a novelty curve, whose windowed Fourier transform is taken at the tempos' frequencies. How
/// strongly the spectrogram is compressed and how much each of five frequency bands counts can be trained.</para>
/// <para><b>For Beginners:</b> The layer marks the moments where the sound suddenly gets louder at some pitch, then checks how well
/// a regular pulse of every speed fits those moments.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class PulseTempogramLayer<T> : LayerBase<T>, IShapeContract
{
    private const double Compression = 1000;
    private const double Floor = 1e-12;
    // Frames on either side of the average that is taken off the novelty curve.
    private const int Neighbors = 10;
    private static readonly double[] BandEdges = { 0, 500, 1250, 3125, 7812.5 };

    private readonly int _sampleRate;
    private readonly int _fftSize;
    private readonly int _hopLength;
    private readonly int _windowFrames;
    private readonly double _minTempo;
    private readonly double _maxTempo;
    private readonly int _tempos;
    private readonly Tensor<T> _spectrumWindow;
    // Per band the share of each bin, [bins, bands].
    private readonly Tensor<T> _bands;
    // The windowed cosines of all tempos and then their negated sines, [2 * tempos, 1, frames].
    private readonly Tensor<T> _waves;

    // The logarithm of the compression, [1], and the bands' weights, [bands, 1].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _logCompression;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _bandWeights;

    /// <summary>Initializes the layer.</summary>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="fftSize">Samples of a spectrogram frame.</param>
    /// <param name="hopLength">Samples between frames.</param>
    /// <param name="windowFrames">Frames over which a tempo is measured.</param>
    /// <param name="minTempo">The slowest tempo in beats per minute.</param>
    /// <param name="maxTempo">Where the tempos end.</param>
    /// <param name="tempos">Tempos.</param>
    public PulseTempogramLayer([LayerState] int sampleRate, [LayerState] int fftSize, [LayerState] int hopLength, [LayerState] int windowFrames,
        [LayerState] double minTempo, [LayerState] double maxTempo, [LayerState] int tempos)
        : base(new[] { -1 }, new[] { tempos })
    {
        if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate));
        if (fftSize < 2 || fftSize % 2 != 0) throw new ArgumentOutOfRangeException(nameof(fftSize), fftSize, "The FFT size must be even.");
        if (hopLength <= 0) throw new ArgumentOutOfRangeException(nameof(hopLength));
        if (windowFrames < 2 || windowFrames % 2 != 0) throw new ArgumentOutOfRangeException(nameof(windowFrames), windowFrames, "The tempo window needs an even number of frames.");
        if (!(minTempo > 0)) throw new ArgumentOutOfRangeException(nameof(minTempo));
        if (!(maxTempo > minTempo)) throw new ArgumentOutOfRangeException(nameof(maxTempo));
        if (tempos <= 0) throw new ArgumentOutOfRangeException(nameof(tempos));
        _sampleRate = sampleRate;
        _fftSize = fftSize;
        _hopLength = hopLength;
        _windowFrames = windowFrames;
        _minTempo = minTempo;
        _maxTempo = maxTempo;
        _tempos = tempos;
        _spectrumWindow = Engine.TensorHannWindow<T>(fftSize, periodic: true);

        int bins = (fftSize / 2) + 1, bands = BandEdges.Length;
        var band = Enumerable.Range(0, bins).Select(k => Array.FindLastIndex(BandEdges, edge => (double)k * sampleRate / fftSize >= edge)).ToArray();
        var shares = new double[bins * bands];
        for (int k = 0; k < bins; k++) shares[(k * bands) + band[k]] = 1.0 / band.Count(b => b == band[k]);
        _bands = new Tensor<double>(shares, new[] { bins, bands }).Cast<T>();

        double sum = Enumerable.Range(0, windowFrames).Sum(Window);
        var waves = new double[2 * tempos * windowFrames];
        for (int tempo = 0; tempo < tempos; tempo++)
        {
            for (int m = 0; m < windowFrames; m++)
            {
                double angle = Turn(tempo) * (m - (windowFrames / 2)), weight = Window(m) / sum;
                waves[(tempo * windowFrames) + m] = weight * Math.Cos(angle);
                waves[((tempos + tempo) * windowFrames) + m] = -weight * Math.Sin(angle);
            }
        }

        _waves = new Tensor<double>(waves, new[] { 2 * tempos, 1, windowFrames }).Cast<T>();
        _logCompression = new Tensor<double>(new[] { Math.Log(Compression) }, new[] { 1 }).Cast<T>();
        _bandWeights = new Tensor<double>(Enumerable.Repeat(1.0, bands).ToArray(), new[] { bands, 1 }).Cast<T>();
        RegisterTrainableParameter(_logCompression, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bandWeights, PersistentTensorRole.Weights);
    }

    private double Window(int m) => 0.5 - (0.5 * Math.Cos(2 * Math.PI * m / _windowFrames));

    // Radians per frame.
    private double Turn(int tempo) => 2 * Math.PI * Tempo(tempo) / 60 * _hopLength / _sampleRate;

    /// <summary>Beats per minute of a tempo's place in the output.</summary>
    internal double Tempo(int index) => _minTempo + ((_maxTempo - _minTempo) * index / _tempos);

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 2 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Fixed(_tempos)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var waves = Waves(Novelty(input));
        int batch = waves.Shape[0], frames = waves.Shape[2];
        Tensor<T> Square(int first) => Engine.TensorSquare(Engine.TensorSlice(waves, new[] { 0, first, 0 }, new[] { batch, _tempos, frames }));
        var strength = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorAdd(Square(0), Square(_tempos)), NumOps.FromDouble(Floor)));
        return Engine.ReduceMean(strength, new[] { 2 }, keepDims: false);
    }

    /// <summary>How suddenly the sound gets louder in every frame, <c>[B, frames]</c>.</summary>
    internal Tensor<T> Novelty(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] <= _fftSize / 2)
            throw new ArgumentException($"Expected [batch, samples] with more than {_fftSize / 2} samples, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        Engine.STFT(input, _fftSize, _hopLength, _spectrumWindow, true, out var magnitude, out _);
        int batch = magnitude.Shape[0], bins = magnitude.Shape[1], frames = magnitude.Shape[2];
        var largest = Engine.TensorClampMin(Engine.ReduceMax(magnitude, new[] { 1, 2 }, keepDims: true), NumOps.FromDouble(Floor));
        magnitude = Engine.TensorDivide(magnitude, Engine.TensorBroadcastTo(largest, magnitude._shape));
        var compression = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorExp(_logCompression), new[] { 1, 1, 1 }), magnitude._shape);
        var level = Engine.TensorLog(Engine.TensorAddScalar(Engine.TensorMultiply(magnitude, compression), NumOps.One));
        if (frames < 2) return new Tensor<T>(new[] { batch, frames });

        var rises = Engine.ReLU(Engine.TensorSubtract(
            Engine.TensorSlice(level, new[] { 0, 0, 1 }, new[] { batch, bins, frames - 1 }), Engine.TensorSlice(level, new[] { 0, 0, 0 }, new[] { batch, bins, frames - 1 })));
        var weights = Engine.Reshape(Engine.TensorMatMul(_bands, _bandWeights), new[] { 1, bins, 1 });
        var curve = Engine.ReduceSum(Engine.TensorMultiply(rises, Engine.TensorBroadcastTo(weights, rises._shape)), new[] { 1 }, keepDims: true);
        curve = Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { batch, 1, 1 }), curve }, 2);
        const int width = (2 * Neighbors) + 1;
        var average = Engine.Conv1D(curve, new Tensor<double>(Enumerable.Repeat(1.0 / width, width).ToArray(), new[] { 1, 1, width }).Cast<T>(), 1, Neighbors);
        return Engine.Reshape(Engine.ReLU(Engine.TensorSubtract(curve, average)), new[] { batch, frames });
    }

    // The real parts at all tempos and then the imaginary parts, [B, 2 * tempos, frames].
    private Tensor<T> Waves(Tensor<T> novelty)
    {
        int batch = novelty.Shape[0], frames = novelty.Shape[1];
        var waves = Engine.Conv1D(Engine.Reshape(novelty, new[] { batch, 1, frames }), _waves, 1, _windowFrames / 2);
        return Engine.TensorSlice(waves, new[] { 0, 0, 0 }, new[] { batch, 2 * _tempos, frames });
    }

    /// <summary>
    /// The predominant local pulse (Grosche and Müller 2011, Sec. IV) of a novelty curve <c>[1, frames]</c>: around every frame the pulse that
    /// fits best, all of them added up. Its peaks are the beats.
    /// </summary>
    internal double[] Pulse(Tensor<T> novelty)
    {
        int frames = novelty.Shape[1], half = _windowFrames / 2;
        var waves = ConversionsHelper.ToDoubles<T>(Waves(novelty).ToArray());
        var pulse = new double[frames];
        for (int frame = 0; frame < frames; frame++)
        {
            int best = 0;
            double most = 0;
            for (int tempo = 0; tempo < _tempos; tempo++)
            {
                double re = waves[(tempo * frames) + frame], im = waves[((_tempos + tempo) * frames) + frame], strength = (re * re) + (im * im);
                if (strength > most) (best, most) = (tempo, strength);
            }

            if (most < 1e-18) continue;
            double phase = Math.Atan2(waves[((_tempos + best) * frames) + frame], waves[(best * frames) + frame]), turn = Turn(best);
            for (int m = Math.Max(0, half - frame); m < _windowFrames && frame + m - half < frames; m++)
                pulse[frame + m - half] += Window(m) * Math.Cos((turn * (m - half)) + phase);
        }

        for (int frame = 0; frame < frames; frame++) pulse[frame] = Math.Max(0, pulse[frame]);
        return pulse;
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
        metadata["SampleRate"] = _sampleRate.ToString(culture);
        metadata["FftSize"] = _fftSize.ToString(culture);
        metadata["HopLength"] = _hopLength.ToString(culture);
        metadata["WindowFrames"] = _windowFrames.ToString(culture);
        metadata["MinTempo"] = _minTempo.ToString("R", culture);
        metadata["MaxTempo"] = _maxTempo.ToString("R", culture);
        metadata["Tempos"] = _tempos.ToString(culture);
        return metadata;
    }
}
