using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Neural Tempogram model for tempo estimation over time.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Fourier tempogram and the predominant local pulse of Grosche and Müller (2011). A novelty curve marks where the spectrum suddenly
/// gets louder. Its windowed Fourier transform says how strong every tempo is, and the pulses that fit best locally, added up,
/// peak at the beats. It works without training; <c>Train</c> fits how much each frequency band counts and how strongly the spectrum is
/// compressed.
/// </para>
/// <para>
/// <b>For Beginners:</b> A tempogram shows how fast music is. The model listens for the moments where a new note or drum hit
/// starts, and finds the regular pulse that lines up with them best.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 220500, outputSize: 300);
/// var model = new Tempogram&lt;float&gt;(arch);
/// var result = model.Track(audioTensor);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.SignalProcessing)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Extracting Predominant Local Pulse Information From Music Recordings", "https://doi.org/10.1109/TASL.2010.2096216", Year = 2011, Authors = "Peter Grosche, Meinard Müller")]
public partial class Tempogram<T> : AudioNeuralNetworkBase<T>, IBeatTracker<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// One strength per tempo.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.NumTempoBins;

    #region Fields

    private readonly TempogramOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IBeatTracker Properties

    /// <inheritdoc />
    public double MinBPM => _options.MinBPM;

    /// <inheritdoc />
    public double MaxBPM => _options.MaxBPM;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Tempogram model in ONNX inference mode.
    /// </summary>
    public Tempogram(NeuralNetworkArchitecture<T> architecture, string modelPath, TempogramOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new TempogramOptions();
        Options = _options;

        // Onset detection needs a SPECTRAL front-end. SampleRate, FftSize and HopLength were all
        // declared in the options and then never used for preprocessing: PreprocessAudio returned the
        // raw waveform, so the onset network read sample amplitudes instead of the time-frequency
        // picture that makes an onset visible. Nothing crashed, because the dense stack resolves its
        // input width lazily -- it simply learned from the wrong representation.
        MelSpec = new AiDotNet.Diffusion.Audio.MelSpectrogram<T>(
            sampleRate: _options.SampleRate,
            nFft: _options.FftSize,
            hopLength: _options.HopLength);
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a Tempogram model in native training mode.
    /// </summary>
    public Tempogram(NeuralNetworkArchitecture<T> architecture, TempogramOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new TempogramOptions();
        Options = _options;

        // Onset detection needs a SPECTRAL front-end. SampleRate, FftSize and HopLength were all
        // declared in the options and then never used for preprocessing: PreprocessAudio returned the
        // raw waveform, so the onset network read sample amplitudes instead of the time-frequency
        // picture that makes an onset visible. Nothing crashed, because the dense stack resolves its
        // input width lazily -- it simply learned from the wrong representation.
        MelSpec = new AiDotNet.Diffusion.Audio.MelSpectrogram<T>(
            sampleRate: _options.SampleRate,
            nFft: _options.FftSize,
            hopLength: _options.HopLength);
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<Tempogram<T>> CreateAsync(TempogramOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new TempogramOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("tempogram", "tempogram.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.FftSize, outputSize: options.NumTempoBins);
        return new Tempogram<T>(arch, mp, options);
    }

    #endregion

    #region IBeatTracker

    /// <inheritdoc />
    public BeatTrackingResult<T> Track(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Network is { } network ? Beats(network, audio) : ExtractTempoAndBeats(audio);
    }

    private PulseTempogramLayer<T>? Network => Layers.Count > 0 ? Layers[0] as PulseTempogramLayer<T> : null;

    // [1, samples]: the mean of the channels of [channels, samples].
    private Tensor<T> Recording(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Rank == 2 && audio.Shape[0] > 1) audio = Engine.ReduceMean(audio, new[] { 0 }, keepDims: false);
        return new Tensor<T>(audio.ToArray(), new[] { 1, audio.Length });
    }

    private BeatTrackingResult<T> Beats(PulseTempogramLayer<T> network, Tensor<T> audio)
    {
        using var noGrad = new NoGradScope<T>();
        var recording = Recording(audio);
        var novelty = network.Novelty(recording);
        var strengths = ConversionsHelper.ToDoubles<T>(Predict(recording).ToArray());
        double most = strengths.Max(), tempo = network.Tempo(Array.IndexOf(strengths, most));
        var pulse = network.Pulse(novelty);
        double highest = pulse.Max();
        // No rise anywhere: nothing to measure a tempo by.
        if (!(highest > 0)) return new BeatTrackingResult<T> { Tempo = NumOps.Zero, TempoConfidence = NumOps.Zero };

        var times = new List<double>();
        var confidences = new List<double>();
        for (int f = 1; f < pulse.Length - 1; f++)
        {
            if (!(pulse[f] > pulse[f - 1] && pulse[f] >= pulse[f + 1])) continue;
            times.Add((double)f * _options.HopLength / _options.SampleRate);
            confidences.Add(pulse[f] / highest);
        }

        return new BeatTrackingResult<T>
        {
            Tempo = NumOps.FromDouble(tempo),
            // How far the tempo stands out from the average one.
            TempoConfidence = NumOps.FromDouble(1 - (strengths.Average() / most)),
            BeatTimes = times,
            BeatConfidences = new Tensor<double>(confidences.ToArray(), new[] { confidences.Count }).Cast<T>().ToArray().ToList(),
            BeatInterval = 60.0 / tempo
        };
    }

    /// <inheritdoc />
    public Task<BeatTrackingResult<T>> TrackAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Track(audio), cancellationToken);
    }

    /// <inheritdoc />
    public T EstimateTempo(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var output = Scores(audio);

        // Find peak in tempogram bins: the first strict maximum above -inf (NaN never wins), else bin 0
        int bestBin = 0;
        int numBins = Math.Min(_options.NumTempoBins, output.Length);
        if (numBins > 0)
        {
            var candidates = Engine.Concat(new[]
            {
                Tensor<T>.CreateDefault([1], AudioEngineOps.NegativeInfinityOrMin<T>()),
                AudioEngineOps.FitLength(Engine, output, numBins)
            }, 0);
            bestBin = Math.Max(0, AudioEngineOps.FirstArgMaxSequential(Engine, candidates) - 1);
        }

        double bpm = BinToBPM(bestBin);
        return NumOps.FromDouble(bpm);
    }

    /// <inheritdoc />
    public IReadOnlyList<TempoHypothesis<T>> GetTempoHypotheses(Tensor<T> audio, int numHypotheses = 5)
    {
        ThrowIfDisposed();
        var output = Scores(audio);

        // Find top peaks: interior bins at least as high as both neighbours
        int numBins = Math.Min(_options.NumTempoBins, output.Length);
        var hypotheses = new List<TempoHypothesis<T>>();
        if (numBins < 3)
            return hypotheses;

        var bins = AudioEngineOps.FitLength(Engine, output, numBins);
        var center = Engine.TensorSlice(bins, [1], [numBins - 2]);
        var isPeak = Engine.TensorMultiply(
            Engine.TensorGreaterEqual(center, Engine.TensorSlice(bins, [0], [numBins - 2])),
            Engine.TensorGreaterEqual(center, Engine.TensorSlice(bins, [2], [numBins - 2])));
        int[] candidates = Engine.TensorNonzero(isPeak).ToArray();
        if (candidates.Length == 0)
            return hypotheses;
        // Peaks by descending value (stable: the lower bin first on ties)
        var peakValues = Engine.TensorIndexSelect(center, new Tensor<int>(candidates, [candidates.Length]), 0);
        int[] order = AudioEngineOps.StableDescendingOrder(Engine, peakValues);

        int count = Math.Min(numHypotheses, order.Length);
        if (count <= 0)
            return hypotheses;

        // Tempo (BinToBPM) and confidence (value / top value when the top value is positive) of the chosen peaks
        var chosen = new int[count];
        for (int i = 0; i < count; i++) chosen[i] = candidates[order[i]] + 1;
        var chosenBins = new Tensor<int>(chosen, [count]);
        var values = Engine.TensorIndexSelect(bins, chosenBins, 0);
        T[] tempos = Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(
                Engine.TensorDivideScalar(chosenBins.Cast<T>(), NumOps.FromDouble(_options.NumTempoBins)),
                NumOps.FromDouble(_options.MaxBPM - _options.MinBPM)),
            NumOps.FromDouble(_options.MinBPM)).ToArray();
        T maxVal = AudioEngineOps.Head(Engine, values, 1)[0];
        T[] confidences = NumOps.GreaterThan(maxVal, NumOps.Zero)
            ? Engine.TensorDivideScalar(values, maxVal).ToArray()
            : new T[count];

        for (int i = 0; i < count; i++)
        {
            var relation = i == 0 ? TempoRelation.Primary : TempoRelation.Alternative;
            hypotheses.Add(new TempoHypothesis<T> { Tempo = tempos[i], Confidence = confidences[i], Relation = relation });
        }

        return hypotheses;
    }

    /// <inheritdoc />
    public DownbeatResult<T> DetectDownbeats(Tensor<T> audio, BeatTrackingResult<T>? beatTrackingResult = null)
    {
        ThrowIfDisposed();
        var result = beatTrackingResult ?? Track(audio);
        var downbeats = new List<double>();
        // Bars of four; they start at the beats with the strongest onsets.
        int first = 0;
        if (Network is not null && result.BeatTimes.Count > 4)
        {
            var onsets = ConversionsHelper.ToDoubles<T>(ComputeOnsetStrength(audio).ToArray());
            double Onset(double time)
            {
                int frame = (int)Math.Round(time * _options.SampleRate / _options.HopLength);
                return Enumerable.Range(frame - 3, 7).Where(f => f >= 0 && f < onsets.Length).Select(f => onsets[f]).DefaultIfEmpty(0).Max();
            }

            first = Enumerable.Range(0, 4).OrderByDescending(start => result.BeatTimes.Where((_, i) => i % 4 == start).Average(Onset)).First();
        }

        for (int i = first; i < result.BeatTimes.Count; i += 4)
            downbeats.Add(result.BeatTimes[i]);

        return new DownbeatResult<T>
        {
            DownbeatTimes = downbeats,
            TimeSignature = new TimeSignature(4, 4),
            MeasureStarts = downbeats
        };
    }

    private Tensor<T> Scores(Tensor<T> audio)
    {
        if (Network is not null) return Engine.Reshape(Predict(Recording(audio)), new[] { _options.NumTempoBins });
        // Layers of the caller's own and a loaded graph read mel bands.
        var features = PreprocessAudio(audio);
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
    }

    /// <inheritdoc />
    public Tensor<T> ComputeOnsetStrength(Tensor<T> audio)
    {
        ThrowIfDisposed();
        if (Network is { } network)
        {
            using var noGrad = new NoGradScope<T>();
            var novelty = network.Novelty(Recording(audio));
            return Engine.Reshape(novelty, new[] { novelty.Length });
        }

        var output = Scores(audio);

        // Sigmoid activation (a fresh tensor)
        return AudioEngineOps.SigmoidSegment(Engine, output, 0, output.Length);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateTempogramLayers(
            _options.SampleRate, _options.FftSize, _options.HopLength, _options.TempoWindowFrames, _options.MinBPM, _options.MaxBPM, _options.NumTempoBins));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        var c = input; foreach (var l in Layers) c = l.Forward(c); return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "Tempogram-Native" : "Tempogram-ONNX",
            Description = "Fourier tempogram and predominant local pulse (Grosche and Müller, 2011)",
            Complexity = 1
        };
        m.AdditionalInfo["MinBPM"] = _options.MinBPM.ToString("F0");
        m.AdditionalInfo["MaxBPM"] = _options.MaxBPM.ToString("F0");
        m.AdditionalInfo["NumTempoBins"] = _options.NumTempoBins.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private double BinToBPM(int bin)
    {
        double ratio = (double)bin / _options.NumTempoBins;
        return _options.MinBPM + ratio * (_options.MaxBPM - _options.MinBPM);
    }

    private BeatTrackingResult<T> ExtractTempoAndBeats(Tensor<T> audio)
    {
        double tempo = NumOps.ToDouble(EstimateTempo(audio));
        if (tempo <= 0) tempo = 120.0; // fallback

        double beatInterval = 60.0 / tempo;
        double duration = (double)audio.Length / _options.SampleRate;
        var beatTimes = new List<double>();
        var beatConfidences = new List<T>();
        T beatConfidence = NumOps.FromDouble(0.7);

        for (double t = 0; t < duration; t += beatInterval)
        {
            beatTimes.Add(t);
            beatConfidences.Add(beatConfidence);
        }

        return new BeatTrackingResult<T>
        {
            Tempo = NumOps.FromDouble(tempo),
            TempoConfidence = NumOps.FromDouble(0.7),
            BeatTimes = beatTimes,
            BeatConfidences = beatConfidences,
            BeatInterval = beatInterval
        };
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(Tempogram<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
