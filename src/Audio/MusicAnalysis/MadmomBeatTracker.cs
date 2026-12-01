using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Madmom-style neural beat tracker using bidirectional RNNs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Madmom beat tracking system (Bock et al., 2016) uses a recurrent neural network to detect
/// beat positions and downbeat positions in audio. It combines spectrogram features with bidirectional
/// RNNs and a dynamic Bayesian network for beat tracking, achieving state-of-the-art results on
/// multiple beat tracking benchmarks.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model listens to music and finds exactly where each beat falls,
/// like a musician tapping their foot in time. It can tell you the tempo (beats per minute) and
/// mark every beat position, which is essential for music synchronization, DJ software, and
/// automatic remixing.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 81, outputSize: 1);
/// var model = new MadmomBeatTracker&lt;float&gt;(arch, "madmom_beat.onnx");
/// var result = model.Track(audioTensor);
/// // Result is available in the returned value
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.SignalProcessing)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Joint Beat and Downbeat Tracking with Recurrent Neural Networks", "https://doi.org/10.5281/zenodo.1160264", Year = 2016, Authors = "Sebastian Böck, Florian Krebs, Gerhard Widmer")]
public partial class MadmomBeatTracker<T> : AudioNeuralNetworkBase<T>, IBeatTracker<T>
{
    #region Fields

    private readonly MadmomBeatTrackerOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IBeatTracker Properties

    /// <inheritdoc />
    public double MinBPM => 30;

    /// <inheritdoc />
    public double MaxBPM => 300;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Madmom Beat Tracker in ONNX inference mode.
    /// </summary>
    public MadmomBeatTracker(NeuralNetworkArchitecture<T> architecture, string modelPath, MadmomBeatTrackerOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new MadmomBeatTrackerOptions();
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
    /// Creates a Madmom Beat Tracker in native training mode.
    /// </summary>
    public MadmomBeatTracker(NeuralNetworkArchitecture<T> architecture, MadmomBeatTrackerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new MadmomBeatTrackerOptions();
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
        // Honor the model's configured LearningRate and clip gradients. The bare AdamWOptimizer(this) dropped
        // both: it ran at Adam's own 1e-3 default, which blew the beat-activation regressor into a high-loss
        // region on the very first step (LossStrictlyDecreasesOnMemorizationTask: step 1 = 1.59, step 2 = 24.45).
        // Fully user-overridable via the optimizer parameter and MadmomBeatTrackerOptions.LearningRate. (#1789)
        _optimizerIsDefault = optimizer is null;
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    /// <summary>
    /// Routes tape training through the configured optimizer on the paths that do NOT pass one explicitly.
    /// </summary>
    /// <remarks>
    /// The previous wording here said the field "was stored but never used" without this override. That is
    /// not true and was worth correcting rather than leaving: <c>Train</c> passes <c>_optimizer</c> to
    /// <c>TrainWithTape</c> directly. This override covers the other direction -- anything reaching the base
    /// trainer without an explicit optimizer argument, which would otherwise fall back to the base Adam 1e-3
    /// default and quietly undo the rate this model needs. (#1789)
    /// </remarks>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _optimizer ?? base.GetOrCreateBaseOptimizer();

    internal static async Task<MadmomBeatTracker<T>> CreateAsync(MadmomBeatTrackerOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new MadmomBeatTrackerOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("madmom_beat", "madmom_beat_tracker.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumBands, outputSize: 1);
        return new MadmomBeatTracker<T>(arch, mp, options);
    }

    #endregion

    #region IBeatTracker

    /// <inheritdoc />
    public BeatTrackingResult<T> Track(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var onsetStrength = ComputeOnsetStrength(audio);
        return ExtractBeatsFromActivation(onsetStrength, audio.Length);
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
        var result = Track(audio);
        return result.Tempo;
    }

    /// <inheritdoc />
    public IReadOnlyList<TempoHypothesis<T>> GetTempoHypotheses(Tensor<T> audio, int numHypotheses = 5)
    {
        ThrowIfDisposed();
        var result = Track(audio);
        double primaryBpm = NumOps.ToDouble(result.Tempo);
        var hypotheses = new List<TempoHypothesis<T>>
        {
            new() { Tempo = result.Tempo, Confidence = result.TempoConfidence, Relation = TempoRelation.Primary }
        };

        if (numHypotheses >= 2 && primaryBpm * 2 <= MaxBPM)
            hypotheses.Add(new TempoHypothesis<T> { Tempo = NumOps.FromDouble(primaryBpm * 2), Confidence = NumOps.FromDouble(0.3), Relation = TempoRelation.DoubleTime });
        if (numHypotheses >= 3 && primaryBpm / 2 >= MinBPM)
            hypotheses.Add(new TempoHypothesis<T> { Tempo = NumOps.FromDouble(primaryBpm / 2), Confidence = NumOps.FromDouble(0.3), Relation = TempoRelation.HalfTime });

        return hypotheses;
    }

    /// <inheritdoc />
    public DownbeatResult<T> DetectDownbeats(Tensor<T> audio, BeatTrackingResult<T>? beatTrackingResult = null)
    {
        ThrowIfDisposed();
        var result = beatTrackingResult ?? Track(audio);
        var downbeats = new List<double>();
        for (int i = 0; i < result.BeatTimes.Count; i += 4)
            downbeats.Add(result.BeatTimes[i]);

        return new DownbeatResult<T>
        {
            DownbeatTimes = downbeats,
            TimeSignature = new TimeSignature(4, 4),
            MeasureStarts = downbeats
        };
    }

    /// <inheritdoc />
    public Tensor<T> ComputeOnsetStrength(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        Tensor<T> output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);

        // Apply sigmoid to get beat activation (a fresh tensor)
        return AudioEngineOps.SigmoidSegment(Engine, output, 0, output.Length);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultMadmomBeatTrackerLayers(
            numBands: _options.NumBands, rnnHiddenSize: _options.RnnHiddenSize,
            numRnnLayers: _options.NumRnnLayers, dropoutRate: _options.DropoutRate));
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
            Name = _useNativeMode ? "MadmomBeatTracker-Native" : "MadmomBeatTracker-ONNX",
            Description = "Madmom neural beat tracker (Bock et al., 2016)",
            Complexity = _options.NumRnnLayers
        };
        m.AdditionalInfo["RnnHiddenSize"] = _options.RnnHiddenSize.ToString();
        m.AdditionalInfo["PeakThreshold"] = _options.PeakThreshold.ToString("F2");
        return m;
    }

    /// <summary>Whether <c>_optimizer</c> is the one this class built rather than the caller's.</summary>
    private bool _optimizerIsDefault;

    /// <summary>
    /// Builds the default optimizer from the CURRENT options.
    /// </summary>
    /// <remarks>
    /// Factored out because it has to run twice: once at construction and again after deserialization.
    /// The constructor bakes LearningRate and MaxGradientNorm into the optimizer, so a checkpoint that
    /// restores different values leaves the optimizer still holding the constructor's -- the restored
    /// model then trains at a rate the saved configuration explicitly did not choose, and nothing
    /// reports the discrepancy because the options object reads correctly.
    /// </remarks>
    private AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                EnableGradientClipping = true,
                MaxGradientNorm = _options.MaxGradientNorm
            });





    #endregion

    #region Private Helpers

    private BeatTrackingResult<T> ExtractBeatsFromActivation(Tensor<T> activation, int audioLength)
    {
        double threshold = _options.PeakThreshold;
        double minInterval = _options.MinBeatInterval;
        double frameTime = (double)_options.HopLength / _options.SampleRate;
        var beatTimes = new List<double>();
        var beatConfidences = new List<T>();
        double lastBeat = double.NegativeInfinity;

        // Interior frames above the threshold that are at least as high as both neighbours
        int n = activation.Length;
        if (n >= 3)
        {
            var flat = AudioEngineOps.Flatten(Engine, activation);
            var center = Engine.TensorSlice(flat, [1], [n - 2]);
            var isPeak = Engine.TensorMultiply(
                Engine.TensorMultiply(
                    Engine.TensorGreaterThan(center, NumOps.FromDouble(threshold)),
                    Engine.TensorGreaterEqual(center, Engine.TensorSlice(flat, [0], [n - 2]))),
                Engine.TensorGreaterEqual(center, Engine.TensorSlice(flat, [2], [n - 2])));
            int[] candidates = Engine.TensorNonzero(isPeak).ToArray();
            T[] values = candidates.Length == 0
                ? new T[0]
                : Engine.TensorIndexSelect(center, new Tensor<int>(candidates, [candidates.Length]), 0).ToArray();

            for (int k = 0; k < candidates.Length; k++)
            {
                double time = (candidates[k] + 1) * frameTime;
                if ((time - lastBeat) >= minInterval)
                {
                    beatTimes.Add(time);
                    beatConfidences.Add(values[k]);
                    lastBeat = time;
                }
            }
        }

        double bpm = 0;
        if (beatTimes.Count >= 2)
        {
            double totalInterval = beatTimes[beatTimes.Count - 1] - beatTimes[0];
            bpm = (beatTimes.Count - 1) / totalInterval * 60.0;
        }

        return new BeatTrackingResult<T>
        {
            Tempo = NumOps.FromDouble(bpm),
            TempoConfidence = NumOps.FromDouble(beatTimes.Count > 0 ? 0.8 : 0.0),
            BeatTimes = beatTimes,
            BeatConfidences = beatConfidences,
            BeatInterval = bpm > 0 ? 60.0 / bpm : 0
        };
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MadmomBeatTracker<T>)); }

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
