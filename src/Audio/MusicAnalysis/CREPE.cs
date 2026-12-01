using AiDotNet.LearningRateSchedulers;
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
/// CREPE (Convolutional Representation for Pitch Estimation) neural pitch detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CREPE (Kim et al., 2018) is a deep convolutional network for monophonic pitch detection.
/// It operates directly on the audio waveform (1024 samples at 16 kHz) and outputs a
/// 360-dimensional vector representing pitch salience across 20-cent bins from C1 to B7.
/// CREPE outperforms traditional methods (YIN, pYIN) especially in noisy conditions.
/// </para>
/// <para>
/// <b>For Beginners:</b> CREPE listens to a single voice or instrument and tells you exactly
/// what note is being played. It's like a very accurate guitar tuner powered by AI. It takes
/// small chunks of audio and outputs which pitch (frequency) is most likely present.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1024, outputSize: 360);
/// var model = new CREPE&lt;float&gt;(arch, "crepe_full.onnx");
/// var (hasPitch, pitch) = model.DetectPitch(audioFrame);
/// // Result is available in the returned value
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("CREPE: A Convolutional Representation for Pitch Estimation", "https://arxiv.org/abs/1802.06182", Year = 2018, Authors = "Jong Wook Kim, Justin Salamon, Peter Li, Juan Pablo Bello")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.0002,
                Source = "Kim et al. 2018: Adam with a learning rate of 0.0002.")]
public partial class CREPE<T> : AudioNeuralNetworkBase<T>, IPitchDetector<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Traced from output construction: PredictCore folds over Layers, and the last layer
    /// CreateDefaultCREPELayers emits is the pitch-bin head <c>DenseLayer&lt;T&gt;(numBins)</c>, wired
    /// from <c>_options.NumBins</c> (360 - CREPE's 20-cent-spaced pitch bins). Not FrameSize (1024),
    /// which is the input width the conv stack starts from.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.NumBins;

    #region Fields

    private readonly CREPEOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IPitchDetector Properties

    /// <inheritdoc />
    public double MinPitch { get; set; }

    /// <inheritdoc />
    public double MaxPitch { get; set; }

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a CREPE model in ONNX inference mode.
    /// </summary>
    public CREPE(NeuralNetworkArchitecture<T> architecture, string modelPath, CREPEOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new CREPEOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        MinPitch = _options.MinFrequency;
        MaxPitch = _options.MaxFrequency;
        InitializeLayers();
    }

    /// <summary>
    /// Creates a CREPE model in native training mode.
    /// </summary>
    public CREPE(NeuralNetworkArchitecture<T> architecture, CREPEOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new CREPEOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        base.SampleRate = _options.SampleRate;
        MinPitch = _options.MinFrequency;
        MaxPitch = _options.MaxFrequency;
        InitializeLayers();
    }

    internal static async Task<CREPE<T>> CreateAsync(CREPEOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new CREPEOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("crepe", $"crepe_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.FrameSize, outputSize: options.NumBins);
        return new CREPE<T>(arch, mp, options);
    }

    #endregion

    #region IPitchDetector

    /// <inheritdoc />
    public (bool HasPitch, T Pitch) DetectPitch(Tensor<T> audioFrame)
    {
        ThrowIfDisposed();
        var result = DetectPitchWithConfidence(audioFrame);
        if (result is null) return (false, NumOps.Zero);
        return (true, result.Value.Pitch);
    }

    /// <inheritdoc />
    public (T Pitch, T Confidence)? DetectPitchWithConfidence(Tensor<T> audioFrame)
    {
        ThrowIfDisposed();
        Tensor<T> logits = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audioFrame) : Predict(audioFrame);

        // Find the bin with maximum activation; confidence via softmax normalization
        var (bestBin, confidenceT) = AudioEngineOps.PeakBinWithSoftmaxConfidence(Engine, logits, _options.NumBins);
        double confidence = NumOps.ToDouble(confidenceT);

        if (confidence < _options.VoicingThreshold) return null;

        // Convert bin to frequency using weighted average around peak
        double pitchHz = BinToFrequency(bestBin, logits);

        if (pitchHz < MinPitch || pitchHz > MaxPitch) return null;

        return (NumOps.FromDouble(pitchHz), confidenceT);
    }

    /// <inheritdoc />
    public T[] ExtractPitchContour(Tensor<T> audio, int hopSizeMs = 10)
    {
        ThrowIfDisposed();
        var detailed = ExtractDetailedPitchContour(audio, hopSizeMs);
        var result = new T[detailed.Count];
        for (int i = 0; i < detailed.Count; i++)
            result[i] = detailed[i].IsVoiced ? detailed[i].Pitch : NumOps.Zero;
        return result;
    }

    /// <inheritdoc />
    public IReadOnlyList<PitchFrame<T>> ExtractDetailedPitchContour(Tensor<T> audio, int hopSizeMs = 10)
    {
        ThrowIfDisposed();
        var results = new List<PitchFrame<T>>();
        int hopSamples = _options.SampleRate * hopSizeMs / 1000;

        var samples = AudioEngineOps.Flatten(Engine, audio);
        T zero = NumOps.Zero;
        for (int start = 0; start + _options.FrameSize <= audio.Length; start += hopSamples)
        {
            var frame = Engine.TensorSlice(samples, [start], [_options.FrameSize]);

            var detection = DetectPitchWithConfidence(frame);
            double time = start / (double)_options.SampleRate;

            if (detection is not null)
            {
                results.Add(new PitchFrame<T>
                {
                    Time = time,
                    Pitch = detection.Value.Pitch,
                    Confidence = detection.Value.Confidence,
                    IsVoiced = true
                });
            }
            else
            {
                results.Add(new PitchFrame<T>
                {
                    Time = time,
                    Pitch = zero,
                    Confidence = zero,
                    IsVoiced = false
                });
            }
        }
        return results;
    }

    /// <inheritdoc />
    public double PitchToMidi(T pitchHz)
    {
        double hz = NumOps.ToDouble(pitchHz);
        if (hz <= 0) return 0;
        return 69.0 + 12.0 * (Math.Log(hz / 440.0) / Math.Log(2.0));
    }

    /// <inheritdoc />
    public T MidiToPitch(double midiNote)
    {
        return NumOps.FromDouble(440.0 * Math.Pow(2.0, (midiNote - 69.0) / 12.0));
    }

    /// <inheritdoc />
    public string PitchToNoteName(T pitchHz)
    {
        double midi = PitchToMidi(pitchHz);
        if (midi <= 0) return "N/A";
        int roundedMidi = (int)Math.Round(midi);
        string[] names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
        int octave = (roundedMidi / 12) - 1;
        int noteIndex = roundedMidi % 12;
        return $"{names[noteIndex]}{octave}";
    }

    /// <inheritdoc />
    public double GetCentsDeviation(T pitchHz)
    {
        double midi = PitchToMidi(pitchHz);
        double nearestMidi = Math.Round(midi);
        return (midi - nearestMidi) * 100.0;
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultCREPELayers(
            frameSize: _options.FrameSize, capacityMultiplier: _options.CapacityMultiplier,
            numBins: _options.NumBins, dropoutRate: _options.DropoutRate));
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
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        // CREPE operates on raw waveform, no mel spectrogram needed
        return rawAudio;
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "CREPE-Native" : "CREPE-ONNX",
            Description = $"CREPE {_options.Variant} pitch detection (Kim et al., 2018)",
            Complexity = 6
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["NumBins"] = _options.NumBins.ToString();
        m.AdditionalInfo["CapacityMultiplier"] = _options.CapacityMultiplier.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private double BinToFrequency(int bin, Tensor<T> logits)
    {
        // Weighted average around the peak for sub-bin accuracy: weights exp(logit - max) over bins
        // bin-4 .. bin+4 (clipped to the bin range)
        double centsBin = bin * _options.CentsPerBin;
        int windowSize = 4;
        int first = Math.Max(0, bin - windowSize);
        int last = Math.Min(_options.NumBins - 1, bin + windowSize);

        double cents = centsBin;
        if (last >= first)
        {
            int count = last - first + 1;
            if (first + count > logits.Length)
                throw new ArgumentOutOfRangeException("flatIndex", "The logits do not cover the frequency window.");
            // Shift by the window's largest logit before exp: the weighted average is unchanged, but
            // large logits no longer overflow to inf / inf = NaN and very negative ones do not all
            // underflow to zero.
            var window = Engine.TensorSlice(AudioEngineOps.Flatten(Engine, logits), [first], [count]);
            var weights = Engine.TensorExp(Engine.TensorSubtractScalar(window, Engine.TensorMaxValue(window)));
            var binCents = Engine.TensorMultiplyScalar(Engine.TensorArange<T>(first, first + count, 1), NumOps.FromDouble(_options.CentsPerBin));
            double weightedSum = NumOps.ToDouble(Engine.TensorSum(Engine.TensorMultiply(weights, binCents)));
            double weightTotal = NumOps.ToDouble(Engine.TensorSum(weights));
            cents = weightTotal > 0 ? weightedSum / weightTotal : centsBin;
        }

        // C1 = MIDI 24 = 32.70 Hz, cents are relative to C1
        return _options.MinFrequency * Math.Pow(2.0, cents / 1200.0);
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(CREPE<T>)); }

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
