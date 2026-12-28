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
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IPitchDetector Properties

    /// <inheritdoc />
    public double MinPitch { get; set; }

    /// <inheritdoc />
    public double MaxPitch { get => _options.MaxFrequency; set => _options.MaxFrequency = value; }

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a CREPE model in ONNX inference mode.
    /// </summary>
    public CREPE(NeuralNetworkArchitecture<T> architecture, string modelPath, CREPEOptions? options = null)
        : base(architecture, new BinaryCrossEntropyLoss<T>())
    {
        _options = options ?? new CREPEOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        MinPitch = _options.MinFrequency;
        InitializeLayers();
    }

    /// <summary>
    /// Creates a CREPE model in native training mode.
    /// </summary>
    public CREPE(NeuralNetworkArchitecture<T> architecture, CREPEOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new BinaryCrossEntropyLoss<T>())
    {
        _options = options ?? new CREPEOptions();
        Options = _options;
        _useNativeMode = true;
        // Kim et al. 2018 §2.2: Adam, at the rate in the options (2e-4).
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        MinPitch = _options.MinFrequency;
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
        var activation = Activations(Engine.Reshape(audioFrame, new[] { 1, audioFrame.Length }));
        var saliences = activation.Cast<double>().ToArray();
        return Decode(saliences, PeakBin(saliences));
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
        int hop = Math.Max(1, _options.SampleRate * hopSizeMs / 1000), size = _options.FrameSize;
        if (audio.Length == 0) return results;

        // Frames are centered on their times, so the signal gets half a frame of silence at each end.
        var padded = Engine.TensorConstantPad(AudioEngineOps.Flatten(Engine, audio), new[] { size / 2, size / 2 }, NumOps.Zero);
        int count = 1 + (padded.Length - size) / hop;
        void Add(double[] saliences, int bin)
        {
            var detection = Decode(saliences, bin);
            results.Add(new PitchFrame<T>
            {
                Time = results.Count * hop / (double)_options.SampleRate,
                Pitch = detection is null ? NumOps.Zero : detection.Value.Pitch,
                Confidence = detection is null ? NumOps.Zero : detection.Value.Confidence,
                IsVoiced = detection is not null
            });
        }

        // Only a path through all frames needs all of them at once.
        var bins = new List<int>();
        var kept = new List<double[]>();
        const int BatchSize = 32;
        for (int start = 0; start < count; start += BatchSize)
        {
            int rows = Math.Min(BatchSize, count - start);
            var activation = Activations(Engine.TensorConcatenate(Enumerable.Range(start, rows).Select(f => Engine.Reshape(
                Engine.TensorSlice(padded, new[] { f * hop }, new[] { size }), new[] { 1, size })).ToArray(), 0)).Cast<double>().ToArray();
            for (int r = 0; r < rows; r++)
            {
                var saliences = activation.AsSpan(r * _options.NumBins, _options.NumBins).ToArray();
                int bin = PeakBin(saliences);
                if (!_options.UseViterbiDecoding)
                {
                    Add(saliences, bin);
                    continue;
                }

                kept.Add(saliences);
                bins.Add(bin);
            }
        }

        if (kept.Count > 0)
        {
            var path = ViterbiPath(bins.ToArray(), _options.NumBins);
            for (int f = 0; f < count; f++) Add(kept[f], path[f]);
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
        // crepe/core.py: every frame has zero mean and unit variance.
        int axis = rawAudio.Rank - 1;
        var shape = rawAudio.Shape.ToArray();
        Tensor<T> Mean(Tensor<T> x) => Engine.ReduceMean(x, new[] { axis }, keepDims: true);
        var centered = Engine.TensorSubtract(rawAudio, Engine.TensorBroadcastTo(Mean(rawAudio), shape));
        var deviation = Engine.TensorClampMin(Engine.TensorSqrt(Mean(Engine.TensorMultiply(centered, centered))), NumOps.FromDouble(1e-8));
        return Engine.TensorDivide(centered, Engine.TensorBroadcastTo(deviation, shape));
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

    /// <summary>The pitch saliences <c>[frames, NumBins]</c> of raw audio frames <c>[frames, FrameSize]</c>.</summary>
    private Tensor<T> Activations(Tensor<T> frames)
    {
        var input = PreprocessAudio(frames);
        var output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Predict(input);
        return Engine.Reshape(output, new[] { frames.Shape[0], _options.NumBins });
    }

    private static int PeakBin(double[] saliences)
    {
        int best = 0;
        for (int b = 1; b < saliences.Length; b++)
            if (saliences[b] > saliences[best]) best = b;
        return best;
    }

    /// <summary>
    /// The pitch at the salience-weighted average of the nine bins around <paramref name="bin"/> (Kim et al. 2018, eq. 1),
    /// with the frame's highest salience as its confidence, or null for an unvoiced or out-of-range frame.
    /// </summary>
    private (T Pitch, T Confidence)? Decode(double[] saliences, int bin)
    {
        double confidence = saliences[PeakBin(saliences)];
        if (confidence < _options.VoicingThreshold) return null;

        double weighted = 0, total = 0;
        for (int b = Math.Max(0, bin - 4); b <= Math.Min(saliences.Length - 1, bin + 4); b++)
        {
            weighted += saliences[b] * b;
            total += saliences[b];
        }

        double center = total > 0 ? weighted / total : bin;
        double pitch = _options.MinFrequency * Math.Pow(2.0, center * _options.CentsPerBin / 1200.0);
        if (pitch < MinPitch || pitch > MaxPitch) return null;
        return (NumOps.FromDouble(pitch), NumOps.FromDouble(confidence));
    }

    /// <summary>
    /// <c>crepe.core.to_viterbi_cents</c>: the likeliest bin sequence when a step can move at most 11 bins, nearer bins
    /// being likelier, and an observed peak is right with probability 0.1 and otherwise uniform over the bins.
    /// </summary>
    internal static int[] ViterbiPath(int[] observed, int bins)
    {
        const int Reach = 12;
        const double SelfEmission = 0.1;
        double miss = Math.Log((1 - SelfEmission) / bins), hit = Math.Log(SelfEmission + (1 - SelfEmission) / bins);
        var rowSum = new double[bins];
        for (int i = 0; i < bins; i++)
            for (int j = Math.Max(0, i - Reach + 1); j <= Math.Min(bins - 1, i + Reach - 1); j++) rowSum[i] += Reach - Math.Abs(i - j);

        var score = new double[bins];
        for (int i = 0; i < bins; i++) score[i] = i == observed[0] ? hit : miss;
        var back = new int[observed.Length][];
        for (int t = 1; t < observed.Length; t++)
        {
            var next = new double[bins];
            back[t] = new int[bins];
            for (int j = 0; j < bins; j++)
            {
                double best = double.NegativeInfinity;
                for (int i = Math.Max(0, j - Reach + 1); i <= Math.Min(bins - 1, j + Reach - 1); i++)
                {
                    double candidate = score[i] + Math.Log((Reach - Math.Abs(i - j)) / rowSum[i]);
                    if (candidate > best) { best = candidate; back[t][j] = i; }
                }

                next[j] = best + (j == observed[t] ? hit : miss);
            }

            score = next;
        }

        var path = new int[observed.Length];
        for (int i = 1; i < bins; i++) if (score[i] > score[path[observed.Length - 1]]) path[observed.Length - 1] = i;
        for (int t = observed.Length - 1; t > 0; t--) path[t - 1] = back[t][path[t]];
        return path;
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
