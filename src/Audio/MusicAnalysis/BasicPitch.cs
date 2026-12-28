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
/// Basic Pitch polyphonic music transcription model from Spotify.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Basic Pitch (Bittner et al., 2022) is a lightweight CNN for polyphonic music transcription.
/// It produces three outputs: note activations, onset activations, and pitch contour. Combined,
/// these produce MIDI-like note events. The model is fast enough for real-time use and handles
/// multiple simultaneous instruments.
/// </para>
/// <para>
/// <b>For Beginners:</b> Basic Pitch is like a music-to-MIDI converter. You feed it a recording
/// of music (even with multiple instruments playing at once) and it outputs a list of every note
/// that was played, when it started, when it stopped, and how loud it was. This is called
/// "polyphonic transcription" because it handles multiple notes at the same time.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 309, outputSize: 440);
/// var model = new BasicPitch&lt;float&gt;(arch, "nmp.onnx");
/// var notes = model.Transcribe(audioTensor);
/// foreach (var note in notes)
///     Console.WriteLine($"{note.NoteName}: {note.StartTime:F2}s - {note.EndTime:F2}s");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.SignalProcessing)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation", "https://arxiv.org/abs/2203.09893", Year = 2022, Authors = "Rachel M. Bittner, Juan Jose Bosch, David Rubinstein, Gabriel Meseguer-Brocal, Sebastian Ewert")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, ReferenceBatchSize = 16,
                Source = "Bittner et al. 2022: Adam with a learning rate of 0.001 and a batch size of 16.")]
public partial class BasicPitch<T> : AudioNeuralNetworkBase<T>, IMusicTranscriber<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Per frame: the note, onset and contour probabilities, in that order.
    /// </remarks>
    protected override int OutputFeatureWidth => (2 * _options.NumMidiNotes) + _options.NumHarmonicBins;

    #region Fields

    private readonly BasicPitchOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private BasicPitchFrontEnd? _frontEnd;

    // basic_pitch/constants.py and inference.py: two-second windows, short of a hop, that overlap by 30 frames.
    private const int WindowSeconds = 2;
    private const int OverlapFrames = 30;
    private const int WindowsPerRun = 8;

    #endregion

    #region IMusicTranscriber Properties

    /// <inheritdoc />
    public int NumMidiNotes => _options.NumMidiNotes;

    /// <inheritdoc />
    public int MidiOffset => _options.MidiOffset;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Basic Pitch model in ONNX inference mode.
    /// </summary>
    public BasicPitch(NeuralNetworkArchitecture<T> architecture, string modelPath, BasicPitchOptions? options = null)
        : base(architecture, CreateLoss(options))
    {
        _options = options ?? new BasicPitchOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a Basic Pitch model in native training mode.
    /// </summary>
    public BasicPitch(NeuralNetworkArchitecture<T> architecture, BasicPitchOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, CreateLoss(options))
    {
        _options = options ?? new BasicPitchOptions();
        Options = _options;
        _useNativeMode = true;
        // Bittner et al. 2022: Adam, at the rate in the options (1e-3).
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<BasicPitch<T>> CreateAsync(BasicPitchOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new BasicPitchOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("basic_pitch", "basic_pitch.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: InputBins(options), outputSize: (2 * options.NumMidiNotes) + options.NumHarmonicBins);
        return new BasicPitch<T>(arch, mp, options);
    }

    private static BasicPitchLoss<T> CreateLoss(BasicPitchOptions? options)
    {
        options ??= new BasicPitchOptions();
        return new BasicPitchLoss<T>(options.NumMidiNotes, options.NumHarmonicBins);
    }

    #endregion

    #region IMusicTranscriber

    /// <inheritdoc />
    public IReadOnlyList<TranscribedNote<T>> Transcribe(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var (frames, onsets, _) = Activations(audio);
        return ExtractNotes(frames, onsets, _options.NoteThreshold, _options.OnsetThreshold);
    }

    /// <inheritdoc />
    public Task<IReadOnlyList<TranscribedNote<T>>> TranscribeAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Transcribe(audio), cancellationToken);
    }

    /// <inheritdoc />
    /// <remarks>Shape <c>[frames, notes]</c>, for the whole recording.</remarks>
    public Tensor<T> GetFrameActivations(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Activations(audio).Notes;
    }

    /// <inheritdoc />
    /// <remarks>Shape <c>[frames, notes]</c>, for the whole recording.</remarks>
    public Tensor<T> GetOnsetActivations(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Activations(audio).Onsets;
    }

    /// <summary>
    /// The pitch contours <c>[frames, contour bins]</c> of a whole recording: finer than semitones, so they show bends and vibrato.
    /// </summary>
    internal Tensor<T> GetContourActivations(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Activations(audio).Contours;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The activations are <c>[frames, notes]</c>. A note starts at an onset peak, or where its activation rises sharply,
    /// and lasts until the activation has stayed below <paramref name="frameThreshold"/> for 11 frames.
    /// </remarks>
    public IReadOnlyList<TranscribedNote<T>> ExtractNotes(
        Tensor<T> frameActivations, Tensor<T> onsetActivations,
        double frameThreshold = 0.5, double onsetThreshold = 0.5)
    {
        ThrowIfDisposed();
        if (frameActivations is null) throw new ArgumentNullException(nameof(frameActivations));
        if (onsetActivations is null) throw new ArgumentNullException(nameof(onsetActivations));
        int notes = _options.NumMidiNotes;
        if (frameActivations.Length != onsetActivations.Length || frameActivations.Length % notes != 0)
            throw new ArgumentException($"Expected two [frames, {notes}] activations, got {frameActivations.Length} and {onsetActivations.Length} values.", nameof(onsetActivations));

        int Index(double hz) => (int)Math.Round(69 + (12 * Math.Log(hz / 440.0) / Math.Log(2.0))) - _options.MidiOffset;
        int minimumFrames = (int)Math.Round(_options.MinNoteDurationSec * _options.SampleRate / _options.HopLength);
        var decoded = BasicPitchNoteDecoder.Decode(
            frameActivations.Cast<double>().ToArray(), onsetActivations.Cast<double>().ToArray(), notes, frameThreshold, onsetThreshold,
            minimumFrames, Index(_options.MinFrequencyHz), Index(_options.MaxFrequencyHz));
        var ordered = decoded.OrderBy(n => n.Start).ThenBy(n => n.Index).ToArray();
        if (ordered.Length == 0) return new List<TranscribedNote<T>>();
        var confidences = new Tensor<double>(ordered.Select(n => (double)n.Amplitude).ToArray(), new[] { ordered.Length }).Cast<T>().ToArray();
        return ordered.Zip(confidences, (n, confidence) => new TranscribedNote<T>
        {
            StartTime = FrameTime(n.Start),
            EndTime = FrameTime(n.End),
            MidiNote = n.Index + _options.MidiOffset,
            Confidence = confidence
        }).ToList();
    }

    private double FrameTime(int frame)
    {
        double seconds = (double)_options.HopLength / _options.SampleRate;
        if (_options.SampleRate != 22050 || _options.HopLength != 256)
        {
            // The frames that each window keeps cover slightly more time than the step to the next window.
            int kept = (WindowSamples / _options.HopLength) + 1 - OverlapFrames, step = WindowSamples - (OverlapFrames * _options.HopLength);
            return kept <= 0 ? frame * seconds : ((frame / kept * (double)step) + (frame % kept * (double)_options.HopLength)) / _options.SampleRate;
        }

        // note_creation.py model_frames_to_time, whose constants were measured on the released model.
        int perWindow = _options.SampleRate / _options.HopLength * WindowSeconds;
        double drift = (seconds * (perWindow - ((double)WindowSamples / _options.HopLength))) + 0.0018;
        return (frame * seconds) - (drift * (frame / perWindow));
    }

    private int WindowSamples => (_options.SampleRate * WindowSeconds) - _options.HopLength;

    // inference.py run_inference: overlapping windows, each half an overlap short at both ends, joined back together.
    private (Tensor<T> Notes, Tensor<T> Onsets, Tensor<T> Contours) Activations(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Length == 0) throw new ArgumentException("The audio is empty.", nameof(audio));
        int window = WindowSamples, lead = OverlapFrames / 2 * _options.HopLength, hop = window - (2 * lead);
        if (hop <= 0) throw new InvalidOperationException($"A hop length of {_options.HopLength} leaves no audio between overlapping windows.");
        int samples = audio.Length, count = (samples + lead + hop - 1) / hop;
        var padded = Engine.TensorConstantPad(AudioEngineOps.Flatten(Engine, audio),
            new[] { lead, Math.Max(0, ((count - 1) * hop) + window - lead - samples) }, NumOps.Zero);
        int notes = _options.NumMidiNotes, contourBins = _options.NumHarmonicBins;
        var parts = new List<Tensor<T>>[] { new(), new(), new() };
        int perWindow = 0;
        for (int first = 0; first < count; first += WindowsPerRun)
        {
            var windows = new Tensor<T>[Math.Min(WindowsPerRun, count - first)];
            for (int w = 0; w < windows.Length; w++)
                windows[w] = Engine.Reshape(Engine.TensorSlice(padded, new[] { (first + w) * hop }, new[] { window }), new[] { 1, window });
            var batch = windows.Length == 1 ? windows[0] : Engine.TensorConcatenate(windows, 0);
            var outputs = RunWindows(batch);
            perWindow = outputs[0].Shape[1] - OverlapFrames;
            for (int k = 0; k < 3; k++)
            {
                int width = k == 2 ? contourBins : notes;
                parts[k].Add(Engine.Reshape(
                    Engine.TensorSlice(outputs[k], new[] { 0, OverlapFrames / 2, 0 }, new[] { windows.Length, perWindow, width }),
                    new[] { windows.Length * perWindow, width }));
            }
        }

        int kept = Math.Max(1, Math.Min(count * perWindow, (int)((double)samples / hop * perWindow)));
        Tensor<T> Join(int k, int width) => Engine.TensorSlice(
            parts[k].Count == 1 ? parts[k][0] : Engine.TensorConcatenate(parts[k].ToArray(), 0), new[] { 0, 0 }, new[] { kept, width });
        return (Join(0, notes), Join(1, notes), Join(2, contourBins));
    }

    // The note, onset and contour activations [windows, frames, width] of audio windows [windows, samples].
    private Tensor<T>[] RunWindows(Tensor<T> windows)
    {
        int notes = _options.NumMidiNotes, contourBins = _options.NumHarmonicBins;
        if (IsOnnxMode && OnnxEncoder is not null)
        {
            // Spotify's nmp.onnx takes the audio itself, [windows, samples, 1], and names its outputs after the graph's call.
            var results = OnnxEncoder.Run(new Dictionary<string, Tensor<T>>
            {
                [OnnxEncoder.Metadata.Inputs.First().Name] = Engine.Reshape(windows, new[] { windows.Shape[0], windows.Shape[1], 1 })
            });
            Tensor<T> Output(string name, string published) => results
                .Where(r => r.Key.IndexOf(name, StringComparison.OrdinalIgnoreCase) >= 0 || r.Key == published).Select(r => r.Value).FirstOrDefault()
                ?? throw new InvalidOperationException($"The ONNX model has no '{name}' output; it has {string.Join(", ", results.Keys)}.");
            return [Output("note", "StatefulPartitionedCall:1"), Output("onset", "StatefulPartitionedCall:2"), Output("contour", "StatefulPartitionedCall:0")];
        }

        var joined = Predict(PreprocessAudio(windows));
        Tensor<T> Part(int start, int width) => Engine.TensorSlice(joined, new[] { 0, 0, start }, new[] { joined.Shape[0], joined.Shape[1], width });
        return [Part(0, notes), Part(notes, notes), Part(2 * notes, contourBins)];
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateBasicPitchLayers(
            numHarmonicBins: _options.NumHarmonicBins, encoderFilters: _options.EncoderFilters,
            numEncoderLayers: _options.NumEncoderLayers, numMidiNotes: _options.NumMidiNotes,
            dropoutRate: _options.DropoutRate, numHarmonics: _options.NumHarmonics, binsPerOctave: _options.BinsPerOctave));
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
    /// <remarks>
    /// Audio <c>[samples]</c> or <c>[batch, samples]</c> to the log constant-Q transform <c>[batch, frames, bins]</c> the
    /// network reads, scaled to 0 to 1 over each clip. Clips shorter than a two-second window are padded with silence.
    /// </remarks>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (rawAudio is null) throw new ArgumentNullException(nameof(rawAudio));
        _frontEnd ??= new BasicPitchFrontEnd(_options.SampleRate, _options.HopLength, LowestFrequency(_options), _options.BinsPerOctave, InputBins(_options));
        int samples = rawAudio.Shape[rawAudio.Rank - 1], batch = rawAudio.Length / Math.Max(1, samples);
        var clips = Engine.Reshape(rawAudio, new[] { batch, samples });
        // At low sample rates the transform needs more than a window; what it adds is no part of the clip.
        int length = Math.Max(WindowSamples, samples), needed = Math.Max(length, _frontEnd.MinimumSamples);
        if (samples < needed) clips = Engine.TensorConstantPad(clips, new[] { 0, needed - samples }, NumOps.Zero);
        return _frontEnd.Transform(Engine, clips.Cast<double>(), length).Cast<T>();
    }

    private static double LowestFrequency(BasicPitchOptions options) => 440.0 * Math.Pow(2.0, (options.MidiOffset - 69) / 12.0);

    // models.py get_cqt: enough semitones above the notes for the highest harmonic, as far as half the sample rate allows.
    private static int InputBins(BasicPitchOptions options)
    {
        double Semitones(double ratio) => 12.0 * Math.Log(ratio) / Math.Log(2.0);
        int wanted = (int)Math.Ceiling(Semitones(Math.Max(1, options.NumHarmonics)) - 1e-9) + options.NumMidiNotes;
        int possible = (int)Math.Floor(Semitones(0.5 * options.SampleRate / LowestFrequency(options)));
        return Math.Min(wanted, possible) * options.BinsPerOctave / 12;
    }

    /// <inheritdoc />
    protected override void OnOptimizerStepEnded(bool succeeded)
    {
        base.OnOptimizerStepEnded(succeeded);
        if (!succeeded) return;
        foreach (var layer in Layers) (layer as BasicPitchNetworkLayer<T>)?.NormalizeKernels();
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "BasicPitch-Native" : "BasicPitch-ONNX",
            Description = "Basic Pitch polyphonic music transcription (Bittner et al., 2022, Spotify)",
            Complexity = _options.NumEncoderLayers
        };
        m.AdditionalInfo["NumMidiNotes"] = _options.NumMidiNotes.ToString();
        m.AdditionalInfo["EncoderFilters"] = _options.EncoderFilters.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(BasicPitch<T>)); }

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
