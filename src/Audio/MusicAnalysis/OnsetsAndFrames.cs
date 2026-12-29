using AiDotNet.Attributes;
using AiDotNet.Audio.Features;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Onsets and Frames piano transcription model from Google Magenta.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Onsets and Frames (Hawthorne et al., 2018) predicts when each piano key is struck and which keys are sounding, from
/// log-mel spectrogram frames. Each detector has its own convolutional acoustic model; the frame detector also reads the
/// onset detector's output through a bidirectional LSTM. A note may only start where the onset detector agrees.
/// </para>
/// <para>
/// <c>Predict</c> takes <c>[batch, frames, mels]</c>, or <c>[frames, mels]</c>, and returns the onset probabilities of the
/// notes followed by their frame probabilities. The defaults are the network Magenta trained for the paper (4.9 million
/// weights). Note velocities, the paper's extension, are not predicted.
/// </para>
/// <para>
/// <b>For Beginners:</b> Onsets and Frames is a piano-specific music transcriber. It listens
/// to piano music and detects every key press: when each key is pressed (onset), how long it
/// is held (frame), and which key it is (pitch). The output is a list of notes that can be
/// saved as MIDI or displayed as sheet music.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 229, outputSize: 176);
/// var model = new OnsetsAndFrames&lt;float&gt;(arch, "onsets_frames.onnx");
/// var notes = model.Transcribe(pianoAudio);
/// foreach (var note in notes)
///     Console.WriteLine($"{note.NoteName}: {note.StartTime:F2}s - {note.EndTime:F2}s");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.SignalProcessing)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.0006, ReferenceBatchSize = 8,
                Source = "Hawthorne et al. 2018, section 4: Adam, learning rate 0.0006, batch size 8, gradient clipping at an L2 norm of 3.")]
[ResearchPaper("Onsets and Frames: Dual-Objective Piano Transcription", "https://arxiv.org/abs/1710.11153", Year = 2018, Authors = "Curtis Hawthorne, Erich Elsen, Jialin Song, Adam Roberts, Ian Simon, Colin Raffel, Jesse Engel, Sageev Oore, Douglas Eck")]
public partial class OnsetsAndFrames<T> : AudioNeuralNetworkBase<T>, IMusicTranscriber<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// The onset probabilities, then the frame probabilities, of every note.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.NumMidiNotes * 2;

    #region Fields

    private readonly OnsetsAndFramesOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private SlaneyLogMelFrontEnd<T>? _frontEnd;

    // librosa.power_to_db's default: nothing is more than 80 dB below the recording's loudest value.
    private const double DynamicRangeDb = 80.0;
    private const double MaxGradientNorm = 3.0;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IMusicTranscriber Properties

    /// <inheritdoc />
    public int NumMidiNotes => _options.NumMidiNotes;

    /// <inheritdoc />
    public int MidiOffset => _options.MidiOffset;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an Onsets and Frames model in ONNX inference mode.
    /// </summary>
    public OnsetsAndFrames(NeuralNetworkArchitecture<T> architecture, string modelPath, OnsetsAndFramesOptions? options = null)
        : base(architecture, new OnsetsAndFramesLoss<T>((options ?? new OnsetsAndFramesOptions()).NumMidiNotes))
    {
        _options = options ?? new OnsetsAndFramesOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates an Onsets and Frames model in native training mode.
    /// </summary>
    public OnsetsAndFrames(NeuralNetworkArchitecture<T> architecture, OnsetsAndFramesOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new OnsetsAndFramesLoss<T>((options ?? new OnsetsAndFramesOptions()).NumMidiNotes))
    {
        _options = options ?? new OnsetsAndFramesOptions();
        Options = _options;
        _useNativeMode = true;
        // Hawthorne et al. 2018, section 4.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = MaxGradientNorm });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<OnsetsAndFrames<T>> CreateAsync(OnsetsAndFramesOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new OnsetsAndFramesOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("onsets_frames", "onsets_frames.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: options.NumMidiNotes * 2);
        return new OnsetsAndFrames<T>(arch, mp, options);
    }

    #endregion

    #region IMusicTranscriber

    /// <inheritdoc />
    public IReadOnlyList<TranscribedNote<T>> Transcribe(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var (onsets, frames) = Activations(audio);
        return ExtractNotes(frames, onsets, _options.FrameThreshold, _options.OnsetThreshold);
    }

    /// <inheritdoc />
    public Task<IReadOnlyList<TranscribedNote<T>>> TranscribeAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => Transcribe(audio), cancellationToken);
    }

    /// <inheritdoc />
    public Tensor<T> GetFrameActivations(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Activations(audio).Frames;
    }

    /// <inheritdoc />
    public Tensor<T> GetOnsetActivations(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return Activations(audio).Onsets;
    }

    // One recording's onset and frame probabilities, [frames, notes] each. An ONNX encoder returns logits.
    private (Tensor<T> Onsets, Tensor<T> Frames) Activations(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        if (audio.Rank == 0 || audio.Length != audio.Shape[audio.Rank - 1])
            throw new ArgumentException($"Expected one mono recording, got [{string.Join(",", audio.Shape.ToArray())}].", nameof(audio));
        var features = PreprocessAudio(Engine.Reshape(audio, new[] { audio.Length }));
        var output = IsOnnxMode && OnnxEncoder is not null ? Engine.Sigmoid(OnnxEncoder.Run(features)) : Predict(features);
        int notes = _options.NumMidiNotes, frames = output.Length / (2 * notes);
        var rows = Engine.Reshape(output, new[] { frames, 2 * notes });
        return (Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { frames, notes }), Engine.TensorSlice(rows, new[] { 0, notes }, new[] { frames, notes }));
    }

    /// <inheritdoc />
    public IReadOnlyList<TranscribedNote<T>> ExtractNotes(
        Tensor<T> frameActivations, Tensor<T> onsetActivations,
        double frameThreshold = 0.5, double onsetThreshold = 0.5)
    {
        ThrowIfDisposed();
        if (frameActivations is null) throw new ArgumentNullException(nameof(frameActivations));
        if (onsetActivations is null) throw new ArgumentNullException(nameof(onsetActivations));
        int notes = _options.NumMidiNotes;
        if (frameActivations.Length != onsetActivations.Length || frameActivations.Length % notes != 0)
            throw new ArgumentException($"Expected onsets and frames of {notes} notes per frame, got [{string.Join(",", onsetActivations.Shape.ToArray())}] and [{string.Join(",", frameActivations.Shape.ToArray())}].", nameof(frameActivations));
        var frames = frameActivations.Cast<double>().ToArray();
        var onsets = onsetActivations.Cast<double>().ToArray();
        int count = frames.Length / notes;
        double secondsPerFrame = (double)_options.HopLength / _options.SampleRate;
        var found = new List<(double Start, double End, int Note, double Confidence)>();

        for (int n = 0; n < notes; n++)
        {
            int start = -1;
            bool struck = false;
            double sum = 0;
            for (int t = 0; t <= count; t++)
            {
                int i = (t * notes) + n;
                bool onset = t < count && onsets[i] > onsetThreshold;
                bool sounding = onset || (t < count && frames[i] > frameThreshold);
                // A note ends when it falls silent or the key is struck again.
                if (start >= 0 && (!sounding || (onset && !struck)))
                {
                    double begin = start * secondsPerFrame, end = t * secondsPerFrame;
                    if (end - begin >= _options.MinNoteDurationSec)
                    {
                        // Confidence: the mean of the onset's probability and the note's average frame probability.
                        found.Add((begin, end, n + _options.MidiOffset, (onsets[(start * notes) + n] + (sum / (t - start))) / 2));
                    }

                    start = -1;
                }

                if (start < 0 && onset)
                {
                    start = t;
                    sum = 0;
                }

                if (start >= 0) sum += frames[i];
                struck = onset;
            }
        }

        var ordered = found.OrderBy(note => note.Start).ThenBy(note => note.Note).ToArray();
        if (ordered.Length == 0) return new List<TranscribedNote<T>>();
        var confidences = new Tensor<double>(ordered.Select(note => note.Confidence).ToArray(), new[] { ordered.Length }).Cast<T>().ToArray();
        return ordered.Zip(confidences, (note, confidence) => new TranscribedNote<T>
        {
            StartTime = note.Start,
            EndTime = note.End,
            MidiNote = note.Note,
            Confidence = confidence,
        }).ToList();
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateOnsetsAndFramesLayers(
            numMels: _options.NumMels, acousticDim: _options.AcousticModelDim,
            lstmHiddenSize: _options.LstmHiddenSize, numLstmLayers: _options.NumLstmLayers,
            numMidiNotes: _options.NumMidiNotes, dropoutRate: _options.DropoutRate));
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
        if (rawAudio is null) throw new ArgumentNullException(nameof(rawAudio));
        _frontEnd ??= new SlaneyLogMelFrontEnd<T>(_options.SampleRate, _options.FftSize, _options.HopLength, _options.NumMels, _options.FMin, _options.FMax);
        int samples = rawAudio.Shape[rawAudio.Rank - 1], batch = rawAudio.Length / Math.Max(1, samples);
        var clips = Engine.Reshape(rawAudio, new[] { batch, samples });
        if (samples < _options.FftSize) clips = Engine.TensorConstantPad(clips, new[] { 0, _options.FftSize - samples }, NumOps.Zero);
        var decibels = _frontEnd.LogMel(Engine, clips);
        // What fills up a transform is no part of the recording.
        if (samples < _options.FftSize)
            decibels = Engine.TensorSlice(decibels, new[] { 0, 0, 0 }, new[] { batch, Math.Min(decibels.Shape[1], 1 + (samples / _options.HopLength)), decibels.Shape[2] });
        var floor = Engine.TensorSubtractScalar(Engine.ReduceMax(decibels, new[] { 1, 2 }, keepDims: true), NumOps.FromDouble(DynamicRangeDb));
        var features = Engine.TensorMax(decibels, Engine.TensorBroadcastTo(floor, decibels.Shape.ToArray()));
        return rawAudio.Rank == 1 ? Engine.Reshape(features, new[] { features.Shape[1], features.Shape[2] }) : features;
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "OnsetsAndFrames-Native" : "OnsetsAndFrames-ONNX",
            Description = "Onsets and Frames piano transcription (Hawthorne et al., 2018, Magenta)",
            Complexity = _options.NumLstmLayers
        };
        m.AdditionalInfo["NumMidiNotes"] = _options.NumMidiNotes.ToString();
        m.AdditionalInfo["AcousticModelDim"] = _options.AcousticModelDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(OnsetsAndFrames<T>)); }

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
