using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Audio.Whisper;

/// <summary>
/// One Whisper checkpoint as a recognizer: the openai-whisper network, its transcription loop, the 30-second log-mel
/// input every forward reads (<c>pad_or_trim</c>), and teacher-forced training on transcript tokens (Radford et al. 2022,
/// section 2.3). The Whisper-family recognizers and the services built on Whisper weights share it.
/// </summary>
internal sealed class WhisperRecognizer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    private readonly IWhisperNetwork<T> _model;

    public WhisperRecognizer(IEngine engine, List<LayerBase<T>> layers, WhisperDimensions dimensions, int seed,
        bool translateToEnglish = false, int beamSize = 1, int? sampleLength = null)
        : this(engine, new OpenAiWhisperNetwork<T>(engine, layers, dimensions, Tensors.Helpers.RandomHelper.CreateSeededRandom(seed)),
            seed, translateToEnglish, beamSize, sampleLength)
    {
    }

    public WhisperRecognizer(IEngine engine, IWhisperNetwork<T> model, int seed, bool translateToEnglish = false, int beamSize = 1,
        int? sampleLength = null)
    {
        _constructionEngine = engine;
        _model = model;
        Transcriber = new OpenAiWhisperTranscriber<T>(engine, model) { TranslateToEnglish = translateToEnglish, BeamSize = beamSize, SampleLength = sampleLength };
        Seed = seed;
    }

    /// <summary>The openai-whisper network; a recognizer over an ONNX graph or custom layers has none.</summary>
    public OpenAiWhisperNetwork<T> Network => _model as OpenAiWhisperNetwork<T>
        ?? throw new NotSupportedException("This recognizer does not run the native Whisper network.");

    public OpenAiWhisperTranscriber<T> Transcriber { get; }

    public int Seed { get; }

    public int Vocabulary => _model.Dimensions.Vocabulary;

    public bool SupportsWordTimestamps => _model.AlignmentHeads.Count > 0;

    /// <summary>The log-mel window <c>[mels, 3000]</c> of a 16 kHz waveform padded or trimmed to 30 seconds.</summary>
    public Tensor<T> Window(double[] audio)
    {
        int mels = _model.Dimensions.Mels, frames = Transcriber.WindowFrames;
        var samples = new double[Transcriber.WindowSamples];
        Array.Copy(audio, samples, Math.Min(audio.Length, samples.Length));
        var mel = OpenAiWhisperTranscriber<T>.LogMelSpectrogram(samples, mels);
        return OpenAiWhisperTranscriber<T>.Window(mel, 0, frames, frames);
    }

    /// <summary>The log-mel window <c>[mels, 3000]</c> computed directly from a <see cref="Tensor{T}"/> waveform via engine ops.</summary>
    public Tensor<T> WindowTensor(Tensor<T> audio)
    {
        int mels = _model.Dimensions.Mels;
        int frames = Transcriber.WindowFrames;
        int chunkSamples = Transcriber.WindowSamples;
        var flat = _engine.Reshape(audio, new[] { audio.Length });
        Tensor<T> paddedOrTrimmed;
        if (flat.Length == chunkSamples)
        {
            paddedOrTrimmed = flat;
        }
        else if (flat.Length > chunkSamples)
        {
            paddedOrTrimmed = _engine.TensorSlice(flat, new[] { 0 }, new[] { chunkSamples });
        }
        else
        {
            paddedOrTrimmed = _engine.TensorConcatenate(new[] { flat, new Tensor<T>(new[] { chunkSamples - flat.Length }) }, axis: 0);
        }

        var mel = OpenAiWhisperTranscriber<T>.LogMelSpectrogram(paddedOrTrimmed, mels);
        return OpenAiWhisperTranscriber<T>.Window(mel, 0, frames, frames);
    }

    /// <summary>The decoder's start: start of transcript, language, transcribe, no timestamps.</summary>
    public int[] Prompt(string language) =>
        Transcriber.SotSequence(language).Concat(new[] { Transcriber.NoTimestamps }).ToArray();

    /// <summary>The decoder's logits <c>[prompt, vocabulary]</c> over the start sequence; the last row is the first
    /// token's distribution.</summary>
    public Tensor<T> PromptLogits(Tensor<T> window, string language) => _model.Logits(Prompt(language), _model.Encode(window));

    /// <summary>
    /// The teacher-forced cross-entropy of a transcript: the decoder reads the start sequence and the transcript, and
    /// predicts each transcript token and the closing end of text (section 2.3: training predicts the transcript tokens
    /// after the special tokens).
    /// </summary>
    public Tensor<T> TranscriptLoss(Tensor<T> window, IReadOnlyList<int> transcript, string language, ILossFunction<T>? loss = null)
    {
        var (input, labels) = TeacherForcing(transcript, language);
        return TranscriptLoss(window, input, labels, loss);
    }

    /// <summary>Teacher-forced loss with integer token IDs, including the language prompt.</summary>
    public Tensor<T> TranscriptLoss(Tensor<T> window, Tensor<int> input, Tensor<T> labels, ILossFunction<T>? loss = null)
        => LogitLoss(_model.Logits(input.ToArray(), _model.Encode(window)), labels, loss);

    /// <summary>
    /// What the decoder reads, the start tokens and the transcript's ids <c>[n]</c>, and what it has to say, the transcript and the
    /// end token as one row per token <c>[length + 1, vocabulary]</c>.
    /// </summary>
    public (Tensor<int> Input, Tensor<T> Labels) TeacherForcing(IReadOnlyList<int> transcript, string language)
    {
        var ids = Prompt(language).Concat(transcript).ToArray();
        int predicted = transcript.Count + 1, vocabulary = _model.Dimensions.Vocabulary;
        var labels = new T[checked(predicted * vocabulary)];
        for (int i = 0; i < transcript.Count; i++)
        {
            if ((uint)transcript[i] >= (uint)Transcriber.Eot)
                throw new ArgumentOutOfRangeException(nameof(transcript), transcript[i], "Expected a Whisper text token.");
            labels[i * vocabulary + transcript[i]] = NumOps.One;
        }
        labels[transcript.Count * vocabulary + Transcriber.Eot] = NumOps.One;
        return (new Tensor<int>(ids, new[] { ids.Length }), new Tensor<T>(labels, new[] { predicted, vocabulary }));
    }

    // The packed objective carries only model-precision tensors. Carry categories as column
    // positions, never as floating-point token IDs. Hard transcript labels already provide
    // those columns, so only the prompt needs additional rows. Soft labels remain intact.
    internal (Tensor<T> Input, Tensor<T> Labels) TrainingRows(Tensor<T> target, string language)
    {
        var (ids, labels) = TeacherForcingTarget(target, language, out bool reuseLabels);
        if (_model is WhisperLayerBackend<T> custom)
            return (custom.DecoderInput(ids), labels);
        int count = reuseLabels ? ids.Length - (labels.Shape[0] - 1) : ids.Length;
        var rows = new T[checked(count * Vocabulary)];
        var tokens = ids.AsSpan();
        for (int i = 0; i < count; i++)
        {
            if ((uint)tokens[i] >= (uint)Vocabulary)
                throw new ArgumentOutOfRangeException(nameof(target), tokens[i], "Invalid Whisper token ID.");
            rows[i * Vocabulary + tokens[i]] = NumOps.One;
        }
        return (new Tensor<T>(rows, new[] { count, Vocabulary }), labels);
    }

    private static readonly int FirstAmbiguousId = NumOps.ToDouble(NumOps.FromDouble(257)) == 257 ? 2048 : 256;
    internal static readonly bool NeedsTokenSelectors = NumOps.ToDouble(NumOps.FromDouble(50259)) != 50259;

    /// <summary>Only decoder inputs use the most likely tokens. Keep the entire distribution for the loss.</summary>
    public (Tensor<int> Input, Tensor<T> Labels) TeacherForcingTarget(Tensor<T> target, string language)
        => TeacherForcingTarget(target, language, out _);

    private (Tensor<int> Input, Tensor<T> Labels) TeacherForcingTarget(Tensor<T> target, string language, out bool reuseLabels)
    {
        var tokens = TranscriptTokens(target, out reuseLabels);
        if (target.Rank < 2 || target.Shape[^1] != Vocabulary)
            return TeacherForcing(tokens, language);

        var ids = Prompt(language).Concat(tokens).ToArray();
        var labels = new T[target.Length + Vocabulary];
        target.AsSpan().CopyTo(labels);
        labels[target.Length + Transcriber.Eot] = NumOps.One;
        return (new Tensor<int>(ids, new[] { ids.Length }), new Tensor<T>(labels, new[] { tokens.Length + 1, Vocabulary }));
    }

    /// <summary>Restore the full teacher input from the current step's rows, omitting the EOT target.</summary>
    internal Tensor<T> DecoderRows(Tensor<T> input, Tensor<T> labels, int promptLength)
    {
        if (input.Rank == 1 || input.Shape[0] != promptLength || labels.Shape[0] == 1) return input;
        var text = _engine.TensorSlice(labels, new[] { 0, 0 }, new[] { labels.Shape[0] - 1, Vocabulary });
        return _engine.TensorConcatenate(new[] { input, text }, axis: 0);
    }

    /// <summary>The loss of one window from the current training step's data.</summary>
    public Tensor<T> TranscriptLoss(Tensor<T> window, Tensor<T> input, Tensor<T> labels, int promptLength, ILossFunction<T>? loss = null)
        => LogitLoss(_model.Logits(DecoderRows(input, labels, promptLength), _model.Encode(window)), labels, loss);

    private Tensor<T> LogitLoss(Tensor<T> logits, Tensor<T> labels, ILossFunction<T>? loss)
    {
        int predicted = labels.Shape[0], vocabulary = labels.Shape[1];
        var spoken = _engine.TensorSlice(logits, new[] { logits.Shape[0] - predicted, 0 }, new[] { predicted, vocabulary });
        // Only the default objective can use the fused reduction. Respect subclasses
        // that override ComputeTapeLoss and explicitly configured class axes.
        if (loss is not null && (loss.GetType() != typeof(LossFunctions.CrossEntropyWithLogitsLoss<T>)
            || loss is LossFunctions.CrossEntropyWithLogitsLoss<T> { ClassAxis: not null }))
            return loss.ComputeTapeLoss(spoken, labels);
        var chosen = _engine.ReduceSum(_engine.TensorMultiply(_engine.TensorLogSoftmax(spoken, axis: -1), labels), new[] { 0, 1 }, keepDims: false);
        return _engine.TensorMultiplyScalar(chosen, NumOps.FromDouble(-1.0 / predicted));
    }

    /// <summary>
    /// The transcript tokens a training target names: token ids <c>[length]</c>, or one distribution per token
    /// <c>[length, vocabulary]</c> (the shape <see cref="PromptLogits"/> returns), read as its most likely tokens.
    /// </summary>
    public int[] TranscriptTokens(Tensor<T> target)
        => TranscriptTokens(target, out _);

    private int[] TranscriptTokens(Tensor<T> target, out bool reuseLabels)
    {
        reuseLabels = true;
        int vocabulary = _model.Dimensions.Vocabulary;
        double[] values = target.Cast<double>().ToArray();
        if (target.Rank >= 2 && target.Shape[^1] == vocabulary)
        {
            int rows = target.Length / vocabulary;
            var tokens = new int[rows];
            for (int r = 0; r < rows; r++)
            {
                int best = 0;
                int rowOffset = r * vocabulary;
                bool unique = true;
                for (int v = 1; v < vocabulary; v++)
                {
                    double current = values[rowOffset + v], maximum = values[rowOffset + best];
                    if (current > maximum)
                    {
                        best = v;
                        unique = true;
                    }
                    else if (current == maximum)
                        unique = false;
                }
                // TopK's tie order need not be the first maximum. A special-token maximum
                // also needs an explicit text selector to retain the decoder's clamp below.
                if (!unique || best >= Transcriber.Eot) reuseLabels = false;
                tokens[r] = Math.Min(best, Transcriber.Eot - 1);
            }
            return tokens;
        }

        var ids = new int[values.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            double value = values[i];
            // Even a seemingly integral Half ID at 2048 could have been 2049 before conversion.
            if (NeedsTokenSelectors && value >= FirstAmbiguousId)
                throw new ArgumentException("This numeric type can round transcript IDs. Supply a distribution per token or use float or double.", nameof(target));
            if (!(value >= 0 && value < Transcriber.Eot) || value != Math.Truncate(value))
                throw new ArgumentException($"Transcript token {value} is not a text token (0 to {Transcriber.Eot - 1}).", nameof(target));
            ids[i] = (int)value;
        }
        return ids;
    }

    /// <summary>openai-whisper's <c>transcribe</c> of a 16 kHz waveform.</summary>
    public TranscriptionResult<T> Transcribe(double[] audio, string? language, bool wordTimestamps, IReadOnlyList<double> temperatures)
    {
        using var _ = new NoGradScope<T>();
        var result = Transcriber.TranscribeAudio(audio, temperatures, wordTimestamps, language, Tensors.Helpers.RandomHelper.CreateSeededRandom(Seed));
        double confidence = result.Segments.Count == 0 ? 0.0 : result.Segments.Average(s => Math.Exp(s.AvgLogprob));
        var rawSegments = new List<(string Text, double Start, double End, double Confidence)>();
        foreach (var s in result.Segments)
        {
            if (wordTimestamps && s.Words.Count > 0)
            {
                foreach (var w in s.Words)
                    rawSegments.Add((w.Word.Trim(), w.Start, w.End, w.Probability));
            }
            else
            {
                rawSegments.Add((s.Text.Trim(), s.Start, s.End, Math.Exp(s.AvgLogprob)));
            }
        }
        var segments = new List<TranscriptionSegment<T>>(rawSegments.Count);
        if (rawSegments.Count > 0)
        {
            var confDoubles = new double[rawSegments.Count];
            for (int i = 0; i < rawSegments.Count; i++) confDoubles[i] = rawSegments[i].Confidence;
            var confValues = new Tensor<double>(confDoubles, new[] { rawSegments.Count }).Cast<T>().ToArray();
            for (int i = 0; i < rawSegments.Count; i++)
            {
                var item = rawSegments[i];
                segments.Add(new TranscriptionSegment<T>
                {
                    Text = item.Text,
                    StartTime = item.Start,
                    EndTime = item.End,
                    Confidence = confValues[i],
                });
            }
        }
        return new TranscriptionResult<T>
        {
            Text = result.Text.Trim(),
            Language = result.Language,
            Confidence = NumOps.FromDouble(confidence),
            DurationSeconds = audio.Length / (double)OpenAiWhisperTranscriber<T>.SampleRate,
            Segments = segments,
        };
    }

    /// <summary>The language probabilities of a waveform's first 30 seconds (<c>detect_language</c>).</summary>
    public Dictionary<string, double> DetectLanguage(double[] audio)
    {
        using var _ = new NoGradScope<T>();
        return Transcriber.DetectLanguage(_model.Encode(Window(audio)));
    }

    /// <summary>The language probabilities of a tensor waveform's first 30 seconds (<c>detect_language</c>).</summary>
    public Dictionary<string, double> DetectLanguage(Tensor<T> audio)
    {
        using var _ = new NoGradScope<T>();
        return Transcriber.DetectLanguage(_model.Encode(WindowTensor(audio)));
    }
}
