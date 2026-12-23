using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// VoiceCraft: a neural codec language model that edits speech and, as an edit at the end of a recording, speaks new text in
/// the recording's voice.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "VoiceCraft: Zero-Shot Speech Editing and Text-to-Speech in the Wild" (Peng et al. 2024,
/// arXiv:2403.16973).</para>
/// <para><b>Verified against the paper only.</b> This class was written from the paper. It has not been compared with the
/// authors' program and doesn't load their weights.</para>
/// <para>
/// The codec's codes are rearranged by causal masking and delayed stacking (§3.1–3.2): the spans to fill in move to the end,
/// each after its mask token, and codebook k is shifted by k − 1 steps. A Transformer decoder reads the phones and then the
/// rearranged codes and predicts all K codes of the next step at once with K heads (§3.3). Training masks one to three random
/// spans and weights the codebooks' cross-entropies by α, scoring every code except mask tokens and [empty]. Synthesis
/// continues the <see cref="TtsModelBase{T}.Voice"/>'s recording (<see cref="TtsVoice{T}.ReferenceCodecTokens"/>, with its
/// phones in <see cref="TtsVoice{T}.ReferenceTokens"/>) with the target phones, samples
/// <see cref="VoiceCraftOptions.SpeechCandidates"/> utterances and keeps the shortest (§5.1). <see cref="EditAudio"/> and
/// <see cref="EditCodes"/> change the words of a recording.
/// </para>
/// <para>
/// While a span is generated, the tokens delayed stacking fixes are written rather than sampled: [empty] before a codebook's
/// first frame and after its end marker, and the end marker in each later codebook once the first codebook has ended the
/// span. That is this library's reading of §3.2.
/// </para>
/// <para><b>For Beginners:</b> give the model a codec (Encodec with 4 codebooks of 2048 codes at 50 frames a second for the
/// paper's model) to hear the result; without one, <see cref="TtsModelBase{T}.Predict"/> returns the codes.</para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "VoiceCraft: Zero-Shot Speech Editing and Text-to-Speech in the Wild",
    "https://arxiv.org/abs/2403.16973",
    Year = 2024,
    Authors = "Peng et al."
)]
[PaperOptimizer(OptimizerKind.ScaledAdam, LearningRate = 0.05,
                Source = "Peng et al. 2024, Sec. 5.1 and Appendix C: ScaledAdam with base learning rate 0.05 and the Eden schedule " +
                         "(step constant 3000, epoch constant 4, warmup from 0.5 over 500 steps, pseudo-epochs of 3000 steps).")]
public partial class VoiceCraft<T> : TtsModelBase<T>, ICodecTts<T>
{
    private readonly VoiceCraftOptions _options;
    private readonly IAudioCodec<T>? _codec;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _trainingRandom;
    private readonly VoiceCraftArrangement _arrangement;
    private VoiceCraftNetwork<T>? _network;

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for the paper's 830M model.</param>
    /// <param name="codec">The codec whose codes the model writes, or null to work on codes only.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's ScaledAdam with the Eden schedule.</param>
    public VoiceCraft(
        NeuralNetworkArchitecture<T> architecture,
        VoiceCraftOptions? options = null,
        IAudioCodec<T>? codec = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new VoiceCraftOptions();
        _options.Validate();
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("VoiceCraft builds the paper's network and can't use custom layers.", nameof(architecture));
        if (codec is not null && (codec.NumQuantizers != _options.Codebooks || codec.CodebookSize != _options.CodebookSize))
            throw new ArgumentException(
                $"VoiceCraft writes {_options.Codebooks} codebooks of {_options.CodebookSize} codes; the codec has {codec.NumQuantizers} of {codec.CodebookSize}.",
                nameof(codec));
        _codec = codec;
        Options = _options;
        base.SampleRate = codec?.SampleRate ?? _options.SampleRate;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        _arrangement = new VoiceCraftArrangement(_options.Codebooks, _options.CodebookSize);
        _trainingRandom = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        _optimizer = optimizer ?? CreatePaperOptimizer();
        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        var options = _options;
        var eden = new LambdaLRScheduler(options.LearningRate, options.EdenFactor);
        return PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: options.LearningRate, weightDecayOverride: options.WeightDecay, learningRateSchedulerOverride: eden)
            ?? throw new InvalidOperationException("VoiceCraft's ScaledAdam recipe could not be created.");
    }

    /// <inheritdoc />
    public int MaxTextLength => _options.MaxTextLength;

    /// <inheritdoc />
    protected override int MaxTextTokens => _options.MaxTextLength;

    /// <inheritdoc />
    public int NumCodebooks => _options.Codebooks;

    /// <inheritdoc />
    public int CodebookSize => _options.CodebookSize;

    /// <inheritdoc />
    public int CodecFrameRate => _codec?.TokenFrameRate ?? _options.SampleRate / _options.HopSize;

    /// <inheritdoc />
    public override int CodecTokenCodebooks => _options.Codebooks;

    /// <inheritdoc />
    public override int CodecTokenVocabulary => _options.CodebookSize;

    /// <inheritdoc />
    protected override TtsSupervision RequiredSupervision => TtsSupervision.CodecTokens;

    // ------------------------------------------------------------- network

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_network is not null) return;
        _network = new VoiceCraftNetwork<T>(Engine, _options);
        ComponentLayers.AddRange(_network.Layers);
    }

    private VoiceCraftNetwork<T> Network => _network ?? throw new InvalidOperationException("VoiceCraft's network has not been built.");

    // ------------------------------------------------------------- text and codes

    /// <inheritdoc />
    protected override Tensor<T> PreprocessText(string text)
    {
        Guard.NotNull(text);
        var symbols = _options.TextSymbols ?? throw new InvalidOperationException(
            $"VoiceCraft reads phones, and the paper doesn't list its phone set. Set {nameof(VoiceCraftOptions)}.{nameof(VoiceCraftOptions.TextSymbols)} " +
            "to the phones of your training data, or pass phone ids to Predict.");
        string phones = _options.TextPhonemizer is null ? text : _options.TextPhonemizer(text);
        var parts = phones.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) throw new ArgumentException("The text contains no phones.", nameof(text));
        if (parts.Length > MaxTextTokens)
            throw new ArgumentException($"The text has {parts.Length} phones; {nameof(VoiceCraftOptions.MaxTextLength)} is {MaxTextTokens}.", nameof(text));
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string symbol in symbols) ids[symbol] = ids.Count;
        return IdTensor(Array.ConvertAll(parts, part => ids.TryGetValue(part, out int id) ? id : throw new ArgumentException(
            $"'{part}' is not in {nameof(VoiceCraftOptions.TextSymbols)}. To enter ordinary text, set {nameof(VoiceCraftOptions.TextPhonemizer)}.",
            nameof(text))));
    }

    private int[] Phones(Tensor<T> tokens)
    {
        var phones = RoundedIds(tokens);
        foreach (int id in phones)
            if (id < 0 || id >= _options.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokens), $"Phone {id} is outside [0, {_options.VocabSize}).");
        return phones;
    }

    // Frame-major codes [frames, K] as rows.
    private List<int[]> Frames(Tensor<T> codes, string name)
    {
        if (codes.Rank != 2 || codes.Shape[1] != _options.Codebooks)
            throw new ArgumentException($"Expected codes [frames, {_options.Codebooks}], got [{string.Join(", ", codes.Shape)}].", name);
        var flat = RoundedIds(codes);
        var frames = new List<int[]>(codes.Shape[0]);
        for (int f = 0; f < codes.Shape[0]; f++)
        {
            var row = new int[_options.Codebooks];
            Array.Copy(flat, f * _options.Codebooks, row, 0, _options.Codebooks);
            if (row.Any(c => c < 0 || c >= _options.CodebookSize))
                throw new ArgumentOutOfRangeException(name, $"Codes must lie in [0, {_options.CodebookSize}).");
            frames.Add(row);
        }
        return frames;
    }

    private Tensor<T> CodesTensor(IReadOnlyList<int[]> frames)
    {
        int k = _options.Codebooks;
        var flat = new int[frames.Count * k];
        for (int f = 0; f < frames.Count; f++) Array.Copy(frames[f], 0, flat, f * k, k);
        return new Tensor<int>(flat, new[] { frames.Count, k }).Cast<T>();
    }

    // ------------------------------------------------------------- generation

    /// <summary>
    /// Fills the masked spans of an arranged context: feeds the phones and the context, then for each span its mask token and
    /// the delayed rows the model writes, until the span's end marker has passed through every codebook.
    /// </summary>
    /// <param name="phones">The phones of the whole target transcript.</param>
    /// <param name="context">The arranged context (<see cref="VoiceCraftArrangement.ArrangeContext"/>).</param>
    /// <param name="spans">The number of masked spans in the context.</param>
    /// <param name="random">The source of the draws.</param>
    /// <param name="penalizeRepeats">Whether to apply <see cref="VoiceCraftOptions.RepetitionPenalty"/>.</param>
    /// <returns>The frames of each span, without the end marker.</returns>
    internal List<List<int[]>> Fill(IReadOnlyList<int> phones, IReadOnlyList<int[]> context, int spans, Random random, bool penalizeRepeats)
    {
        if (phones.Count == 0) throw new ArgumentException("The transcript has no phones.", nameof(phones));
        if (spans > _options.MaxSpans)
            throw new ArgumentException($"The model has {_options.MaxSpans} mask tokens; {spans} spans can't be filled.", nameof(spans));
        var network = Network;
        using var _ = new NoGradScope<T>();
        var cache = new VoiceCraftCache<T>();
        var prefix = context.Count == 0 ? network.EmbedPhones(phones, 0)
            : Engine.TensorConcatenate(new[] { network.EmbedPhones(phones, 0), network.EmbedRows(context, 0) }, 0);
        network.Forward(prefix, cache);
        int rowPosition = context.Count, k = _options.Codebooks;
        var filled = new List<List<int[]>>(spans);
        for (int m = 0; m < spans; m++)
        {
            var hidden = network.Forward(network.EmbedRows(new[] { _arrangement.MaskRow(m) }, rowPosition++), cache);
            var rows = new List<int[]>();
            int length = -1;   // L, known once codebook 1 writes the end marker
            for (int t = 0; ; t++)
            {
                var row = new int[k];
                for (int c = 1; c <= k; c++)
                {
                    int frame = t - c + 1;
                    if (frame < 1 || (length >= 0 && frame > length + 1)) row[c - 1] = _arrangement.Empty;
                    else if (length >= 0 && frame == length + 1) row[c - 1] = _arrangement.EndOfSpan;
                    else if (c == 1 && frame > _options.MaxGeneratedFrames) row[c - 1] = _arrangement.EndOfSpan;
                    else row[c - 1] = DrawCode(hidden, c - 1, frame, rows, penalizeRepeats, random);
                    if (c == 1 && row[0] == _arrangement.EndOfSpan && length < 0) length = frame - 1;
                }
                rows.Add(row);
                if (length >= 0 && t == length + k) break;
                hidden = network.Forward(network.EmbedRows(new[] { row }, rowPosition++), cache);
            }
            var frames = _arrangement.Undelay(rows);
            frames.RemoveAt(frames.Count - 1);
            filled.Add(frames);
        }
        return filled;
    }

    // One code of codebook c (from 0) for the given frame: codebook 0 may also end the span.
    private int DrawCode(Tensor<T> hidden, int codebook, int frame, IReadOnlyList<int[]> rows, bool penalizeRepeats, Random random)
    {
        int vocabulary = _arrangement.Vocabulary, size = _options.CodebookSize;
        var last = Engine.TensorSlice(hidden, new[] { hidden.Shape[0] - 1, 0 }, new[] { 1, hidden.Shape[1] });
        var logits = Engine.Reshape(Network.Logits(last, codebook), new[] { vocabulary });
        if (penalizeRepeats && _options.RepetitionPenalty > 0 && frame > 1)
        {
            // The code this codebook wrote for the previous frames, and how many times in a row.
            int Previous(int f) => rows[f + codebook][codebook];   // frame f (from 1) of codebook c sits in row f + c − 1
            int code = Previous(frame - 1), repeats = 0;
            for (int f = frame - 1; f >= 1 && Previous(f) == code; f--) repeats++;
            var shift = new T[vocabulary];
            shift[code] = NumOps.FromDouble(-_options.Temperature * Math.Log(1.0 + _options.RepetitionPenalty * repeats));
            logits = Engine.TensorAdd(logits, new Tensor<T>(shift, new[] { vocabulary }));
        }
        var ranges = codebook == 0 ? new[] { (0, size), (_arrangement.EndOfSpan, 1) } : new[] { (0, size) };
        return SpeechTokenSampler<T>.Draw(Engine, logits, vocabulary, ranges, _options.Temperature, _options.TopP, random);
    }

    /// <summary>
    /// Zero-shot speech (§3.4): an insertion edit at the end of the voice's recording. Samples
    /// <see cref="VoiceCraftOptions.SpeechCandidates"/> utterances with different seeds and returns the frames of the
    /// shortest (§5.1).
    /// </summary>
    internal List<int[]> Speak(IReadOnlyList<int> phones)
    {
        var promptFrames = new List<int[]>();
        IReadOnlyList<int> transcript = phones;
        if (Voice?.ReferenceCodecTokens is { } reference)
        {
            var promptPhones = Voice.ReferenceTokens ?? throw new InvalidOperationException(
                $"VoiceCraft continues the recording's transcript; set {nameof(TtsVoice<T>.ReferenceTokens)} on {nameof(Voice)} to its phones.");
            promptFrames = Frames(reference, nameof(Voice));
            transcript = Phones(promptPhones).Concat(phones).ToArray();
        }
        var context = _arrangement.ArrangeContext(promptFrames, new[] { new FrameSpan(promptFrames.Count, 0) });
        List<int[]>? best = null;
        for (int candidate = 0; candidate < _options.SpeechCandidates; candidate++)
        {
            var frames = Fill(transcript, context, 1, RandomHelper.CreateSeededRandom(unchecked(_options.SamplingSeed * 31 + candidate)), true)[0];
            if (best is null || frames.Count < best.Count) best = frames;
        }
        return best ?? new List<int[]>();
    }

    /// <summary>
    /// Edits a recording so that it says <paramref name="targetText"/> (§3.4, §5.1): the spans are widened by a margin, written
    /// anew and spliced back; everything else keeps its codes. The codec must be set.
    /// </summary>
    /// <param name="recording">The recording, <c>[samples]</c>, at the codec's sample rate.</param>
    /// <param name="targetText">The transcript of the whole recording after the edit, not only of the changed words.</param>
    /// <param name="spans">The parts whose words change, in order and without overlap, from a word alignment of the original
    /// transcript. A span of no length inserts.</param>
    /// <returns>The edited recording.</returns>
    /// <remarks><see cref="VoiceCraftOptions.EditMargins"/> sets the margins, one candidate each, and
    /// <see cref="VoiceCraftOptions.EditDiscardLongest"/> how many of the longest candidates are dropped before one is picked.
    /// The whole result is decoded from codes, so the unedited parts carry the codec's reconstruction error.</remarks>
    /// <exception cref="ArgumentException">Thrown when a span is out of order, overlaps another or leaves the recording.</exception>
    public Tensor<T> EditAudio(Tensor<T> recording, string targetText, IReadOnlyList<SpeechEditSpan> spans)
    {
        Guard.NotNull(recording);
        Guard.NotNull(spans);
        if (recording.Rank != 1 || recording.Length == 0)
            throw new ArgumentException($"Expected a recording [samples], got [{string.Join(", ", recording.Shape)}].", nameof(recording));
        CheckSeconds(spans, recording.Length / (double)Codec.SampleRate);
        var codes = EncodeToTokens(recording);
        return DecodeFromTokens(EditCodes(codes, targetText, ToFrames(spans, CodecFrameRate, codes.Shape[0])));
    }

    /// <summary>Edits a recording given as codec codes; see <see cref="EditAudio"/>. No codec is needed.</summary>
    /// <param name="recordingCodes">The recording's codes, <c>[frames, codebooks]</c>.</param>
    /// <param name="targetText">The transcript of the whole recording after the edit.</param>
    /// <param name="spans">The frames whose words change, in order and without overlap. A span of no frames inserts.</param>
    /// <returns>The edited codes, <c>[frames, codebooks]</c>.</returns>
    /// <exception cref="ArgumentException">Thrown when a span is out of order, overlaps another or leaves the recording.</exception>
    public Tensor<T> EditCodes(Tensor<T> recordingCodes, string targetText, IReadOnlyList<SpeechEditFrameSpan> spans)
    {
        Guard.NotNull(recordingCodes);
        Guard.NotNull(spans);
        var frames = Frames(recordingCodes, nameof(recordingCodes));
        var checkedSpans = CheckFrames(spans, frames.Count);
        var phones = Phones(PreprocessText(targetText));
        SetTrainingMode(false);
        return CodesTensor(Edit(phones, frames, checkedSpans));
    }

    private List<FrameSpan> CheckFrames(IReadOnlyList<SpeechEditFrameSpan> spans, int frames)
    {
        CheckCount(spans.Count);
        var result = new List<FrameSpan>(spans.Count);
        long end = 0;
        for (int i = 0; i < spans.Count; i++)
        {
            int start = spans[i].StartFrame, count = spans[i].FrameCount;
            if (start < 0 || count < 0)
                throw new ArgumentException($"Span {i} starts at frame {start} with {count} frames; neither may be negative.", nameof(spans));
            if ((long)start + count > frames)
                throw new ArgumentException($"Span {i} ends at frame {(long)start + count}; the recording has {frames} frames.", nameof(spans));
            if (i > 0 && start < end)
                throw new ArgumentException($"Span {i} starts at frame {start}, before span {i - 1} ends at {end}; give the spans in order and without overlap.", nameof(spans));
            end = (long)start + count;
            result.Add(new FrameSpan(start, count));
        }
        return result;
    }

    private void CheckSeconds(IReadOnlyList<SpeechEditSpan> spans, double duration)
    {
        CheckCount(spans.Count);
        for (int i = 0; i < spans.Count; i++)
        {
            double start = spans[i].StartSeconds, end = spans[i].EndSeconds;
            if (!(start >= 0) || !(end >= start))
                throw new ArgumentException($"Span {i} runs from {start} s to {end} s; it needs a start of at least 0 and an end that isn't before it.", nameof(spans));
            if (end > duration)
                throw new ArgumentException($"Span {i} ends at {end} s; the recording lasts {duration} s.", nameof(spans));
            if (i > 0 && start < spans[i - 1].EndSeconds)
                throw new ArgumentException($"Span {i} starts at {start} s, before span {i - 1} ends at {spans[i - 1].EndSeconds} s; give the spans in order and without overlap.", nameof(spans));
        }
    }

    private void CheckCount(int count)
    {
        if (count == 0) throw new ArgumentException("An edit needs at least one span.", "spans");
        if (count > _options.MaxSpans)
            throw new ArgumentException($"The model has {_options.MaxSpans} mask tokens ({nameof(VoiceCraftOptions.MaxSpans)}); it can't edit {count} spans at once.", "spans");
    }

    /// <summary>Checked spans in frames: every frame a span touches, or for an insertion the nearest frame boundary. Where two
    /// neighbouring spans touch the same frame, the first keeps it.</summary>
    internal static List<SpeechEditFrameSpan> ToFrames(IReadOnlyList<SpeechEditSpan> spans, double frameRate, int frames)
    {
        // A time that is a frame boundary up to rounding, such as 0.14 s × 50, counts as that boundary.
        const double tolerance = 1e-6;
        var result = new List<SpeechEditFrameSpan>(spans.Count);
        int previous = 0;
        foreach (var span in spans)
        {
            double from = span.StartSeconds * frameRate, to = span.EndSeconds * frameRate;
            bool inserts = span.EndSeconds <= span.StartSeconds;
            int start = (int)(inserts ? Math.Round(from) : Math.Floor(from + tolerance));
            int end = inserts ? start : (int)Math.Ceiling(to - tolerance);
            start = Math.Min(frames, Math.Max(previous, start));
            end = Math.Min(frames, Math.Max(start, end));
            result.Add(new SpeechEditFrameSpan(start, end - start));
            previous = end;
        }
        return result;
    }

    /// <summary>
    /// Speech editing (§3.4, §5.1): for each margin of <see cref="VoiceCraftOptions.EditMargins"/>, widens the spans by the
    /// margin on both sides, fills them for the target transcript and splices the result into the recording; discards the
    /// <see cref="VoiceCraftOptions.EditDiscardLongest"/> longest results and returns one of the rest at random.
    /// </summary>
    /// <param name="phones">The phones of the target transcript.</param>
    /// <param name="recording">The recording's frames.</param>
    /// <param name="spans">The frames to replace, in order and without overlap (from a word alignment of the original
    /// transcript).</param>
    internal List<int[]> Edit(IReadOnlyList<int> phones, IReadOnlyList<int[]> recording, IReadOnlyList<FrameSpan> spans)
    {
        var random = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        var results = new List<List<int[]>>(_options.EditMargins.Length);
        for (int run = 0; run < _options.EditMargins.Length; run++)
        {
            var widened = Widen(spans, (int)Math.Round(_options.EditMargins[run] * CodecFrameRate), recording.Count);
            var context = _arrangement.ArrangeContext(recording, widened);
            var filled = Fill(phones, context, widened.Count, RandomHelper.CreateSeededRandom(unchecked(_options.SamplingSeed * 31 + run)), false);
            results.Add(Splice(recording, widened, filled));
        }
        var kept = results.Select((r, i) => (r, i)).OrderBy(x => x.r.Count).ThenBy(x => x.i)
            .Take(results.Count - _options.EditDiscardLongest).ToList();
        return kept[random.Next(kept.Count)].r;
    }

    /// <summary>The spans widened by <paramref name="margin"/> frames on both sides, clipped to the recording, with spans
    /// that come to touch merged.</summary>
    internal static List<FrameSpan> Widen(IReadOnlyList<FrameSpan> spans, int margin, int frames)
    {
        var widened = new List<FrameSpan>();
        foreach (var span in spans)
        {
            int start = Math.Max(0, span.Start - margin), end = Math.Min(frames, span.End + margin);
            if (widened.Count > 0 && start <= widened[widened.Count - 1].End)
            {
                var previous = widened[widened.Count - 1];
                widened[widened.Count - 1] = new FrameSpan(previous.Start, Math.Max(previous.End, end) - previous.Start);
            }
            else widened.Add(new FrameSpan(start, end - start));
        }
        return widened;
    }

    /// <summary>The recording with each span replaced by its filled frames.</summary>
    internal static List<int[]> Splice(IReadOnlyList<int[]> recording, IReadOnlyList<FrameSpan> spans, IReadOnlyList<List<int[]>> filled)
    {
        var result = new List<int[]>();
        int position = 0;
        for (int m = 0; m < spans.Count; m++)
        {
            for (int f = position; f < spans[m].Start; f++) result.Add(recording[f]);
            result.AddRange(filled[m]);
            position = spans[m].End;
        }
        for (int f = position; f < recording.Count; f++) result.Add(recording[f]);
        return result;
    }

    /// <summary>Generates codes <c>[frames, codebooks]</c> from phone ids <c>[phones]</c> (or <c>[batch, frames, codebooks]</c>
    /// from <c>[batch, phones]</c>, padded with code 0).</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (input.Rank == 1) return CodesTensor(Speak(Phones(input)));
        if (input.Rank != 2)
            throw new ArgumentException($"Expected phones [phones] or [batch, phones], got [{string.Join(", ", input.Shape)}].", nameof(input));
        var outputs = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++) outputs.Add(CodesTensor(Speak(Phones(BatchRow(input, b)))));
        return PadAndStack(outputs, _options.Codebooks);
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> modelOutput) => DecodeFromTokens(modelOutput);

    private IAudioCodec<T> Codec => _codec ?? throw new InvalidOperationException(
        "This VoiceCraft has no codec. Pass one to the constructor to turn codes into audio, or use Predict for the codes.");

    /// <inheritdoc />
    /// <returns>The codes <c>[frames, codebooks]</c>.</returns>
    public Tensor<T> EncodeToTokens(Tensor<T> audio) => FrameMajorCodes(Codec.Encode(audio), _options.Codebooks);

    /// <inheritdoc />
    /// <param name="tokens">The codes <c>[frames, codebooks]</c>.</param>
    public Tensor<T> DecodeFromTokens(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        Frames(tokens, nameof(tokens));
        return Codec.Decode(LevelMajorCodes(tokens));
    }

    // -------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A token/mel pair has no codec codes, so it can't train this model.
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var (phones, rows) = Prepare(sample, _trainingRandom);
        TrainWithCustomObjective(IdTensor(phones), IdTensor(new[] { rows.Count }), (_, _) => Objective(phones, rows), _optimizer);
        return LastLoss ?? NumOps.Zero;
    }

    /// <inheritdoc />
    /// <remarks>The spans are drawn with <see cref="VoiceCraftOptions.SamplingSeed"/>, so equal parameters give equal values.</remarks>
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var (phones, rows) = Prepare(sample, RandomHelper.CreateSeededRandom(_options.SamplingSeed));
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            return Objective(phones, rows)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>The phones and the rearranged codes of a sample, with spans drawn as §5.1 describes.</summary>
    internal (int[] Phones, List<int[]> Rows) Prepare(TtsTrainingSample<T> sample, Random random)
    {
        var phones = Phones(sample.Tokens);
        if (phones.Length == 0) throw new ArgumentException("The sample has no phones.", nameof(sample));
        var codes = sample.CodecTokens ?? (sample.Audio is { } audio ? EncodeToTokens(audio)
            : throw new ArgumentException("Set the sample's CodecTokens or Audio.", nameof(sample)));
        var frames = Frames(codes, nameof(sample));
        if (frames.Count == 0) throw new ArgumentException("The recording has no frames.", nameof(sample));
        var spans = VoiceCraftArrangement.DrawSpans(frames.Count, _options.SpanCountMean, _options.MinSpans, _options.MaxSpans,
            _options.MaxSpanFrames, random);
        return (phones, _arrangement.Arrange(frames, spans));
    }

    /// <summary>Σ α_k L_k (§3.3): L_k is the mean cross-entropy of codebook k over the rows' codes, mask rows and [empty]
    /// not scored. Each row is predicted from the position before it, the first from the last phone.</summary>
    internal Tensor<T> Objective(IReadOnlyList<int> phones, IReadOnlyList<int[]> rows)
    {
        var network = Network;
        int p = phones.Count, r = rows.Count, vocabulary = _arrangement.Vocabulary;
        var x = Engine.TensorConcatenate(new[] { network.EmbedPhones(phones, 0), network.EmbedRows(rows, 0) }, 0);
        var hidden = network.Forward(x, null);
        var predicting = Engine.TensorSlice(hidden, new[] { p - 1, 0 }, new[] { r, _options.HiddenDim });
        Tensor<T>? total = null;
        for (int c = 0; c < _options.Codebooks; c++)
        {
            var picks = new List<int>();
            for (int i = 0; i < r; i++)
            {
                if (VoiceCraftArrangement.IsMask(rows[i]) || rows[i][c] == _arrangement.Empty) continue;
                picks.Add(i * vocabulary + rows[i][c]);
            }
            var logits = network.Logits(predicting, c);
            Tensor<T> loss;
            if (picks.Count == 0) loss = Engine.TensorMultiplyScalar(Engine.ReduceSum(logits, null), NumOps.Zero);
            else
            {
                var logProbabilities = Engine.Reshape(Engine.TensorLogSoftmax(logits, axis: 1), new[] { r * vocabulary, 1 });
                var picked = Engine.TensorIndexSelect(logProbabilities, new Tensor<int>(picks.ToArray(), new[] { picks.Count }), 0);
                loss = Engine.TensorMultiplyScalar(Engine.ReduceSum(picked, null), NumOps.FromDouble(-_options.CodebookWeights[c] / picks.Count));
            }
            total = total is null ? loss : Engine.TensorAdd(total, loss);
        }
        return total ?? throw new InvalidOperationException("VoiceCraft has no codebooks.");
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "VoiceCraft",
            Description = "VoiceCraft: Zero-Shot Speech Editing and Text-to-Speech in the Wild (Peng et al., 2024)",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "VoiceCraft";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata.AdditionalInfo["Codebooks"] = _options.Codebooks.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
