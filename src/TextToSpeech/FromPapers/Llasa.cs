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
using AiDotNet.Tokenization.Models;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// Llasa: a Llama language model that writes the codes of a single-codebook speech codec after the text it reads.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis" (Ye et al.
/// 2025, arXiv:2502.04128).</para>
/// <para><b>Verified against the paper only.</b> This class was written from the paper, the Llasa-1B model card and the
/// configuration published with the weights. It has not been compared with the authors' program. <see cref="LoadAuthorWeights"/>
/// reads the released checkpoint; its licence, CC-BY-NC-4.0, doesn't allow commercial use. Nothing is downloaded.</para>
/// <para>
/// A sequence is the text's tokens between two markers, then a marker that starts the speech, the speech codes and a marker
/// that ends them (§2.2 and §3.2.1: text left, speech right; the markers are the model card's). Training is next-token
/// prediction with the loss on the speech codes and the end marker only. Synthesis samples codes until the end marker or
/// <see cref="LlasaOptions.MaxSequenceLength"/>. With a <see cref="TtsModelBase{T}.Voice"/> whose
/// <see cref="TtsVoice{T}.ReferenceTokens"/> hold the transcript of a recording and whose
/// <see cref="TtsVoice{T}.ReferenceCodecTokens"/> hold its codes, the text follows that transcript and the codes continue
/// the recording's, which clones its voice (the model card's prompted synthesis). The paper's inference-time search is
/// <see cref="SynthesizeBestOfN"/> and <see cref="SynthesizeWithBeamSearch"/>, with a scorer you supply as the verifier.
/// </para>
/// <para><b>For Beginners:</b> give the model a codec (X-codec2 for Llasa) to hear the result; without one,
/// <see cref="TtsModelBase{T}.Predict"/> returns the codes.</para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis",
    "https://arxiv.org/abs/2502.04128",
    Year = 2025,
    Authors = "Ye et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, Schedule = LearningRateSchedulerType.LinearWarmup,
                WarmupFraction = 0.01, PostWarmupDecay = LinearWarmupScheduler.DecayMode.Cosine,
                Source = "Ye et al. 2025, Sec. 3.2.1: peak learning rate 5e-5, cosine schedule to 10 % after a warmup of 3 % of one of " +
                         "three epochs. The paper doesn't name the optimizer; AdamW is this library's choice.")]
public partial class Llasa<T> : TtsModelBase<T>, ICodecTts<T>
{
    private readonly LlasaOptions _options;
    private readonly IAudioCodec<T>? _codec;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private LlamaNetwork<T>? _network;

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for Llasa-1B's.</param>
    /// <param name="codec">The speech codec whose codes the model writes (X-codec2 for Llasa), or null to work on codes only.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's schedule.</param>
    public Llasa(
        NeuralNetworkArchitecture<T> architecture,
        LlasaOptions? options = null,
        IAudioCodec<T>? codec = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new LlasaOptions();
        _options.Validate();
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("Llasa builds the paper's network and can't use custom layers.", nameof(architecture));
        if (codec is not null && (codec.NumQuantizers != 1 || codec.CodebookSize != _options.SpeechCodebookSize))
            throw new ArgumentException(
                $"Llasa writes one codebook of {_options.SpeechCodebookSize} codes; the codec has {codec.NumQuantizers} of {codec.CodebookSize}.",
                nameof(codec));
        _codec = codec;
        Options = _options;
        base.SampleRate = codec?.SampleRate ?? _options.SampleRate;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        _optimizer = optimizer ?? CreatePaperOptimizer();
        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        int steps = _options.TrainingSteps;
        var schedule = new LinearWarmupScheduler(_options.LearningRate, Math.Max(1, (int)Math.Round(0.01 * steps)), steps,
            decayMode: LinearWarmupScheduler.DecayMode.Cosine, endLr: 0.1 * _options.LearningRate);
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay,
            trainingStepsOverride: steps, learningRateSchedulerOverride: schedule)
            ?? throw new InvalidOperationException("Llasa's training recipe could not be created.");
        // The paper doesn't clip gradients.
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.EnableGradientClipping = false;
        return optimizer;
    }

    /// <inheritdoc />
    public int MaxTextLength => _options.MaxTextLength;

    /// <inheritdoc />
    protected override int MaxTextTokens => _options.MaxTextLength;

    /// <inheritdoc />
    public int NumCodebooks => 1;

    /// <inheritdoc />
    public int CodebookSize => _options.SpeechCodebookSize;

    /// <inheritdoc />
    public int CodecFrameRate => _codec?.TokenFrameRate ?? _options.SampleRate / _options.HopSize;

    /// <inheritdoc />
    public override int CodecTokenCodebooks => 1;

    /// <inheritdoc />
    public override int CodecTokenVocabulary => _options.SpeechCodebookSize;

    /// <inheritdoc />
    protected override TtsSupervision RequiredSupervision => TtsSupervision.CodecTokens;

    // ------------------------------------------------------------- layout

    private int TextStart => _options.ResolvedTextStart;
    private int TextEnd => _options.ResolvedTextEnd;
    private int SpeechStart => _options.ResolvedSpeechStart;

    /// <summary>The id of the marker that ends the speech.</summary>
    internal int SpeechEnd => _options.ResolvedSpeechEnd;

    /// <summary>The id of speech code 0; code c is this plus c.</summary>
    internal int SpeechOffset => _options.ResolvedSpeechOffset;

    /// <summary>The prompt the model continues: the text between its markers, the speech marker and any prompt codes.</summary>
    internal int[] Prompt(IReadOnlyList<int> text, IReadOnlyList<int> promptCodes)
    {
        CheckText(text);
        CheckCodes(promptCodes);
        var ids = new List<int>(text.Count + promptCodes.Count + 3);
        ids.AddRange(_options.TextPrefixIds ?? Array.Empty<int>());
        ids.Add(TextStart);
        ids.AddRange(text);
        ids.Add(TextEnd);
        ids.AddRange(_options.SpeechPrefixIds ?? Array.Empty<int>());
        ids.Add(SpeechStart);
        foreach (int code in promptCodes) ids.Add(SpeechOffset + code);
        if (ids.Count >= _options.MaxSequenceLength)
            throw new ArgumentException(
                $"The prompt has {ids.Count} tokens; {nameof(LlasaOptions.MaxSequenceLength)} is {_options.MaxSequenceLength}.");
        return ids.ToArray();
    }

    /// <summary>A training sequence and its labels: the codes and the end marker are scored, everything before them is
    /// not (−100). The sequence is cropped to <see cref="LlasaOptions.MaxSequenceLength"/>.</summary>
    internal (int[] Ids, int[] Labels) TrainingSequence(IReadOnlyList<int> text, IReadOnlyList<int> codes)
    {
        if (codes.Count == 0) throw new ArgumentException("The recording has no codes.", nameof(codes));
        var prompt = Prompt(text, Array.Empty<int>());
        int length = Math.Min(prompt.Length + codes.Count + 1, _options.MaxSequenceLength);
        var ids = new int[length];
        var labels = new int[length];
        for (int i = 0; i < length; i++)
        {
            int s = i - prompt.Length;
            ids[i] = s < 0 ? prompt[i] : s < codes.Count ? SpeechOffset + codes[s] : SpeechEnd;
            labels[i] = s < 0 ? -100 : ids[i];
        }
        return (ids, labels);
    }

    private void CheckText(IReadOnlyList<int> text)
    {
        if (text.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        foreach (int id in text)
            if (id < 0 || id >= _options.TextVocabularySize)
                throw new ArgumentOutOfRangeException(nameof(text), $"Text token {id} is outside [0, {_options.TextVocabularySize}).");
    }

    private void CheckCodes(IReadOnlyList<int> codes)
    {
        foreach (int code in codes)
            if (code < 0 || code >= _options.SpeechCodebookSize)
                throw new ArgumentOutOfRangeException(nameof(codes), $"Speech code {code} is outside [0, {_options.SpeechCodebookSize}).");
    }

    // ------------------------------------------------------------- network

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_network is not null) return;
        var layers = new List<LayerBase<T>>();
        _network = new LlamaNetwork<T>(Engine, layers, new LlamaConfiguration
        {
            VocabSize = _options.VocabSize,
            Hidden = _options.HiddenDim,
            Layers = _options.NumDecoderLayers,
            Heads = _options.NumHeads,
            KeyValueHeads = _options.KeyValueHeads,
            Intermediate = _options.IntermediateSize,
            RmsEpsilon = _options.RmsEpsilon,
            RopeTheta = _options.RopeTheta,
            RopeScalingFactor = _options.RopeScalingFactor,
            TieWordEmbeddings = _options.TieWordEmbeddings,
        });
        // Llama's initialization: normal weights of standard deviation 0.02, norms at 1.
        _network.InitializeLikeReference(RandomHelper.CreateSeededRandom(Architecture.RandomSeed ?? _options.SamplingSeed));
        ComponentLayers.AddRange(layers);
    }

    private LlamaNetwork<T> Network => _network ?? throw new InvalidOperationException("Llasa's network has not been built.");

    private static int[,] Row(IReadOnlyList<int> ids)
    {
        var row = new int[1, ids.Count];
        for (int i = 0; i < ids.Count; i++) row[0, i] = ids[i];
        return row;
    }

    // ------------------------------------------------------------- synthesis

    /// <inheritdoc />
    protected override Tensor<T> PreprocessText(string text)
    {
        Guard.NotNull(text);
        var tokenizer = _options.TextTokenizer ?? throw new InvalidOperationException(
            $"Llasa reads text through its language model's tokenizer. Set {nameof(LlasaOptions)}.{nameof(LlasaOptions.TextTokenizer)}, " +
            "or pass token ids to Predict.");
        var ids = tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;
        if (ids.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        if (ids.Count > MaxTextTokens)
            throw new ArgumentException($"The text has {ids.Count} tokens; {nameof(LlasaOptions.MaxTextLength)} is {MaxTextTokens}.", nameof(text));
        return IdTensor(ids);
    }

    /// <summary>Generates speech codes, <c>[frames, 1]</c>, from text token ids <c>[tokens]</c> (or <c>[batch, frames, 1]</c>
    /// from <c>[batch, tokens]</c>, padded with code 0).</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (input.Rank == 1) return Codes(Generate(RoundedIds(input)));
        if (input.Rank != 2)
            throw new ArgumentException($"Expected text tokens [tokens] or [batch, tokens], got [{string.Join(", ", input.Shape)}].", nameof(input));
        var outputs = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++) outputs.Add(Codes(Generate(RoundedIds(BatchRow(input, b)))));
        return PadAndStack(outputs, 1);
    }

    private static Tensor<T> Codes(int[] codes) => new Tensor<T>(new[] { codes.Length, 1 },
        new Vector<T>(Array.ConvertAll(codes, c => MathHelper.GetNumericOperations<T>().FromDouble(c))));

    /// <summary>Samples codes after <paramref name="text"/> until the end marker or the sequence limit.</summary>
    internal int[] Generate(IReadOnlyList<int> text) =>
        Continue(PromptFor(text), Array.Empty<int>(), int.MaxValue, RandomHelper.CreateSeededRandom(_options.SamplingSeed)).Codes;

    /// <summary>The prompt for <paramref name="text"/>, after the transcript and codes of the
    /// <see cref="TtsModelBase{T}.Voice"/>'s recording when it has them.</summary>
    private int[] PromptFor(IReadOnlyList<int> text)
    {
        if (Voice?.ReferenceCodecTokens is not { } reference) return Prompt(text, Array.Empty<int>());
        var transcript = Voice.ReferenceTokens ?? throw new InvalidOperationException(
            $"Prompted synthesis continues the text of the recording; set {nameof(TtsVoice<T>.ReferenceTokens)} on {nameof(Voice)} " +
            "to the token ids of its transcript.");
        return Prompt(RoundedIds(transcript).Concat(text).ToArray(), RoundedIds(reference));
    }

    /// <summary>Samples up to <paramref name="steps"/> more tokens after <paramref name="prompt"/> and the codes
    /// <paramref name="written"/> so far: the codes with the new ones, and whether the end marker or the sequence limit
    /// was reached.</summary>
    internal (int[] Codes, bool Finished) Continue(int[] prompt, IReadOnlyList<int> written, int steps, Random random)
    {
        var network = Network;
        network.Training = false;
        using var _ = new NoGradScope<T>();
        var codes = new List<int>(written);
        var ids = prompt.Concat(written.Select(c => SpeechOffset + c)).ToArray();
        if (ids.Length >= _options.MaxSequenceLength) return (codes.ToArray(), true);
        var cache = new LlamaCache<T>();
        var logits = network.Forward(network.Embed(Row(ids)), null, null, cache, lastLogitsOnly: true).Logits
            ?? throw new InvalidOperationException("The decoder produced no logits.");
        for (int step = 0, length = ids.Length; step < steps; step++, length++)
        {
            int next = Draw(logits, random);
            if (next == SpeechEnd) return (codes.ToArray(), true);
            codes.Add(next - SpeechOffset);
            if (length + 1 == _options.MaxSequenceLength) return (codes.ToArray(), true);
            if (step + 1 == steps) break;
            logits = network.Forward(network.Embed(new[,] { { next } }), null, null, cache, lastLogitsOnly: true).Logits
                ?? throw new InvalidOperationException("The decoder produced no logits.");
        }
        return (codes.ToArray(), false);
    }

    /// <summary>Draws the next token among the speech codes and the end marker, with the temperature and top-p of the
    /// options. Text tokens and the other markers carry no loss in training, so they are never drawn.</summary>
    internal int Draw(Tensor<T> logits, Random random) => SpeechTokenSampler<T>.Draw(Engine, logits, _options.VocabSize,
        new[] { (SpeechEnd, 1), (SpeechOffset, _options.SpeechCodebookSize) }, _options.Temperature, _options.TopP, random);

    // ------------------------------------------------------------- search (§2.4)

    /// <summary>
    /// Best-of-N (§2.4, an output reward model): samples <paramref name="candidates"/> utterances independently and returns
    /// the audio that <paramref name="scorer"/> rates highest.
    /// </summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="candidates">How many utterances to sample (the paper matches the B × N of its beam search).</param>
    /// <param name="scorer">Rates a candidate's audio; higher is better (the paper uses speaker similarity, or the negative
    /// word error rate of a speech recognizer).</param>
    /// <returns>The chosen audio.</returns>
    public Tensor<T> SynthesizeBestOfN(string text, int candidates, Func<Tensor<T>, double> scorer)
    {
        Guard.NotNull(scorer);
        return Codec.Decode(LevelMajor(BestOfN(RoundedIds(PreprocessText(text)), candidates, Score(scorer))));
    }

    /// <summary>
    /// Beam search (§2.4 and §3.2.3, a process reward model): keeps <paramref name="beamWidth"/> partial utterances, extends
    /// each by <paramref name="tokensPerStep"/> codes into <paramref name="candidatesPerBeam"/> candidates, and keeps the
    /// <paramref name="beamWidth"/> that <paramref name="stepScorer"/> rates highest, until every beam has ended. With
    /// <paramref name="searchedCodes"/> the beam search stops after that many codes; each beam is then sampled to its end
    /// <paramref name="candidatesPerBeam"/> times and <paramref name="finalScorer"/> picks the result (the paper's partial
    /// process reward, n = 2 seconds).
    /// </summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="stepScorer">Rates the audio of a partial utterance; higher is better.</param>
    /// <param name="beamWidth">B, the beams kept (§3.2.3 evaluates up to 16).</param>
    /// <param name="candidatesPerBeam">N, the candidates each beam is extended into (§3.2.3: 16).</param>
    /// <param name="tokensPerStep">M, the codes added per step (§3.2.3: 25, half a second).</param>
    /// <param name="searchedCodes">The codes after which the beam search hands over to <paramref name="finalScorer"/>, or
    /// null to search to the end (§3.2.3's partial strategy uses 2 seconds, 100 codes).</param>
    /// <param name="finalScorer">Rates the finished utterances; null uses <paramref name="stepScorer"/>.</param>
    /// <returns>The chosen audio.</returns>
    public Tensor<T> SynthesizeWithBeamSearch(string text, Func<Tensor<T>, double> stepScorer, int beamWidth = 16,
        int candidatesPerBeam = 16, int tokensPerStep = 25, int? searchedCodes = null, Func<Tensor<T>, double>? finalScorer = null)
    {
        Guard.NotNull(stepScorer);
        return Codec.Decode(LevelMajor(BeamSearch(RoundedIds(PreprocessText(text)), Score(stepScorer), beamWidth, candidatesPerBeam,
            tokensPerStep, searchedCodes, Score(finalScorer ?? stepScorer))));
    }

    // A scorer of codes through the codec; an utterance without codes scores lowest.
    private Func<int[], double> Score(Func<Tensor<T>, double> scorer) => codes =>
    {
        if (codes.Length == 0) return double.NegativeInfinity;
        double value = scorer(Codec.Decode(LevelMajor(codes)));
        if (double.IsNaN(value)) throw new InvalidOperationException("The scorer returned NaN.");
        return value;
    };

    private static int[,] LevelMajor(int[] codes)
    {
        var row = new int[1, codes.Length];
        for (int f = 0; f < codes.Length; f++) row[0, f] = codes[f];
        return row;
    }

    // Candidate k samples with its own seed, so the candidates differ and a search is reproducible.
    private Random CandidateRandom(int step, int beam, int candidate) => RandomHelper.CreateSeededRandom(
        unchecked(_options.SamplingSeed * 1000003 + ((step * 7919) + beam) * 104729 + candidate));

    /// <summary>Best-of-N over codes.</summary>
    internal int[] BestOfN(IReadOnlyList<int> text, int candidates, Func<int[], double> score)
    {
        if (candidates < 1) throw new ArgumentOutOfRangeException(nameof(candidates), "Best-of-N needs at least one candidate.");
        var prompt = PromptFor(text);
        int[] best = Array.Empty<int>();
        double bestScore = double.NegativeInfinity;
        for (int k = 0; k < candidates; k++)
        {
            var codes = Continue(prompt, Array.Empty<int>(), int.MaxValue, CandidateRandom(0, 0, k)).Codes;
            double value = score(codes);
            if (k == 0 || value > bestScore)
            {
                best = codes;
                bestScore = value;
            }
        }
        return best;
    }

    /// <summary>Beam search over codes; see <see cref="SynthesizeWithBeamSearch"/>.</summary>
    internal int[] BeamSearch(IReadOnlyList<int> text, Func<int[], double> stepScore, int beamWidth, int candidatesPerBeam,
        int tokensPerStep, int? searchedCodes, Func<int[], double> finalScore)
    {
        if (beamWidth < 1) throw new ArgumentOutOfRangeException(nameof(beamWidth), "The beam search needs at least one beam.");
        if (candidatesPerBeam < 1) throw new ArgumentOutOfRangeException(nameof(candidatesPerBeam), "Each beam needs at least one candidate.");
        if (tokensPerStep < 1) throw new ArgumentOutOfRangeException(nameof(tokensPerStep), "Each step adds at least one code.");
        if (searchedCodes is < 0) throw new ArgumentOutOfRangeException(nameof(searchedCodes), "The searched codes can't be negative.");
        var prompt = PromptFor(text);
        var beams = new List<(int[] Codes, bool Finished, double Score)> { (Array.Empty<int>(), false, double.NegativeInfinity) };
        for (int step = 0; beams.Any(b => !b.Finished && (searchedCodes is not int limit || b.Codes.Length < limit)); step++)
        {
            var pool = new List<(int[] Codes, bool Finished, double Score)>();
            for (int b = 0; b < beams.Count; b++)
            {
                var beam = beams[b];
                if (beam.Finished || (searchedCodes is int limit && beam.Codes.Length >= limit))
                {
                    pool.Add(beam);
                    continue;
                }
                for (int k = 0; k < candidatesPerBeam; k++)
                {
                    var (codes, finished) = Continue(prompt, beam.Codes, tokensPerStep, CandidateRandom(step + 1, b, k));
                    pool.Add((codes, finished, stepScore(codes)));
                }
            }
            // The highest scores first; ties keep the earlier candidate.
            beams = pool.Select((c, i) => (c, i)).OrderByDescending(x => x.c.Score).ThenBy(x => x.i).Take(beamWidth)
                .Select(x => x.c).ToList();
        }
        if (searchedCodes is null) return beams.OrderByDescending(b => b.Score).First().Codes;
        // Hand over to the output reward: finish each beam N times and keep the best.
        int[] best = Array.Empty<int>();
        double bestScore = double.NegativeInfinity;
        bool any = false;
        for (int b = 0; b < beams.Count; b++)
            for (int k = 0; k < (beams[b].Finished ? 1 : candidatesPerBeam); k++)
            {
                var codes = beams[b].Finished ? beams[b].Codes
                    : Continue(prompt, beams[b].Codes, int.MaxValue, CandidateRandom(-1, b, k)).Codes;
                double value = finalScore(codes);
                if (!any || value > bestScore)
                {
                    best = codes;
                    bestScore = value;
                    any = true;
                }
            }
        return best;
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> modelOutput) => DecodeFromTokens(modelOutput);

    private IAudioCodec<T> Codec => _codec ?? throw new InvalidOperationException(
        "This Llasa has no codec. Pass one (X-codec2) to the constructor to turn codes into audio, or use Predict for the codes.");

    /// <inheritdoc />
    /// <returns>The codes <c>[frames, 1]</c>.</returns>
    public Tensor<T> EncodeToTokens(Tensor<T> audio)
    {
        var codes = Codec.Encode(audio);
        var frames = new int[codes.GetLength(1)];
        for (int f = 0; f < frames.Length; f++) frames[f] = codes[0, f];
        return Codes(frames);
    }

    /// <inheritdoc />
    /// <param name="tokens">The codes <c>[frames, 1]</c> or <c>[frames]</c>.</param>
    public Tensor<T> DecodeFromTokens(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        if (!(tokens.Rank == 1 || (tokens.Rank == 2 && tokens.Shape[1] == 1)))
            throw new ArgumentException($"Expected codes [frames, 1], got [{string.Join(", ", tokens.Shape)}].", nameof(tokens));
        var codes = RoundedIds(tokens);
        CheckCodes(codes);
        var row = new int[1, codes.Length];
        for (int f = 0; f < codes.Length; f++) row[0, f] = codes[f];
        return Codec.Decode(row);
    }

    // -------------------------------------------------------------- weights

    /// <summary>
    /// Loads a Hugging Face <c>LlamaForCausalLM</c> checkpoint into the network, such as the <c>model.safetensors</c> of
    /// Llasa-1B. Nothing is downloaded.
    /// </summary>
    /// <remarks>The options must describe the checkpoint. For the released Llasa-1B: <see cref="LlasaOptions.VocabSize"/>
    /// 193,800, <see cref="LlasaOptions.TextStartId"/> 128,258, <see cref="LlasaOptions.TextEndId"/> 128,259,
    /// <see cref="LlasaOptions.SpeechStartId"/> 128,260, <see cref="LlasaOptions.SpeechEndId"/> 128,261 and
    /// <see cref="LlasaOptions.SpeechTokenOffset"/> 128,264, the ids of its published tokenizer configuration; the other
    /// defaults are its configuration. Its prompt wraps the text in Llama 3's chat template; set
    /// <see cref="LlasaOptions.TextPrefixIds"/> and <see cref="LlasaOptions.SpeechPrefixIds"/> to it. The weights are licensed CC-BY-NC-4.0.</remarks>
    /// <param name="path">The checkpoint file (<c>.safetensors</c>, <c>.pt</c> or <c>.pth</c>).</param>
    public void LoadAuthorWeights(string path)
    {
        Guard.NotNull(path);
        using var checkpoint = AiDotNet.ModelLoading.TorchCheckpointFile.Open(path);
        Network.LoadTorchWeights(checkpoint);
    }

    // -------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A token/mel pair has no speech codes, so it can't train this model.
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var (ids, labels) = Prepare(sample);
        Network.Training = true;
        TrainWithCustomObjective(IdTensor(ids), IdTensor(labels.Select(l => Math.Max(l, 0)).ToArray()),
            (_, _) => Objective(ids, labels), _optimizer);
        return LastLoss ?? NumOps.Zero;
    }

    /// <inheritdoc />
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var (ids, labels) = Prepare(sample);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        Network.Training = false;
        try
        {
            using var _ = new NoGradScope<T>();
            return Objective(ids, labels)[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    private (int[] Ids, int[] Labels) Prepare(TtsTrainingSample<T> sample)
    {
        var text = RoundedIds(sample.Tokens);
        int[] codes;
        if (sample.CodecTokens is { } tokens)
        {
            if (!(tokens.Rank == 1 || (tokens.Rank == 2 && tokens.Shape[1] == 1)))
                throw new ArgumentException($"Llasa's codes are one codebook, [frames, 1]; got [{string.Join(", ", tokens.Shape)}].", nameof(sample));
            codes = RoundedIds(tokens);
        }
        else
        {
            var audio = sample.Audio ?? throw new ArgumentException("Set the sample's CodecTokens or Audio.", nameof(sample));
            codes = RoundedIds(EncodeToTokens(audio));
        }
        CheckCodes(codes);
        return TrainingSequence(text, codes);
    }

    /// <summary>The mean cross-entropy of the next token over the scored positions (§2.2).</summary>
    private Tensor<T> Objective(int[] ids, int[] labels)
    {
        var network = Network;
        var (_, logits) = network.ForwardWithLogits(network.Embed(Row(ids)));
        return network.CausalLmLoss(logits, Row(labels));
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "Llasa",
            Description = "Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis (Ye et al., 2025)",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "Llasa";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata.AdditionalInfo["SpeechCodebookSize"] = _options.SpeechCodebookSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
