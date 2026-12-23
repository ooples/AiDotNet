using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.Interfaces;
using AiDotNet.TextToSpeech.Vocoders;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>XTTS-v2, a multilingual text-to-speech model that speaks in the voice of a short recording.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model" (Casanova et al. 2024, arXiv:2406.04904).</para>
/// <para><b>Verified against the paper only.</b> Written from this paper and the papers it builds on. It has not been compared with
/// the authors' program, and it can't read their weights.</para>
/// <para>
/// A GPT-2 decoder reads 32 vectors made from the recording, then the text, and writes audio codes. A HiFi-GAN decoder turns the
/// GPT-2 decoder's activations, not the codes, into 24 kHz audio; the speaker's embedding is added after every upsampling layer.
/// </para>
/// <para>
/// Training has three stages (<see cref="TrainingStage"/>). First the autoencoder that defines the codes. Then
/// <see cref="KeepMostUsedCodes"/> reduces its codebook, and the GPT-2 decoder learns to write the codes. Last, the HiFi-GAN decoder
/// is trained against discriminators, with the first two parts fixed. In the second stage a step averages the gradients of
/// <see cref="XTTSv2Options.BatchSize"/> times <see cref="XTTSv2Options.GradientAccumulationSteps"/> samples, 64 by default; in the
/// other two stages every sample is one step.
/// </para>
/// <para><b>What you must supply:</b> pretrained weights for the speaker encoder. It is never trained here. Load them with
/// <see cref="LoadSpeakerEncoder"/> before the last stage; with random weights, the speaker embedding and the speaker consistency
/// loss have no meaning.</para>
/// <para><b>Languages:</b> there is no language setting, because the paper doesn't say how the network is told the language. The
/// model speaks the languages of its training texts. The paper romanizes Korean, Japanese and Chinese text; do the same before you
/// pass such text.</para>
/// <para><b>For Beginners:</b> set <see cref="TtsModelBase{T}.Voice"/> to a few seconds of someone's speech and call
/// <see cref="TtsModelBase{T}.Synthesize"/>. A new model has random weights and must be trained first.</para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model",
    "https://arxiv.org/abs/2406.04904",
    Year = 2024,
    Authors = "Casanova et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-5, Beta1 = 0.9, Beta2 = 0.96, WeightDecay = 0.01,
                Source = "Casanova et al. 2024, Sec. 3.3: AdamW, betas 0.9 and 0.96, weight decay 0.01 on weights only, learning rate 5e-5, " +
                         "halved at steps 5000, 150000 and 300000.")]
public partial class XTTSv2<T> : TtsModelBase<T>, ITtsModel<T>, IEpochEndAware
{
    private readonly XTTSv2Options _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _trainingRandom;
    private readonly Dictionary<Part, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>> _optimizers = new();
    private readonly List<LayerBase<T>> _autoencoderLayers = new();
    private readonly List<LayerBase<T>> _languageLayers = new();
    private readonly Dictionary<Tensor<T>, Tensor<T>> _gradientSums = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _waitingSamples;
    private double _waitingLoss;
    private Network? _network;
    private Part? _training;
    private XTTSv2TrainingStage _stage;

    private enum Part
    {
        Autoencoder,
        LanguageModel,
        Decoder,
        Discriminators,
    }

    private sealed record Network(MelVqVae<T> Autoencoder, SpeechConditioningEncoder<T> Conditioning, CausalSpeechDecoder<T> Language,
        HiFiGanGenerator<T> Decoder, HiFiGanDiscriminators<T> Discriminators, HaspSpeakerEncoder<T> Speaker,
        DifferentiableMel<T> AnalysisMel, DifferentiableMel<T> OutputMel);

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for the paper's.</param>
    /// <param name="optimizer">The optimizer of every stage, or null for the paper's.</param>
    public XTTSv2(
        NeuralNetworkArchitecture<T> architecture,
        XTTSv2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new XTTSv2Options();
        _options.Validate();
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("XTTS-v2 builds the paper's network and can't use custom layers.", nameof(architecture));
        Options = _options;
        base.SampleRate = _options.SampleRate;
        base.HopSize = _options.HopSize;
        base.MelChannels = _options.MelChannels;
        base.HiddenDim = _options.HiddenDim;
        _optimizer = optimizer;
        _stage = _options.TrainingStage;
        _trainingRandom = NewRandom();
        InitializeLayers();
    }

    /// <inheritdoc />
    public int MaxTextLength => _options.MaxTextLength;

    /// <inheritdoc />
    protected override int MaxTextTokens => _options.MaxTextLength;

    /// <summary>The part the next training steps update. Changing it first makes a step with the samples still waiting for one.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The stage doesn't exist.</exception>
    public XTTSv2TrainingStage TrainingStage
    {
        get => _stage;
        set
        {
            if (!Enum.IsDefined(typeof(XTTSv2TrainingStage), value)) throw new ArgumentOutOfRangeException(nameof(value), value, "This stage doesn't exist.");
            if (value != _stage) CompleteTrainingStep();
            _stage = value;
        }
    }

    /// <inheritdoc />
    protected override TtsSupervision RequiredSupervision => TtsSupervision.ReferenceRecording;

    /// <inheritdoc />
    protected override TtsSupervision RequiredVoice => TtsSupervision.ReferenceRecording;

    /// <inheritdoc />
    /// <remarks>A step reads codes and segments that change with every sample, so it isn't compiled.</remarks>
    protected override bool SupportsFusedCompiledTraining => false;

    private Network Parts => _network ?? throw new InvalidOperationException("The network has not been built.");

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_network is not null) return;
        var o = _options;
        var random = NewRandom();
        var autoencoder = new MelVqVae<T>(Engine, _autoencoderLayers, new MelVqVaeConfiguration
        {
            MelChannels = o.MelChannels, TopWidth = o.AutoencoderTopWidth, BottomWidth = o.AutoencoderBottomWidth,
            ResidualBlocks = o.AutoencoderResidualBlocks, CodeWidth = o.CodeWidth, Codes = o.TrainedCodes, KeptCodes = o.KeptCodes,
            WeightAveraging = o.AutoencoderWeightAveraging,
        }, random);
        var conditioning = new SpeechConditioningEncoder<T>(Engine, _languageLayers, o.MelChannels, o.HiddenDim, o.NumEncoderLayers, o.NumHeads,
            o.ConditioningVectors, o.ResamplerLayers, random);
        var language = new CausalSpeechDecoder<T>(Engine, _languageLayers, new CausalSpeechDecoderConfiguration
        {
            Width = o.HiddenDim, Layers = o.NumDecoderLayers, Heads = o.NumHeads, TextTokens = o.VocabSize, AudioCodes = o.KeptCodes,
            MaxTextLength = o.MaxTextLength, MaxAudioLength = o.MaxAudioCodes,
        }, random);
        var decoder = new HiFiGanGenerator<T>(Engine, o.HiddenDim, o.DecoderWidth, o.UpsampleRates, o.UpsampleKernels, o.ResidualKernels,
            o.ResidualKernels.Select(_ => o.ResidualDilations).ToArray(), resblockType1: true, conditionChannels: o.SpeakerEmbeddingWidth,
            initialization: random, conditionInEachUpsamplingLayer: true, defaultInitialization: random, conditionInput: false);
        var discriminators = new HiFiGanDiscriminators<T>(Engine, new[] { 2, 3, 5, 7, 11 }, 3, widthDivisor: o.DiscriminatorWidthDivisor, initialization: random);
        var speaker = new HaspSpeakerEncoder<T>(Engine, o.SpeakerEmbeddingWidth, o.SpeakerEncoderChannels);
        _network = new Network(autoencoder, conditioning, language, decoder, discriminators, speaker,
            new DifferentiableMel<T>(Engine, o.AnalysisSampleRate, o.FftSize, o.HopSize, o.FftSize, o.MelChannels, 0, o.MelMaxFrequency),
            new DifferentiableMel<T>(Engine, o.SampleRate, o.FftSize, o.HopSize, o.FftSize, o.MelChannels, 0, o.SampleRate / 2.0));
        ComponentLayers.AddRange(_autoencoderLayers);
        ComponentLayers.AddRange(_languageLayers);
        ComponentLayers.AddRange(decoder.Layers);
        ComponentLayers.AddRange(discriminators.Layers);
        ComponentLayers.AddRange(speaker.Layers);
    }

    // The layers of every part, for tests of what a step changes.
    internal IReadOnlyDictionary<string, IReadOnlyList<LayerBase<T>>> ComponentParts() => new Dictionary<string, IReadOnlyList<LayerBase<T>>>
    {
        ["autoencoder"] = _autoencoderLayers, ["language"] = _languageLayers, ["decoder"] = Parts.Decoder.Layers,
        ["discriminators"] = Parts.Discriminators.Layers, ["speaker"] = Parts.Speaker.Layers,
    };

    // ------------------------------------------------------------- preparation

    /// <summary>Loads the pretrained H/ASP speaker encoder (Heo et al. 2020, arXiv:2009.14153).</summary>
    /// <param name="state">The encoder's tensors by name.</param>
    public void LoadSpeakerEncoder(IReadOnlyDictionary<string, Tensor<T>> state)
    {
        Guard.NotNull(state);
        Parts.Speaker.LoadState(state);
    }

    /// <summary>
    /// Ends the first training stage: counts the codes of <paramref name="recordings"/> and keeps the most used ones (Sec. 2 of the paper).
    /// </summary>
    /// <param name="recordings">Recordings <c>[samples]</c> at the model's sample rate, best the training set.</param>
    /// <exception cref="ArgumentException">There are no recordings.</exception>
    /// <remarks>
    /// <para>Call it once, after the autoencoder is trained. Calling it again renumbers the codes, and the GPT-2 decoder must then be
    /// trained again.</para>
    /// </remarks>
    public void KeepMostUsedCodes(IEnumerable<Tensor<T>> recordings)
    {
        Guard.NotNull(recordings);
        var uses = new long[_options.TrainedCodes];
        bool any = false;
        using (new NoGradScope<T>())
            foreach (var recording in recordings)
            {
                any = true;
                foreach (int code in Parts.Autoencoder.Assign(AnalysisMel(Waveform(recording, nameof(recordings))), averaged: true).Codes) uses[code]++;
            }
        if (!any) throw new ArgumentException("At least one recording is needed to count the codes.", nameof(recordings));
        Parts.Autoencoder.Keep(uses);
    }

    // ------------------------------------------------------------- synthesis

    /// <inheritdoc />
    protected override Tensor<T> PreprocessText(string text)
    {
        Guard.NotNull(text);
        var tokenizer = _options.TextTokenizer ?? throw new InvalidOperationException(
            $"XTTS-v2 reads text through a tokenizer. Set {nameof(XTTSv2Options)}.{nameof(XTTSv2Options.TextTokenizer)}, or pass token ids to Predict.");
        var ids = tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;
        if (ids.Count == 0) throw new ArgumentException("The text has no tokens.", nameof(text));
        return IdTensor(ids);
    }

    /// <inheritdoc />
    /// <remarks>Reads token ids <c>[tokens]</c> or <c>[batch, tokens]</c> and returns <c>[samples]</c> or <c>[batch, samples]</c>, where
    /// shorter recordings end in silence.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (input.Rank == 1) return Speak(RoundedIds(input));
        if (input.Rank != 2)
            throw new ArgumentException($"Expected token ids [tokens] or [batch, tokens], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var columns = Enumerable.Range(0, input.Shape[0]).Select(row =>
        {
            var audio = Speak(RoundedIds(BatchRow(input, row)));
            return Engine.Reshape(audio, new[] { audio.Length, 1 });
        }).ToList();
        var stacked = PadAndStack(columns, 1);
        return Engine.Reshape(stacked, new[] { stacked.Shape[0], stacked.Shape[1] });
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> modelOutput) => modelOutput;

    // The starting weights, the training segments and synthesis repeat themselves if the options have a seed or, failing
    // that, the architecture has one.
    private Random NewRandom() => (_options.Seed ?? Architecture.RandomSeed) is { } seed
        ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();

    private Tensor<T> Speak(int[] text)
    {
        var recording = Waveform(RequireVoice().ReferenceAudio, nameof(Voice));
        using var _ = new NoGradScope<T>();
        var (_, activations) = Write(Condition(recording), text, NewRandom());
        return Decode(Frames(activations), Speaker(recording));
    }

    // The conditioning vectors of the first seconds of a recording.
    internal Tensor<T> Condition(Tensor<T> recording)
    {
        int longest = (int)Math.Min(int.MaxValue, Math.Round(_options.ConditioningSeconds * _options.SampleRate));
        var part = recording.Length <= longest ? recording : Engine.TensorSlice(recording, new[] { 0 }, new[] { longest });
        var mel = AnalysisMel(part);
        return Parts.Conditioning.Forward(Engine.Reshape(mel, new[] { 1, mel.Shape[0], mel.Shape[1] }));
    }

    // Writes codes until the end token or the limit, and returns the activations [codes, width] each was drawn from.
    internal (int[] Codes, Tensor<T> Activations) Write(Tensor<T> conditioning, IReadOnlyList<int> text, Random random)
    {
        var language = Parts.Language;
        var codes = new List<int>();
        var activations = new List<Tensor<T>>();
        var cache = new CausalSpeechDecoderCache<T>();
        var x = Engine.TensorConcatenate(new[] { conditioning, language.EmbedText(language.WrapText(text)), language.EmbedAudio(new[] { language.BeginAudio }) }, 1);
        while (true)
        {
            var hidden = language.Forward(x, cache);
            var last = Engine.TensorSlice(hidden, new[] { 0, hidden.Shape[1] - 1, 0 }, new[] { 1, 1, _options.HiddenDim });
            // The first draw can't be the end token: a recording has at least one code.
            int next = Draw(language.AudioLogits(last).Cast<double>().ToArray(), codes, codes.Count > 0, random);
            if (next == language.EndAudio) break;
            codes.Add(next);
            activations.Add(Engine.Reshape(last, new[] { 1, _options.HiddenDim }));
            if (codes.Count == _options.MaxAudioCodes) break;
            x = language.EmbedAudio(new[] { next }, codes.Count);
        }
        return (codes.ToArray(), activations.Count == 1 ? activations[0] : Engine.TensorConcatenate(activations.ToArray(), 0));
    }

    // Repetition penalty (arXiv:1909.05858, Sec. 4.1, with negative scores multiplied instead of divided), temperature, top-k, top-p.
    internal int Draw(double[] logits, IReadOnlyCollection<int> written, bool mayEnd, Random random)
    {
        var scores = logits.Take(_options.KeptCodes).ToList();
        foreach (int code in written.Distinct())
            scores[code] = scores[code] > 0 ? scores[code] / _options.RepetitionPenalty : scores[code] * _options.RepetitionPenalty;
        var ids = Enumerable.Range(0, scores.Count).ToList();
        if (mayEnd)
        {
            scores.Add(logits[Parts.Language.EndAudio]);
            ids.Add(Parts.Language.EndAudio);
        }
        var best = Enumerable.Range(0, scores.Count).OrderByDescending(i => scores[i]).Take(_options.TopK).ToArray();
        double top = scores[best[0]];
        var candidates = best.Select(i => (Token: ids[i], Weight: Math.Exp((scores[i] - top) / _options.Temperature))).ToList();
        double total = candidates.Sum(c => c.Weight);
        candidates = candidates.Select(c => (c.Token, c.Weight / total)).ToList();
        HuggingFaceNucleusSampling.Retain(candidates, _options.TopP);
        double target = random.NextDouble() * candidates.Sum(c => c.Weight), running = 0;
        foreach (var (token, weight) in candidates)
        {
            running += weight;
            if (running > target) return token;
        }
        return candidates[candidates.Count - 1].Token;
    }

    // The activations [codes, width] stretched linearly to the decoder's frames, as [1, width, frames].
    internal Tensor<T> Frames(Tensor<T> activations)
    {
        int codes = activations.Shape[0], width = activations.Shape[1];
        var columns = Engine.Reshape(Engine.TensorPermute(activations, new[] { 1, 0 }), new[] { 1, width, codes });
        return Engine.Interpolate(columns, new[] { FrameCount(codes) }, InterpolateMode.Linear, false);
    }

    // A code covers four hops at the analysis rate; the decoder's frames are one hop at the output rate.
    internal int FrameCount(int codes) =>
        Math.Max(1, (int)Math.Round((double)codes * _options.CodeSamples / _options.AnalysisSampleRate * _options.SampleRate / _options.HopSize));

    // The waveform [samples] of frames [1, width, frames].
    private Tensor<T> Decode(Tensor<T> frames, Tensor<T> speaker)
    {
        var audio = Parts.Decoder.Forward(frames, Engine.Reshape(speaker, new[] { 1, speaker.Length, 1 }));
        return Engine.Reshape(audio, new[] { audio.Length });
    }

    private Tensor<T> Speaker(Tensor<T> audio) =>
        Parts.Speaker.Embed(AudioHelper<T>.ResampleBandLimited(Engine, audio, _options.SampleRate, HaspSpeakerEncoder<T>.SampleRate));

    private Tensor<T> AnalysisMel(Tensor<T> audio) =>
        Parts.AnalysisMel.Forward(_options.SampleRate == _options.AnalysisSampleRate ? audio
            : AudioHelper<T>.ResampleBandLimited(Engine, audio, _options.SampleRate, _options.AnalysisSampleRate));

    private Tensor<T> Waveform(Tensor<T>? audio, string name)
    {
        if (audio is null) throw new ArgumentException("A recording is needed.", name);
        if (!(audio.Rank == 1 || (audio.Rank == 2 && audio.Shape[0] == 1)))
            throw new ArgumentException($"Expected a recording [samples], got [{string.Join(", ", audio.Shape.ToArray())}].", name);
        // One code of audio, and enough samples to mirror at the ends of the spectrogram.
        int shortest = (int)Math.Ceiling((double)(_options.CodeSamples + _options.FftSize) * _options.SampleRate / _options.AnalysisSampleRate);
        if (audio.Length < shortest) throw new ArgumentException($"The recording has {audio.Length} samples; at least {shortest} are needed.", name);
        return Engine.Reshape(audio, new[] { audio.Length });
    }

    // ------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var audio = Waveform(sample.Audio, nameof(sample));
        switch (_stage)
        {
            case XTTSv2TrainingStage.AudioCodes:
            {
                Tensor<T> mel, vectors;
                int[] codes;
                using (new NoGradScope<T>())
                {
                    mel = AnalysisMel(audio);
                    (codes, vectors) = Parts.Autoencoder.Assign(mel);
                }
                var loss = Step(Part.Autoencoder, sample.Tokens, () => Parts.Autoencoder.Loss(mel, codes, _options.CommitmentWeight));
                using (new NoGradScope<T>())
                {
                    Parts.Autoencoder.UpdateCodebook(codes, vectors, _options.CodebookDecay);
                    Parts.Autoencoder.AverageWeights();
                }
                return loss;
            }
            case XTTSv2TrainingStage.LanguageModel:
            {
                var (recording, text, codes) = PrepareLanguage(sample, audio);
                return Accumulate(sample.Tokens, () => LanguageLoss(recording, text, codes));
            }
            default:
            {
                var segment = PrepareDecoder(sample, audio, _trainingRandom);
                Tensor<T> generated;
                using (new NoGradScope<T>()) generated = Decode(segment.Frames, segment.Speaker);
                Step(Part.Discriminators, sample.Tokens, () => DiscriminatorLoss(segment.Audio, generated));
                return Step(Part.Decoder, sample.Tokens, () => DecoderLoss(segment));
            }
        }
    }

    /// <inheritdoc />
    /// <remarks>The loss of the current <see cref="TrainingStage"/>. In the last stage it is the waveform decoder's, on the sample's first segment.</remarks>
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var audio = Waveform(sample.Audio, nameof(sample));
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            switch (_stage)
            {
                case XTTSv2TrainingStage.AudioCodes:
                    var mel = AnalysisMel(audio);
                    return Parts.Autoencoder.Loss(mel, Parts.Autoencoder.Assign(mel, averaged: true).Codes, _options.CommitmentWeight, averaged: true)[0];
                case XTTSv2TrainingStage.LanguageModel:
                    var (recording, text, codes) = PrepareLanguage(sample, audio);
                    return LanguageLoss(recording, text, codes)[0];
                default:
                    return DecoderLoss(PrepareDecoder(sample, audio, null))[0];
            }
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>Makes a step with the samples that are still waiting for one, for the end of an epoch or of the training.</summary>
    /// <returns>Their mean loss, or zero if none were waiting.</returns>
    public T CompleteTrainingStep()
    {
        ThrowIfDisposed();
        return _waitingSamples == 0 ? NumOps.Zero : StepOnWaiting(new Tensor<T>(new[] { 1 }));
    }

    // Makes the step for the samples left over, and lets the rates that fall per epoch fall.
    void IEpochEndAware.OnEpochEnd()
    {
        CompleteTrainingStep();
        if (_stage != XTTSv2TrainingStage.Decoder) return;
        foreach (var optimizer in new[] { OptimizerFor(Part.Decoder), OptimizerFor(Part.Discriminators) }.Distinct())
            (optimizer as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.OnEpochEnd();
    }

    // The current rates of the waveform decoder and its discriminators.
    internal (double Decoder, double Discriminators) DecoderLearningRates()
    {
        double Rate(Part part) => OptimizerFor(part) is GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> known
            ? known.GetCurrentLearningRate() : throw new InvalidOperationException("The supplied optimizer doesn't tell its learning rate.");
        return (Rate(Part.Decoder), Rate(Part.Discriminators));
    }

    // Adds a sample's gradients to the waiting ones, and makes a step once there are enough. Returns the sample's loss, or the
    // mean loss of the samples of the step.
    private T Accumulate(Tensor<T> key, Func<Tensor<T>> loss)
    {
        int needed = checked(_options.BatchSize * _options.GradientAccumulationSteps);
        if (needed == 1) return Step(Part.LanguageModel, key, loss);
        var parameters = ParametersOf(Part.LanguageModel).ToArray();
        T value;
        // The tape resets the current arena when it ends, so it gets one of its own.
        using (TensorArena.Create())
        using (var tape = new GradientTape<T>(Training.TrainingTapeOptions.Step))
        {
            var scalar = loss();
            value = scalar[0];
            double number = NumOps.ToDouble(value);
            if (double.IsNaN(number) || double.IsInfinity(number)) throw new InvalidOperationException("The training loss must be a finite number.");
            var gradients = tape.ComputeGradients(scalar, parameters);
            using var _ = new NoGradScope<T>();
            foreach (var parameter in parameters)
                if (gradients.TryGetValue(parameter, out var gradient))
                    _gradientSums[parameter] = _gradientSums.TryGetValue(parameter, out var sum)
                        ? Engine.TensorAdd(sum, gradient) : Engine.TensorAddScalar(gradient, NumOps.Zero);
            _waitingLoss += number;
            _waitingSamples++;
        }
        if (_waitingSamples >= needed) return StepOnWaiting(key);
        LastLoss = value;
        return value;
    }

    // The sum of every parameter times its mean gradient has exactly these gradients, so the ordinary step applies them.
    private T StepOnWaiting(Tensor<T> key)
    {
        double share = 1.0 / _waitingSamples;
        var mean = NumOps.FromDouble(_waitingLoss * share);
        var terms = _gradientSums.Select(pair => (Parameter: pair.Key, Gradient: Scale(pair.Value, share))).ToArray();
        _gradientSums.Clear();
        _waitingSamples = 0;
        _waitingLoss = 0;
        Step(Part.LanguageModel, key, () => Sum(terms.Select(term =>
            Engine.ReduceSum(Engine.TensorMultiply(term.Parameter, Engine.StopGradient(term.Gradient)), null))));
        LastLoss = mean;
        return mean;
    }

    private T Step(Part part, Tensor<T> key, Func<Tensor<T>> loss)
    {
        _training = part;
        try
        {
            return TrainWithCustomObjective(key, key, (_, _) => loss(), OptimizerFor(part));
        }
        finally
        {
            _training = null;
        }
    }

    // The recording to imitate, the text and the codes. The recording is another one of the same speaker if there is one (Tortoise, App. B.2).
    private (Tensor<T> Recording, int[] Text, int[] Codes) PrepareLanguage(TtsTrainingSample<T> sample, Tensor<T> audio)
    {
        if (Parts.Autoencoder.KeptCodes is null)
            throw new InvalidOperationException($"Call {nameof(KeepMostUsedCodes)} after the {nameof(XTTSv2TrainingStage.AudioCodes)} stage and before this one.");
        using var _ = new NoGradScope<T>();
        var recording = sample.SpeakerReference is null ? audio : Waveform(sample.SpeakerReference, nameof(sample));
        return (recording, RoundedIds(sample.Tokens), Parts.Autoencoder.AssignKept(AnalysisMel(audio)));
    }

    // The decoder's activations for a known text and known codes, split into the text's positions and the codes' positions.
    internal (Tensor<T> Text, Tensor<T> Audio) Read(Tensor<T> conditioning, int[] text, int[] codes)
    {
        var language = Parts.Language;
        int[] words = language.WrapText(text), sounds = language.WrapAudio(codes);
        int first = conditioning.Shape[1], width = _options.HiddenDim, inputs = sounds.Length - 1;
        var hidden = language.Forward(Engine.TensorConcatenate(new[]
        {
            conditioning, language.EmbedText(words), language.EmbedAudio(sounds.Take(inputs).ToArray()),
        }, 1));
        Tensor<T> Rows(int from, int count) => Engine.Reshape(Engine.TensorSlice(hidden, new[] { 0, from, 0 }, new[] { 1, count, width }), new[] { count, width });
        return (Rows(first, words.Length - 1), Rows(first + words.Length, inputs));
    }

    internal Tensor<T> LanguageLoss(Tensor<T> recording, int[] text, int[] codes)
    {
        var language = Parts.Language;
        var (words, sounds) = Read(Condition(recording), text, codes);
        var textLoss = TokenCrossEntropy(language.TextLogits(words), language.WrapText(text).Skip(1).ToArray());
        var audioLoss = TokenCrossEntropy(language.AudioLogits(sounds), language.WrapAudio(codes).Skip(1).ToArray());
        return Engine.TensorAdd(Scale(textLoss, _options.TextLossWeight), Scale(audioLoss, _options.AudioLossWeight));
    }

    private sealed record Segment(Tensor<T> Frames, Tensor<T> Speaker, Tensor<T> Audio);

    // A random part of the recording (its beginning without a stream) and the activations it belongs to.
    private Segment PrepareDecoder(TtsTrainingSample<T> sample, Tensor<T> audio, Random? random)
    {
        var (recording, text, codes) = PrepareLanguage(sample, audio);
        using var _ = new NoGradScope<T>();
        var (_, sounds) = Read(Condition(recording), text, codes);
        var frames = Frames(Engine.TensorSlice(sounds, new[] { 0, 0 }, new[] { codes.Length, _options.HiddenDim }));
        int hop = _options.HopSize, available = Math.Min(frames.Shape[2], audio.Length / hop);
        int count = Math.Min(available, _options.DecoderSegmentSamples / hop);
        int start = random is null ? 0 : random.Next(available - count + 1);
        return new Segment(Engine.TensorSlice(frames, new[] { 0, 0, start }, new[] { 1, _options.HiddenDim, count }), Speaker(recording),
            Engine.TensorSlice(audio, new[] { start * hop }, new[] { count * hop }));
    }

    // Least squares, summed over the discriminators (HiFi-GAN, Eq. 1).
    private Tensor<T> DiscriminatorLoss(Tensor<T> real, Tensor<T> generated)
    {
        var realScores = Parts.Discriminators.Forward(real);
        var generatedScores = Parts.Discriminators.Forward(generated);
        return Sum(realScores.Select((r, i) => Engine.TensorAdd(SquaredDistance(r.Score, 1.0), SquaredDistance(generatedScores[i].Score, 0.0))));
    }

    // Adversarial, feature matching and mel losses (HiFi-GAN, Eqs. 2 to 7) plus the speaker consistency loss (YourTTS, Eq. 1).
    private Tensor<T> DecoderLoss(Segment segment)
    {
        var generated = Decode(segment.Frames, segment.Speaker);
        List<(Tensor<T> Score, List<Tensor<T>> Features)> real;
        Tensor<T> realMel, realSpeaker;
        using (new NoGradScope<T>())
        {
            real = Parts.Discriminators.Forward(segment.Audio);
            realMel = Parts.OutputMel.Forward(segment.Audio);
            realSpeaker = Speaker(segment.Audio);
        }
        var judged = Parts.Discriminators.Forward(generated);
        var terms = new List<Tensor<T>>
        {
            Sum(judged.Select(j => SquaredDistance(j.Score, 1.0))),
            Scale(Sum(judged.SelectMany((j, d) => j.Features.Select((feature, l) => MeanDistance(feature, real[d].Features[l])))), _options.FeatureMatchingWeight),
            Scale(MeanDistance(Parts.OutputMel.Forward(generated), realMel), _options.MelLossWeight),
        };
        if (_options.SpeakerConsistencyWeight > 0)
        {
            // Both embeddings have length 1, so their product is the cosine similarity.
            var similarity = Engine.ReduceSum(Engine.TensorMultiply(Speaker(generated), realSpeaker), null);
            terms.Add(Scale(similarity, -_options.SpeakerConsistencyWeight));
        }
        return Sum(terms);
    }

    private Tensor<T> Sum(IEnumerable<Tensor<T>> terms) => terms.Aggregate((a, b) => Engine.TensorAdd(a, b));

    private Tensor<T> Scale(Tensor<T> x, double factor) => Engine.TensorMultiplyScalar(x, NumOps.FromDouble(factor));

    private Tensor<T> Mean(Tensor<T> x) => Scale(Engine.ReduceSum(x, null), 1.0 / x.Length);

    private Tensor<T> SquaredDistance(Tensor<T> x, double target)
    {
        var d = Engine.TensorAddScalar(x, NumOps.FromDouble(-target));
        return Mean(Engine.TensorMultiply(d, d));
    }

    private Tensor<T> MeanDistance(Tensor<T> x, Tensor<T> target) => Mean(Engine.TensorAbs(Engine.TensorSubtract(x, target)));

    // ------------------------------------------------------------- optimizers

    private IReadOnlyList<LayerBase<T>> LayersOf(Part part) => part switch
    {
        Part.Autoencoder => Parts.Autoencoder.TrainedLayers,
        Part.LanguageModel => _languageLayers,
        Part.Decoder => Parts.Decoder.Layers,
        _ => Parts.Discriminators.Layers,
    };

    private List<Tensor<T>> ParametersOf(Part part) =>
        Training.TapeTrainingStep<T>.CollectParameters(LayersOf(part).Cast<ILayer<T>>().ToList(), -1).ToList();

    /// <inheritdoc />
    /// <remarks>A step updates its own part only. The speaker encoder is never updated.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_training is not { } part) return parameters;
        var selected = new HashSet<Tensor<T>>(ParametersOf(part), TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(selected.Contains).ToList();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> OptimizerFor(Part part)
    {
        if (_optimizer is not null) return _optimizer;
        if (_optimizers.TryGetValue(part, out var existing)) return existing;
        var o = _options;
        var settings = new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { EnableGradientClipping = false };
        switch (part)
        {
            case Part.Autoencoder:
                // Tortoise, Table 1.
                settings.InitialLearningRate = o.AutoencoderLearningRate;
                settings.Beta1 = 0.9;
                settings.Beta2 = 0.9999;
                settings.WeightDecay = 0.01;
                break;
            case Part.LanguageModel:
                settings.InitialLearningRate = o.LearningRate;
                settings.Beta1 = 0.9;
                settings.Beta2 = 0.96;
                settings.WeightDecay = o.WeightDecay;
                settings.LearningRateScheduler = new MultiStepLRScheduler(o.LearningRate, o.LearningRateMilestones, o.LearningRateFactor);
                settings.SchedulerStepMode = SchedulerStepMode.StepPerBatch;
                // Decay on weights only: gains and biases are the parameters with one row.
                var parameters = ParametersOf(part);
                settings.MaskParameters = parameters;
                settings.WeightDecayMask = new Vector<T>(parameters
                    .SelectMany(p => Enumerable.Repeat(p.Shape[0] > 1 ? NumOps.One : NumOps.Zero, p.Length)).ToArray());
                break;
            default:
                settings.InitialLearningRate = o.DecoderLearningRate;
                settings.Beta1 = 0.8;
                settings.Beta2 = 0.99;
                settings.WeightDecay = 0.01;
                settings.LearningRateScheduler = new ExponentialLRScheduler(o.DecoderLearningRate, o.DecoderLearningRateDecay);
                settings.SchedulerStepMode = SchedulerStepMode.StepPerEpoch;
                break;
        }
        var optimizer = new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, settings);
        _optimizers[part] = optimizer;
        return optimizer;
    }

    /// <inheritdoc />
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        _optimizers.Clear();
        _gradientSums.Clear();
        _waitingSamples = 0;
        _waitingLoss = 0;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "XTTS-v2",
            Description = "XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model (Casanova et al., 2024)",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.NumDecoderLayers,
        };
        metadata.AdditionalInfo["Architecture"] = "XTTS-v2";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
