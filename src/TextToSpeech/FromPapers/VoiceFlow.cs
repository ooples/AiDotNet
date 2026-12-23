using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// VoiceFlow: turns phones into a mel spectrogram by rectified flow matching.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "VoiceFlow: Efficient Text-to-Speech with Rectified Flow Matching" (Guo et al., ICASSP 2024,
/// arXiv:2309.05027). Its network is that of Grad-TTS (Popov et al. 2021, arXiv:2105.06337).</para>
/// <para><b>Verified against the paper only.</b> This class was written from the two papers. It has not been compared with the
/// authors' program and doesn't load their weights.</para>
/// <para>
/// The text encoder and the duration predictor give each phone a latent vector and a length; repeating the vectors gives the
/// condition y. The estimator u_θ(x_t, y, t) is trained to equal x₁ − x₀ on x_t ~ N(t x₁ + (1 − t) x₀, σ² I) with x₀ ~ N(0, I)
/// and the mel spectrogram x₁ (Eq. 4–5), together with the mean squared error of the log-durations. Synthesis solves
/// dx = u_θ dt from noise with Euler steps (Eq. 6). <see cref="VoiceFlowOptions.RectificationStartStep"/> adds the
/// rectification of §3.2, which trains the flow again on its own noise and result pairs so that few steps suffice.
/// </para>
/// <para><b>For Beginners:</b> the model starts from random noise and moves it, in a few steps, to a picture of the sound (a
/// mel spectrogram). A vocoder such as HiFi-GAN then makes audio from it. Training needs the length of every phone, which a
/// forced aligner provides.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 100, outputSize: 80);
/// var model = new VoiceFlow&lt;double&gt;(architecture, new VoiceFlowOptions
/// {
///     VocabSize = 4,
///     TextSymbols = new[] { "HH", "AH", "L", "OW" },
/// });
/// Tensor&lt;double&gt; mel = model.TextToMel("HH AH L OW");   // untrained: noise until it is trained
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "VoiceFlow: Efficient Text-to-Speech with Rectified Flow Matching",
    "https://arxiv.org/abs/2309.05027",
    Year = 2023,
    Authors = "Guo et al."
)]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.0001,
                Source = "Guo et al. 2023, Sec. 4.1 trains with Grad-TTS's configuration; Popov et al. 2021, Sec. 4: Adam, learning rate 0.0001.")]
public partial class VoiceFlow<T> : TtsModelBase<T>, IAcousticModel<T>
{
    private readonly VoiceFlowOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly Random _trainingRandom;
    private VoiceFlowNetwork<T>? _network;

    // Rectification: the completed steps and the frozen flow that generates the pairs. Both are saved with the model; the
    // network that runs the frozen parameters is rebuilt from them.
    private int _completedSteps;
    private Vector<T>? _rectificationTeacher;
    private VoiceFlowNetwork<T>? _teacherNetwork;

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for the paper's.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's Adam.</param>
    public VoiceFlow(
        NeuralNetworkArchitecture<T> architecture,
        VoiceFlowOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new VoiceFlowOptions();
        _options.Validate();
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("VoiceFlow builds the paper's network and can't use custom layers.", nameof(architecture));
        Options = _options;
        base.SampleRate = _options.SampleRate;
        base.MelChannels = _options.MelChannels;
        base.HopSize = _options.HopSize;
        base.HiddenDim = _options.HiddenDim;
        _trainingRandom = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        _optimizer = optimizer ?? CreatePaperOptimizer();
        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        var optimizer = PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
            learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
            ?? throw new InvalidOperationException("VoiceFlow's Adam recipe could not be created.");
        // Neither paper clips gradients.
        if (optimizer.GetOptions() is GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> settings)
            settings.EnableGradientClipping = false;
        return optimizer;
    }

    /// <inheritdoc />
    public int MaxTextLength => _options.MaxTextLength;

    /// <inheritdoc />
    public int FftSize => _options.FftSize;

    /// <inheritdoc />
    protected override int MaxTextTokens => _options.MaxTextLength;

    /// <inheritdoc />
    protected override int TargetFftSize => _options.FftSize;

    /// <inheritdoc />
    protected override int TargetWindowSize => _options.WindowSize;

    /// <inheritdoc />
    /// <remarks>§3.1 learns durations from a forced alignment.</remarks>
    protected override TtsSupervision RequiredSupervision =>
        _options.NumSpeakers > 1 ? TtsSupervision.Durations | TtsSupervision.SpeakerId : TtsSupervision.Durations;

    /// <inheritdoc />
    protected override TtsSupervision RequiredVoice =>
        _options.NumSpeakers > 1 ? TtsSupervision.SpeakerId : TtsSupervision.None;

    /// <summary>Whether the flow is being trained on its own noise and result pairs (§3.2).</summary>
    public bool IsRectifying => _rectificationTeacher is not null;

    /// <summary>Generates a mel spectrogram, <c>[frames, mel]</c>, from text.</summary>
    /// <param name="text">The text, or phones separated by spaces when no
    /// <see cref="VoiceFlowOptions.TextPhonemizer"/> is set.</param>
    public Tensor<T> TextToMel(string text) => Synthesize(text);

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_network is not null) return;
        _network = new VoiceFlowNetwork<T>(Engine, _options);
        AddEncoderDecoderLayers(_network.EncoderLayers, Array.Empty<ILayer<T>>());
        ComponentLayers.AddRange(_network.ComponentLayers);
    }

    private VoiceFlowNetwork<T> Network =>
        _network ?? throw new InvalidOperationException("VoiceFlow's network has not been built.");

    /// <inheritdoc />
    protected override Tensor<T> PreprocessText(string text)
    {
        Guard.NotNull(text);
        var symbols = _options.TextSymbols ?? throw new InvalidOperationException(
            $"VoiceFlow reads phones, and the paper doesn't list its phone set. Set {nameof(VoiceFlowOptions)}.{nameof(VoiceFlowOptions.TextSymbols)} " +
            "to the phones of your training data, or pass phone ids to Predict.");
        string phones = _options.TextPhonemizer is null ? text : _options.TextPhonemizer(text);
        var parts = phones.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) throw new ArgumentException("The text contains no phones.", nameof(text));
        if (parts.Length > MaxTextTokens)
            throw new ArgumentException($"The text has {parts.Length} phones; {nameof(VoiceFlowOptions.MaxTextLength)} is {MaxTextTokens}.", nameof(text));
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string symbol in symbols) ids[symbol] = ids.Count;
        return IdTensor(Array.ConvertAll(parts, part => ids.TryGetValue(part, out int id) ? id : throw new ArgumentException(
            $"'{part}' is not in {nameof(VoiceFlowOptions.TextSymbols)}. To enter ordinary text, set {nameof(VoiceFlowOptions.TextPhonemizer)}.",
            nameof(text))));
    }

    private Tensor<T>? Speaker(int? id)
    {
        if (_options.NumSpeakers == 1) return null;
        int speaker = id ?? throw new ArgumentException("A model with several speakers needs a speaker id.");
        if (speaker < 0 || speaker >= _options.NumSpeakers)
            throw new ArgumentOutOfRangeException(nameof(id), $"Speaker {speaker} is not in 0 … {_options.NumSpeakers - 1}.");
        return IdTensor(new[] { speaker });
    }

    // ------------------------------------------------------------- synthesis

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetTrainingMode(false);
        if (input.Rank == 1) return SynthesizeOne(input);
        if (input.Rank != 2)
            throw new ArgumentException($"Expected phones [phones] or [batch, phones], got [{string.Join(", ", input.Shape)}].", nameof(input));
        var outputs = new List<Tensor<T>>(input.Shape[0]);
        for (int b = 0; b < input.Shape[0]; b++) outputs.Add(SynthesizeOne(BatchRow(input, b)));
        return PadAndStack(outputs, _options.MelChannels);
    }

    private Tensor<T> SynthesizeOne(Tensor<T> tokens)
    {
        using var _ = new NoGradScope<T>();
        var speaker = Speaker(_options.NumSpeakers > 1 ? RequireVoice().SpeakerId : null);
        var (hidden, condition) = Network.Encode(tokens, speaker);
        var durations = CeilScaledDurations(Network.LogDurations(hidden), _options.LengthScale);
        long total = durations.Sum(d => (long)d);
        if (total == 0) durations[durations.Length - 1] = 1;
        if (total > _options.MaxMelLength)
            throw new InvalidOperationException(
                $"The predicted durations give {total} frames; {nameof(VoiceFlowOptions.MaxMelLength)} is {_options.MaxMelLength}.");
        var random = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        var y = LengthRegulator.Expand(condition, durations);
        var noise = SeededNoiseTensors.StandardNormal<T>(new[] { y.Shape[0], _options.MelChannels }, random);
        return Solve(Network, noise, y, _options.SamplingSteps);
    }

    // Pads to the U-Net's frame multiple, solves the ODE and removes the padding.
    private Tensor<T> Solve(VoiceFlowNetwork<T> network, Tensor<T> noise, Tensor<T> y, int steps)
    {
        int frames = y.Shape[0], padded = PaddedLength(frames);
        var x = network.Solve(Pad(noise, padded), Pad(y, padded), steps, PaddedFrameMask(frames, padded));
        return frames == padded ? x : Engine.TensorSlice(x, new[] { 0, 0 }, new[] { frames, _options.MelChannels });
    }

    private int PaddedLength(int frames)
    {
        int multiple = _options.FrameMultiple;
        return (frames + multiple - 1) / multiple * multiple;
    }

    private Tensor<T> Pad(Tensor<T> x, int length) => x.Shape[0] == length ? x
        : Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { length - x.Shape[0], x.Shape[1] }) }, 0);

    // -------------------------------------------------------------- training

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A token/mel pair has no durations, so it can't train this model.
        ThrowIfTokenMelTrainingUnsupported();
        return false;
    }

    /// <inheritdoc />
    protected override T TrainOnSample(TtsTrainingSample<T> sample)
    {
        var (tokens, mel, durations) = Prepare(sample);
        var speaker = Speaker(sample.SpeakerId);
        if (_rectificationTeacher is null && _completedSteps >= _options.RectificationStartStep)
            _rectificationTeacher = Network.CopyParameters();
        var pair = Endpoints(tokens, mel, durations, speaker, _trainingRandom);
        var draw = DrawStep(mel.Shape[0], _trainingRandom);
        TrainWithCustomObjective(tokens, pair.X1,
            (phones, x1) => Objective(phones, pair.X0, x1, durations, speaker, draw), _optimizer);
        _completedSteps++;
        return LastLoss ?? NumOps.Zero;
    }

    /// <inheritdoc />
    /// <remarks>The random draws come from <see cref="VoiceFlowOptions.SamplingSeed"/>, so equal parameters give equal
    /// values.</remarks>
    public override T EvaluateTrainingObjective(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        var (tokens, mel, durations) = Prepare(sample);
        var speaker = Speaker(sample.SpeakerId);
        var random = RandomHelper.CreateSeededRandom(_options.SamplingSeed);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new NoGradScope<T>();
            var pair = Endpoints(tokens, mel, durations, speaker, random);
            return Objective(tokens, pair.X0, pair.X1, durations, speaker, DrawStep(mel.Shape[0], random))[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    private (Tensor<T> Tokens, Tensor<T> Mel, int[] Durations) Prepare(TtsTrainingSample<T> sample)
    {
        var tokens = sample.Tokens.Rank == 2 && sample.Tokens.Shape[0] == 1
            ? Engine.Reshape(sample.Tokens, new[] { sample.Tokens.Shape[1] }) : sample.Tokens;
        var mel = DeriveAcousticTargets(sample).Mel;
        if (mel.Rank == 3 && mel.Shape[0] == 1) mel = Engine.Reshape(mel, new[] { mel.Shape[1], mel.Shape[2] });
        var durations = sample.Durations ?? throw new ArgumentException(
            "VoiceFlow learns durations from a forced alignment; set Durations on the sample.", nameof(sample));
        if (tokens.Rank != 1 || mel.Rank != 2 || mel.Shape[1] != _options.MelChannels)
            throw new ArgumentException($"Expected phones [phones] and a mel spectrogram [frames, {_options.MelChannels}].", nameof(sample));
        if (durations.Length != tokens.Shape[0] || durations.Any(d => d < 0) || durations.Sum() != mel.Shape[0])
            throw new ArgumentException(
                $"Need one duration per phone ({tokens.Shape[0]}), none negative, adding up to the {mel.Shape[0]} mel frames; " +
                $"got {durations.Length} adding up to {durations.Sum()}.", nameof(sample));
        return (tokens, mel, durations);
    }

    /// <summary>The path's endpoints for a whole utterance: fresh noise and the recording, or, while rectifying, the
    /// utterance's own noise and what the frozen flow makes of it (Algorithm 1, lines 10–14).</summary>
    private (Tensor<T> X0, Tensor<T> X1) Endpoints(Tensor<T> tokens, Tensor<T> mel, int[] durations, Tensor<T>? speaker, Random random)
    {
        if (_rectificationTeacher is null)
            return (SeededNoiseTensors.StandardNormal<T>(mel._shape, random), mel);
        using var _ = new NoGradScope<T>();
        var x0 = SeededNoiseTensors.StandardNormal<T>(mel._shape, RandomHelper.CreateSeededRandom(UtteranceSeed(tokens, durations)));
        var teacher = _teacherNetwork ??= RestoreTeacher(_rectificationTeacher);
        var y = LengthRegulator.Expand(teacher.Encode(tokens, speaker).Condition, durations);
        return (x0, Solve(teacher, x0, y, _options.RectificationSamplingSteps));
    }

    // FNV-1a over the phones and durations: the same utterance always gets the same noise.
    private int UtteranceSeed(Tensor<T> tokens, int[] durations)
    {
        uint hash = 2166136261;
        foreach (int value in RoundedIds(tokens).Concat(durations).Append(_options.SamplingSeed))
            hash = unchecked((hash ^ (uint)value) * 16777619);
        return unchecked((int)(hash & 0x7FFFFFFF));
    }

    private VoiceFlowNetwork<T> RestoreTeacher(Vector<T> parameters)
    {
        var teacher = new VoiceFlowNetwork<T>(Engine, _options);
        foreach (var layer in teacher.EncoderLayers) layer.SetTrainingMode(false);
        foreach (var layer in teacher.ComponentLayers) layer.SetTrainingMode(false);
        // Some layers learn their sizes from the first input.
        int frames = _options.FrameMultiple;
        var (hidden, condition) = teacher.Encode(IdTensor(new[] { 0 }), Speaker(0));
        teacher.LogDurations(hidden);
        teacher.Field(new Tensor<T>(new[] { frames, _options.MelChannels }), LengthRegulator.Expand(condition, new[] { frames }), 0.0,
            PaddedFrameMask(frames, frames));
        teacher.LoadParameters(parameters);
        return teacher;
    }

    private sealed record StepDraw(double Time, int Offset, int Length, Tensor<T> PathNoise);

    private StepDraw DrawStep(int frames, Random random)
    {
        double time = random.NextDouble();
        int length = Math.Min(frames, _options.SegmentFrames);
        int offset = random.Next(frames - length + 1);
        return new StepDraw(time, offset, length,
            SeededNoiseTensors.StandardNormal<T>(new[] { length, _options.MelChannels }, random, _options.Sigma));
    }

    /// <summary>L_FM + L_dur (§3.1): the mean of (u_θ(x_t, y, t) − (x₁ − x₀))² over the segment, with
    /// x_t = t x₁ + (1 − t) x₀ + σ ε, plus the mean squared error of the phones' log-durations.</summary>
    private Tensor<T> Objective(Tensor<T> tokens, Tensor<T> x0, Tensor<T> x1, int[] durations, Tensor<T>? speaker, StepDraw draw)
    {
        var (hidden, condition) = Network.Encode(tokens, speaker);
        // Popov et al. §3: the duration loss doesn't reach the encoder.
        var durationError = Engine.TensorSubtract(Network.LogDurations(DetachTensor(hidden)), LogDurationTarget(durations, 1e-8));
        var durationLoss = MeanSquare(durationError, durations.Length);

        int channels = _options.MelChannels, padded = PaddedLength(draw.Length);
        Tensor<T> Segment(Tensor<T> whole) => Engine.TensorSlice(whole, new[] { draw.Offset, 0 }, new[] { draw.Length, channels });
        var start = Segment(x0);
        var end = Segment(x1);
        var y = Segment(LengthRegulator.Expand(condition, durations));
        var xt = Engine.TensorAdd(draw.PathNoise, Engine.TensorAdd(
            Engine.TensorMultiplyScalar(end, NumOps.FromDouble(draw.Time)),
            Engine.TensorMultiplyScalar(start, NumOps.FromDouble(1.0 - draw.Time))));
        // The estimator returns 0 on the padding, where the target is 0 too.
        var field = Network.Field(Pad(xt, padded), Pad(y, padded), draw.Time, PaddedFrameMask(draw.Length, padded));
        var flowError = Engine.TensorSubtract(field, Pad(Engine.TensorSubtract(end, start), padded));
        return Engine.TensorAdd(MeanSquare(flowError, draw.Length * (double)channels), durationLoss);
    }

    private Tensor<T> MeanSquare(Tensor<T> error, double count) => Engine.TensorMultiplyScalar(
        Engine.ReduceSum(Engine.TensorMultiply(error, error), Enumerable.Range(0, error.Rank).ToArray(), keepDims: false),
        NumOps.FromDouble(1.0 / count));

    /// <inheritdoc />
    protected override Tensor<T> PostprocessAudio(Tensor<T> modelOutput) => modelOutput;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "VoiceFlow",
            Description = "VoiceFlow: Efficient Text-to-Speech with Rectified Flow Matching (Guo et al., 2023)",
            FeatureCount = _options.HiddenDim,
            Complexity = _options.NumEncoderLayers + _options.SamplingSteps,
        };
        metadata.AdditionalInfo["Architecture"] = "VoiceFlow";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = _options.SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata.AdditionalInfo["MelChannels"] = _options.MelChannels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
