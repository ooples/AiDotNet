using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.SpeechRecognition.LLMIntegrated;

/// <summary>
/// Granite-speech (Saon et al., IBM 2025): a conformer CTC acoustic encoder, a window Q-Former speech modality adapter
/// and a Granite LLM with LoRA adapters, which writes the transcript of the audio it is given in its chat prompt.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Granite-speech listens with a conformer encoder, squeezes every 15 encoder frames into 3
/// vectors with a small query transformer, and places those vectors in a chat message to IBM's Granite language model,
/// which answers with the transcript.</para>
/// <para>
/// §II of the paper and the release (<c>modeling_granite_speech.py</c>, the processor and the model card) fix the
/// details. The encoder reads 80-band log-mels in pairs of stacked frames (160 values, 50 per second) through conformer
/// blocks with block self-attention of 200 frames and Shaw relative positions, and self-conditioned CTC at the middle
/// layer. The projector pads the encoder frames to windows of 15 and reads each with a two-layer Q-Former's 3 learned
/// queries (5× downsampling), then maps them into the LLM's width; they replace the <c>&lt;|audio|&gt;</c> tokens of
/// the chat prompt. The LLM is granite-3.3-instruct with its embedding, residual, attention and logits multipliers and
/// LoRA of rank 64 on the query and value projections. The paper trains the encoder with CTC (0.2 weight on the middle
/// layer), then the projector and LoRA adapters on the frozen encoder and LLM with the transcript's cross-entropy
/// (<see cref="GraniteSpeechTrainingStage"/>); a model built here starts from random weights, so the default trains
/// every parameter on the transcript.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Your recording: 16 kHz mono samples in [-1, 1], shaped [1, samples]. Noise stands in for it here.
/// var waveform = Tensor&lt;float&gt;.CreateRandom(1, 16000);
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.SpeechRecognition,
///     inputSize: 160000, outputSize: 49160);
/// var model = new GraniteSpeech&lt;float&gt;(architecture);
/// var text = model.Transcribe(waveform).Text;
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.SpeechRecognition)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Granite-speech: open-source speech-aware LLMs with strong English ASR capabilities", "https://arxiv.org/abs/2505.08699", Year = 2025, Authors = "IBM Research")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-4, ReferenceBatchSize = 256,
                MinLearningRate = 5e-6, Schedule = LearningRateSchedulerType.Cyclic,
                CyclicPolicy = CyclicLRScheduler.CyclicMode.Triangular,
                Phase = TrainingPhase.PreTraining,
                Source = "Saon et al. 2025, Sec. 4: the acoustic encoder trains for 20 epochs at a "
                        + "batch size of 256 utterances under a triangular learning rate schedule that "
                        + "ramps from 5e-5 to 5e-4 over the first 6 epochs and decays to 5e-6 "
                        + "thereafter.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, ReferenceBatchSize = 128,
                WarmupSteps = 1000, Phase = TrainingPhase.FineTuning,
                Source = "Saon et al. 2025, Sec. 4: the speech-aware LLM stage trains over three epochs "
                        + "and 660000 updates at a peak learning rate of 1e-4 with a 1000-step warm-up, "
                        + "at a batch size of 128 utterances.")]
public partial class GraniteSpeech<T> : AudioNeuralNetworkBase<T>, ISpeechRecognizer<T>, ITrainingObjectiveProvider<T>
{
    /// <inheritdoc />
    /// <remarks>The decoder's vocabulary.</remarks>
    protected override int OutputFeatureWidth => _options.VocabSize;

    private readonly GraniteSpeechOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    // The paper network on the native path; null in ONNX mode or with custom layers.
    private GraniteSpeechNetwork<T>? _network;
    internal GraniteSpeechNetwork<T>? Network => _network;
    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages { get; }
    /// <inheritdoc />
    public bool SupportsStreaming => false;
    /// <inheritdoc />
    public bool SupportsWordTimestamps => false;

    public GraniteSpeech(NeuralNetworkArchitecture<T> architecture, string modelPath, GraniteSpeechOptions? options = null) : base(architecture)
    {
        _options = options ?? new GraniteSpeechOptions(); Options = _options; _useNativeMode = false;
        base.SampleRate = _options.SampleRate; base.NumMels = _options.NumMels;
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path required.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath; OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        SupportedLanguages = new[] { _options.Language }; InitializeLayersCore();
    }

    public GraniteSpeech(NeuralNetworkArchitecture<T> architecture, GraniteSpeechOptions? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null) : base(architecture)
    {
        _options = options ?? new GraniteSpeechOptions(); Options = _options; _useNativeMode = true;
        // The encoder's CTC stage follows §4's acoustic-encoder recipe; the transcript stages follow the speech-aware
        // LLM recipe, with its warmup from the options.
        bool encoderStage = _options.TrainingStage == GraniteSpeechTrainingStage.EncoderCtc;
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, warmupStepsOverride: encoderStage ? 0 : _options.WarmupSteps,
                phase: encoderStage ? TrainingPhase.PreTraining : TrainingPhase.FineTuning)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.SampleRate = _options.SampleRate; base.NumMels = _options.NumMels;
        SupportedLanguages = new[] { _options.Language }; InitializeLayersCore();
    }

    /// <inheritdoc />
    /// <remarks>The model's optimizer, unless a base training optimizer was set explicitly.</remarks>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <summary>Transcribes audio: the LLM's greedy answer to the transcription prompt, at most
    /// <see cref="GraniteSpeechOptions.MaxTextLength"/> tokens.</summary>
    public TranscriptionResult<T> Transcribe(Tensor<T> audio, string? language = null, bool? includeTimestamps = null)
    {
        ThrowIfDisposed();
        if (ResolveReturnTimestamps(includeTimestamps)) throw new NotSupportedException("Word-level timestamps are not supported for Granite-speech.");
        var network = _network ?? throw new NotSupportedException("Transcription runs on the native network.");
        int[] tokens;
        using (new Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var speech = network.Speech(Samples(audio), training: false);
            tokens = network.Greedy(network.Prompt(speech, _options.SystemPrompt, _options.Instruction), Math.Max(1, _options.MaxTextLength));
        }
        return new TranscriptionResult<T>
        {
            Text = Text(network, tokens), Language = language ?? _options.Language, Confidence = NumOps.FromDouble(tokens.Length > 0 ? 1.0 : 0.0),
            DurationSeconds = audio.Length / (double)SampleRate, Segments = Array.Empty<TranscriptionSegment<T>>(),
        };
    }

    /// <inheritdoc/>
    public Task<TranscriptionResult<T>> TranscribeAsync(Tensor<T> audio, string? language = null, bool? includeTimestamps = null, CancellationToken cancellationToken = default) => Task.Run(() => Transcribe(audio, language, includeTimestamps), cancellationToken);
    /// <inheritdoc/>
    public string DetectLanguage(Tensor<T> audio) => _options.Language;
    /// <inheritdoc/>
    public IReadOnlyDictionary<string, T> DetectLanguageProbabilities(Tensor<T> audio) => new Dictionary<string, T> { [_options.Language] = NumOps.One };
    /// <inheritdoc/>
    public IStreamingTranscriptionSession<T> StartStreamingSession(string? language = null) => throw new NotSupportedException("Granite-speech does not support streaming.");

    // Granite's tokenizer decodes when the vocabulary is Granite's; otherwise each token is its vocabulary entry or code point.
    private string Text(GraniteSpeechNetwork<T> network, int[] tokens)
    {
        if (network.UsesGraniteVocabulary) return network.Tokenizer.Decode(tokens).Trim();
        var vocabulary = _options.Vocabulary;
        var sb = new System.Text.StringBuilder();
        foreach (int t in tokens)
        {
            if (vocabulary is not null && t < vocabulary.Length) sb.Append(vocabulary[t]);
            else if (t <= 0x10FFFF && (t < 0xD800 || t > 0xDFFF)) sb.Append(char.ConvertFromUtf32(t));
        }
        return sb.ToString().Trim();
    }

    protected override void InitializeLayers() => InitializeLayersCore();

    private void InitializeLayersCore()
    {
        if (!_useNativeMode) return;
        _network = null;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) { Layers.AddRange(Architecture.Layers); return; }
        // The encoder, projector and LLM (see the class remarks). It used to be a generic LLM-ASR template.
        var o = _options;
        var layers = new List<LayerBase<T>>();
        _network = new GraniteSpeechNetwork<T>(Engine, new GraniteSpeechConfiguration
        {
            SampleRate = o.SampleRate, Mels = o.NumMels, EncoderWidth = o.EncoderDim, EncoderLayers = o.NumEncoderLayers,
            EncoderHeads = o.NumAttentionHeads, EncoderHeadDim = o.EncoderHeadDim, FeedForwardMultiplier = o.FeedForwardMultiplier,
            ContextSize = o.AttentionContextSize, MaxRelativePosition = o.MaxRelativePosition, ConvKernel = o.ConvKernel,
            ConvExpansion = o.ConvExpansionFactor, CtcOutputs = o.CtcVocabSize, ProjectorWidth = o.ProjectorDim,
            ProjectorLayers = o.NumProjectorLayers, ProjectorHeads = o.NumProjectorHeads, ProjectorIntermediate = o.ProjectorFeedForwardDim,
            WindowSize = o.ProjectorWindowSize, DownsampleRate = o.ProjectorDownsampleRate,
            Llm = new LlamaConfiguration
            {
                VocabSize = o.VocabSize, Hidden = o.LlmDim, Layers = o.NumLlmLayers, Heads = o.NumLlmAttentionHeads, KeyValueHeads = o.NumLlmKvHeads,
                Intermediate = o.LlmFeedForwardDim, RmsEpsilon = o.LlmRmsEpsilon, RopeTheta = o.LlmRopeTheta, TieWordEmbeddings = true,
                EmbeddingMultiplier = o.EmbeddingMultiplier, ResidualMultiplier = o.ResidualMultiplier, AttentionMultiplier = o.AttentionMultiplier,
                LogitsScaling = o.LogitsScaling, LoraRank = o.LoraRank, LoraAlpha = o.LoraAlpha, LoraDropout = o.LoraDropout,
                LoraTargets = LlamaLoraTargets.Query | LlamaLoraTargets.Value,
            },
        }, layers, Tensors.Helpers.RandomHelper.CreateSeededRandom(o.Seed ?? 42));
        Layers.AddRange(layers);
    }

    private double[] Samples(Tensor<T> audio) =>
        ExtractHostAudioSamples(TruncateAudioWaveform(audio, _options.MaxAudioLengthSeconds));

    // The logits [1, vocabulary] of the answer's first token for a waveform [S], or [batch, 1, vocabulary] for [batch, S].
    private Tensor<T> FirstLogits(Tensor<T> input, bool training) =>
        ForwardNativeWaveformBatch(input, _network, (net, wave) =>
            net.FirstLogits(net.Prompt(net.Speech(Samples(wave), training), _options.SystemPrompt, _options.Instruction)));

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) { ThrowIfDisposed(); return FirstLogits(input, training: false); }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => _network is null ? base.ForwardForTraining(input) : FirstLogits(input, training: true);

    private int[] Labels(Tensor<T> target, int outputs, int excluded) =>
        ParseVocabularyTargetTokens(target, outputs, excluded);

    private Tensor<T> BatchLoss(GraniteSpeechNetwork<T> network, Tensor<T> input, Tensor<T> target, bool training)
    {
        int rows = input.Rank == 1 ? 1 : input.Shape[0];
        return AverageWaveformBatchLoss(input, (r, wave) =>
        {
            var samples = Samples(wave);
            var labelsOf = SliceBatchTargetRow(target, r, rows, input.Rank > 1);
            return _options.TrainingStage == GraniteSpeechTrainingStage.EncoderCtc
                ? network.CtcLoss(network.Features(samples), Labels(labelsOf, _options.CtcVocabSize, GraniteSpeechNetwork<T>.Blank), training)
                : network.Loss(network.Prompt(network.Speech(samples, training), _options.SystemPrompt, _options.Instruction),
                    Labels(labelsOf, _options.VocabSize, network.EndToken));
        });
    }

    /// <inheritdoc />
    /// <remarks>The stage's loss averaged over the batch: the transcript's cross-entropy after the prompt, or the
    /// encoder's self-conditioned CTC.</remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        var network = _network;
        if (network is null) return false;
        int rows = input.Rank == 1 ? 1 : input.Shape[0];
        if (rows == 0) throw new ArgumentException("No audio.", nameof(input));
        var rowFeatures = new Tensor<T>[rows];
        var rowLabels = new int[rows][];
        bool isCtc = _options.TrainingStage == GraniteSpeechTrainingStage.EncoderCtc;
        for (int r = 0; r < rows; r++)
        {
            rowFeatures[r] = network.Features(Samples(SliceBatchAudioRow(input, r, rows)));
            var labelsOf = SliceBatchTargetRow(target, r, rows, input.Rank > 1);
            rowLabels[r] = isCtc
                ? Labels(labelsOf, _options.CtcVocabSize, GraniteSpeechNetwork<T>.Blank)
                : Labels(labelsOf, _options.VocabSize, network.EndToken);
        }
        network.Llm.Training = true;
        try
        {
            TrainWithCustomObjective(rowFeatures[0], target, (_, _) =>
            {
                Tensor<T>? total = null;
                for (int r = 0; r < rows; r++)
                {
                    Tensor<T> loss = isCtc
                        ? network.CtcLoss(rowFeatures[r], rowLabels[r], training: true)
                        : network.Loss(
                            network.Prompt(
                                network.Project(network.Encode(rowFeatures[r], training: true).Hidden),
                                _options.SystemPrompt,
                                _options.Instruction),
                            rowLabels[r]);
                    loss = Engine.Reshape(loss, new[] { 1 });
                    total = total is null ? loss : Engine.TensorAdd(total, loss);
                }
                return Engine.TensorMultiplyScalar(total ?? throw new ArgumentException("No audio.", nameof(input)), NumOps.FromDouble(1.0 / rows));
            });
        }
        finally { network.Llm.Training = false; }
        return true;
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
        => _network is not null;

    /// <inheritdoc />
    /// <remarks>The encoder for <see cref="GraniteSpeechTrainingStage.EncoderCtc"/>; the projector and the LoRA adapters
    /// for <see cref="GraniteSpeechTrainingStage.ProjectorAndLora"/>; otherwise every parameter.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        var network = _network;
        if (network is null || _options.TrainingStage == GraniteSpeechTrainingStage.Joint) return parameters;
        IEnumerable<LayerBase<T>> trainedLayers = _options.TrainingStage == GraniteSpeechTrainingStage.EncoderCtc
            ? network.EncoderLayers
            : network.ProjectorLayers.Concat(network.Llm.LoraLayers);
        var trained = new HashSet<Tensor<T>>(Training.TapeTrainingStep<T>.CollectParameters(trainedLayers.Cast<ILayer<T>>().ToList(), -1),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return parameters.Where(trained.Contains).ToList();
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The objective <see cref="TryApplyLearningRule"/> minimizes.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        var network = _network ?? throw new NotSupportedException("The objective is defined on the native network.");
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        return BatchLoss(network, input, target, training: false)[0];
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new() { Name = _useNativeMode ? "GraniteSpeech-Native" : "GraniteSpeech-ONNX", Description = "Granite-speech: conformer CTC encoder, window Q-Former and Granite LLM (IBM 2025)", FeatureCount = _options.NumMels, Complexity = _options.NumEncoderLayers + _options.NumLlmLayers, AdditionalInfo = BaseAudioMetadataInfo() };

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(GraniteSpeech<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }
}
