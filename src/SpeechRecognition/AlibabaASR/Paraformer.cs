using AiDotNet.Attributes;
using AiDotNet.Audio;
using AiDotNet.Audio.Foundations;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.SpeechRecognition.AlibabaASR;

/// <summary>
/// Paraformer (Gao et al. 2022): a non-autoregressive recognizer whose CIF predictor counts the tokens and extracts one
/// acoustic embedding per token, which a parallel decoder turns into the transcript in one pass.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Instead of writing the transcript word by word, Paraformer first predicts how many tokens
/// the audio holds and gathers the stretch of audio belonging to each, then a decoder fills in every token at once. In
/// training a "glancing" step shows the decoder some of the correct tokens so it learns how neighbouring tokens depend on
/// each other.</para>
/// <para>
/// This is FunASR's AISHELL-1 recipe (<c>paraformer_conformer_12e_6d_2048_256</c>), the configuration of the paper's
/// benchmark results: 80-band log-mel features, a Conformer encoder (4x convolution subsampling, width 256, 4 heads,
/// feed-forward 2048, convolution kernel 15, 12 blocks), the depthwise CIF predictor (context 1 each side, tail weight
/// 0.45), and a 6-block SAN decoder (self-attention without a causal mask, cross-attention and a ReLU feed-forward). A CTC
/// layer on the encoder is weighted 0.3. Training minimizes 0.7 times the label-smoothed (0.1) decoder loss with the
/// glancing sampler (λ = 0.4), 0.3 times the CTC loss, and the MAE between the target length and the predicted count;
/// SpecAugment masks two frequency bands of up to 30 bins and two time spans (the recipe's time warp is not applied).
/// The recipe's optimizer is Adam at 5e-4 with 30,000 warmup steps and gradient clipping at 5. The encoder's blocks use
/// rotary relative positions in place of the recipe's Transformer-XL encoding (see <see cref="ConformerAsrNetwork{T}"/>).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Your recording: 16 kHz mono samples in [-1, 1], shaped [1, samples]. Noise stands in for it here.
/// var waveform = Tensor&lt;float&gt;.CreateRandom(1, 16000);
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.SpeechRecognition,
///     inputSize: 16000, outputSize: 8404);
/// var model = new Paraformer&lt;float&gt;(architecture);
/// var text = model.Transcribe(waveform).Text;
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.SpeechRecognition)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Paraformer: Fast and Accurate Parallel Transformer for Non-autoregressive End-to-End Speech Recognition", "https://arxiv.org/abs/2206.08317", Year = 2022, Authors = "Gao et al.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 5e-4, WarmupSteps = 30000, Schedule = LearningRateSchedulerType.Noam, MaxGradientNorm = 5,
                Source = "FunASR's AISHELL-1 Paraformer recipe (paraformer_conformer_12e_6d_2048_256.yaml): Adam at 5e-4, warmuplr with 30000 warmup steps, grad_clip 5.")]
[AiDotNet.Attributes.PreprocessesInput("ConformerAsrNetwork converts the waveform to log-mel features and feeds them to the first convolution as a [B, 1, frames, bins] image, so Layers[0] never sees the raw samples.")]
[AiDotNet.Attributes.StackInputLayout(AiDotNet.Enums.TensorAxis.Batch, AiDotNet.Enums.TensorAxis.Channels, AiDotNet.Enums.TensorAxis.Height, AiDotNet.Enums.TensorAxis.Width)]
public partial class Paraformer<T> : AudioNeuralNetworkBase<T>, ISpeechRecognizer<T>, ITrainingObjectiveProvider<T>
{
    /// <inheritdoc />
    /// <remarks>The output vocabulary, blank (0), start (1) and end (2) included.</remarks>
    protected override int OutputFeatureWidth => _options.VocabSize;

    private readonly ParaformerOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    // The paper network on the native path; null in ONNX mode or with custom layers.
    private ConformerAsrNetwork<T>? _encoder;
    private ParaformerNetwork<T>? _network;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    internal ParaformerNetwork<T>? Network => _network;
    internal ConformerAsrNetwork<T>? Encoder => _encoder;
    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedLanguages { get; }
    /// <inheritdoc />
    public bool SupportsStreaming => false;
    /// <inheritdoc />
    public bool SupportsWordTimestamps => false;

    public Paraformer(NeuralNetworkArchitecture<T> architecture, string modelPath, ParaformerOptions? options = null) : base(architecture)
    {
        _options = options ?? new ParaformerOptions(); Options = _options; _useNativeMode = false;
        base.SampleRate = _options.SampleRate; base.NumMels = _options.NumMels;
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path required.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath; OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        SupportedLanguages = new[] { _options.Language }; InitializeLayersCore();
    }

    public Paraformer(NeuralNetworkArchitecture<T> architecture, ParaformerOptions? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null) : base(architecture)
    {
        _options = options ?? new ParaformerOptions(); Options = _options; _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, warmupStepsOverride: _options.WarmupSteps) ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.SampleRate = _options.SampleRate; base.NumMels = _options.NumMels;
        SupportedLanguages = new[] { _options.Language }; InitializeLayersCore();
    }

    /// <inheritdoc />
    /// <remarks>The model's optimizer, unless a base training optimizer was set explicitly.</remarks>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <summary>Transcribes audio: the CIF token count and acoustic embeddings, then one parallel decoder pass.</summary>
    public TranscriptionResult<T> Transcribe(Tensor<T> audio, string? language = null, bool? includeTimestamps = null)
    {
        ThrowIfDisposed();
        if (ResolveReturnTimestamps(includeTimestamps)) throw new NotSupportedException("Word-level timestamps are not supported for Paraformer.");
        var waveform = PreprocessAudio(audio);
        List<int> tokens;
        using (new Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            if (_network is null || _encoder is null) tokens = ConformerAsrNetwork<T>.GreedyCtc(Logits(waveform, training: false));
            else tokens = _network.Greedy(_encoder.Encode(_encoder.FeatureTensor(waveform), training: false), _options.MaxTextLength);
        }
        return new TranscriptionResult<T>
        {
            Text = Text(tokens), Language = language ?? _options.Language, Confidence = NumOps.FromDouble(tokens.Count > 0 ? 1.0 : 0.0),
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
    public IStreamingTranscriptionSession<T> StartStreamingSession(string? language = null) => throw new NotSupportedException("Paraformer does not support streaming.");

    // Each token is its vocabulary entry when a vocabulary is configured, otherwise its Unicode code point.
    private string Text(List<int> tokens)
    {
        var vocabulary = _options.Vocabulary;
        var sb = new System.Text.StringBuilder();
        foreach (int t in tokens)
        {
            if (vocabulary is not null && t < vocabulary.Length) { string s = vocabulary[t]; if (!s.StartsWith("<", StringComparison.Ordinal)) sb.Append(s); }
            else if (t <= 0x10FFFF) sb.Append(char.ConvertFromUtf32(t));
        }
        return sb.ToString().Trim();
    }

    protected override void InitializeLayers() => InitializeLayersCore();

    private void InitializeLayersCore()
    {
        if (!_useNativeMode) return;
        _encoder = null; _network = null;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) { Layers.AddRange(Architecture.Layers); return; }
        // The paper network (see the class remarks). It used to be a generic Paraformer template.
        var o = _options;
        if (o.FeedForwardDim % o.EncoderDim != 0) throw new ArgumentException("FeedForwardDim must be a multiple of EncoderDim.", nameof(o.FeedForwardDim));
        var layers = new List<LayerBase<T>>();
        _encoder = new ConformerAsrNetwork<T>(Engine, layers, new ConformerAsrConfiguration
        {
            SampleRate = o.SampleRate, NumMels = o.NumMels, EncoderDim = o.EncoderDim, NumEncoderLayers = o.NumEncoderLayers,
            NumAttentionHeads = o.NumAttentionHeads, FeedForwardMultiplier = o.FeedForwardDim / o.EncoderDim, ConvKernel = o.ConvKernel,
            FrequencyMasks = o.FrequencyMasks, FrequencyMaskWidth = o.FrequencyMaskWidth, TimeMasks = o.TimeMasks, TimeMaskRatio = o.TimeMaskRatio,
            VocabSize = o.VocabSize,
        });
        _network = new ParaformerNetwork<T>(Engine, layers, new ParaformerConfiguration
        {
            Width = o.EncoderDim, Heads = o.NumAttentionHeads, FeedForward = o.FeedForwardDim, DecoderLayers = o.NumDecoderLayers,
            Decoder = ParaformerDecoderKind.San, Predictor = CifPredictorKind.DepthwiseResidual, VocabSize = o.VocabSize,
            TailThreshold = o.TailThreshold, SamplingRatio = o.SamplingRatio, LabelSmoothing = o.LabelSmoothing, CtcWeight = o.CtcWeight,
            PredictorWeight = o.PredictorWeight,
        });
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((o.Seed ?? 42) + 1);
        Layers.AddRange(layers);
    }

    private protected override int? NativeWaveformMaxAudioLengthSeconds => _network is null ? null : _options.MaxAudioLengthSeconds;

    // The decoder's logits [1, vocabulary] for the first acoustic token of a waveform [S] (at least one token is
    // integrated), or [batch, 1, vocabulary] for [batch, S].
    private Tensor<T> Logits(Tensor<T> input, bool training)
    {
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        if (_network is null || _encoder is null) { var c = input; foreach (var l in Layers) c = l.Forward(c); return c; }
        var encoder = _encoder;
        return ForwardNativeWaveformBatch(input, _network, (net, wave) =>
        {
            var encoded = encoder.Encode(encoder.FeatureTensor(wave), training);
            var acoustic = net.AcousticEmbeddings(encoded, minimumTokens: 1) ?? throw new InvalidOperationException("No acoustic token.");
            var logits = net.Decode(encoded, acoustic);
            return Engine.TensorSlice(logits, new[] { 0, 0 }, new[] { 1, logits.Shape[1] });
        });
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) { ThrowIfDisposed(); return Logits(input, training: false); }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => _network is null ? base.ForwardForTraining(input) : Logits(input, training: true);

    private int[] Labels(Tensor<T> target) => ParseCtcOrTokenTargetLabels(target, _options.VocabSize, ConformerAsrNetwork<T>.GreedyCtc);

    // One utterance's loss (ParaformerNetwork.Loss), the encoder's CTC loss included.
    private Tensor<T> Loss(Tensor<T> features, int[] labels, bool training)
    {
        var encoder = _encoder ?? throw new InvalidOperationException("No native network.");
        var network = _network ?? throw new InvalidOperationException("No native network.");
        var encoded = encoder.Encode(features, training);
        var ctc = _options.CtcWeight > 0 && labels.Length > 0 ? encoder.CtcLoss(encoder.CtcLogits(encoded), labels) : null;
        return network.Loss(encoded, labels, _random, ctc);
    }

    /// <inheritdoc />
    /// <remarks>The recipe's loss over SpecAugmented features, averaged over the batch.</remarks>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
    {
        var encoder = _encoder;
        if (encoder is null || _network is null) return false;
        return TrainNativeWaveformBatch(input, target, _network, null, (_, row) => Labels(row),
            (_, wave, rowLabels) => Loss(encoder.SpecAugment(encoder.FeatureTensor(wave), _random), rowLabels, training: true));
    }

    /// <inheritdoc />
    // The condition under which the rule above takes the step.
    private protected override bool LearningRuleTakesStep(Tensor<T> input, Tensor<T> target)
        => _encoder is not null && _network is not null;

    /// <inheritdoc />
    // Native waveform batch training parses host labels and runs the host-RNG glancing sampler per step.
    private protected override bool HostPreprocessesTrainingInput => _encoder is not null && _network is not null;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The objective <see cref="TryApplyLearningRule"/> minimizes, on unaugmented features in inference mode
    /// without the glancing sampler, averaged over the batch.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        var encoder = _encoder ?? throw new NotSupportedException("The objective is defined on the native network.");
        return EvaluateNativeWaveformBatchObjective(input, target, _network, (_, row) => Labels(row),
            (net, wave, rowLabels) =>
            {
                var encoded = encoder.Encode(encoder.FeatureTensor(wave), training: false);
                var ctc = _options.CtcWeight > 0 && rowLabels.Length > 0 ? encoder.CtcLoss(encoder.CtcLogits(encoded), rowLabels) : null;
                return net.Loss(encoded, rowLabels, _random, ctc, sample: false);
            });
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new() { Name = _useNativeMode ? "Paraformer-Native" : "Paraformer-ONNX", Description = "Paraformer: a Conformer encoder, CIF predictor and parallel SAN decoder (Gao et al. 2022)", FeatureCount = 1, Complexity = _options.NumEncoderLayers + _options.NumDecoderLayers, AdditionalInfo = BaseAudioMetadataInfo() };

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(Paraformer<T>)); }
    /// <inheritdoc />
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }
}
