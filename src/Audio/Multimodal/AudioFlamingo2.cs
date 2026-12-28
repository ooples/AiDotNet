using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Audio.Multimodal;

/// <summary>
/// Audio Flamingo 2 multimodal audio-language model for audio understanding with interleaved inputs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Audio Flamingo 2 (2024) extends the Flamingo architecture for audio understanding with
/// interleaved audio-text inputs. It uses a frozen audio encoder with perceiver-style
/// cross-attention to adapt a pre-trained LLM for audio captioning, QA, and reasoning.
/// </para>
/// <para>
/// <b>For Beginners:</b> Audio Flamingo 2 gives a language AI the ability to hear. It can
/// listen to audio recordings and answer questions about them, generate descriptions, or
/// reason about what's happening in the audio scene. It works by connecting a pre-trained
/// audio encoder to a language model using a special adapter layer.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 768, outputSize: 2048);
/// var model = new AudioFlamingo2&lt;float&gt;(arch, "audio_flamingo2.onnx");
/// string answer = model.Understand(audio, "What sounds do you hear?");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Audio Flamingo: A Novel Audio Language Model with Few-Shot Learning and Dialogue Abilities", "https://doi.org/10.48550/arXiv.2402.01831", Year = 2024, Authors = "Zhifeng Kong, Arushi Goel, Rohan Badlani, Wei Ping, Rafael Valle, Bryan Catanzaro")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 0.1,
                ReferenceBatchSize = 384, Phase = TrainingPhase.PreTraining,
                Source = "Kong et al. 2024, Sec. 4: pre-training uses a batch size of 384 with the "
                        + "AdamW optimizer at a learning rate of 1e-4 and a weight decay of 0.1.")]
public partial class AudioFlamingo2<T> : AudioNeuralNetworkBase<T>, IAudioLanguageModel<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Traced from output construction: PredictCore delegates to the canonical Layers executor, and
    /// the last layer CreateDefaultAudioFlamingo2Layers emits is the LLM output projection
    /// <c>DenseLayer&lt;T&gt;(llmHiddenDim)</c>, wired from <c>_options.LLMHiddenDim</c> (2048). The
    /// perceiver resampler stays in LLM embedding space - it never projects to a token vocabulary -
    /// so the width is the hidden dim, not AudioEncoderDim (the input side) nor NumPerceiverTokens
    /// (a sequence-length quantity, not the last axis).
    /// </remarks>
    protected override int OutputFeatureWidth => _options.LLMHiddenDim;

    #region Fields

    private readonly AudioFlamingo2Options _options;
    private readonly IConditioningModule<T>? _textConditioner;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    private static readonly string[] Capabilities =
        ["captioning", "qa", "reasoning", "audio_scene_analysis"];

    #endregion

    #region IAudioLanguageModel Properties

    /// <inheritdoc />
    public double MaxAudioDurationSeconds => _options.MaxAudioDurationSeconds;

    /// <inheritdoc />
    public int MaxResponseTokens => _options.MaxResponseTokens;

    #endregion

    #region Constructors

    /// <summary>Creates the model without a text conditioner, so prompts are not encoded by a learned text model;
    /// see the overload taking <c>textConditioner</c>.</summary>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public AudioFlamingo2(NeuralNetworkArchitecture<T> architecture, string modelPath, AudioFlamingo2Options? options = null)
        : this(architecture, modelPath, options, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates an Audio Flamingo 2 model in ONNX inference mode.</summary>
    public AudioFlamingo2(NeuralNetworkArchitecture<T> architecture, string modelPath, AudioFlamingo2Options? options, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new AudioFlamingo2Options();
        AudioPromptConditioning.Validate(textConditioner, _options.LLMHiddenDim, "AudioFlamingo2Options.LLMHiddenDim", "AudioFlamingo2");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.LLaMA);
        InitializeLayers();
    }

    /// <summary>Creates the model without a text conditioner, so prompts are not encoded by a learned text model;
    /// see the overload taking <c>textConditioner</c>.</summary>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public AudioFlamingo2(NeuralNetworkArchitecture<T> architecture, AudioFlamingo2Options? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : this(architecture, options, optimizer, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates an Audio Flamingo 2 model in native training mode.</summary>
    public AudioFlamingo2(NeuralNetworkArchitecture<T> architecture, AudioFlamingo2Options? options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new AudioFlamingo2Options();
        AudioPromptConditioning.Validate(textConditioner, _options.LLMHiddenDim, "AudioFlamingo2Options.LLMHiddenDim", "AudioFlamingo2");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = true;
        // The paper rate from this model's own options. Built bare, AdamW would use its
        // own 1e-3 default instead and LearningRate would be configuration nobody reads —
        // the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _tokenizer = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.LLaMA);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<AudioFlamingo2<T>> CreateAsync(AudioFlamingo2Options? options = null,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new AudioFlamingo2Options();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("audio_flamingo2", "audio_flamingo2.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.AudioEncoderDim, outputSize: options.LLMHiddenDim);
        return new AudioFlamingo2<T>(arch, mp, options);
    }

    #endregion

    #region IAudioLanguageModel Methods

    /// <inheritdoc />
    public IReadOnlyList<string> GetCapabilities() => Capabilities;

    /// <inheritdoc />
    public string Understand(Tensor<T> audio, string prompt, int maxTokens = 256, double temperature = 0.7)
    {
        ThrowIfDisposed();
        var audioFeatures = PreprocessAudio(audio);
        var audioEmbedding = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audioFeatures) : Predict(audioFeatures);
        var adapted = AdaptAudioFeatures(audioEmbedding);
        var promptEmb = EncodePrompt(prompt);
        var combined = CombineEmbeddings(adapted, promptEmb);
        var output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(combined) : Predict(combined);
        return DecodeToText(output, maxTokens);
    }

    /// <inheritdoc />
    public Task<string> UnderstandAsync(Tensor<T> audio, string prompt, int maxTokens = 256,
        double temperature = 0.7, CancellationToken cancellationToken = default)
        => Task.Run(() => Understand(audio, prompt, maxTokens, temperature), cancellationToken);

    /// <inheritdoc />
    public string Caption(Tensor<T> audio, int maxTokens = 128)
        => Understand(audio, "Describe this audio in detail.", maxTokens);

    /// <inheritdoc />
    public Tensor<T> ExtractAudioEmbeddings(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
    }

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultAudioFlamingo2Layers(
            audioEncoderDim: _options.AudioEncoderDim, llmHiddenDim: _options.LLMHiddenDim,
            numPerceiverLayers: _options.NumPerceiverLayers, numPerceiverTokens: _options.NumPerceiverTokens,
            dropoutRate: _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        // The native Audio Flamingo graph is the sequential Layers pipeline.
        // Use the canonical executor for deterministic evaluation, streaming
        // materialize/release, and per-layer scratch recycling.
        return base.PredictCore(input);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "AudioFlamingo2-Native" : "AudioFlamingo2-ONNX",
            Description = "Audio Flamingo 2 multimodal audio-language model (2024)",
            Complexity = _options.NumPerceiverLayers
        };
        m.AdditionalInfo["LLMHiddenDim"] = _options.LLMHiddenDim.ToString();
        m.AdditionalInfo["NumPerceiverTokens"] = _options.NumPerceiverTokens.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private Tensor<T> AdaptAudioFeatures(Tensor<T> audioEmbed)
    {
        // The first NumPerceiverTokens embedding values, zero-padded (a fresh tensor)
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AudioEngineOps.FitLength(Engine, audioEmbed, _options.NumPerceiverTokens).Clone();
    }

    /// <summary>
    /// The prompt's <c>[LLMHiddenDim]</c> conditioning vector from the text conditioner passed to the constructor.
    /// Audio Flamingo 2's prompt is Qwen2.5-3B text: its tokenizer and its token embeddings; pass a conditioner of that kind whose pooled width is <see cref="AudioFlamingo2Options.LLMHiddenDim"/>.
    /// </summary>
    internal Tensor<T> EncodePrompt(string prompt) =>
        AudioPromptConditioning.Encode(Engine, _textConditioner, prompt, _options.LLMHiddenDim, "AudioFlamingo2",
            "Qwen2.5-3B's tokenizer and token embeddings (Qwen2TextConditioner)");

    private Tensor<T> CombineEmbeddings(Tensor<T> a, Tensor<T> b)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.Concat(new[] { AudioEngineOps.Flatten(Engine, a), AudioEngineOps.Flatten(Engine, b) }, 0);
    }

    private string DecodeToText(Tensor<T> output, int maxTokens)
    {
        int numTokens = Math.Min(maxTokens, output.Length);
        if (numTokens <= 0)
            return _tokenizer.Decode(new List<int>());

        // Token ids: round to nearest (banker's), clamped to [0, vocab - 1]; NaN maps to 0
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var rounded = Engine.TensorRound(AudioEngineOps.FitLength(Engine, output, numTokens));
        var zeros = new Tensor<T>([numTokens]);
        T maxId = NumOps.FromDouble(_tokenizer.VocabularySize - 1);
        var clamped = Engine.TensorWhere(Engine.TensorLessThan(rounded, NumOps.Zero), zeros, rounded);
        clamped = Engine.TensorWhere(
            Engine.TensorGreaterThan(clamped, maxId), Tensor<T>.CreateDefault([numTokens], maxId), clamped);
        clamped = Engine.TensorWhere(Engine.TensorIsNan(clamped), zeros, clamped);
        return _tokenizer.Decode(clamped.Cast<int>().ToArray().ToList());
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(AudioFlamingo2<T>)); }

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
