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
/// Pengi audio language model that frames all audio tasks as text-generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Pengi (Deshmukh et al., 2023, Microsoft) is an audio language model that frames all audio
/// tasks as text-generation tasks. It uses a frozen Audio Spectrogram Transformer (AST) encoder
/// paired with a pre-trained language model, enabling open-ended audio reasoning, captioning,
/// and question answering without task-specific classification heads.
/// </para>
/// <para>
/// <b>For Beginners:</b> Pengi treats all audio understanding as a conversation. Instead of
/// having separate models for "what sound is this?" and "describe this audio", Pengi uses one
/// model that can answer any question about audio by generating text responses. Think of it
/// as a chat assistant that can hear audio.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 768, outputSize: 2048);
/// var model = new Pengi&lt;float&gt;(arch, "pengi.onnx");
/// string answer = model.Understand(audio, "What is happening in this audio?");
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
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Pengi: An Audio Language Model for Audio Tasks", "https://doi.org/10.48550/arXiv.2305.11834", Year = 2023, Authors = "Soham Deshmukh, Benjamin Elizalde, Rita Singh, Huaming Wang")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, ReferenceBatchSize = 384,
                WarmupSteps = 2000, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Linear,
                Source = "Deshmukh et al. 2023, Sec. 4: the Adam optimiser for 60 epochs at a batch "
                        + "size of 384, under a linear schedule with 2000 warmup steps and a base "
                        + "learning rate of 1e-4.")]
public partial class Pengi<T> : AudioNeuralNetworkBase<T>, IAudioLanguageModel<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Traced from output construction: PredictCore folds over Layers, and the last layer
    /// CreateDefaultPengiLayers emits is the LM output projection
    /// <c>DenseLayer&lt;T&gt;(llmHiddenDim)</c>, wired from <c>_options.LLMHiddenDim</c> (2048).
    /// The intermediate projection layers ramp from AudioEncoderDim through
    /// <c>(audioEncoderDim + llmHiddenDim) / 2</c>, but the final layer lands on llmHiddenDim.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.LLMHiddenDim;

    #region Fields

    private readonly PengiOptions _options;
    private readonly IConditioningModule<T>? _textConditioner;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    private static readonly string[] Capabilities =
        ["captioning", "qa", "reasoning", "sound_event_detection", "classification"];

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
    public Pengi(NeuralNetworkArchitecture<T> architecture, string modelPath, PengiOptions? options = null)
        : this(architecture, modelPath, options, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates a Pengi model in ONNX inference mode.</summary>
    public Pengi(NeuralNetworkArchitecture<T> architecture, string modelPath, PengiOptions? options, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new PengiOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.LLMHiddenDim, "PengiOptions.LLMHiddenDim", "Pengi");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.FlanT5);
        InitializeLayers();
    }

    /// <summary>Creates the model without a text conditioner, so prompts are not encoded by a learned text model;
    /// see the overload taking <c>textConditioner</c>.</summary>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public Pengi(NeuralNetworkArchitecture<T> architecture, PengiOptions? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : this(architecture, options, optimizer, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates a Pengi model in native training mode.</summary>
    public Pengi(NeuralNetworkArchitecture<T> architecture, PengiOptions? options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new PengiOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.LLMHiddenDim, "PengiOptions.LLMHiddenDim", "Pengi");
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
        _tokenizer = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.FlanT5);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<Pengi<T>> CreateAsync(PengiOptions? options = null,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new PengiOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("pengi", "pengi.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.AudioEncoderDim, outputSize: options.LLMHiddenDim);
        return new Pengi<T>(arch, mp, options);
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
        var projected = ProjectAudioToLM(audioEmbedding);
        var promptEmb = EncodePrompt(prompt);
        var combined = CombineEmbeddings(projected, promptEmb);
        var output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(combined) : Predict(combined);
        return DecodeToText(output, maxTokens);
    }

    /// <inheritdoc />
    public Task<string> UnderstandAsync(Tensor<T> audio, string prompt, int maxTokens = 256,
        double temperature = 0.7, CancellationToken cancellationToken = default)
        => Task.Run(() => Understand(audio, prompt, maxTokens, temperature), cancellationToken);

    /// <inheritdoc />
    public string Caption(Tensor<T> audio, int maxTokens = 128)
        => Understand(audio, "Describe this audio.", maxTokens);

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
        else Layers.AddRange(LayerHelper<T>.CreateDefaultPengiLayers(
            audioEncoderDim: _options.AudioEncoderDim, llmHiddenDim: _options.LLMHiddenDim,
            numProjectionLayers: _options.NumProjectionLayers, dropoutRate: _options.DropoutRate));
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
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "Pengi-Native" : "Pengi-ONNX",
            Description = "Pengi audio language model (Deshmukh et al., 2023, Microsoft)",
            Complexity = _options.NumProjectionLayers
        };
        m.AdditionalInfo["LLMHiddenDim"] = _options.LLMHiddenDim.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private Tensor<T> ProjectAudioToLM(Tensor<T> audioEmbed)
    {
        // Linear projection from audio encoder space to LM space (the first values, zero-padded; a fresh tensor)
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AudioEngineOps.FitLength(Engine, audioEmbed, _options.LLMHiddenDim).Clone();
    }

    /// <summary>
    /// The prompt's <c>[LLMHiddenDim]</c> conditioning vector from the text conditioner passed to the constructor.
    /// Pengi encodes its text prompt with the frozen CLIP ViT-B/16 text encoder (configs/base.yml <c>text_model</c>); pass a conditioner of that kind whose pooled width is <see cref="PengiOptions.LLMHiddenDim"/>.
    /// </summary>
    internal Tensor<T> EncodePrompt(string prompt) =>
        AudioPromptConditioning.Encode(Engine, _textConditioner, prompt, _options.LLMHiddenDim, "Pengi",
            "the frozen CLIP ViT-B/16 text encoder (CLIPTextConditioner)");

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

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(Pengi<T>)); }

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
