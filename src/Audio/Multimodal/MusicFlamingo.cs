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
/// Music Flamingo multimodal music-language model for music understanding and reasoning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Music Flamingo (2024) adapts the Flamingo architecture specifically for music understanding.
/// It uses a frozen music encoder (e.g., MERT or Jukebox features) with perceiver cross-attention
/// to enable a pre-trained LLM to reason about music: answering questions about genre, instruments,
/// mood, structure, and musical theory.
/// </para>
/// <para>
/// <b>For Beginners:</b> Music Flamingo gives a language AI the ability to understand music.
/// You can play it a song and ask "What genre is this?" or "What instruments are playing?" and
/// it answers in natural language by combining its music listening with language understanding.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 768, outputSize: 2048);
/// var model = new MusicFlamingo&lt;float&gt;(arch, "music_flamingo.onnx");
/// string answer = model.Understand(musicAudio, "What genre is this?");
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
[ResearchPaper("MusicFlamingo: Multimodal Music Understanding and Generation with Pretrained Language Models", "https://doi.org/10.48550/arXiv.2410.01250", Year = 2024, Authors = "Zhifeng Kong, Arushi Goel, Rohan Badlani, Wei Ping, Rafael Valle, Bryan Catanzaro")]
public partial class MusicFlamingo<T> : AudioNeuralNetworkBase<T>, IAudioLanguageModel<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Traced from output construction: PredictCore folds over Layers, and the last layer
    /// CreateDefaultMusicFlamingoLayers emits is the LLM output projection
    /// <c>DenseLayer&lt;T&gt;(llmHiddenDim)</c>, wired from <c>_options.LLMHiddenDim</c> (2048).
    /// The stack ends in LLM embedding space, not at a vocabulary; MusicEncoderDim is the input side
    /// and NumPerceiverTokens is a sequence length, neither is the last axis.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.LLMHiddenDim;

    #region Fields

    private readonly MusicFlamingoOptions _options;
    private readonly IConditioningModule<T>? _textConditioner;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer _tokenizer;
    private bool _useNativeMode;
    private bool _disposed;

    private static readonly string[] Capabilities =
        ["captioning", "qa", "reasoning", "genre_classification", "instrument_detection", "music_theory"];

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
    public MusicFlamingo(NeuralNetworkArchitecture<T> architecture, string modelPath, MusicFlamingoOptions? options = null)
        : this(architecture, modelPath, options, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates a Music Flamingo model in ONNX inference mode.</summary>
    public MusicFlamingo(NeuralNetworkArchitecture<T> architecture, string modelPath, MusicFlamingoOptions? options, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new MusicFlamingoOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.LLMHiddenDim, "MusicFlamingoOptions.LLMHiddenDim", "MusicFlamingo");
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
    public MusicFlamingo(NeuralNetworkArchitecture<T> architecture, MusicFlamingoOptions? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : this(architecture, options, optimizer, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates a Music Flamingo model in native training mode.</summary>
    public MusicFlamingo(NeuralNetworkArchitecture<T> architecture, MusicFlamingoOptions? options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new MusicFlamingoOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.LLMHiddenDim, "MusicFlamingoOptions.LLMHiddenDim", "MusicFlamingo");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = true;
        // The options declare the training learning rate; the optimizer's generic default (0.01) is 100 times it,
        // which is what made a two-step training probe raise the loss on this 105M-parameter model.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _tokenizer = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.LLaMA);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<MusicFlamingo<T>> CreateAsync(MusicFlamingoOptions? options = null,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new MusicFlamingoOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("music_flamingo", "music_flamingo.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.MusicEncoderDim, outputSize: options.LLMHiddenDim);
        return new MusicFlamingo<T>(arch, mp, options);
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
        var adapted = AdaptMusicFeatures(audioEmbedding);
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
        => Understand(audio, "Describe this music in detail, including genre, instruments, and mood.", maxTokens);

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
        else Layers.AddRange(LayerHelper<T>.CreateDefaultMusicFlamingoLayers(
            musicEncoderDim: _options.MusicEncoderDim, llmHiddenDim: _options.LLMHiddenDim,
            numPerceiverLayers: _options.NumPerceiverLayers, numPerceiverTokens: _options.NumPerceiverTokens,
            dropoutRate: _options.DropoutRate));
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
            Name = _useNativeMode ? "MusicFlamingo-Native" : "MusicFlamingo-ONNX",
            Description = "Music Flamingo multimodal music-language model (2024)",
            Complexity = _options.NumPerceiverLayers
        };
        m.AdditionalInfo["LLMHiddenDim"] = _options.LLMHiddenDim.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    private Tensor<T> AdaptMusicFeatures(Tensor<T> musicEmbed)
    {
        // The first NumPerceiverTokens embedding values, zero-padded (a fresh tensor)
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AudioEngineOps.FitLength(Engine, musicEmbed, _options.NumPerceiverTokens).Clone();
    }

    /// <summary>
    /// The prompt's <c>[LLMHiddenDim]</c> conditioning vector from the text conditioner passed to the constructor.
    /// Music Flamingo's prompt is Qwen2.5-7B text: its tokenizer and its token embeddings; pass a conditioner of that kind whose pooled width is <see cref="MusicFlamingoOptions.LLMHiddenDim"/>.
    /// </summary>
    internal Tensor<T> EncodePrompt(string prompt) =>
        AudioPromptConditioning.Encode(Engine, _textConditioner, prompt, _options.LLMHiddenDim, "MusicFlamingo",
            "Qwen2.5-7B's tokenizer and token embeddings (Qwen2TextConditioner)");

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

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MusicFlamingo<T>)); }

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
