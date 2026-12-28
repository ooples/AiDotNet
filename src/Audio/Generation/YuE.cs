using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.Generation;

/// <summary>
/// YuE full-song music generation model with vocals and accompaniment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// YuE (Yuan et al., 2025) generates complete songs with vocals and accompaniment from lyrics
/// and genre/style tags. It uses a dual-AR architecture: a lyrics-conditioned language model
/// generates semantic tokens, then a second stage produces acoustic tokens, enabling generation
/// of songs lasting several minutes.
/// </para>
/// <para>
/// <b>For Beginners:</b> YuE is like having a virtual band that can write and perform an
/// entire song. You give it lyrics and a style ("pop, female vocalist, upbeat") and it
/// generates a complete song with singing, instruments, and production. Unlike most AI music
/// tools that only make short clips, YuE can create full-length songs.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 2048, outputSize: 2048);
/// var model = new YuE&lt;float&gt;(arch, "yue.onnx");
/// var song = model.GenerateMusic("Upbeat pop with female vocals", durationSeconds: 180);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("YuE: Open Music Foundation Models for Full-Song Generation", "https://arxiv.org/abs/2503.08638", Year = 2025, Authors = "Ruibin Yuan, Hanfeng Lin, Ge Zhang, Jiahao Pan, Jiatong Shi, Tian Yuan, Yinghao Ma, Xingjian Du, Haohe Liu, Yiming Liang, Ziyang Ma, Siqi Zheng, Zuoxian Liang, Ziyu Wang, Chenghua Lin, Tianyu Zheng, Yizhi Li, Yifei Yuan, Shangda Wu, Yifu Sun, Peng Li, Wenye Ma, Jie Fu, Roger Dannenberg, Xie Chen, Emmanouil Benetos, Wenwu Wang, Wei Xue, Yike Guo")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-4, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Yuan et al. 2025: a linear warm-up and cosine annealing schedule with a maximum learning rate of 3e-4. The warm-up length is given in tokens (280B) rather than steps, so none is declared. Built by the model rather than by the factory because it constructs explicit options; the declaration verifies those values instead of replacing them.")]
public partial class YuE<T> : AudioNeuralNetworkBase<T>, IAudioGenerator<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Traced from output construction, and deliberately NOT a vocabulary: PredictCore folds over
    /// Layers, and the final layer CreateDefaultYuELayers emits is
    /// <c>FullyConnectedLayer&lt;T&gt;(semanticDim)</c> - the stack projects back to the hidden width
    /// (2048), it does not project to LyricsVocabSize (32000) or SemanticVocabSize (16384). Reading
    /// either "VocabSize" field by name would be wrong here.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.SemanticDim;

    #region Fields

    private readonly YuEOptions _options;
    private readonly IConditioningModule<T>? _textConditioner;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IAudioGenerator Properties

    /// <inheritdoc />
    public double MaxDurationSeconds => _options.MaxDurationSeconds;

    /// <inheritdoc />
    public bool SupportsTextToAudio => false;

    /// <inheritdoc />
    public bool SupportsTextToMusic => true;

    /// <inheritdoc />
    public bool SupportsAudioContinuation => true;

    /// <inheritdoc />
    public bool SupportsAudioInpainting => false;

    /// <inheritdoc />
    public new bool IsOnnxMode => base.IsOnnxMode;

    #endregion

    #region Constructors

    /// <summary>Creates the model without a text conditioner, so prompts are not encoded by a learned text model;
    /// see the overload taking <c>textConditioner</c>.</summary>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public YuE(NeuralNetworkArchitecture<T> architecture, string modelPath, YuEOptions? options = null)
        : this(architecture, modelPath, options, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>
    /// Creates a YuE model in ONNX inference mode.
    /// </summary>
    public YuE(NeuralNetworkArchitecture<T> architecture, string modelPath, YuEOptions? options, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new YuEOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.SemanticDim, "YuEOptions.SemanticDim", "YuE");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates the model without a text conditioner, so prompts are not encoded by a learned text model;
    /// see the overload taking <c>textConditioner</c>.</summary>
    // The shipped optional-argument constructor is kept (binary compatibility) beside the wider required-argument one.
#pragma warning disable RS0027
    public YuE(NeuralNetworkArchitecture<T> architecture, YuEOptions? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : this(architecture, options, optimizer, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>
    /// Creates a YuE model in native training mode.
    /// </summary>
    public YuE(NeuralNetworkArchitecture<T> architecture, YuEOptions? options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new YuEOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.SemanticDim, "YuEOptions.SemanticDim", "YuE");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = true;
        _optimizer = PaperOptimizerFactory.VerifyHandBuilt(this,
            optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    EnableGradientClipping = true,
                    MaxGradientNorm = 1.0
                }));
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<YuE<T>> CreateAsync(YuEOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new YuEOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("yue", "yue.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.SemanticDim, outputSize: options.SemanticDim);
        return new YuE<T>(arch, mp, options);
    }

    #endregion

    #region IAudioGenerator

    /// <inheritdoc />
    public Tensor<T> GenerateAudio(string prompt, string? negativePrompt = null, double durationSeconds = 5.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null)
    {
        throw new NotSupportedException("YuE is a music generation model. Use GenerateMusic() or GenerateSong() instead.");
    }

    /// <inheritdoc />
    public Task<Tensor<T>> GenerateAudioAsync(string prompt, string? negativePrompt = null, double durationSeconds = 5.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => GenerateAudio(prompt, negativePrompt, durationSeconds, numInferenceSteps, guidanceScale, seed), cancellationToken);
    }

    /// <inheritdoc />
    public Tensor<T> GenerateMusic(string prompt, string? negativePrompt = null, double durationSeconds = 10.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null)
    {
        ThrowIfDisposed();
        int numSamples = (int)(durationSeconds * SampleRate);

        // Encode style/genre prompt
        var styleEmbedding = EncodeStylePrompt(prompt);

        // Stage 1: Generate semantic tokens from style conditioning
        var semanticTokens = GenerateSemanticTokens(styleEmbedding, durationSeconds, seed);

        // Stage 2: Generate acoustic tokens from semantic tokens
        var acousticTokens = GenerateAcousticTokens(semanticTokens);

        // Decode to waveform
        return DecodeToWaveform(acousticTokens, numSamples);
    }

    /// <inheritdoc />
    public Tensor<T> ContinueAudio(Tensor<T> inputAudio, string? prompt = null, double extensionSeconds = 5.0,
        int numInferenceSteps = 100, int? seed = null)
    {
        ThrowIfDisposed();
        int extensionSamples = (int)(extensionSeconds * SampleRate);
        var features = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(inputAudio) : Predict(inputAudio);

        // [input | tanh(features) zero-padded or truncated to the extension length], a fresh tensor
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var extension = Engine.TensorTanh(AudioEngineOps.FitLength(Engine, features, extensionSamples));
        return Engine.Concat(new[] { AudioEngineOps.Flatten(Engine, inputAudio), extension }, 0);
    }

    /// <inheritdoc />
    public Tensor<T> InpaintAudio(Tensor<T> audio, Tensor<T> mask, string? prompt = null,
        int numInferenceSteps = 100, int? seed = null)
    {
        throw new NotSupportedException("YuE does not support audio inpainting.");
    }

    /// <inheritdoc />
    public AudioGenerationOptions<T> GetDefaultOptions() => new()
    {
        DurationSeconds = _options.MaxDurationSeconds,
        NumInferenceSteps = 100,
        GuidanceScale = 3.0,
        Seed = null,
        SchedulerType = "autoregressive"
    };

    #endregion

    #region Song Generation

    /// <summary>
    /// Generates a complete song from lyrics and style tags.
    /// </summary>
    /// <param name="lyrics">The song lyrics.</param>
    /// <param name="styleTags">Genre and style tags (e.g., "pop, female vocalist, upbeat, 120bpm").</param>
    /// <param name="durationSeconds">Desired song duration in seconds.</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <returns>Generated song waveform tensor.</returns>
    public Tensor<T> GenerateSong(string lyrics, string styleTags, double durationSeconds = 180.0, int? seed = null)
    {
        ThrowIfDisposed();
        string combinedPrompt = $"{styleTags} | {lyrics}";
        return GenerateMusic(combinedPrompt, durationSeconds: durationSeconds, seed: seed);
    }

    /// <summary>
    /// Generates a complete song asynchronously.
    /// </summary>
    public Task<Tensor<T>> GenerateSongAsync(string lyrics, string styleTags, double durationSeconds = 180.0,
        int? seed = null, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => GenerateSong(lyrics, styleTags, durationSeconds, seed), cancellationToken);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultYuELayers(
            semanticDim: _options.SemanticDim, numSemanticLayers: _options.NumSemanticLayers,
            numSemanticHeads: _options.NumSemanticHeads, lyricsVocabSize: _options.LyricsVocabSize,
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
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "YuE-Native" : "YuE-ONNX",
            Description = "YuE full-song music generation with vocals (Yuan et al., 2025)",
            Complexity = _options.NumSemanticLayers + _options.NumAcousticLayers
        };
        m.AdditionalInfo["LyricsVocabSize"] = _options.LyricsVocabSize.ToString();
        m.AdditionalInfo["MaxDurationSeconds"] = _options.MaxDurationSeconds.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    /// <summary>
    /// The prompt's <c>[SemanticDim]</c> conditioning vector from the text conditioner passed to the constructor.
    /// YuE's stage-1 LLaMA-architecture LM reads the genre tags as text tokens of its SentencePiece tokenizer; pass a conditioner of that kind whose pooled width is <see cref="YuEOptions.SemanticDim"/>.
    /// </summary>
    internal Tensor<T> EncodeStylePrompt(string prompt) =>
        AudioPromptConditioning.Encode(Engine, _textConditioner, prompt, _options.SemanticDim, "YuE",
            "the stage-1 LLaMA-architecture LM's own token embeddings over its SentencePiece tokenizer (mm_tokenizer_v0.2_hf)");

    private Tensor<T> GenerateSemanticTokens(Tensor<T> conditioning, double durationSeconds, int? seed)
    {
        var output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(conditioning) : Predict(conditioning);
        int numTokens = (int)(durationSeconds * 50); // ~50 semantic tokens/sec

        // The first numTokens outputs, zero-padded (a fresh tensor)
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AudioEngineOps.FitLength(Engine, output, numTokens).Clone();
    }

    private Tensor<T> GenerateAcousticTokens(Tensor<T> semanticTokens)
    {
        // Each semantic token repeated once per acoustic quantizer
        int quantizers = _options.NumAcousticQuantizers;
        int totalTokens = semanticTokens.Length * quantizers;
        if (totalTokens <= 0)
            return new Tensor<T>([totalTokens]);

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var column = Engine.Reshape(semanticTokens, [semanticTokens.Length, 1]);
        return Engine.Reshape(Engine.TensorTile(column, [1, quantizers]), [totalTokens]);
    }

    private Tensor<T> DecodeToWaveform(Tensor<T> tokens, int numSamples)
    {
        // waveform[i] = tanh(tokens[i * |tokens| / numSamples]) (nearest-lower token)
        if (numSamples <= 0 || tokens.Length == 0)
            return new Tensor<T>([numSamples]);

        var tokenIndex = new int[numSamples];
        for (int i = 0; i < numSamples; i++)
        {
            int ti = i * tokens.Length / numSamples;
            if (ti < 0)
                throw new ArgumentOutOfRangeException("flatIndex", "Token index overflowed for this output length.");
            tokenIndex[i] = ti;
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var picked = Engine.TensorIndexSelect(AudioEngineOps.Flatten(Engine, tokens), new Tensor<int>(tokenIndex, [numSamples]), 0);
        return Engine.TensorTanh(picked);
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(YuE<T>)); }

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
