using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.Generation;

/// <summary>
/// ACE-Step accelerated consistency-enhanced music generation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ACE-Step (2024) uses consistency training to generate high-quality music in just 1-4
/// diffusion steps instead of the 50-100 steps needed by standard models. It achieves
/// real-time music generation while maintaining quality comparable to multi-step models,
/// making it practical for interactive applications.
/// </para>
/// <para>
/// <b>For Beginners:</b> ACE-Step generates music from text descriptions super fast. While
/// most AI music generators need many steps (like painting layer by layer), ACE-Step can
/// create music in just 1-4 steps, making it fast enough for real-time use. You describe
/// the music you want and it creates it almost instantly.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 768, outputSize: 128);
/// var model = new ACEStep&lt;float&gt;(arch, "ace_step.onnx");
/// var music = model.GenerateMusic("Upbeat jazz piano trio");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(string), typeof(Tensor<>))]
[ResearchPaper("ACE-Step: A Step Towards Music Generation Foundation Model", "https://doi.org/10.48550/arXiv.2501.09263", Year = 2024, Authors = "Yushen Chen, Liwei Deng, Ziyang Ma, Kehan Chen, Yongqi Wang, Jianwei Yu, Dong Yu")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.8, Beta2 = 0.9, WeightDecay = 0.01,
                MaxGradientNorm = 0.5,
                WarmupSteps = 4000, Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Constant,
                Source = "Gong et al. 2025, appendix A, Table 4 (ACE-Step Model Training Details): AdamW with a "
                        + "weight decay of 1e-2 and betas of (0.8, 0.9), gradient clipping at a max norm of 0.5, and "
                        + "a learning rate of 1e-4 with linear warm-up over the first 4,000 steps. The table states "
                        + "no decay after the warm-up, so the tail is left constant.")]
public partial class ACEStep<T> : AudioNeuralNetworkBase<T>, IAudioGenerator<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Measured: <c>PredictCore</c> folds <c>Layers</c> and <c>PostprocessOutput</c> is the identity.
    /// <c>CreateDefaultACEStepLayers</c> ends by projecting each latent-frame token back to the latent
    /// channel dim, <c>DenseLayer&lt;T&gt;(latentDim)</c>, supplied from <c>_options.LatentDim</c> -
    /// this is a score network operating in a COMPRESSED latent space, so the output axis is the
    /// latent width, not <c>UNetDim</c> (the transformer width) or <c>NumChannels</c> (the raw audio
    /// channels the Conv1D stem consumes).
    /// </remarks>
    protected override int OutputFeatureWidth => _options.LatentDim;

    #region Fields

    private readonly ACEStepOptions _options;
    private readonly IConditioningModule<T>? _textConditioner;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IAudioGenerator Properties

    /// <inheritdoc />
    public double MaxDurationSeconds => 30.0;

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
    public ACEStep(NeuralNetworkArchitecture<T> architecture, string modelPath, ACEStepOptions? options = null)
        : this(architecture, modelPath, options, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates an ACE-Step model in ONNX inference mode.</summary>
    public ACEStep(NeuralNetworkArchitecture<T> architecture, string modelPath, ACEStepOptions? options, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new ACEStepOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.TextEncoderDim, "ACEStepOptions.TextEncoderDim", "ACEStep");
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
    public ACEStep(NeuralNetworkArchitecture<T> architecture, ACEStepOptions? options = null, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : this(architecture, options, optimizer, textConditioner: null)
    {
    }
#pragma warning restore RS0027

    /// <summary>Creates an ACE-Step model in native training mode.</summary>
    public ACEStep(NeuralNetworkArchitecture<T> architecture, ACEStepOptions? options, IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, IConditioningModule<T>? textConditioner)
        : base(architecture)
    {
        _options = options ?? new ACEStepOptions();
        AudioPromptConditioning.Validate(textConditioner, _options.TextEncoderDim, "ACEStepOptions.TextEncoderDim", "ACEStep");
        _textConditioner = textConditioner;
        Options = _options;
        _useNativeMode = true;
        // ACEStepOptions.LearningRate was declared and then read by nothing, so the optimizer ran at
        // AdamWOptimizerOptions' own default of 1e-3 -- ten times the rate this model documents and
        // the rate ACE-Step trains its diffusion transformer at. That went unnoticed while the
        // TransformerEncoderBlock's feed-forward projections were never materialized into the
        // trainable set: with those weights sitting out, 1e-3 did not diverge. Once lazy sublayer
        // materialization was reconnected the block's parameter count went 16,704 -> 33,280, the
        // feed-forward weights started receiving updates, and five iterations at 1e-3 left the loss
        // worse than the untrained baseline (6.371 against 4.836). Honour the configured rate.
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    Beta1 = 0.8,
                    Beta2 = 0.9,
                    WeightDecay = 0.01,
                    EnableGradientClipping = true,
                    MaxGradientNorm = 0.5,
                }));
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<ACEStep<T>> CreateAsync(ACEStepOptions? options = null,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new ACEStepOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("ace_step", "ace_step.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.TextEncoderDim, outputSize: options.LatentDim);
        return new ACEStep<T>(arch, mp, options);
    }

    #endregion

    #region IAudioGenerator Methods

    /// <inheritdoc />
    public Tensor<T> GenerateAudio(string prompt, string? negativePrompt = null, double durationSeconds = 5.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null)
        => GenerateMusic(prompt, negativePrompt, durationSeconds, numInferenceSteps, guidanceScale, seed);

    /// <inheritdoc />
    public Task<Tensor<T>> GenerateAudioAsync(string prompt, string? negativePrompt = null, double durationSeconds = 5.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null, CancellationToken cancellationToken = default)
        => Task.Run(() => GenerateAudio(prompt, negativePrompt, durationSeconds, numInferenceSteps, guidanceScale, seed), cancellationToken);

    /// <inheritdoc />
    public Tensor<T> GenerateMusic(string prompt, string? negativePrompt = null, double durationSeconds = 10.0,
        int numInferenceSteps = 100, double guidanceScale = 3.0, int? seed = null)
    {
        ThrowIfDisposed();
        int steps = Math.Min(numInferenceSteps, _options.NumSteps);
        var textEmbedding = EncodePrompt(prompt);
        // Initialize latent noise
        int latentLength = (int)(durationSeconds * _options.SampleRate / 256); // downsample factor
        var latent = InitializeLatent(latentLength * _options.LatentDim, seed);
        // Consistency sampling
        for (int s = 0; s < steps; s++)
        {
            BuildCancellation.ThrowIfRequested();
            var conditioned = ApplyGuidance(latent, textEmbedding, guidanceScale);
            latent = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(conditioned) : Predict(conditioned);
        }
        // Decode latent to waveform
        int numSamples = (int)(durationSeconds * _options.SampleRate) * _options.NumChannels;
        return DecodeLatentToWaveform(latent, numSamples);
    }

    /// <inheritdoc />
    public Tensor<T> ContinueAudio(Tensor<T> inputAudio, string? prompt = null, double extensionSeconds = 5.0,
        int numInferenceSteps = 100, int? seed = null)
    {
        ThrowIfDisposed();
        var extended = GenerateMusic(prompt ?? "Continue the music", null, extensionSeconds, numInferenceSteps, 3.0, seed);
        // Concatenate original + extension
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.Concat(new[] { AudioEngineOps.Flatten(Engine, inputAudio), AudioEngineOps.Flatten(Engine, extended) }, 0);
    }

    /// <inheritdoc />
    public Tensor<T> InpaintAudio(Tensor<T> audio, Tensor<T> mask, string? prompt = null,
        int numInferenceSteps = 100, int? seed = null)
        => throw new NotSupportedException("ACE-Step does not support audio inpainting.");

    /// <inheritdoc />
    public AudioGenerationOptions<T> GetDefaultOptions() => new()
    {
        DurationSeconds = 10.0,
        NumInferenceSteps = _options.NumSteps,
        GuidanceScale = 3.0,
        Stereo = _options.NumChannels == 2
    };

    #endregion

    #region NeuralNetworkBase Implementation

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultACEStepLayers(
            latentDim: _options.LatentDim, uNetDim: _options.UNetDim,
            numUNetLayers: _options.NumUNetLayers, textEncoderDim: _options.TextEncoderDim,
            dropoutRate: _options.DropoutRate, inputChannels: _options.NumChannels));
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
            Name = _useNativeMode ? "ACEStep-Native" : "ACEStep-ONNX",
            Description = "ACE-Step accelerated consistency music generation (2024)",
            Complexity = _options.NumUNetLayers
        };
        m.AdditionalInfo["NumSteps"] = _options.NumSteps.ToString();
        m.AdditionalInfo["NumChannels"] = _options.NumChannels.ToString();
        return m;
    }





    #endregion

    #region Private Helpers

    /// <summary>
    /// The prompt's <c>[TextEncoderDim]</c> conditioning vector from the text conditioner passed to the constructor.
    /// ACE-Step encodes its tags with UMT5-base (<c>UMT5EncoderModel</c>, 768 wide); pass a conditioner of that kind whose pooled width is <see cref="ACEStepOptions.TextEncoderDim"/>.
    /// </summary>
    internal Tensor<T> EncodePrompt(string prompt) =>
        AudioPromptConditioning.Encode(Engine, _textConditioner, prompt, _options.TextEncoderDim, "ACEStep",
            "the UMT5-base encoder's hidden states (T5TextConditioner over a UMT5 SentencePiece tokenizer)");

    private Tensor<T> InitializeLatent(int size, int? seed)
    {
        var latent = new Tensor<T>([size]);
        var rng = seed.HasValue
            ? Tensors.Helpers.RandomHelper.CreateSeededRandom(seed.Value)
            : Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var values = new double[size];
        for (int i = 0; i < size; i++)
            values[i] = rng.NextDouble() * 2.0 - 1.0;
        ConversionsHelper.FromDoubles<T>(values, latent.AsWritableSpan());
        return latent;
    }

    private Tensor<T> ApplyGuidance(Tensor<T> latent, Tensor<T> textEmb, double scale)
    {
        // [latent | textEmb * scale] as one flat, fresh tensor
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var scaled = Engine.TensorMultiplyScalar(AudioEngineOps.Flatten(Engine, textEmb), NumOps.FromDouble(scale));
        return Engine.Concat(new[] { AudioEngineOps.Flatten(Engine, latent), scaled }, 0);
    }

    private Tensor<T> DecodeLatentToWaveform(Tensor<T> latent, int numSamples)
    {
        // tanh of the latent, zero-padded or truncated to numSamples
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.TensorTanh(AudioEngineOps.FitLength(Engine, latent, numSamples));
    }

    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(ACEStep<T>)); }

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
