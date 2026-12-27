using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion.Audio;

/// <summary>
/// AudioLDM 2 - Enhanced Audio Latent Diffusion Model with dual text encoders.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// AudioLDM 2 is an improved version of AudioLDM with significant architectural enhancements
/// for better text-to-audio and text-to-music generation. Key improvements include:
///
/// 1. Dual Text Encoders: Combines CLAP (audio-text) and T5/GPT-2 (language) embeddings
/// 2. Larger Architecture: 384 base channels vs 256 in AudioLDM 1
/// 3. Higher Resolution: 128 mel channels vs 64 for better audio quality
/// 4. Improved Music Generation: Better temporal coherence and musical structure
/// 5. Longer Duration Support: Up to 30 seconds of audio generation
/// </para>
/// <para>
/// <b>For Beginners:</b> AudioLDM 2 generates higher-quality audio than AudioLDM 1:
///
/// Example prompts:
/// - "A symphony orchestra playing a dramatic crescendo" -> orchestral music
/// - "Footsteps on gravel with birds chirping" -> detailed soundscape
/// - "Electric guitar riff with heavy distortion" -> rock music
///
/// The dual encoder architecture means:
/// - CLAP encoder understands audio concepts (instrument sounds, effects)
/// - T5/GPT-2 encoder understands language (descriptions, context)
/// - Combined, they produce audio that matches both sound and meaning
/// </para>
/// <para>
/// Technical specifications:
/// - Sample rate: 16 kHz (speech/effects) or 48 kHz (high-quality music)
/// - Latent channels: 8
/// - Mel channels: 128 (double AudioLDM 1)
/// - Base channels: 384 (1.5x AudioLDM 1)
/// - Context dimension: 1024 (combined encoder output)
/// - Duration: Up to 30 seconds
/// - Guidance scale: 3.0-6.0 typical
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an AudioLDM 2 model
/// var audioLDM2 = new AudioLDM2Model&lt;float&gt;();
///
/// // Generate high-quality music
/// var music = audioLDM2.GenerateMusic(
///     prompt: "Cinematic orchestral music with dramatic strings and timpani",
///     durationSeconds: 20.0,
///     numInferenceSteps: 200,
///     guidanceScale: 4.5);
///
/// // Generate complex sound effects
/// var soundscape = audioLDM2.GenerateAudio(
///     prompt: "A busy city street with traffic, horns, and people talking",
///     durationSeconds: 15.0,
///     numInferenceSteps: 150,
///     guidanceScale: 4.0);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining", "https://arxiv.org/abs/2308.05734", Year = 2023, Authors = "Liu et al.")]
public partial class AudioLDM2Model<T> : AudioDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_audioVAE);
        RegisterParameterComponent(_projectionModel);
    }

    #region Constants

    /// <summary>
    /// AudioLDM 2 default sample rate for high-quality audio.
    /// </summary>
    /// <remarks>
    /// 16 kHz standard for speech and sound effects. Music variant supports 48 kHz.
    /// </remarks>
    public const int AUDIOLDM2_SAMPLE_RATE = 16000;

    /// <summary>
    /// AudioLDM 2 mel spectrogram channels (increased from 64 to 128).
    /// </summary>
    /// <remarks>
    /// Double the mel channels of AudioLDM 1, providing higher frequency resolution
    /// for better audio quality especially in music generation.
    /// </remarks>
    public const int AUDIOLDM2_MEL_CHANNELS = 128;

    /// <summary>
    /// AudioLDM 2 latent space channels.
    /// </summary>
    /// <remarks>
    /// 8 latent channels for rich audio latent representation, matching AudioLDM 1.
    /// </remarks>
    public const int AUDIOLDM2_LATENT_CHANNELS = 8;

    /// <summary>
    /// AudioLDM 2 U-Net base channels: block_out_channels [128, 256, 384, 640] in every released checkpoint.
    /// </summary>
    public const int AUDIOLDM2_BASE_CHANNELS = 128;

    /// <summary>
    /// Combined context dimension from dual encoders.
    /// </summary>
    /// <remarks>
    /// 1024-dimensional combined output from CLAP and T5/GPT-2 encoders
    /// via the projection layer, providing rich audio-language conditioning.
    /// </remarks>
    public const int AUDIOLDM2_CONTEXT_DIM = 1024;

    /// <summary>
    /// Maximum supported duration in seconds.
    /// </summary>
    /// <remarks>
    /// AudioLDM 2 supports up to 30 seconds of audio generation,
    /// 3x longer than AudioLDM 1's typical 10-second limit.
    /// </remarks>
    public const double AUDIOLDM2_MAX_DURATION = 30.0;

    #endregion

    #region Fields

    /// <summary>
    /// The U-Net noise predictor optimized for AudioLDM 2.
    /// </summary>
    private UNetNoisePredictor<T> _unet;

    /// <summary>
    /// The AudioVAE for high-resolution mel spectrogram encoding/decoding.
    /// </summary>
    private AudioVAE<T> _audioVAE;

    /// <summary>
    /// Primary conditioning module (CLAP encoder for audio-text alignment).
    /// </summary>
    private readonly IConditioningModule<T>? _clapConditioner;

    /// <summary>
    /// Secondary conditioning module (T5/GPT-2 for language understanding).
    /// </summary>
    private readonly IConditioningModule<T>? _languageConditioner;

    /// <summary>
    /// Projection layer to combine dual encoder outputs.
    /// </summary>
    private AudioLDM2ProjectionModel<T> _projectionModel;

    /// <summary>
    /// Model variant configuration.
    /// </summary>
    private readonly AudioLDM2Variant _variant;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _audioVAE;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _clapConditioner;

    /// <inheritdoc />
    public override int LatentChannels => AUDIOLDM2_LATENT_CHANNELS;

    /// <inheritdoc />
    public override bool SupportsTextToAudio => _clapConditioner != null;

    /// <inheritdoc />
    public override bool SupportsTextToMusic => _clapConditioner != null && _languageConditioner != null;

    /// <inheritdoc />
    public override bool SupportsTextToSpeech => false; // TTS requires specialized architecture

    /// <inheritdoc />
    public override bool SupportsAudioToAudio => true;

    /// <summary>
    /// Gets the secondary language conditioning module.
    /// </summary>
    public IConditioningModule<T>? LanguageConditioner => _languageConditioner;

    /// <summary>
    /// Gets the model variant.
    /// </summary>
    public AudioLDM2Variant Variant => _variant;

    /// <summary>
    /// Gets the AudioVAE for direct access.
    /// </summary>
    public AudioVAE<T> AudioVAE => _audioVAE;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes a new AudioLDM 2 model with full customization support.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="unet">Optional custom U-Net noise predictor.</param>
    /// <param name="audioVAE">Optional custom AudioVAE.</param>
    /// <param name="clapConditioner">Optional CLAP conditioning module.</param>
    /// <param name="languageConditioner">Optional T5/GPT-2 conditioning module.</param>
    /// <param name="variant">Model variant (Base, Large, or Music).</param>
    /// <param name="sampleRate">Audio sample rate in Hz.</param>
    /// <param name="defaultDurationSeconds">Default audio duration.</param>
    /// <param name="seed">Optional random seed.</param>
    public AudioLDM2Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        AudioVAE<T>? audioVAE = null,
        IConditioningModule<T>? clapConditioner = null,
        IConditioningModule<T>? languageConditioner = null,
        AudioLDM2Variant variant = AudioLDM2Variant.Large,
        int sampleRate = AUDIOLDM2_SAMPLE_RATE,
        double defaultDurationSeconds = 10.0,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            sampleRate,
            defaultDurationSeconds,
            AUDIOLDM2_MEL_CHANNELS,
            architecture)
    {
        _variant = variant;
        _clapConditioner = clapConditioner;
        _languageConditioner = languageConditioner;

        InitializeLayers(unet, audioVAE, variant, seed);
    }

    #endregion

    #region Layer Initialization

    /// <summary>
    /// Initializes the U-Net, AudioVAE, and projection layers.
    /// </summary>
    [MemberNotNull(nameof(_unet), nameof(_audioVAE), nameof(_projectionModel))]
    private void InitializeLayers(
        UNetNoisePredictor<T>? unet,
        AudioVAE<T>? audioVAE,
        AudioLDM2Variant variant,
        int? seed)
    {
        _audioVAE = audioVAE ?? new AudioVAE<T>(
            melBins: AUDIOLDM2_MEL_CHANNELS,
            latentChannels: AUDIOLDM2_LATENT_CHANNELS,
            latentScaleFactor: AudioVAE<T>.AudioLdm2LatentScale,
            seed: seed,
            baseChannels: VaeSize.BaseChannels,
            layersPerBlock: VaeSize.NumResBlocksPerLevel ?? 2);

        // cvssp/audioldm2, audioldm2-music and audioldm2-large unet (AudioLDM2UNet2DConditionModel): block_out_channels
        // [128, 256, 384, 640], cross-attention blocks at the lower three levels, and at each attention site one
        // transformer per entry of cross_attention_dim [None, 768, 1024] (large: [None, 768, 1024, None] with two
        // blocks each), None attending to the site's own tokens. 346,943,496 parameters (large 718,012,296).
        bool large = variant == AudioLDM2Variant.Large;
        _unet = unet ?? new UNetNoisePredictor<T>(
            inputChannels: AUDIOLDM2_LATENT_CHANNELS,
            outputChannels: AUDIOLDM2_LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 3, 5 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: new[] { 2, 4, 8 },
            contextDim: 0,
            architecture: Architecture,
            seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            transformerLayersPerBlock: large ? new[] { 2, 2, 2, 2 } : null,
            attentionContextDims: large
                ? new[] { 0, AUDIOLDM2_LANGUAGE_MODEL_DIM, AUDIOLDM2_CONTEXT_DIM, 0 }
                : new[] { 0, AUDIOLDM2_LANGUAGE_MODEL_DIM, AUDIOLDM2_CONTEXT_DIM });

        // diffusers AudioLDM2ProjectionModel (projection_model config: text_encoder_dim 512, text_encoder_1_dim 1024,
        // langauge_model_dim 768): 1,184,256 parameters.
        _projectionModel = new AudioLDM2ProjectionModel<T>(CLAP_DIM, AUDIOLDM2_CONTEXT_DIM, AUDIOLDM2_LANGUAGE_MODEL_DIM, seed);
    }

    /// <summary>Width of the CLAP text embedding.</summary>
    private const int CLAP_DIM = 512;

    /// <summary>Width of the language model's hidden states (GPT-2), the U-Net's first cross-attention context.</summary>
    private const int AUDIOLDM2_LANGUAGE_MODEL_DIM = 768;

    /// <summary>
    /// The U-Net's contexts for a CLAP embedding and a T5 embedding (null without a language conditioner), one per
    /// stacked transformer: none for the self-attending slots, the projection model's sequence
    /// <c>[sos, proj(clap), eos, sos_1, proj_1(t5), eos_1]</c> for the 768-wide slot and the T5 states for the 1024-wide
    /// slot. diffusers feeds the projection model's sequence to GPT-2 and attends to the 8 states it generates; without
    /// a GPT-2 the sequence itself is the 768-wide context.
    /// </summary>
    private IReadOnlyList<Tensor<T>?> BuildContexts(Tensor<T> clapEmbedding, Tensor<T>? languageEmbedding)
    {
        var sequence = _projectionModel.Forward(clapEmbedding, languageEmbedding);
        var contexts = new List<Tensor<T>?> { null, sequence, languageEmbedding };
        if (_unet.AttentionContextSlotCount == 4) contexts.Add(null);
        return contexts;
    }

    /// <summary>The contexts for <paramref name="prompt"/>, or the unconditional contexts when it is null or empty.</summary>
    private IReadOnlyList<Tensor<T>?> EncodeContexts(IConditioningModule<T> clap, string? prompt)
    {
        bool unconditional = string.IsNullOrEmpty(prompt);
        var text = prompt ?? string.Empty;
        var clapEmbedding = unconditional ? clap.GetUnconditionalEmbedding(1) : clap.EncodeText(clap.Tokenize(text));
        Tensor<T>? languageEmbedding = null;
        if (_languageConditioner is not null)
            languageEmbedding = unconditional
                ? _languageConditioner.GetUnconditionalEmbedding(1)
                : _languageConditioner.EncodeText(_languageConditioner.Tokenize(text));
        return BuildContexts(clapEmbedding, languageEmbedding);
    }

    /// <summary>The U-Net's noise prediction for <paramref name="contexts"/>.</summary>
    private Tensor<T> PredictWithContexts(Tensor<T> latent, int timestep, IReadOnlyList<Tensor<T>?>? contexts)
    {
        if (contexts is null) return _unet.PredictNoise(latent, timestep, null);
        if (_unet.AttentionContextSlotCount == contexts.Count)
            return _unet.PredictNoiseWithContexts(latent, timestep, contexts);
        return _unet.PredictNoise(latent, timestep, contexts[2] ?? contexts[1]);
    }

    #endregion

    /// <summary>
    /// Generates audio from a text prompt using dual encoders.
    /// </summary>
    /// <param name="prompt">Text description of the desired audio.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="durationSeconds">Duration of audio to generate (max 30s).</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 150 steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Audio waveform tensor [1, samples].</returns>
    /// <remarks>
    /// <para>
    /// AudioLDM 2's dual encoder architecture provides better prompt understanding:
    ///
    /// - CLAP encoder: Understands audio-specific concepts (instruments, sounds, textures)
    /// - T5/GPT-2 encoder: Understands language semantics (descriptions, contexts, styles)
    ///
    /// This combination allows for more nuanced control over generated audio.
    /// </para>
    /// </remarks>
    public virtual Tensor<T> GenerateAudio(
        string prompt,
        string? negativePrompt = null,
        double? durationSeconds = null,
        int? numInferenceSteps = null,
        double guidanceScale = 4.0,
        int? seed = null)
    {
        var duration = Math.Min(durationSeconds ?? DefaultDurationSeconds, AUDIOLDM2_MAX_DURATION);

        // Generate mel spectrogram in latent space with combined embeddings
        var melLatent = GenerateWithDualEncoders(
            prompt,
            negativePrompt,
            duration,
            InferenceSteps(numInferenceSteps, fallback: 150),
            guidanceScale,
            seed);

        // Decode latent to mel spectrogram
        var melSpectrogram = _audioVAE.Decode(melLatent);

        // Convert mel spectrogram to audio waveform
        return _audioVAE.MelSpectrogramToAudio(melSpectrogram, SampleRate, HopLength);
    }

    /// <summary>
    /// Generates latent using both encoders.
    /// </summary>
    private Tensor<T> GenerateWithDualEncoders(
        string prompt,
        string? negativePrompt,
        double durationSeconds,
        int numInferenceSteps,
        double guidanceScale,
        int? seed)
    {
        // Calculate latent dimensions for the duration
        var numSamples = (int)(durationSeconds * SampleRate);
        var numFrames = numSamples / HopLength + 1;
        var latentTimeFrames = numFrames / VAE.DownsampleFactor;

        var latentShape = new[] { 1, LatentChannels, latentTimeFrames, MelChannels / VAE.DownsampleFactor };

        // Encode prompts with both encoders
        IReadOnlyList<Tensor<T>?>? combinedEmbedding = null;
        IReadOnlyList<Tensor<T>?>? negativeEmbedding = null;
        if (_clapConditioner != null)
        {
            combinedEmbedding = EncodeContexts(_clapConditioner, prompt);
            if (guidanceScale > 1.0)
                negativeEmbedding = EncodeContexts(_clapConditioner, negativePrompt);
        }

        // Initialize random latent
        var rng = CreateInferenceRng(seed);
        var latent = SampleNoiseTensor(latentShape, rng);

        // Set up scheduler
        SetSchedulerTimesteps(numInferenceSteps, latentShape);
        latent = ScaleInitialNoise(latent);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            latent = DenoiseStep(latent, timestep, modelInput =>
            {
                Tensor<T> noisePrediction;

                if (combinedEmbedding != null && negativeEmbedding != null && guidanceScale > 1.0)
                {
                    // Classifier-free guidance
                    var condPred = PredictWithContexts(modelInput, timestep, combinedEmbedding);
                    var uncondPred = PredictWithContexts(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else if (combinedEmbedding != null)
                {
                    noisePrediction = PredictWithContexts(modelInput, timestep, combinedEmbedding);
                }
                else
                {
                    noisePrediction = _unet.PredictNoise(modelInput, timestep, null);
                }
                return noisePrediction;
            });
        }

        // Unscale latent for VAE decoding
        return _audioVAE.UnscaleLatent(latent);
    }

    /// <summary>
    /// Generates music from a text prompt with enhanced musical understanding.
    /// </summary>
    /// <param name="prompt">Text description of the desired music.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="durationSeconds">Duration of music to generate (max 30s).</param>
    /// <param name="numInferenceSteps">Denoising steps. Omit to use the configured count or 200 steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Audio waveform tensor [1, samples].</returns>
    /// <remarks>
    /// <para>
    /// AudioLDM 2 excels at music generation due to its dual encoder architecture.
    /// The T5/GPT-2 encoder provides better understanding of musical concepts like:
    ///
    /// - Genre descriptions ("jazz fusion", "baroque classical")
    /// - Mood and emotion ("melancholic", "uplifting")
    /// - Instrumentation ("string quartet", "electronic synths")
    /// - Tempo and rhythm ("slow waltz", "fast breakbeat")
    ///
    /// The CLAP encoder ensures the generated audio sounds authentic.
    /// </para>
    /// </remarks>
    public override Tensor<T> GenerateMusic(
        string prompt,
        string? negativePrompt = null,
        double? durationSeconds = null,
        int? numInferenceSteps = null,
        double guidanceScale = 4.5,
        int? seed = null)
    {
        // Music benefits from more inference steps and slightly higher guidance
        var defaultNegative = negativePrompt ?? "low quality, distorted, noise, static, mono, flat";

        return GenerateAudio(
            prompt,
            defaultNegative,
            durationSeconds ?? 20.0, // Longer default for music
            InferenceSteps(numInferenceSteps, fallback: 200),
            guidanceScale,
            seed);
    }

    /// <summary>
    /// Transforms audio based on a text prompt (audio-to-audio).
    /// </summary>
    /// <param name="inputAudio">Input audio waveform [batch, samples].</param>
    /// <param name="prompt">Text description for transformation.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="strength">Transformation strength (0.0-1.0).</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>Transformed audio waveform tensor.</returns>
    public virtual Tensor<T> TransformAudio(
        Tensor<T> inputAudio,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.5,
        int numInferenceSteps = 150,
        double guidanceScale = 4.0,
        int? seed = null)
    {
        if (_clapConditioner == null)
            throw new InvalidOperationException("Audio transformation requires a conditioning module.");

        // Convert input audio to mel spectrogram
        var inputMel = _audioVAE.AudioToMelSpectrogram(inputAudio, SampleRate, HopLength);

        // Encode to latent
        var latent = _audioVAE.Encode(inputMel, sampleMode: false);
        latent = _audioVAE.ScaleLatent(latent);

        // Encode prompts with dual encoders
        var combinedEmbedding = EncodeContexts(_clapConditioner, prompt);
        IReadOnlyList<Tensor<T>?>? negativeEmbedding = guidanceScale > 1.0
            ? EncodeContexts(_clapConditioner, negativePrompt)
            : null;

        // Calculate starting timestep based on strength
        SetSchedulerTimesteps(numInferenceSteps, latent._shape);
        var startStep = (int)(numInferenceSteps * (1.0 - strength));
        var remainingTimesteps = Scheduler.Timesteps.Skip(startStep).ToArray();

        // Add noise at starting timestep. Zero strength leaves no steps to run, so the input latent is kept
        // unchanged rather than noised with nothing to remove that noise.
        if (remainingTimesteps.Length > 0)
        {
            var rng = CreateInferenceRng(seed);
            var noise = SampleNoiseTensor(latent._shape, rng);
            latent = NoiseToTimestep(latent, noise, remainingTimesteps[0]);
        }

        // Denoising loop
        foreach (var timestep in remainingTimesteps)
        {
            BuildCancellation.ThrowIfRequested();
            latent = DenoiseStep(latent, timestep, modelInput =>
            {
                Tensor<T> noisePrediction;

                if (negativeEmbedding != null)
                {
                    var condPred = PredictWithContexts(modelInput, timestep, combinedEmbedding);
                    var uncondPred = PredictWithContexts(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else
                {
                    noisePrediction = PredictWithContexts(modelInput, timestep, combinedEmbedding);
                }
                return noisePrediction;
            });
        }

        // Decode to audio
        var unscaledLatent = _audioVAE.UnscaleLatent(latent);
        var outputMel = _audioVAE.Decode(unscaledLatent);
        return _audioVAE.MelSpectrogramToAudio(outputMel, SampleRate, HopLength);
    }

    /// <summary>
    /// Generates audio variations with enhanced diversity.
    /// </summary>
    /// <param name="inputAudio">Input audio waveform.</param>
    /// <param name="numVariations">Number of variations to generate.</param>
    /// <param name="variationStrength">How much to vary (0.0-1.0).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>List of audio variation tensors.</returns>
    public virtual List<Tensor<T>> GenerateVariations(
        Tensor<T> inputAudio,
        int numVariations = 4,
        double variationStrength = 0.3,
        int? seed = null)
    {
        var variations = new List<Tensor<T>>();
        var baseSeed = seed ?? RandomGenerator.Next();

        // Convert to latent once
        var inputMel = _audioVAE.AudioToMelSpectrogram(inputAudio, SampleRate, HopLength);
        var baseLatent = _audioVAE.Encode(inputMel, sampleMode: false);
        baseLatent = _audioVAE.ScaleLatent(baseLatent);

        var strength = NumOps.FromDouble(variationStrength);
        for (int i = 0; i < numVariations; i++)
        {
            var variationSeed = baseSeed + i;
            var rng = RandomHelper.CreateSeededRandom(variationSeed);

            // Add controlled noise
            var noise = SampleNoiseTensor(baseLatent._shape, rng);
            var noisyLatent = Engine.TensorAdd(baseLatent, Engine.TensorMultiplyScalar(noise, strength));

            // Decode variation
            var unscaled = _audioVAE.UnscaleLatent(noisyLatent);
            var melVar = _audioVAE.Decode(unscaled);
            var audioVar = _audioVAE.MelSpectrogramToAudio(melVar, SampleRate, HopLength);
            variations.Add(audioVar);
        }

        return variations;
    }

    /// <summary>
    /// Interpolates between two audio samples in latent space.
    /// </summary>
    /// <param name="audio1">First audio sample.</param>
    /// <param name="audio2">Second audio sample.</param>
    /// <param name="numSteps">Number of interpolation steps.</param>
    /// <returns>List of interpolated audio tensors.</returns>
    public virtual List<Tensor<T>> InterpolateAudio(
        Tensor<T> audio1,
        Tensor<T> audio2,
        int numSteps = 5)
    {
        var results = new List<Tensor<T>>();

        // Encode both to latent
        var mel1 = _audioVAE.AudioToMelSpectrogram(audio1, SampleRate, HopLength);
        var mel2 = _audioVAE.AudioToMelSpectrogram(audio2, SampleRate, HopLength);

        var latent1 = _audioVAE.Encode(mel1, sampleMode: false);
        var latent2 = _audioVAE.Encode(mel2, sampleMode: false);

        latent1 = _audioVAE.ScaleLatent(latent1);
        latent2 = _audioVAE.ScaleLatent(latent2);

        // Interpolate
        // Interpolation weights t = step / numSteps and their complements 1 - t
        int count = Math.Max(0, numSteps + 1);
        var tValues = new double[count];
        var complementValues = new double[count];
        for (int step = 0; step <= numSteps; step++)
        {
            tValues[step] = (double)step / numSteps;
            complementValues[step] = 1.0 - tValues[step];
        }

        var tWeights = new Tensor<double>(new[] { count }, new Vector<double>(tValues)).Cast<T>().ToArray();
        var complementWeights = new Tensor<double>(new[] { count }, new Vector<double>(complementValues)).Cast<T>().ToArray();

        for (int step = 0; step <= numSteps; step++)
        {
            // interpolated = (1 - t) * latent1 + t * latent2
            var scaledL1 = Engine.TensorMultiplyScalar<T>(latent1, complementWeights[step]);
            var scaledL2 = Engine.TensorMultiplyScalar<T>(latent2, tWeights[step]);
            var interpolated = Engine.TensorAdd<T>(scaledL1, scaledL2);

            // Decode
            var unscaled = _audioVAE.UnscaleLatent(interpolated);
            var mel = _audioVAE.Decode(unscaled);
            var audio = _audioVAE.MelSpectrogramToAudio(mel, SampleRate, HopLength);
            results.Add(audio);
        }

        return results;
    }

    #region IParameterizable Implementation





    /// <inheritdoc />
    #endregion

    #region ICloneable Implementation

    #endregion
}

/// <summary>
/// AudioLDM 2 model variant.
/// </summary>
public enum AudioLDM2Variant
{
    /// <summary>
    /// cvssp/audioldm2: one transformer block per context at each attention site.
    /// </summary>
    Base,

    /// <summary>
    /// cvssp/audioldm2-large: two transformer blocks per context and a second self-attending transformer at each site.
    /// </summary>
    Large,

    /// <summary>
    /// cvssp/audioldm2-music: the base U-Net layout, trained on music.
    /// </summary>
    Music
}

/// <summary>
/// AudioLDM 2's projection model (diffusers <c>AudioLDM2ProjectionModel</c>): projects the CLAP and T5 text embeddings to
/// the language model's width and brackets each with learned start and end embeddings, giving
/// <c>[sos, proj(clap), eos, sos_1, proj_1(t5), eos_1]</c>.
/// </summary>
/// <typeparam name="T">Numeric type.</typeparam>
internal sealed class AudioLDM2ProjectionModel<T> : IParameterSource<T>
{
    private readonly int _clapDim;
    private readonly int _t5Dim;
    private readonly int _outputDim;

    // diffusers' parameter order: sos_embed, eos_embed, sos_embed_1, eos_embed_1, projection, projection_1.
    private readonly Tensor<T> _sos;
    private readonly Tensor<T> _eos;
    private readonly Tensor<T> _sos1;
    private readonly Tensor<T> _eos1;
    private readonly Tensor<T> _weight;
    private readonly Tensor<T> _bias;
    private readonly Tensor<T> _weight1;
    private readonly Tensor<T> _bias1;

    public AudioLDM2ProjectionModel(int clapDim, int t5Dim, int outputDim, int? seed = null)
    {
        if (clapDim <= 0) throw new ArgumentOutOfRangeException(nameof(clapDim));
        if (t5Dim <= 0) throw new ArgumentOutOfRangeException(nameof(t5Dim));
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim));
        _clapDim = clapDim;
        _t5Dim = t5Dim;
        _outputDim = outputDim;

        var rng = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        // torch.ones for the start/end embeddings; nn.Linear's uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) for the maps.
        _sos = Filled(outputDim, 1.0);
        _eos = Filled(outputDim, 1.0);
        _sos1 = Filled(outputDim, 1.0);
        _eos1 = Filled(outputDim, 1.0);
        _weight = Uniform(new[] { outputDim, clapDim }, 1.0 / Math.Sqrt(clapDim), rng);
        _bias = Uniform(new[] { outputDim }, 1.0 / Math.Sqrt(clapDim), rng);
        _weight1 = Uniform(new[] { outputDim, t5Dim }, 1.0 / Math.Sqrt(t5Dim), rng);
        _bias1 = Uniform(new[] { outputDim }, 1.0 / Math.Sqrt(t5Dim), rng);
    }

    private IEnumerable<Tensor<T>> Tensors()
    {
        yield return _sos;
        yield return _eos;
        yield return _sos1;
        yield return _eos1;
        yield return _weight;
        yield return _bias;
        yield return _weight1;
        yield return _bias1;
    }

    private static Tensor<T> Filled(int length, double value)
    {
        var tensor = new Tensor<T>(new[] { length });
        tensor.Fill(MathHelper.GetNumericOperations<T>().FromDouble(value));
        return tensor;
    }

    private static Tensor<T> Uniform(int[] shape, double bound, Random rng)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return AiDotNetEngine.Current.TensorRandomUniformRange(
            shape, numOps.FromDouble(-bound), numOps.FromDouble(bound), rng.Next());
    }

    /// <summary>
    /// The projected sequence [batch, Nc + 2 (+ Nt + 2), outputDim] for a CLAP embedding ([batch, Nc, clapDim] or
    /// [batch, clapDim]) and an optional T5 embedding ([batch, Nt, t5Dim]).
    /// </summary>
    public Tensor<T> Forward(Tensor<T> clap, Tensor<T>? t5)
    {
        if (clap is null) throw new ArgumentNullException(nameof(clap));
        var parts = new List<Tensor<T>>();
        int batch = clap.Shape[0];
        parts.AddRange(Bracket(Project(clap, _weight, _bias, _clapDim), _sos, _eos));
        if (t5 is not null)
            parts.AddRange(Bracket(Project(t5, _weight1, _bias1, _t5Dim), _sos1, _eos1));
        return AiDotNetEngine.Current.TensorConcatenate(parts.ToArray(), 1);

        IEnumerable<Tensor<T>> Bracket(Tensor<T> sequence, Tensor<T> start, Tensor<T> end)
        {
            var engine = AiDotNetEngine.Current;
            var shape = new[] { batch, 1, _outputDim };
            yield return engine.TensorBroadcastTo(start.Reshape(new[] { 1, 1, _outputDim }), shape);
            yield return sequence;
            yield return engine.TensorBroadcastTo(end.Reshape(new[] { 1, 1, _outputDim }), shape);
        }
    }

    private Tensor<T> Project(Tensor<T> input, Tensor<T> weight, Tensor<T> bias, int inputDim)
    {
        var engine = AiDotNetEngine.Current;
        int width = input.Shape[input.Shape.Length - 1];
        if (width != inputDim)
            throw new ArgumentException($"Expected a {inputDim}-wide embedding; got {width}.", nameof(input));
        int batch = input.Shape[0];
        int tokens = input.Length / (batch * inputDim);
        var rows = engine.Reshape(input, new[] { batch * tokens, inputDim });
        var projected = engine.TensorAdd(
            engine.TensorMatMul(rows, engine.TensorTranspose(weight)),
            engine.TensorBroadcastTo(bias.Reshape(new[] { 1, _outputDim }), new[] { batch * tokens, _outputDim }));
        return engine.Reshape(projected, new[] { batch, tokens, _outputDim });
    }

    /// <inheritdoc />
    public long ParameterCount => Tensors().Sum(tensor => (long)tensor.Length);

    /// <inheritdoc />
    public Vector<T> GetParameters() => Vector<T>.Concatenate(Tensors().Select(tensor => new Vector<T>(tensor.AsSpan().ToArray())).ToArray());

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException($"Expected {ParameterCount} parameters, got {parameters.Length}.", nameof(parameters));
        int offset = 0;
        foreach (var tensor in Tensors())
        {
            parameters.AsSpan().Slice(offset, tensor.Length).CopyTo(tensor.AsWritableSpan());
            offset += tensor.Length;
        }
    }
}
