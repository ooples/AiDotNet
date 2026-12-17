using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// Emu Edit - precise image editing via recognition and generation tasks.
/// </summary>
/// <remarks>
/// <para><b>Architecture, per Sheynin et al.</b> Emu Edit is a LATENT DIFFUSION model built on Emu,
/// which "incorporated a <b>16-channel autoencoder</b> with encoder E and decoder D" and generates
/// at 512x512. That is the one place this model departs from its SmartEdit and MGIE siblings, which
/// inherit StableDiffusion's 4-channel latent: Emu's autoencoder is deliberately wider.</para>
///
/// <para>Its distinguishing mechanism is the <b>learned task embedding</b>. The paper: "for each
/// task, we learn a unique task embedding vector, and integrate it into the model through
/// cross-attention interactions, and by adding it to the timestep embedding" - so a single model
/// infers the right edit type from a free-form instruction rather than being told.</para>
///
/// <para><b>Why this derives from <see cref="LatentDiffusionModelBase{T}"/>.</b> It previously
/// derived from <c>VisionLanguageModelBase</c> and folded a flat list of layers in order, which
/// cannot express a U-Net's skip connections or timestep conditioning - and timestep conditioning
/// is exactly where this model's task embedding lives, so the old shape could not represent its
/// central idea. The latent-diffusion base supplies the scheduler, the sampling loop, the channel
/// padding and the diffusion training objective.</para>
///
/// <para><b>For Beginners:</b> Emu Edit changes a photo according to a written instruction. It
/// first works out what KIND of edit you are asking for - remove something, change a colour, add an
/// object - and uses that judgement to steer a diffusion model as it repeatedly removes noise from
/// the image.</para>
/// </remarks>
/// <example>
/// <code>
/// // Emu Edit: instruction-based image editing on a latent-diffusion backbone. Every constructor argument has a default,
/// // so the paper configuration needs none of them.
/// var model = new EmuEdit&lt;double&gt;();
///
/// // Or start from its options and change what you need.
/// var configured = new EmuEdit&lt;double&gt;(options: new EmuEditOptions());
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Emu Edit: Precise Image Editing via Recognition and Generation Tasks",
    "https://arxiv.org/abs/2311.10089",
    Year = 2024,
    Authors = "Sheynin et al."
)]
public partial class EmuEdit<T> : LatentDiffusionModelBase<T>, IImageEditingVLM<T>
{
    #region Constants

    /// <summary>
    /// Emu's 16-channel autoencoder, stated in the paper. Not StableDiffusion's 4 - this is the
    /// geometry Emu Edit inherits from Emu, and it is why this model is wider than its siblings.
    /// </summary>
    private const int LATENT_CHANNELS = 16;

    /// <summary>16 noisy latent channels plus 16 channels of the encoded source image.</summary>
    private const int INPUT_CHANNELS = 32;

    /// <summary>Emu Edit's sixteen editing and recognition tasks, each with a learned task embedding (Sec. 3.2).</summary>
    private const int EmuTaskCount = 16;

    #endregion

    #region Fields

    private readonly EmuEditOptions _editOptions;
    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;

    /// <summary>
    /// The instruction path: token and position embeddings, the edit head (depth <c>EditHeadLayers</c>, width the
    /// U-Net's cross-attention width) and the learned task embedding appended to its tokens.
    /// </summary>
    private InstructionEditGuidance<T> _guidance;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <summary>
    /// No separate text conditioner: the learned task embedding is what steers generation toward
    /// the correct edit type, and it reaches the denoiser through cross-attention and the timestep
    /// embedding rather than through a text-encoder module.
    /// </summary>
    public override IConditioningModule<T>? Conditioner => null;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    /// <summary>Width of the decoder whose tokens the edit head consumes.</summary>
    public int EmbeddingDimension => _editOptions.DecoderDim;

    /// <summary>Edge length of the produced image.</summary>
    public int OutputImageSize => _editOptions.OutputImageSize;

    /// <inheritdoc />
    int IVisualEncoder<T>.ImageSize => _editOptions.ImageSize;

    /// <summary>RGB. The VAE is built with inputChannels: 3 to match.</summary>
    int IVisualEncoder<T>.ImageChannels => 3;

    #endregion

    #region Constructor

    /// <summary>Creates an Emu Edit model.</summary>
    /// <param name="architecture">Optional architecture; a default is supplied when omitted.</param>
    /// <param name="options">Emu Edit options. Defaults follow the paper.</param>
    /// <param name="diffusionOptions">Diffusion schedule; defaults to the StableDiffusion schedule.</param>
    /// <param name="scheduler">Noise scheduler; defaults to the StableDiffusion scheduler.</param>
    /// <param name="unet">Optional pre-built denoiser.</param>
    /// <param name="vae">Optional pre-built VAE.</param>
    /// <param name="seed">Optional seed for reproducible initialization.</param>
    public EmuEdit(
        NeuralNetworkArchitecture<T>? architecture = null,
        EmuEditOptions? options = null,
        DiffusionModelOptions<T>? diffusionOptions = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        int? seed = null)
        : base(
            diffusionOptions ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new EulerDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _editOptions = options ?? new EmuEditOptions();
        InitializeComponents(unet, vae, seed);
    }

    [MemberNotNull(nameof(_unet), nameof(_vae), nameof(_guidance))]
    private void InitializeComponents(UNetNoisePredictor<T>? unet, StandardVAE<T>? vae, int? seed)
    {
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: INPUT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: _editOptions.UNetBaseChannels,
            channelMultipliers: _editOptions.UNetChannelMultipliers,
            numResBlocks: _editOptions.UNetNumResBlocks,
            attentionResolutions: _editOptions.UNetAttentionResolutions,
            contextDim: _editOptions.CrossAttentionDim,
            seed: seed);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: _editOptions.VaeBaseChannels,
            channelMultipliers: _editOptions.VaeChannelMultipliers,
            numResBlocksPerLevel: _editOptions.VaeNumResBlocksPerLevel,
            latentScaleFactor: 0.18215,
            seed: seed);

        _guidance = new InstructionEditGuidance<T>(_editOptions.VocabSize, _editOptions.MaxSequenceLength,
            _editOptions.CrossAttentionDim, _editOptions.NumHeads, _editOptions.EditHeadLayers,
            _editOptions.DropoutRate, taskCount: EmuTaskCount);
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_vae);
        RegisterParameterComponent(_guidance.TokenEmbedding);
        RegisterParameterComponent(_guidance.PositionEmbedding);
        foreach (var block in _guidance.Blocks)
        {
            RegisterParameterComponent(block);
        }

        RegisterParameterComponent(_guidance.TaskClassifier);
        RegisterParameterComponent(_guidance.TaskEmbedding);
    }

    #endregion

    #region IImageEditingVLM

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        return EncodeToLatent(image);
    }

    /// <summary>Edits <paramref name="image"/> according to <paramref name="instruction"/>.</summary>
    public Tensor<T> EditImage(Tensor<T> image, string instruction)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (instruction is null)
            throw new ArgumentNullException(nameof(instruction));

        // Both inputs condition every step (InstructPix2Pix, Sec. 3.2): the source latent is concatenated to the
        // noisy latent as the U-Net's extra input channels, and the denoiser cross-attends to the edit-head output
        // computed from the instruction tokens. Previously the edit-head output was discarded, the instruction was never
        // tokenized and sampling started from noise alone, so every image and instruction gave the same result.
        var sourceLatent = InstructionEditGuidance<T>.SourceLatent(Engine, _vae, image, _editOptions.OutputImageSize);
        var (guidance, nullGuidance) = _guidance.Encode(Engine, instruction, sourceLatent.Shape[0]);
        var edited = GenerateConditioned(sourceLatent.Shape.ToArray(), _editOptions.NumDiffusionSteps, seed: null,
            standardNoise: null, InstructionEditGuidance<T>.GuidedPrediction(Engine, _unet, sourceLatent, guidance,
                nullGuidance, _editOptions.GuidanceScale));
        var decoded = DecodeFromLatent(edited);
        return image.Rank == 3 ? Engine.Reshape(decoded, new[] { decoded.Shape[1], decoded.Shape[2], decoded.Shape[3] }) : decoded;
    }

    #endregion

    // PredictNoise is deliberately NOT overridden. LatentDiffusionModelBase already calls
    // EnsureLatentShape, pads the 16-channel latent up to the U-Net's 32 inputChannels and strips
    // the result back to LatentChannels.

    #region Metadata

    /// <inheritdoc />
    public override ModelOptions GetOptions() => _editOptions;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "EmuEdit",
            Version = "1.0",
            Description = "Precise instruction-based image editing with learned task embeddings",
            FeatureCount = (int)Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "emu-16ch-latent-task-embedding");
        metadata.SetProperty("latentChannels", LATENT_CHANNELS);
        metadata.SetProperty("editHeadLayers", _editOptions.EditHeadLayers);
        metadata.SetProperty("paper", "arXiv:2311.10089");
        return metadata;
    }

    #endregion
}
