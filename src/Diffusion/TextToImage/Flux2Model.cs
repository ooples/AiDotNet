using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>FLUX.2, a text-to-image model by Black Forest Labs.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A transformer (<see cref="Flux2TransformerPredictor{T}"/>) turns noise into the latent of an image along a rectified flow, and
/// an autoencoder with 32 latent channels turns the latent into the image. Defaults of the published models
/// (black-forest-labs/flux2, src/flux2/util.py and model.py):
/// </para>
/// <list type="table">
/// <listheader><term>Variant</term><description>Joint and single-stream blocks, width, steps, guidance scale</description></listheader>
/// <item><term>Dev</term><description>8 + 48, 6144, 50 steps, 4.0 as an input of the network</description></item>
/// <item><term>Klein4B</term><description>5 + 20, 3072, 4 steps, no guidance</description></item>
/// <item><term>Klein9B</term><description>8 + 24, 4096, 4 steps, no guidance</description></item>
/// <item><term>KleinBase4B</term><description>as Klein4B, 50 steps, classifier-free guidance at 4.0</description></item>
/// <item><term>KleinBase9B</term><description>as Klein9B, 50 steps, classifier-free guidance at 4.0</description></item>
/// </list>
/// <para>
/// The text states are three hidden layers of the text encoder side by side: Mistral Small 3's 10th, 20th and 30th for Dev,
/// Qwen3's 9th, 18th and 27th for the klein models, 512 tokens each. A conditioner that produces them has to be passed in.
/// </para>
/// <para><b>For Beginners:</b> Describe a picture and the model paints it, starting from noise. The klein variants are smaller
/// and much faster than Dev.</para>
/// </remarks>
/// <example>
/// <code>
/// // The small, fast model
/// var flux2 = new Flux2Model&lt;float&gt;(variant: Flux2Variant.Klein4B, conditioner: conditioner);
/// var image = flux2.GenerateFromText("A lighthouse at dawn", width: 1024, height: 1024, seed: 42);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FLUX.2", "https://github.com/black-forest-labs/flux2")]
public partial class Flux2Model<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    /// <summary>
    /// Default image width for FLUX.2 (1024x1024).
    /// </summary>
    public const int DefaultWidth = 1024;

    /// <summary>
    /// Default image height for FLUX.2 (1024x1024).
    /// </summary>
    public const int DefaultHeight = 1024;

    private const int LATENT_CHANNELS = 32;
    private const double BASE_GUIDANCE_SCALE = 4.0;
    private const double DISTILLED_GUIDANCE_SCALE = 1.0;

    #endregion

    #region Fields

    private Flux2TransformerPredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly Flux2Variant _variant;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <summary>FLUX.2 packs PatchSize x PatchSize latent patches (2x2 by default) into one token; resolution-dependent shifting counts those tokens, so the size comes from the predictor actually in use.</summary>
    private protected override int LatentPatchSize => _predictor.PatchSize;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    /// <summary>Gets the published model whose defaults this one has.</summary>
    public Flux2Variant Variant => _variant;

    /// <summary>Gets whether the variant was distilled to work without guidance.</summary>
    public bool IsGuidanceFree => _variant is Flux2Variant.Klein4B or Flux2Variant.Klein9B;

    #endregion

    #region Constructor

    /// <summary>Initializes a FLUX.2 model.</summary>
    /// <param name="architecture">Optional neural network architecture.</param>
    /// <param name="options">The options; <see cref="Flux2Options{T}"/> also sets the transformer. Null uses the variant's.</param>
    /// <param name="scheduler">The noise schedule. Null uses the published flow matching with its shift by image size.</param>
    /// <param name="predictor">The transformer. Null builds the one of <see cref="Flux2Options{T}.Transformer"/>.</param>
    /// <param name="vae">The autoencoder, with 32 latent channels. Null builds the published size.</param>
    /// <param name="conditioner">The text encoder.</param>
    /// <param name="variant">The published model whose defaults to use (default: Dev).</param>
    /// <param name="seed">Seed of the random numbers.</param>
    public Flux2Model(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        Flux2TransformerPredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        Flux2Variant variant = Flux2Variant.Dev,
        int? seed = null)
        : base(
            options is null ? new Flux2Options<T>() : new Flux2Options<T>(options),
            // Rectified-flow Euler sampling with FLUX.2's resolution-dependent shift (diffusers Flux2Pipeline:
            // mu = compute_empirical_mu(image_seq_len, num_steps), image_seq_len the packed 2x2 latent tokens).
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow(), useDynamicShifting: true,
                dynamicShiftRule: FlowMatchingDynamicShiftRule.Flux2Empirical),
            architecture)
    {
        _conditioner = conditioner;
        _variant = variant;

        InitializeLayers(predictor, vae, seed);

        SetGuidanceScale(_predictor.EmbeddedGuidance ?? (IsGuidanceFree ? DISTILLED_GUIDANCE_SCALE : BASE_GUIDANCE_SCALE));
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(Flux2TransformerPredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        var transformer = (DiffusionOptions as Flux2Options<T>)?.Transformer ?? new Flux2TransformerOptions(_variant);
        _predictor = predictor ?? new Flux2TransformerPredictor<T>(transformer.With(PredictorSize), lossFunction: null, seed);

        // AutoEncoderParams of the official autoencoder.py. It has no scale factor: the published weights bring a mean and a
        // variance for each packed channel, which an untrained autoencoder doesn't have.
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentScaleFactor: 1.0,
            seed: seed);
    }

    #endregion

    #region Generation Methods

    /// <inheritdoc />
    protected override int PublishedInferenceSteps => IsGuidanceFree ? 4 : 50;

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        return base.GenerateFromText(
            prompt,
            negativePrompt,
            width,
            height,
            numInferenceSteps,
            guidanceScale,
            seed);
    }

    /// <inheritdoc />
    public override Tensor<T> ImageToImage(
        Tensor<T> inputImage,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.75,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        return base.ImageToImage(
            inputImage,
            prompt,
            negativePrompt,
            strength,
            numInferenceSteps,
            guidanceScale,
            seed);
    }

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = $"FLUX.2 [{_variant}]",
            Version = _variant.ToString(),
            Description = $"FLUX.2 [{_variant}]: a transformer with {_predictor.NumJointLayers} joint and {_predictor.NumSingleLayers} single-stream blocks, trained by flow matching",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("base_model", "FLUX.2");
        metadata.SetProperty("context_dim", _predictor.ContextDimension);
        metadata.SetProperty("hidden_size", _predictor.HiddenSize);
        metadata.SetProperty("joint_layers", _predictor.NumJointLayers);
        metadata.SetProperty("single_layers", _predictor.NumSingleLayers);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_resolution", DefaultWidth);
        metadata.SetProperty("guidance_free", IsGuidanceFree);
        metadata.SetProperty("default_guidance_scale", GuidanceScale);
        metadata.SetProperty("default_inference_steps", PublishedInferenceSteps);

        return metadata;
    }

    #endregion
}
