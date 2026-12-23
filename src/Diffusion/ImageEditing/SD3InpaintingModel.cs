using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.Diffusion.ImageEditing;

/// <summary>
/// Stable Diffusion 3 inpainting model using MMDiT architecture for mask-guided generation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Adapts the SD3 MMDiT (Multimodal Diffusion Transformer) architecture for inpainting.
/// Uses 16-channel latent space with the MMDiT-X noise predictor for high-quality
/// mask-conditioned generation with improved text understanding via triple text encoders.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is Stable Diffusion 3's inpainting mode. SD3 uses a modern
/// transformer architecture (instead of U-Net) and three text encoders for better prompt
/// understanding. It produces high-quality inpainting results with excellent text following.
/// </para>
/// <para>
/// Technical specifications (SD3 Medium):
/// - Architecture: MMDiT-X (Multimodal Diffusion Transformer with cross-attention)
/// - Hidden size: 1536, 24 joint attention layers, 24 heads
/// - Text encoders: CLIP-L (768-dim) + CLIP-G (1280-dim) + T5-XXL (4096-dim)
/// - Latent space: 16 channels with rectified flow training
/// - Prediction type: v-prediction (velocity)
/// - Resolution: Up to 1024x1024 (aspect-ratio buckets)
///
/// Reference: Esser et al., "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", ICML 2024
/// </para>
/// <para>
/// The latents are scaled as Stable Diffusion 3's: this model uses its autoencoder. That is a conclusion; no configuration of its own was read.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 28 };
/// var maskedInput = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new SD3InpaintingModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var inpainted = result.Predict(maskedInput);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Inpainting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", "https://arxiv.org/abs/2403.03206", Year = 2024, Authors = "Esser et al.")]
public partial class SD3InpaintingModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 16;
    private const int SD3_HIDDEN_SIZE = 1536;
    private const int SD3_NUM_LAYERS = 24;
    private const int SD3_NUM_HEADS = 24;
    private const int SD3_CONTEXT_DIM = 4096;
    private const double DEFAULT_GUIDANCE = 7.0;
    private const int DEFAULT_STEPS = 28;

    private MMDiTXNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    public SD3InpaintingModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, MMDiTXNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new DiffusionModelOptions<T> { TrainTimesteps = 1000, BetaStart = 0.0001, BetaEnd = 0.02, BetaSchedule = BetaSchedule.Linear },
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()), architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(MMDiTXNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new MMDiTXNoisePredictor<T>(
            seed: seed,
            hiddenSizeOverride: PredictorSize.HiddenSize ?? 0,
            numLayersOverride: PredictorSize.NumLayers ?? 0,
            numHeadsOverride: PredictorSize.NumHeads ?? 0);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4], numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentNormalization: PublishedLatentNormalizations.StableDiffusion3, seed: seed)
        {
            FormerLatentScale = 1.5305
        };
    }



    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "SD3 Inpainting",
            Version = "3.0",
            Description = "SD3 MMDiT-based inpainting with triple text encoders and rectified flow",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "mmdit-x-inpainting");
        m.SetProperty("hidden_size", SD3_HIDDEN_SIZE);
        m.SetProperty("num_layers", SD3_NUM_LAYERS);
        m.SetProperty("num_heads", SD3_NUM_HEADS);
        m.SetProperty("context_dim", SD3_CONTEXT_DIM);
        m.SetProperty("text_encoder_1", "CLIP ViT-L/14");
        m.SetProperty("text_encoder_2", "CLIP ViT-G/14");
        m.SetProperty("text_encoder_3", "T5-XXL");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("default_steps", DEFAULT_STEPS);
        m.SetProperty("training", "rectified-flow-v-prediction");
        return m;
    }
}
