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
/// PowerPaint v2 model for versatile task-aware image inpainting with learnable task prompts.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PowerPaint uses learnable task prompts to handle multiple inpainting tasks including
/// text-guided object insertion, object removal, shape-guided generation, and outpainting
/// with a single model. Task-specific prompt tokens are prepended to guide behavior.
/// Built on the Stable Diffusion 1.5 inpainting U-Net with the CLIP ViT-L/14 text encoder, as released
/// (JunhaoZhuang/PowerPaint-v1: unet/ + text_encoder/; its diffusers U-Net is 859,535,364 parameters).
/// </para>
/// <para>
/// <b>For Beginners:</b> PowerPaint is a versatile inpainting model that can handle
/// many different tasks: removing objects, inserting new objects, changing shapes, or
/// extending images. You just tell it which task you want, and it adapts automatically
/// through special learned task tokens.
/// </para>
/// <para>
/// Technical specifications:
/// - Base model: Stable Diffusion 1.5 inpainting (UNet); PowerPaint v2's separate BrushNet branch is not built
/// - Text encoder: CLIP ViT-L/14 (768-dim context; PowerPaint-v2-1's base U-Net config also has
///   cross_attention_dim 768)
/// - Input channels: 9 (4 latent + 4 masked image + 1 mask)
/// - Task prompts: 4 learnable tokens per task type
/// - Tasks: text-guided insertion, removal, shape-guided, outpainting
/// - Resolution: 512x512 native
///
/// Reference: Zhuang et al., "A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 30 };
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new PowerPaintModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var inpainted = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Inpainting)]
[ModelTask(ModelTask.Editing)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Task is Worth One Word: Learning with Task Prompts for High-Quality Versatile Image Inpainting", "https://arxiv.org/abs/2312.03594", Year = 2024, Authors = "Zhuang et al.")]
public partial class PowerPaintModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    private const int LATENT_CHANNELS = 4;
    private const int PP_CONTEXT_DIM = 768;
    private const double DEFAULT_GUIDANCE = 7.5;

    private UNetNoisePredictor<T> _predictor;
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

    public PowerPaintModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options ?? new DiffusionModelOptions<T> { TrainTimesteps = 1000, BetaStart = 0.00085, BetaEnd = 0.012, BetaSchedule = BetaSchedule.ScaledLinear },
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()), architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: 9, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: [4, 2, 1],
            // A supplied conditioner sets the cross-attention width; the release's CLIP ViT-L/14 (768) is the default.
            contextDim: _conditioner?.EmbeddingDimension ?? PP_CONTEXT_DIM, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);
    }



    /// <inheritdoc />
    internal override string? MissingFromPaper =>
        "chooses the task with learned task prompts (arXiv:2312.03594), which are missing here";

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "PowerPaint",
            Version = "2.0",
            Description = "Versatile task-aware inpainting with learnable task prompts on SD 1.5 inpainting",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "task-prompt-sd15-inpainting");
        m.SetProperty("base_model", "Stable Diffusion 1.5 inpainting");
        m.SetProperty("text_encoder", "CLIP ViT-L/14");
        m.SetProperty("context_dim", _predictor.ContextDimension);
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("tasks", "insertion, removal, shape-guided, outpainting");
        return m;
    }
}
