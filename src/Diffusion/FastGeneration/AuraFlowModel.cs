using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion.FastGeneration;

/// <summary>
/// AuraFlow model — open-source flow-matching text-to-image model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// AuraFlow is an open-source flow-matching model from Fal.ai that uses a modified
/// DiT architecture with flow matching for high-quality text-to-image generation.
/// </para>
/// <para>
/// <b>For Beginners:</b> AuraFlow is a community-driven alternative to commercial models:
///
/// Key characteristics:
/// - Flow matching: continuous-time formulation (not discrete DDPM steps)
/// - DiT backbone: transformer-based denoiser
/// - Open-source: fully open weights and code
/// - T5 text encoder for strong prompt understanding
/// - Competitive quality with commercial models
///
/// Use AuraFlow when you need:
/// - Open-source flow-matching model
/// - Alternative to SD3/Flux architecture
/// - Research-friendly model
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: DiT with flow matching
/// - Text encoder: T5-XXL (4096-dim)
/// - Resolution: 1024x1024
/// - Latent channels: 4, 8x downsampling
/// - Scheduler: Flow matching (Euler/midpoint)
///
/// Reference: Fal.ai, "AuraFlow v0.3", 2024
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an AuraFlow model for open-source flow-matching generation
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 4, DefaultInferenceSteps = 28 };
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 128, 128 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new AuraFlowModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("AuraFlow v0.3", "https://blog.fal.ai/auraflow/", Year = 2024, Authors = "Fal.ai")]
public partial class AuraFlowModel<T> : LatentDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_dit);
        RegisterParameterComponent(_vae);
    }

    #region Constants

    public const int DefaultWidth = 1024;
    public const int DefaultHeight = 1024;
    private const int LATENT_CHANNELS = 4;
    private const int CROSS_ATTENTION_DIM = 4096;
    private const double DEFAULT_GUIDANCE_SCALE = 3.5;

    #endregion

    #region Fields

    private DiTNoisePredictor<T> _dit;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _dit;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    /// <remarks>Our choice: the model samples with guidance, and no published rate was found.</remarks>
    private protected override double DefaultUnconditionalProbability => 0.1;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />

    #endregion

    #region Constructor

    public AuraFlowModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? dit = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(
            options ?? CreateDefaultOptions(),
            // fal/AuraFlow samples a rectified flow with velocity prediction (FlowMatchEulerDiscreteScheduler).
            // The checkpoint's timestep shift (fal/AuraFlow: shift 1.73).
            scheduler ?? new FlowMatchingScheduler<T>((options ?? CreateDefaultOptions()).CreateSchedulerConfig(), shift: 1.73)
            {
                // The AuraFlow pipeline lets the scheduler build its own grid (set_timesteps without sigmas).
                SigmaGrid = FlowMatchingSigmaGrid.SchedulerDefault,
            },
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(dit, vae, seed);
    }

    #endregion

    #region Layer Initialization

    [MemberNotNull(nameof(_dit), nameof(_vae))]
    private void InitializeLayers(DiTNoisePredictor<T>? dit, StandardVAE<T>? vae, int? seed)
    {
        // Zero start of minRF's advanced/mmdit.py, AuraFlow's training code.
        _dit = dit ?? new DiTNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS, hiddenSize: PredictorSize.HiddenSize ?? 1536,
            numLayers: PredictorSize.NumLayers ?? 24, numHeads: PredictorSize.NumHeads ?? 24, patchSize: 2,
            contextDim: CROSS_ATTENTION_DIM, seed: seed) { ZeroStart = DiTZeroStart.Output | DiTZeroStart.BlockModulation };

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, latentScaleFactor: 0.13025, seed: seed);
    }

    #endregion

    #region Generation Methods

    /// <inheritdoc />
    public override Tensor<T> GenerateFromText(
        string prompt, string? negativePrompt = null,
        int width = DefaultWidth, int height = DefaultHeight,
        int? numInferenceSteps = null, double? guidanceScale = null, int? seed = null)
    {
        return base.GenerateFromText(prompt, negativePrompt, width, height,
            numInferenceSteps, guidanceScale ?? DEFAULT_GUIDANCE_SCALE, seed);
    }

    #endregion

    #region IParameterizable



    #endregion

    #region ICloneable

    #endregion

    #region Metadata

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "AuraFlow",
            Version = "0.3",
            Description = "AuraFlow open-source flow-matching text-to-image model",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", "dit-flow-matching");
        m.SetProperty("text_encoder", "T5-XXL");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_resolution", DefaultWidth);
        return m;
    }

    #endregion

    /// <summary>
    /// AuraFlow's noise process (fal/AuraFlow): a rectified flow over 1000 steps with velocity prediction.
    /// </summary>
    private static DiffusionModelOptions<T> CreateDefaultOptions() => new DiffusionModelOptions<T>
        {
            TrainTimesteps = 1000,
            BetaStart = 0.0001,
            BetaEnd = 0.02,
            BetaSchedule = BetaSchedule.Linear,
            PredictionType = DiffusionPredictionType.VPrediction
        };
}
