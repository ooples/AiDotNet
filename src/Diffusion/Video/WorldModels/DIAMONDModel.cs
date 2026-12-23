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

namespace AiDotNet.Diffusion.Video.WorldModels;

/// <summary>
/// DIAMOND diffusion-based game engine from video with action conditioning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "DIAMOND: Diffusion for World Modeling" (2024)</item></list></para>
/// <para><b>For Beginners:</b> DIAMOND is a game engine built from video - it learns to simulate game environments from recorded gameplay. Given an action (e.g., press right), it predicts what the next frame should look like.</para>
/// <para>
/// DIAMOND (DIffusion As a Model Of eNvironment Dreams) creates a game engine from video using
/// action-conditioned diffusion. The model learns environment dynamics from gameplay video and
/// can generate consistent game frames conditioned on player actions, effectively creating a
/// playable world model.
/// </para>
/// <para>
/// Technical specifications:
/// - Architecture: Action-Conditioned Diffusion + World Dynamics Learning
/// - Latent channels: 16
/// - Default: 1 frames at 30 FPS
/// - Supports I2V: Yes | T2V: Yes | V2V: No
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new DiffusionModelOptions&lt;float&gt; { LatentChannels = 16, DefaultInferenceSteps = 10 };
/// var actionInput = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 1, 32, 32 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new DIAMONDModel&lt;float&gt;(options: options))
///     .Build(trainX, trainY);
/// var nextFrame = result.Predict(actionInput);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.VideoGeneration)]
[ModelTask(ModelTask.TextToVideo)]
[ModelTask(ModelTask.ImageToVideo)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DIAMOND: Diffusion for World Modeling", "https://arxiv.org/abs/2405.12399", Year = 2024, Authors = "Alonso et al.")]
public partial class DIAMONDModel<T> : VideoDiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_temporalVAE);
    }

    private const int LATENT_CHANNELS = 16;
    private const int CONTEXT_DIM = 4096;
    private const int DEFAULT_NUM_FRAMES = 1;
    private const int DEFAULT_FPS = 30;

    private DiTNoisePredictor<T> _predictor;
    private TemporalVAE<T> _temporalVAE;
    private readonly IConditioningModule<T>? _conditioner;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _temporalVAE;
    /// <inheritdoc />
    public override IVAEModel<T>? TemporalVAE => _temporalVAE;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;
    /// <inheritdoc />
    public override bool SupportsImageToVideo => true;
    /// <inheritdoc />
    public override bool SupportsTextToVideo => true;
    /// <inheritdoc />
    public override bool SupportsVideoToVideo => false;

    /// <summary>
    /// Initializes a new instance of DIAMONDModel with full customization support.
    /// </summary>
    public DIAMONDModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        DiTNoisePredictor<T>? predictor = null,
        TemporalVAE<T>? temporalVAE = null,
        IConditioningModule<T>? conditioner = null,
        int defaultNumFrames = DEFAULT_NUM_FRAMES,
        int defaultFPS = DEFAULT_FPS)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
            },
            // DIAMOND (Alonso et al. 2024) is an EDM denoiser (Karras et al. 2022 preconditioning, sigma_data 0.5),
            // sampled with first-order Euler steps on sigma 0.002 to 5, rho 7 (eloialonso/diamond
            // DiffusionSamplerConfig defaults and config/agent/default.yaml).
            scheduler ?? new EDMDPMSolverMultistepScheduler<T>(
                SchedulerConfig<T>.CreateDefault(),
                sigmaMin: 0.002, sigmaMax: 5.0, sigmaData: 0.5, rho: 7.0, solverOrder: 1),
            defaultNumFrames,
            defaultFPS,
            architecture)
    {
        _conditioner = conditioner;
        InitializeLayers(predictor, temporalVAE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_temporalVAE))]
    private void InitializeLayers(
        DiTNoisePredictor<T>? predictor,
        TemporalVAE<T>? temporalVAE)
    {
        _predictor = predictor ?? new DiTNoisePredictor<T>(
            inputChannels: LATENT_CHANNELS,
            hiddenSize: PredictorSize.HiddenSize ?? 1536,
            numLayers: PredictorSize.NumLayers ?? 24,
            numHeads: PredictorSize.NumHeads ?? 16,
            patchSize: 2,
            contextDim: CONTEXT_DIM)
        {
            ZeroStart = TransformerZeroStart.OutputProjection
        };

        _temporalVAE = temporalVAE ?? new TemporalVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numTemporalLayers: VaeSize.NumTemporalLayers ?? 3,
            temporalKernelSize: 3,
            causalMode: true,
            latentScaleFactor: 0.13025);
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "DIAMOND",
            Version = "1.0",
            Description = "DIAMOND diffusion-based game engine from video with action conditioning.",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        metadata.SetProperty("architecture", "dit-action-conditioned-world");
        metadata.SetProperty("open_source", true);
        metadata.SetProperty("latent_channels", LATENT_CHANNELS);
        metadata.SetProperty("default_frames", DEFAULT_NUM_FRAMES);
        return metadata;
    }
}
