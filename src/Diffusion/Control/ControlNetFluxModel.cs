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

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// ControlNet adapted for the FLUX.1 architecture with flow matching.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Adapts ControlNet conditioning for FLUX.1's flow-matching diffusion framework
/// with double-stream transformer blocks. Uses 16-channel latent space and
/// rectified flow scheduling native to FLUX.
/// </para>
/// <para>
/// <b>For Beginners:</b> This brings ControlNet's "follow my reference image" capability
/// to FLUX models. FLUX uses a different internal architecture than Stable Diffusion,
/// so this specialized version ensures control signals work correctly with FLUX.
/// </para>
/// <para>
/// Control path: a FLUX ControlNet (the transformer form of Zhang et al. 2023, as diffusers' FluxControlNetModel).
/// The control image is encoded by the VAE and patch-embedded by a zero-initialized linear layer, added to the image
/// tokens of a trainable copy of the transformer's embeddings and of its first double-stream and single-stream blocks
/// (a quarter of each, rounded up: 5 and 10 of FLUX.1's 19 and 38). Each copied block's image tokens pass through a
/// zero-initialized linear layer and are added to the base transformer's image tokens after its blocks, each residual
/// serving ceil(blocks / residuals) consecutive blocks, scaled by the conditioning strength. The copy starts from the
/// transformer's weights, so an untrained ControlNet leaves the base prediction unchanged.
/// </para>
/// <para>
/// The latents are scaled as FLUX.1's: this model uses its autoencoder. That is a conclusion; no configuration of its own was read.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ControlNet for FLUX.1 architecture
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
///     LatentChannels = 16,
///     DefaultInferenceSteps = 28
/// };
///
/// // Generate with edge-guided control
/// var edgeCondition = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 1, 1024, 1024 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ControlNetFluxModel&lt;float&gt;(options: options, controlType: ControlType.Canny))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(edgeCondition);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Adding Conditional Control to Text-to-Image Diffusion Models", "https://arxiv.org/abs/2302.05543")]
public partial class ControlNetFluxModel<T> : LatentDiffusionModelBase<T>, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
        RegisterParameterComponent(_controlNet);
    }

    private const int FLUX_LATENT_CHANNELS = 16;
    private const int FLUX_CONTEXT_DIM = 4096;
    private const double DEFAULT_GUIDANCE = 3.5;

    private FluxDoubleStreamPredictor<T> _predictor;
    private StandardVAE<T> _vae;
    /// <summary>
    /// The FLUX ControlNet: a trainable copy of the transformer's embeddings and of a quarter of its double- and
    /// single-stream blocks, with zero-initialized control embedding and output projections.
    /// </summary>
    private TransformerControlNetBranch<T> _controlNet;

    /// <summary>The control encoder, for tests that check what a clone shares with its source.</summary>
    private readonly IConditioningModule<T>? _conditioner;
    private readonly ControlType _controlType;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;
    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;
    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;
    /// <inheritdoc />
    public override int LatentChannels => FLUX_LATENT_CHANNELS;
    /// <inheritdoc />

    /// <summary>
    /// Initializes a new ControlNet-FLUX model.
    /// </summary>
    public ControlNetFluxModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        FluxDoubleStreamPredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        ControlType controlType = ControlType.Canny,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear
            },
            scheduler ?? new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
            architecture)
    {
        _controlType = controlType;
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae), nameof(_controlNet))]
    private void InitializeLayers(FluxDoubleStreamPredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new FluxDoubleStreamPredictor<T>(
            inputChannels: 16,
            hiddenSize: PredictorSize.HiddenSize ?? FluxDoubleStreamPredictor<T>.PaperHiddenSize,
            numJointLayers: PredictorSize.NumLayers ?? FluxDoubleStreamPredictor<T>.PaperNumJointLayers,
            numSingleLayers: PredictorSize.NumSingleLayers ?? FluxDoubleStreamPredictor<T>.PaperNumSingleLayers,
            numHeads: PredictorSize.NumHeads ?? FluxDoubleStreamPredictor<T>.PaperNumHeads,
            seed: seed);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: FLUX_LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            latentNormalization: PublishedLatentNormalizations.Flux1,
            seed: seed)
        {
            FormerLatentScale = 0.18215
        };

        // A quarter of the double- and single-stream blocks, rounded up (5 and 10 at FLUX.1 scale).
        _controlNet = new TransformerControlNetBranch<T>(
            _predictor,
            TransformerControlNetBranch<T>.CopiedBlocks(_predictor.NumJointLayers, 4),
            TransformerControlNetBranch<T>.CopiedBlocks(_predictor.NumSingleLayers, 4));
    }


    /// <summary>The transformer ControlNet.</summary>
    internal TransformerControlNetBranch<T> ControlNet => _controlNet;

    /// <summary>
    /// Generates an image whose structure follows <paramref name="controlImage"/>: the ControlNet's residuals act on the
    /// transformer's image tokens at every denoising step.
    /// </summary>
    /// <param name="prompt">The text prompt.</param>
    /// <param name="controlImage">
    /// The control image as an RGB image at the output size, [1, 3, height, width]; the VAE encodes it to the latent.
    /// </param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="width">Output width in pixels.</param>
    /// <param name="height">Output height in pixels.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Guidance scale, or null for the model's default.</param>
    /// <param name="conditioningStrength">How strongly the control acts (the scale of its residuals; 0 turns it off).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    public virtual Tensor<T> GenerateWithControl(
        string prompt,
        Tensor<T> controlImage,
        string? negativePrompt = null,
        int width = 1024,
        int height = 1024,
        int numInferenceSteps = 50,
        double? guidanceScale = null,
        double conditioningStrength = 1.0,
        int? seed = null)
    {
        var controlLatent = EncodeToLatent(controlImage, sampleMode: false);
        var latentShape = new[] { 1, FLUX_LATENT_CHANNELS, height / VAE.DownsampleFactor, width / VAE.DownsampleFactor };
        if (!controlLatent.Shape.ToArray().SequenceEqual(latentShape))
            throw new ArgumentException(
                $"The control image must be [1, 3, {height}, {width}]; its latent is [{string.Join(", ", controlLatent.Shape)}].",
                nameof(controlImage));
        return SampleWithNoisePrediction(
            prompt, negativePrompt, latentShape, numInferenceSteps, guidanceScale, seed,
            (latents, timestep, conditioning) => _controlNet.PredictNoise(
                _predictor, latents, timestep, conditioning, controlLatent, conditioningStrength));
    }

    /// <summary>
    /// Predicts noise for one denoising step with the ControlNet reading <paramref name="controlImage"/>, encoded by the
    /// VAE.
    /// </summary>
    internal Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> controlImage, double strength = 1.0)
        => _controlNet.PredictNoise(
            _predictor, noisyLatent, timestep, conditioning, EncodeToLatent(controlImage, sampleMode: false), strength);

    /// <summary>
    /// Carries the ControlNet's initialized state to a clone: the weights move through the base clone, but the copy is
    /// taken from the transformer on first use, and a clone of a trained model must not replace its weights.
    /// </summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
        => _controlNet.IsInitialized = ((ControlNetFluxModel<T>)source)._controlNet.IsInitialized;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "ControlNet-FLUX",
            Version = "1.0",
            Description = "ControlNet adapted for FLUX.1 flow-matching architecture",
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "flux-double-stream-controlnet");
        metadata.SetProperty("base_model", "FLUX.1");
        metadata.SetProperty("text_encoder", "CLIP-L + T5-XXL");
        metadata.SetProperty("context_dim", FLUX_CONTEXT_DIM);
        metadata.SetProperty("control_type", _controlType.ToString());
        metadata.SetProperty("latent_channels", FLUX_LATENT_CHANNELS);
        metadata.SetProperty("guidance_scale", DEFAULT_GUIDANCE);

        return metadata;
    }
}
