using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion;

/// <summary>
/// DDPM (Denoising Diffusion Probabilistic Models) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DDPM is the foundational diffusion model architecture that introduced the modern
/// approach to diffusion-based generation. It learns to reverse a gradual noising
/// process to generate data from pure noise.
/// </para>
/// <para>
/// <b>For Beginners:</b> DDPM is like learning to restore a damaged photograph.
///
/// Training process:
/// 1. Take a clear photo
/// 2. Add a specific amount of noise (determined by timestep)
/// 3. Train a neural network to predict what noise was added
/// 4. Repeat with different photos and noise levels
///
/// Generation process:
/// 1. Start with pure random noise
/// 2. Ask the trained model "what noise is in this?"
/// 3. Remove the predicted noise to get a slightly clearer image
/// 4. Repeat 1000 times (or use DDIM for faster generation)
/// 5. End up with a new, never-before-seen image
///
/// This implementation provides a minimal but functional DDPM that serves as:
/// - A reference implementation for understanding diffusion
/// - A base for more sophisticated diffusion models
/// - A demonstration of scheduler integration
/// </para>
/// <para>
/// <b>Reference:</b> "Denoising Diffusion Probabilistic Models" by Ho et al., 2020
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// // Create a DDPM model for image generation
/// var options = new DiffusionModelOptions&lt;float&gt;
/// {
/// };
///
/// // Generate an image from random noise
/// var noise = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 64, 64 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new DDPMModel&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var generated = result.Predict(noise);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Denoising Diffusion Probabilistic Models", "https://arxiv.org/abs/2006.11239", Year = 2020, Authors = "Ho et al.")]
public partial class DDPMModel<T> : DiffusionModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_unet);
    }

    #region Fields

    /// <summary>
    /// The UNet noise predictor per Ho et al. 2020 Section 3.
    /// Uses the standard architecture: residual blocks with GroupNorm → SiLU → Conv3x3,
    /// sinusoidal time embeddings, and self-attention at lower resolutions.
    /// </summary>
    private readonly UNetNoisePredictor<T> _unet;

    /// <summary>
    /// Optional custom noise prediction function for testing or custom architectures.
    /// When provided, overrides the UNet for noise prediction.
    /// </summary>
    private readonly Func<Tensor<T>, int, Tensor<T>>? _customPredictor;

    #endregion

    #region Properties



    #endregion

    #region Constructor

    /// <summary>
    /// Creates a DDPM model with the standard UNet architecture from Ho et al. 2020.
    /// </summary>
    /// <param name="architecture">Optional neural network architecture specification.</param>
    /// <param name="options">Configuration options. Default: 1000 timesteps, linear beta schedule.</param>
    /// <param name="scheduler">Optional custom scheduler. Default: DDIM scheduler.</param>
    /// <param name="unet">Optional custom UNet. Default: creates per-paper architecture.</param>
    /// <param name="customPredictor">Optional function override for noise prediction (for testing).</param>
    /// <param name="channels">Number of data channels. Default: 3 (RGB images).</param>
    /// <param name="imageSize">Spatial size of input data. Default: 32 (CIFAR-10 size per paper).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    public DDPMModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        Func<Tensor<T>, int, Tensor<T>>? customPredictor = null,
        int channels = 3,
        int imageSize = 32,
        int? seed = null)
        : base(
            options ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.0001,
                BetaEnd = 0.02,
                BetaSchedule = BetaSchedule.Linear,
                DefaultInferenceSteps = 50
            },
            scheduler,
            architecture,
            constructionSeed: seed)
    {
        _customPredictor = customPredictor;

        // Per Ho et al. 2020 Table 1: UNet with channel multipliers [1, 2, 2, 2] for CIFAR-10
        // Self-attention at 16×16 resolution, GroupNorm with 32 groups, SiLU activations
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: architecture,
            inputChannels: channels,
            outputChannels: channels,
            baseChannels: PredictorSize.BaseChannels ?? 128,
            channelMultipliers: [1, 2, 2, 2],
            numResBlocks: PredictorSize.NumResBlocks ?? 2,
            attentionResolutions: [2],  // Attention at 16×16 (downsampling factor 2)
            contextDim: 0,  // No cross-attention (unconditional DDPM)
            numHeads: PredictorSize.NumHeads ?? 4,
            inputHeight: imageSize,
            seed: seed ?? UsedSeed);
    }

    /// <summary>
    /// Initializes a new instance of the DDPM model with a scheduler only.
    /// </summary>
    public DDPMModel(INoiseScheduler<T> scheduler, Func<Tensor<T>, int, Tensor<T>>? customPredictor = null)
        : this(architecture: null, options: null, scheduler: scheduler, unet: null, customPredictor: customPredictor)
    {
    }

    /// <summary>
    /// Initializes a new instance of the DDPM model with a seed for reproducibility.
    /// </summary>
    public DDPMModel(int seed)
        : this(architecture: null, options: null, scheduler: null, unet: null, customPredictor: null, seed: seed)
    {
    }

    #endregion

    #region Core Methods

    /// <summary>
    /// Predicts the noise in a batch of images <c>[batch, channels, height, width]</c>, or in one image
    /// <c>[channels, height, width]</c>; the result has the shape of the input.
    /// </summary>
    /// <param name="noisySample">The noisy image or batch of images.</param>
    /// <param name="timestep">The timestep the noise was added at.</param>
    /// <returns>The noise the U-Net, or the custom predictor, finds in the sample.</returns>
    /// <exception cref="ArgumentException">The sample is no image, or has another number of channels than the U-Net.</exception>
    /// <remarks>
    /// <para>
    /// A custom predictor given at construction receives the sample as it is and may accept any shape.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The neural network looks at a noisy image and estimates what noise was added.
    /// Better predictions give better generated images.
    /// </para>
    /// </remarks>
    public override Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep)
    {
        if (noisySample == null)
            throw new ArgumentNullException(nameof(noisySample));

        return _customPredictor is not null
            ? _customPredictor(noisySample, timestep)
            : PredictForImages(noisySample, images => _unet.PredictNoise(images, timestep, null));
    }

    /// <summary>
    /// Runs <paramref name="predict"/> on the sample as a batch of images. One image gets a batch axis of 1, which its
    /// result loses again.
    /// </summary>
    private Tensor<T> PredictForImages(Tensor<T> sample, Func<Tensor<T>, Tensor<T>> predict)
    {
        int channels = _unet.InputChannels;
        if (sample.Rank == 4 && sample.Shape[1] == channels)
            return predict(sample);

        if (sample.Rank != 3 || sample.Shape[0] != channels)
        {
            throw new ArgumentException(
                $"DDPMModel takes images of shape [batch, {channels}, height, width] or one image [{channels}, height, width]; " +
                $"got [{string.Join(", ", sample.Shape.ToArray())}].",
                nameof(sample));
        }

        var predicted = predict(Engine.Reshape(sample, new[] { 1, channels, sample.Shape[1], sample.Shape[2] }));
        return Engine.Reshape(predicted, new[] { predicted.Shape[1], predicted.Shape[2], predicted.Shape[3] });
    }

    /// <summary>
    /// With the U-Net only a sample of rank 4 is a batch; <c>[channels, height, width]</c> is one image with one timestep.
    /// </summary>
    protected override bool IsBatchedTrainingSample(Tensor<T> sample) =>
        _customPredictor is null ? sample.Rank == 4 : base.IsBatchedTrainingSample(sample);

    /// <summary>
    /// The U-Net takes one timestep embedding per batch element, so training runs a batch through one forward
    /// (and on the fused plan) instead of one forward per element. Not with a custom predictor, which takes an int.
    /// </summary>
    protected override bool CanPredictFromTimestepTensor =>
        _customPredictor is null && _unet.SupportsBatchedTimeEmbedding;

    /// <inheritdoc />
    protected override Tensor<T> PredictTrainingNoise(
        Tensor<T> noisySample, Tensor<T> timesteps, Tensor<T> input, Tensor<T> expectedOutput)
    {
        return PredictForImages(
            noisySample, images => _unet.PredictNoiseWithEmbedding(images, _unet.GetTimestepEmbedding(timesteps), null));
    }

    /// <summary>
    /// Creates a DDPM model with a custom scheduler configuration.
    /// </summary>
    /// <param name="config">The scheduler configuration.</param>
    /// <param name="unet">Optional custom UNet noise predictor.</param>
    /// <returns>A new DDPM model instance.</returns>
    public static DDPMModel<T> Create(
        SchedulerConfig<T> config,
        UNetNoisePredictor<T>? unet = null)
    {
        var scheduler = new DDIMScheduler<T>(config);
        return new DDPMModel<T>(scheduler: scheduler, unet: unet);
    }

    /// <summary>
    /// Creates a DDPM model with a custom noise predictor function (for testing).
    /// </summary>
    public static DDPMModel<T> Create(
        SchedulerConfig<T> config,
        Func<Tensor<T>, int, Tensor<T>> customPredictor)
    {
        var scheduler = new DDIMScheduler<T>(config);
        return new DDPMModel<T>(scheduler: scheduler, customPredictor: customPredictor);
    }

    #endregion

    #region IParameterizable Implementation



    #endregion

    #region ICloneable Implementation

    #endregion
}
