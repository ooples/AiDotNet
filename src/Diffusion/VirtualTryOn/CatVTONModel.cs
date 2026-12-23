using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Diffusion.VirtualTryOn;

/// <summary>
/// CatVTON: dresses a person in the garment of another picture, by letting one denoiser look at both pictures side by side.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The latents of the person and of the garment are joined into one picture, so the U-Net's own self-attention carries the
/// garment over. There is no second network, no image encoder and no text: the U-Net has no cross-attention (paper, Sec. 3.1).
/// </para>
/// <para>
/// There are two versions. The one with a mask starts from Stable Diffusion 1.5's inpainting U-Net with 9 input channels and
/// redraws the masked area; it is the default. The one without a mask starts from the InstructPix2Pix U-Net with 8 input channels:
/// pass such a U-Net as <c>predictor</c>. It is trained on pictures of persons in other clothes, which the paper makes with the
/// first version (Fig. 4).
/// </para>
/// <para>
/// Training changes only the self-attention layers, so it needs a trained U-Net and VAE to start from, unless
/// <see cref="CatVTONOptions{T}.TrainedLayers"/> says otherwise.
/// </para>
/// <para>
/// <b>For Beginners:</b> Give a photo of a person, a photo of a garment and a mask of the area to redraw. The model paints the
/// area anew while it looks at the garment, so that the person seems to wear it.
/// </para>
/// <para>
/// <see cref="Predict"/> and training through <c>AiModelBuilder</c> take one tensor <c>[batch, channels, height, width]</c> with
/// the pictures stacked along the channels: person, garment and, for the version with a mask, the mask (1 where the image is
/// redrawn). The expected output is the person wearing the garment.
/// </para>
/// <para>
/// Written from the paper; it hasn't been compared with other implementations. The published weights are licensed CC BY-NC-SA 4.0,
/// without commercial use, and the library never downloads them.
/// </para>
/// <para>
/// Reference: Chong et al., "CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models", ICLR 2025
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var model = new CatVTONModel&lt;float&gt;(predictor: trainedUNet, vae: trainedVae);
/// var images = new DiffusionImageConditions&lt;float&gt; { SourceImage = person, ReferenceImage = garment, Mask = mask };
/// var result = model.GenerateFromImages(images, prompt: "");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.ImageEditing)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models", "https://arxiv.org/abs/2407.15886", Year = 2024, Authors = "Chong et al.")]
public partial class CatVTONModel<T> : LatentDiffusionModelBase<T>
{
    private const int LATENT_CHANNELS = 4;
    private const int MASKED_CHANNELS = (2 * LATENT_CHANNELS) + 1;
    private const int MASK_FREE_CHANNELS = 2 * LATENT_CHANNELS;
    // The strength used for all the paper's experiments (Sec. 4.6).
    private const double DEFAULT_GUIDANCE = 2.5;

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;

    // The pictures of the current training step, when they came as pictures and not stacked in one tensor.
    [Scratch]
    private DiffusionImageConditions<T>? _stepImages;

    /// <summary>Initializes a new instance of the CatVTON model.</summary>
    /// <param name="architecture">Optional architecture with custom layers for the U-Net.</param>
    /// <param name="options">The options; <see cref="CatVTONOptions{T}"/> has the ones of this model.</param>
    /// <param name="scheduler">The noise scheduler. Default: DDIM with the options' noise schedule.</param>
    /// <param name="predictor">
    /// The denoiser: a latent diffusion U-Net with 9 input channels for the version with a mask or 8 for the one without. Default:
    /// Stable Diffusion 1.5's inpainting U-Net without its cross-attention.
    /// </param>
    /// <param name="vae">The VAE. Default: Stable Diffusion 1.5's.</param>
    /// <param name="conditioner">
    /// A text encoder. Default: none, as published; the paper found that text makes the results worse (Table 4). With one, the
    /// U-Net needs its cross-attention.
    /// </param>
    /// <param name="seed">The seed of the starting weights.</param>
    /// <exception cref="ArgumentException">The U-Net or the VAE doesn't fit the model.</exception>
    public CatVTONModel(
        NeuralNetworkArchitecture<T>? architecture = null, DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null, UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null, IConditioningModule<T>? conditioner = null, int? seed = null)
        : base(options as CatVTONOptions<T> ?? (options is null ? new CatVTONOptions<T>() : new CatVTONOptions<T>(options)), scheduler, architecture)
    {
        Settings.Validate();
        _conditioner = conditioner;
        InitializeLayers(predictor, vae, seed);
        SetGuidanceScale(DEFAULT_GUIDANCE);
    }

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    /// <inheritdoc />
    /// <remarks>The mask of this model marks where the garment goes; it doesn't fill an area without a garment.</remarks>
    public override bool SupportsInpainting => false;

    private CatVTONOptions<T> Settings => (CatVTONOptions<T>)DiffusionOptions;

    // The axis along which the two pictures are joined.
    private int JoinAxis => Settings.GarmentPlacement == CatVTONGarmentPlacement.Below ? 2 : 3;

    /// <inheritdoc />
    /// <remarks>Registration order is serialization order.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        int textWidth = _conditioner?.EmbeddingDimension ?? 0;
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: MASKED_CHANNELS, outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: [1, 2, 4, 4],
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: [4, 2, 1], contextDim: textWidth, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8,
            attentionContextDims: textWidth > 0 ? null : [UNetTransformer2DLayer<T>.NoCrossAttention]);
        _vae = vae ?? new StandardVAE<T>(inputChannels: 3, latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? 128, channelMultipliers: [1, 2, 4, 4],
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2, seed: seed);

        if (_predictor.InputChannels is not (MASKED_CHANNELS or MASK_FREE_CHANNELS) || _predictor.OutputChannels != LATENT_CHANNELS)
            throw new ArgumentException(
                $"The U-Net reads {MASKED_CHANNELS} channels with a mask or {MASK_FREE_CHANNELS} without and returns {LATENT_CHANNELS}; "
                + $"got one for {_predictor.InputChannels} and {_predictor.OutputChannels}.", nameof(predictor));
        if (_vae.LatentChannels != LATENT_CHANNELS)
            throw new ArgumentException($"The VAE must have {LATENT_CHANNELS} latent channels; got {_vae.LatentChannels}.", nameof(vae));
        if (_conditioner is not null && !_predictor.SupportsCrossAttention)
            throw new ArgumentException("The U-Net has no cross-attention, so it can't read what the text encoder returns.", nameof(predictor));
        if (Settings.TrainedLayers != CatVTONTrainedLayers.WholeNetwork && !_predictor.HasTransformers)
            throw new ArgumentException(
                $"The U-Net has no transformers, so there is nothing to train for {nameof(CatVTONOptions<T>.TrainedLayers)} = "
                + $"{Settings.TrainedLayers}. Use a latent diffusion U-Net or {nameof(CatVTONTrainedLayers.WholeNetwork)}.", nameof(predictor));
    }

    /// <inheritdoc />
    /// <remarks>AdamW, as in Sec. 4.2. The paper gives no weight decay; it is the library's default for AdamW.</remarks>
    private protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultTrainingOptimizer() =>
        new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(null,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = Settings.LearningRate });

    /// <inheritdoc />
    private protected override IEnumerable<object> FrozenTrainingParts =>
        Settings.TrainedLayers == CatVTONTrainedLayers.WholeNetwork
            ? base.FrozenTrainingParts
            : base.FrozenTrainingParts.Concat(
                _predictor.LayersOutsideTransformers(Settings.TrainedLayers == CatVTONTrainedLayers.SelfAttention));

    /// <summary>Dresses the person of a picture in the garment of another.</summary>
    /// <param name="images">
    /// The person as the source image, the garment as the reference image, both of one size, and for the version with a mask the
    /// area to redraw.
    /// </param>
    /// <param name="prompt">Empty, unless the model has a text encoder.</param>
    /// <param name="negativePrompt">Null, unless the model has a text encoder.</param>
    /// <param name="numInferenceSteps">The number of denoising steps. Default: the options'.</param>
    /// <param name="guidanceScale">
    /// How strongly the result follows the garment. Default: 2.5; the paper finds 2.5 to 3.5 the most natural. Values up to 1 turn
    /// guidance off, which halves the time.
    /// </param>
    /// <param name="seed">The seed of the starting noise.</param>
    /// <returns>The person wearing the garment, of the size of the source image.</returns>
    /// <exception cref="ArgumentException">A picture is missing, isn't read by this model or has the wrong shape.</exception>
    public override Tensor<T> GenerateFromImages(
        DiffusionImageConditions<T> images, string prompt, string? negativePrompt = null, int? numInferenceSteps = null,
        double? guidanceScale = null, int? seed = null) =>
        DecodeFromLatent(TryOn(images, encoded: false, prompt, negativePrompt, InferenceSteps(numInferenceSteps), guidanceScale ?? GuidanceScale, seed));

    /// <summary>
    /// Dresses the person of pictures stacked along the channels (person, garment and, if the model reads one, mask), or denoises a
    /// latent.
    /// </summary>
    /// <param name="input">The stacked pictures, or a noisy latent of 4 channels.</param>
    /// <returns>The person wearing the garment, or the denoised latent.</returns>
    /// <remarks>
    /// With <see cref="DiffusionModelOptions{T}.TrainingSampleSpace"/> set to latents, the stacked pictures and the result are latents.
    /// </remarks>
    /// <exception cref="ArgumentException">The input has another number of channels.</exception>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int channels = input.Rank is 3 or 4 ? input.Shape[input.Rank - 3] : 0;
        if (channels == StackedChannels)
        {
            var result = TryOn(Unstack(input), WorksOnLatents, string.Empty, null, PredictionSteps, GuidanceScale, seed: null);
            if (!WorksOnLatents) result = DecodeFromLatent(result);
            return input.Rank == 4 ? result : Engine.Reshape(result, new[] { result.Shape[1], result.Shape[2], result.Shape[3] });
        }
        if (channels == LATENT_CHANNELS) return base.Predict(input);
        throw new ArgumentException(
            $"Pass the {(WorksOnLatents ? "latents" : "pictures")} of the person, the garment{(ReadsMask ? " and the mask" : string.Empty)} stacked to "
            + $"[batch, {StackedChannels}, height, width]; got [{string.Join(", ", input._shape)}].", nameof(input));
    }

    /// <summary>Not available: a try-on needs the pictures of a person and a garment.</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Tensor<T> GenerateFromText(string prompt, string? negativePrompt = null, int width = 512, int height = 512,
        int? numInferenceSteps = null, double? guidanceScale = null, int? seed = null) => throw NeedsBothPictures();

    /// <summary>Not available: a try-on needs the pictures of a person and a garment.</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Tensor<T> ImageToImage(Tensor<T> inputImage, string prompt, string? negativePrompt = null, double strength = 0.8,
        int? numInferenceSteps = null, double? guidanceScale = null, int? seed = null) => throw NeedsBothPictures();

    /// <summary>Not available: a try-on needs the picture of a garment too.</summary>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Tensor<T> Inpaint(Tensor<T> inputImage, Tensor<T> mask, string prompt, string? negativePrompt = null,
        int? numInferenceSteps = null, double? guidanceScale = null, int? seed = null) => throw NeedsBothPictures();

    private static NotSupportedException NeedsBothPictures() =>
        new($"CatVTON dresses a person in a garment: pass both pictures to {nameof(GenerateFromImages)}.");

    private Tensor<T> TryOn(
        DiffusionImageConditions<T> images, bool encoded, string prompt, string? negativePrompt, int steps, double scale, int? seed)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (_conditioner is null && !(string.IsNullOrEmpty(prompt) && string.IsNullOrEmpty(negativePrompt)))
            throw new ArgumentException("This model reads no text. Pass an empty prompt, or a text encoder to the constructor.", nameof(prompt));

        using var noGrad = new NoGradScope<T>();
        var rng = CreateInferenceRng(seed);
        var (person, garment) = Conditions(images, images.SourceImage, encoded, rng);
        var dressed = Join(person, garment);
        // Guidance compares with the prediction for the same person without a garment.
        var undressed = scale > 1.0 ? Join(person, new Tensor<T>(garment._shape)) : null;
        var text = _conditioner?.EncodeText(_conditioner.Tokenize(prompt ?? string.Empty));
        var otherText = undressed is null || _conditioner is null ? null
            : negativePrompt is { Length: > 0 } negative ? _conditioner.EncodeText(_conditioner.Tokenize(negative))
            : _conditioner.GetUnconditionalEmbedding(1);

        var shape = new[] { dressed.Shape[0], LATENT_CHANNELS, dressed.Shape[2], dressed.Shape[3] };
        var latents = SampleNoiseTensor(shape, rng);
        SetSchedulerTimesteps(steps, shape);
        latents = ScaleInitialNoise(latents);
        foreach (int timestep in Scheduler.Timesteps)
        {
            var input = ScaleModelInputForStep(latents, timestep);
            var noise = _predictor.PredictNoise(WithChannels(input, dressed), timestep, text);
            if (undressed is not null)
                noise = ApplyGuidance(_predictor.PredictNoise(WithChannels(input, undressed), timestep, otherText), noise, scale);
            latents = new Tensor<T>(shape,
                TakeSchedulerStep(noise.ToVector(), timestep, latents.ToVector(), () => SampleNoiseTensor(shape, rng).ToVector()));
        }
        // Eq. 5: the person's part of the joined picture.
        return Engine.TensorNarrow(latents, JoinAxis, 0, person.Shape[JoinAxis]).Contiguous();
    }

    /// <summary>Trains one step on a person, a garment and the person wearing it.</summary>
    /// <param name="captions">Null, unless the model has a text encoder.</param>
    /// <param name="images">
    /// The garment as the reference image, and the mask if the model reads one. The source image is the person before the try-on;
    /// with a mask it may be left out when training on images, and is then the expected output.
    /// </param>
    /// <param name="expectedOutput">The person wearing the garment.</param>
    public override void Train(Tensor<T>? captions, DiffusionImageConditions<T> images, Tensor<T> expectedOutput)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        if (captions is not null && _conditioner is null)
            throw new ArgumentException("This model reads no text. Pass null, or a text encoder to the constructor.", nameof(captions));
        _stepImages = images;
        try
        {
            Train(captions ?? expectedOutput, expectedOutput);
        }
        finally
        {
            _stepImages = null;
        }
    }

    /// <inheritdoc />
    internal override bool TrainsOnConditions(Tensor<T> input, Tensor<T> expectedOutput) =>
        IsStacked(input) || base.TrainsOnConditions(input, expectedOutput);

    /// <inheritdoc />
    /// <remarks>
    /// The clean sample is the person wearing the garment joined with the garment. A sample without a garment trains the prediction
    /// that guidance compares with.
    /// </remarks>
    protected override Tensor<T> PrepareTrainingSample(Tensor<T> input, Tensor<T> expectedOutput)
    {
        var images = _stepImages;
        if (images is null)
        {
            if (!IsStacked(input))
            {
                if (!ReferenceEquals(input, expectedOutput) && input.Rank > 2 && !input._shape.SequenceEqual(expectedOutput._shape))
                    throw new ArgumentException(
                        $"The input stacks the person, the garment{(ReadsMask ? " and the mask" : string.Empty)} to {StackedChannels} channels; got "
                        + $"[{string.Join(", ", input._shape)}].", nameof(input));
                return base.PrepareTrainingSample(input, expectedOutput);
            }
            images = Unstack(input);
            input = expectedOutput;
        }

        var person = images.SourceImage ?? (ReadsMask && !WorksOnLatents ? expectedOutput : null);
        var target = Batched(TrainingLatent(input, expectedOutput, out _));
        using var noGrad = new NoGradScope<T>();
        var (kept, garment) = Conditions(images, person, WorksOnLatents, RandomGenerator);
        if (kept.Shape[0] != target.Shape[0] || kept.Shape[2] != target.Shape[2] || kept.Shape[3] != target.Shape[3])
            throw new ArgumentException("The expected output must have the size and the batch of the person's picture.", nameof(expectedOutput));

        var worn = Picture(images.ReferenceImage, nameof(images.ReferenceImage), WorksOnLatents ? LATENT_CHANNELS : _vae.InputChannels, target.Shape[0]);
        SetTrainingChannels(Join(kept, DropGarments(garment)));
        return Join(target, WorksOnLatents ? worn : EncodeToLatent(worn, sampleMode: true));
    }

    /// <inheritdoc />
    /// <remarks>
    /// DREAM (Zhou et al. 2024, Eq. 13 and 14; appendix A.1 of the CatVTON paper): with the error d = e - e_theta of the current
    /// prediction, the noise e becomes e + lambda_t d in the sample and in the target, lambda_t = sqrt(1 - alpha_bar_t)^p.
    /// </remarks>
    private protected override (Tensor<T> Input, Vector<T> Target)? AdjustTrainingPair(
        Tensor<T> noisySample, Vector<T> target, int[] timesteps, Func<Tensor<T>> predict)
    {
        if (Settings.DreamStrength is not { } power) return null;
        if (Scheduler.Config.PredictionType != DiffusionPredictionType.Epsilon || Scheduler is IContinuousModelTimesteps or INoiseSchedulerTrainingTarget<T>)
            throw new NotSupportedException(
                $"DREAM is defined for a scheduler whose denoiser predicts the noise. Set {nameof(CatVTONOptions<T>.DreamStrength)} to null for {Scheduler.GetType().Name.Split('`')[0]}.");

        var error = Engine.Subtract(target, predict().ToVector());
        var sample = noisySample.ToVector();
        int length = target.Length / timesteps.Length;
        var inputs = new Tensor<T>[timesteps.Length];
        var targets = new Tensor<T>[timesteps.Length];
        for (int b = 0; b < timesteps.Length; b++)
        {
            double noiseShare = Math.Sqrt(1.0 - NumOps.ToDouble(Scheduler.GetAlphaCumulativeProduct(timesteps[b])));
            var added = Engine.Multiply(error.GetSubVector(b * length, length), NumOps.FromDouble(Math.Pow(noiseShare, power)));
            targets[b] = new Tensor<T>(new[] { length }, Engine.Add(target.GetSubVector(b * length, length), added));
            inputs[b] = new Tensor<T>(new[] { length },
                Engine.Add(sample.GetSubVector(b * length, length), Engine.Multiply(added, NumOps.FromDouble(noiseShare))));
        }
        return (Engine.Reshape(Engine.TensorConcatenate(inputs, 0), noisySample._shape), Engine.TensorConcatenate(targets, 0).ToVector());
    }

    private bool WorksOnLatents => TrainingSampleSpace == DiffusionTrainingSampleSpace.Latent;

    private int StackedChannels => (2 * (WorksOnLatents ? LATENT_CHANNELS : _vae.InputChannels)) + (ReadsMask ? 1 : 0);

    private bool IsStacked(Tensor<T> input) => input is { Rank: 3 or 4 } && input.Shape[input.Rank - 3] == StackedChannels;

    private DiffusionImageConditions<T> Unstack(Tensor<T> stacked)
    {
        var batch = Batched(stacked);
        int channels = StackedChannels / 2;
        return new DiffusionImageConditions<T>
        {
            SourceImage = Engine.TensorNarrow(batch, 1, 0, channels).Contiguous(),
            ReferenceImage = Engine.TensorNarrow(batch, 1, channels, channels).Contiguous(),
            Mask = ReadsMask ? Engine.TensorNarrow(batch, 1, 2 * channels, 1).Contiguous() : null
        };
    }

    // What the U-Net reads beside the noisy latent for each of the two pictures: the mask M_i, which is zero over the garment, and
    // the latent X_i (Eq. 1 to 4). Without a mask only the latent, scaled as the InstructPix2Pix U-Net expects its source image.
    private (Tensor<T> Person, Tensor<T> Garment) Conditions(DiffusionImageConditions<T> images, Tensor<T>? source, bool encoded, Random rng)
    {
        if (images.PoseImage is not null) throw new ArgumentException($"CatVTON does not read a {nameof(images.PoseImage)}.", nameof(images));
        if (!ReadsMask && images.Mask is not null)
            throw new ArgumentException($"This U-Net has {MASK_FREE_CHANNELS} input channels and reads no {nameof(images.Mask)}.", nameof(images));

        int channels = encoded ? LATENT_CHANNELS : _vae.InputChannels;
        var person = Picture(source, nameof(images.SourceImage), channels, batch: 0);
        int batch = person.Shape[0];
        var garment = Picture(images.ReferenceImage, nameof(images.ReferenceImage), channels, batch);
        RequireSize(garment, person, nameof(images.ReferenceImage));
        if (!ReadsMask)
            return (EncodeImageCondition(person, person, rng, encoded), SourceChannels(encoded ? garment : EncodeToLatent(garment, sampleMode: false)));

        var mask = Picture(images.Mask, nameof(images.Mask), 1, batch);
        RequireSize(mask, person, nameof(images.Mask));
        var latent = encoded ? garment : EncodeKeptImage(garment, rng);
        return (EncodeImageCondition(encoded ? Engine.TensorConcatenate(new[] { mask, person }, axis: 1) : mask, person, rng, encoded),
            Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { batch, 1, latent.Shape[2], latent.Shape[3] }), latent }, axis: 1));
    }

    private static void RequireSize(Tensor<T> image, Tensor<T> person, string name)
    {
        if (image.Shape[2] != person.Shape[2] || image.Shape[3] != person.Shape[3])
            throw new ArgumentException(
                $"The {name} must have the person's size, {person.Shape[2]} x {person.Shape[3]}; got {image.Shape[2]} x {image.Shape[3]}.", name);
    }

    // The picture as [batch, channels, height, width]; one picture serves the whole batch. A batch of 0 accepts any.
    private Tensor<T> Picture(Tensor<T>? image, string name, int channels, int batch)
    {
        if (image is null) throw new ArgumentException($"CatVTON needs a {name}.", name);
        if (image.Rank is not (3 or 4) || image.Shape[image.Rank - 3] != channels)
            throw new ArgumentException($"The {name} must be [batch, {channels}, height, width]; got [{string.Join(", ", image._shape)}].", name);
        var batched = Batched(image);
        if (batch == 0 || batched.Shape[0] == batch) return batched;
        if (batched.Shape[0] != 1)
            throw new ArgumentException($"There are {batched.Shape[0]} pictures in {name} for {batch} persons.", name);
        return Engine.TensorBroadcastTo(batched, new[] { batch, channels, batched.Shape[2], batched.Shape[3] }).Contiguous();
    }

    private Tensor<T> Batched(Tensor<T> image) => image.Rank == 4 ? image
        : Engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] });

    private Tensor<T> Join(Tensor<T> person, Tensor<T> garment) => Engine.TensorConcatenate(new[] { person, garment }, JoinAxis);

    // A dropped garment is a latent of zeros, as InstructPix2Pix drops its source image.
    private Tensor<T> DropGarments(Tensor<T> garments)
    {
        double probability = Settings.GarmentUnconditionalProbability;
        if (probability <= 0.0) return garments;
        int length = garments.Length / garments.Shape[0];
        var result = garments.Clone();
        var values = result.AsWritableSpan();
        for (int b = 0; b < garments.Shape[0]; b++)
            if (RandomGenerator.NextDouble() < probability) values.Slice(b * length, length).Clear();
        return result;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "CatVTON",
            Version = "1.0",
            Description = "Virtual try-on by joining the person and the garment into one picture",
            FeatureCount = (int)Math.Min(int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };
        m.SetProperty("architecture", ReadsMask ? "sd15-inpainting-without-text" : "instructpix2pix-without-text");
        m.SetProperty("base_model", "Stable Diffusion 1.5");
        m.SetProperty("latent_channels", LATENT_CHANNELS);
        m.SetProperty("default_guidance_scale", DEFAULT_GUIDANCE);
        m.SetProperty("trained_layers", Settings.TrainedLayers.ToString());
        m.SetProperty("garment_placement", Settings.GarmentPlacement.ToString());
        return m;
    }
}
