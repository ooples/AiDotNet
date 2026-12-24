using System;
using System.Collections.Generic;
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
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Diffusion.StyleTransfer;

/// <summary>
/// UniVST: training-free LOCALIZED video style transfer over a frozen latent diffusion model
/// (Song, Lin, Zhan, Yan, Cao and Ji, arXiv:2410.20084, TPAMI 2025).
/// </summary>
/// <remarks>
/// <para>
/// UniVST restyles only a chosen region of a video and leaves the rest untouched, which is what
/// separates it from diffusion methods that transfer style across the whole frame. It trains nothing:
/// all three of its mechanisms steer a pretrained Stable Diffusion v1.5.
/// </para>
/// <para>
/// The three mechanisms live in their own classes, each independently testable:
/// <see cref="MaskPropagation"/> (point-matching propagation over DDIM-inversion features, which
/// removes the external tracking model other localized-editing pipelines need),
/// <see cref="Stylization"/> (AdaIN at both the latent and attention level), and
/// <see cref="Smoothing"/> (sliding-window flow-warped smoothing fed back as refined noise).
/// </para>
/// <para>
/// <b>There is no loss and no training step.</b> The inherited training surface exists because the
/// base class models a diffusion pipeline, but UniVST has no objective of its own: attempting to
/// train it would be training the underlying Stable Diffusion weights, not UniVST.
/// </para>
/// <para><b>For Beginners:</b> Give it a video, a mask on the first frame, and a style image. It
/// restyles just that region across the whole video, tracking the region itself and smoothing the
/// result so it does not flicker.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
/// <example>
/// <code>
/// var model = new UniVSTModel&lt;double&gt;();
///
/// // one feature tensor per video frame, and the mask you drew on the first
/// var inversionFeatures = new List&lt;Tensor&lt;double&gt;&gt;
/// {
///     new Tensor&lt;double&gt;([1, 4, 64, 64]),
///     new Tensor&lt;double&gt;([1, 4, 64, 64])
/// };
/// var firstFrameMask = new Tensor&lt;double&gt;([1, 1, 64, 64]);
///
/// var masks = model.MaskPropagation.Propagate(inversionFeatures, firstFrameMask);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.StyleTransfer)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("UniVST: A Unified Framework for Training-free Localized Video Style Transfer",
    "https://arxiv.org/abs/2410.20084",
    Year = 2024,
    Authors = "Quanjian Song, Mingbao Lin, Wengyi Zhan, Shuicheng Yan, Liujuan Cao, Rongrong Ji")]
public partial class UniVSTModel<T> : LatentDiffusionModelBase<T>, IVideoMaskPropagation<T>
{
    /// <inheritdoc />
    /// <remarks>Registration order is serialization order, and matches the
    /// concatenation the previous hand-written GetParameters performed.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(_predictor);
        RegisterParameterComponent(_vae);
    }

    /// <summary>
    /// Stable Diffusion v1.5's latent depth, used when neither a VAE nor
    /// <see cref="DiffusionModelOptions{T}.LatentChannels"/> says otherwise. A default, never a
    /// hardcoded constant: an explicitly configured value always wins.
    /// </summary>
    private const int DEFAULT_LATENT_CHANNELS = 4;

    private UNetNoisePredictor<T> _predictor;
    private StandardVAE<T> _vae;
    private readonly IConditioningModule<T>? _conditioner;
    private readonly int _latentChannels;
    private readonly UniVSTOptions<T> _univstOptions;

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _predictor;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <inheritdoc />
    public override IConditioningModule<T>? Conditioner => _conditioner;

    /// <inheritdoc />
    public override int LatentChannels => _latentChannels;

    /// <inheritdoc />

    /// <summary>Gets the UniVST-specific settings (schedules and mask hyperparameters).</summary>
    public UniVSTOptions<T> UniVSTOptions => _univstOptions;

    /// <summary>Gets the point-matching mask propagator.</summary>
    public UniVSTMaskPropagation<T> MaskPropagation { get; }

    /// <summary>Gets the AdaIN stylization helper (latent and attention level).</summary>
    public UniVSTAdaInStylization<T> Stylization { get; }

    /// <summary>Gets the sliding-window consistent smoother.</summary>
    public UniVSTConsistentSmoothing<T> Smoothing { get; }

    /// <summary>
    /// Gets the Q/K/V transform that carries the attention-level stylization. Attach it to the
    /// attention layers of the UNet being steered; see <see cref="IQkvTransform{T}"/>.
    /// </summary>
    /// <remarks>
    /// Exposed rather than wired internally because the frozen UNet whose attention UniVST steers is
    /// supplied by the caller. Its reference tensors change every denoising step, so the driver sets
    /// them alongside <see cref="UniVSTQkvTransform{T}.TimestepFraction"/>.
    /// </remarks>
    public UniVSTQkvTransform<T> QkvTransform { get; }

    /// <summary>Creates a UniVST model.</summary>
    /// <param name="architecture">Optional network architecture.</param>
    /// <param name="options">Settings of UniVST and of its diffusion model. Defaults to the published values.</param>
    /// <param name="scheduler">Noise scheduler. Defaults to DDIM, which UniVST requires for inversion.</param>
    /// <param name="predictor">Optional pretrained noise predictor.</param>
    /// <param name="vae">Optional pretrained VAE.</param>
    /// <param name="conditioner">Optional conditioning module.</param>
    /// <param name="seed">Optional seed for weight initialization and anchor downsampling.</param>
    public UniVSTModel(
        NeuralNetworkArchitecture<T>? architecture = null,
        UniVSTOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? predictor = null,
        StandardVAE<T>? vae = null,
        IConditioningModule<T>? conditioner = null,
        int? seed = null)
        : base(options ??= new UniVSTOptions<T>(),
            // DDIM specifically: UniVST's mask propagation reads features from a DDIM INVERSION pass,
            // which a non-invertible sampler cannot provide.
            scheduler ?? new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _univstOptions = options;
        _univstOptions.Validate();
        _conditioner = conditioner;

        // A supplied VAE is authoritative: its latent depth is a property of trained weights, so it
        // wins over a requested value that would silently disagree with them.
        int requested = options.LatentChannels ?? DEFAULT_LATENT_CHANNELS;
        _latentChannels = vae?.LatentChannels ?? requested;

        InitializeLayers(predictor, vae, seed);

        MaskPropagation = new UniVSTMaskPropagation<T>(
            neighbors: _univstOptions.MaskMatchNeighbors,
            anchorHistory: _univstOptions.MaskAnchorHistory,
            downsampleRate: _univstOptions.MaskDownsampleRate,
            seed: seed);
        Stylization = new UniVSTAdaInStylization<T>(_univstOptions);
        Smoothing = new UniVSTConsistentSmoothing<T>(_univstOptions);
        QkvTransform = new UniVSTQkvTransform<T>(Stylization);
    }

    [MemberNotNull(nameof(_predictor), nameof(_vae))]
    private void InitializeLayers(UNetNoisePredictor<T>? predictor, StandardVAE<T>? vae, int? seed)
    {
        _predictor = predictor ?? new UNetNoisePredictor<T>(
            architecture: Architecture, inputChannels: _latentChannels, outputChannels: _latentChannels,
            baseChannels: PredictorSize.BaseChannels ?? 320, channelMultipliers: new[] { 1, 2, 4 },
            numResBlocks: PredictorSize.NumResBlocks ?? 2, attentionResolutions: new[] { 4, 2 }, contextDim: 768, seed: seed,
            numHeads: PredictorSize.NumHeads ?? 8);
        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3, latentChannels: _latentChannels,
            baseChannels: VaeSize.BaseChannels ?? 128,
            channelMultipliers: new[] { 1, 2, 4, 4 },
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? 2,
            seed: seed);
    }

    /// <summary>
    /// Maps a DDIM timestep index to the fraction of T that UniVST's schedules are expressed in.
    /// </summary>
    /// <param name="step">Zero-based index by noise level: 0 is the cleanest timestep, so denoising counts down.</param>
    /// <remarks>
    /// The paper writes every boundary as a fraction of T (0.4T, [0.1T, 0.15T], ...), so schedules
    /// stay meaningful when the step count changes. Converting here keeps that conversion in one place
    /// rather than scattering <c>step / (double)steps</c> through the driver.
    /// </remarks>
    public double TimestepFraction(int step)
    {
        int steps = _univstOptions.DdimSteps;
        if (step < 0 || step >= steps)
            throw new ArgumentOutOfRangeException(nameof(step), step, $"step must be in [0, {steps - 1}].");

        // (step + 1) / steps, so the noisiest step maps to exactly 1.0 and the key/value ramp starts at its
        // documented end value.
        return (step + 1) / (double)steps;
    }

    /// <summary>
    /// Follows marked regions through a video: points of later frames take the label of the points with the most similar
    /// features in earlier ones (paper, section IV-A and Algorithm 1).
    /// </summary>
    /// <param name="frames">The video, <c>[frames, 3, height, width]</c> in [-1, 1].</param>
    /// <param name="mask">The region in the first frame, <c>[height, width]</c>, or several, <c>[objects, height, width]</c>;
    /// values above 0.5 belong to it.</param>
    /// <param name="maskFrame">The frame of the mask. This model accepts only the first, 0.</param>
    /// <returns>Zeros and ones, <c>[frames, height, width]</c> or <c>[frames, objects, height, width]</c>.</returns>
    /// <remarks>
    /// The features are those of decoder level <see cref="UniVSTOptions{T}.MaskFeatureUpBlockIndex"/> when the video's
    /// latents, inverted with DDIM, reach <see cref="UniVSTOptions{T}.MaskFeatureTimestepFraction"/> of the noise schedule.
    /// </remarks>
    public Tensor<T> PropagateMask(Tensor<T> frames, Tensor<T> mask, int maskFrame = 0)
    {
        if (frames is not null && frames.Rank == 4 && frames.Shape[1] != _vae.InputChannels)
            throw new ArgumentException($"Expected a video [frames, {_vae.InputChannels}, height, width].", nameof(frames));
        return ComputerVision.Segmentation.Common.VideoMaskOps.Run(frames ?? throw new ArgumentNullException(nameof(frames)), mask,
            maskFrame, anyFrame: false, "UniVST", (video, regions) =>
            {
                var features = MaskFeatures(frames);
                return ComputerVision.Segmentation.Common.VideoMaskOps.EachObject(video.Count, regions, region => FollowRegion(features, region));
            });
    }

    // Each frame's features [rows, columns, channels].
    private List<Tensor<T>> MaskFeatures(Tensor<T> frames)
    {
        // GetOptions exposes the same mutable configuration used for this call.
        _univstOptions.Validate();
        // Mask inversion must leave the generation schedule intact even if a batch fails.
        if (Scheduler is not Schedulers.DDIMScheduler<T>)
            throw new InvalidOperationException("Mask propagation inverts the video with DDIM, so the scheduler must be a DDIMScheduler.");
        var inversion = new DDIMScheduler<T>(Scheduler.Config);
        inversion.SetTimesteps(_univstOptions.DdimSteps);
        var timesteps = inversion.Timesteps.OrderBy(t => t).ToArray();
        int count = frames.Shape[0], batchSize = _univstOptions.NumFrames;
        var features = new List<Tensor<T>>(count);
        for (int start = 0; start < count; start += batchSize)
        {
            int batch = Math.Min(batchSize, count - start);
            var maps = Engine.TensorPermute(
                InversionFeatures(Engine.TensorNarrow(frames, 0, start, batch).Contiguous(), inversion, timesteps), new[] { 0, 2, 3, 1 }).Contiguous();
            var shape = new[] { maps.Shape[1], maps.Shape[2], maps.Shape[3] };
            for (int frame = 0; frame < batch; frame++)
                features.Add(Engine.Reshape(Engine.TensorNarrow(maps, 0, frame, 1), shape));
        }

        return features;
    }

    private IReadOnlyList<Tensor<T>> FollowRegion(List<Tensor<T>> features, Tensor<T> region)
    {
        int height = region.Shape[0], width = region.Shape[1], rows = features[0].Shape[0], columns = features[0].Shape[1];
        // The mask is read at the centre of each feature cell.
        int[] Centres(int cells, int pixels) => Enumerable.Range(0, cells).Select(i => (int)(((2L * i) + 1) * pixels / (2L * cells))).ToArray();
        var small = Engine.TensorIndexSelect(
            Engine.TensorIndexSelect(region, new Tensor<int>(Centres(rows, height), new[] { rows }), 0),
            new Tensor<int>(Centres(columns, width), new[] { columns }), 1);
        return MaskPropagation.Propagate(features, small).Select(labels => Engine.Interpolate(
            Engine.Reshape(labels, new[] { 1, 1, rows, columns }), new[] { height, width }, InterpolateMode.Bilinear, alignCorners: false)).ToArray();
    }

    // DDIM inversion (Song et al. 2021) of the frames' latents without a prompt, up to the timestep the features come from.
    private Tensor<T> InversionFeatures(Tensor<T> frames, DDIMScheduler<T> inversion, int[] timesteps)
    {
        // TimestepFraction counts steps from one, while the ascending schedule is indexed from zero.
        int ordinal = (int)Math.Round(_univstOptions.MaskFeatureTimestepFraction * timesteps.Length);
        int target = Math.Max(0, Math.Min(timesteps.Length - 1, ordinal - 1));
        var latent = EncodeToLatent(frames, sampleMode: false);
        var noPrompt = _conditioner?.GetUnconditionalEmbedding(frames.Shape[0]);
        double SignalAt(int timestep) => NumOps.ToDouble(inversion.GetAlphaCumulativeProduct(timestep));
        double signal = inversion.Config.SetAlphaToOne ? 1.0 : SignalAt(0);
        for (int step = 0; ; step++)
        {
            int timestep = timesteps[step];
            if (step == target)
                return _predictor.PredictNoiseWithDecoderFeatures(latent, timestep, noPrompt, _univstOptions.MaskFeatureUpBlockIndex).Features;

            // z_t = sqrt(a_t) (z - sqrt(1 - a) e) / sqrt(a) + sqrt(1 - a_t) e, with a the signal the latent has now.
            var output = _predictor.PredictNoise(latent, timestep, noPrompt);
            double next = SignalAt(timestep), noise = Math.Sqrt(1.0 - signal);
            if (inversion.Config.PredictionType == DiffusionPredictionType.VPrediction)
            {
                output = Engine.TensorAdd(Engine.TensorMultiplyScalar(output, NumOps.FromDouble(Math.Sqrt(signal))),
                    Engine.TensorMultiplyScalar(latent, NumOps.FromDouble(noise)));
            }
            else if (inversion.Config.PredictionType != DiffusionPredictionType.Epsilon)
            {
                throw new InvalidOperationException($"Mask propagation cannot invert a {inversion.Config.PredictionType} model.");
            }

            double scale = Math.Sqrt(next / signal);
            latent = Engine.TensorAdd(Engine.TensorMultiplyScalar(latent, NumOps.FromDouble(scale)),
                Engine.TensorMultiplyScalar(output, NumOps.FromDouble(Math.Sqrt(1.0 - next) - (scale * noise))));
            signal = next;
        }
    }

    /// <summary>
    /// Applies the latent-level half of the stylization for one denoising step: AdaIN inside its
    /// window, then mask gating so only the tracked region is affected.
    /// </summary>
    /// <param name="editLatent">The editing branch's latent, <c>[channels, height, width]</c>.</param>
    /// <param name="contentLatent">The content branch's latent, same shape.</param>
    /// <param name="styleLatent">The style latent supplying the AdaIN statistics.</param>
    /// <param name="mask">The propagated mask for this frame, <c>[height, width]</c>.</param>
    /// <param name="timestepFraction">Progress through the schedule; see <see cref="TimestepFraction"/>.</param>
    /// <returns>The latent to carry into the next step.</returns>
    /// <remarks>
    /// Mask gating is applied whether or not AdaIN fired. Gating only on AdaIN steps would let the
    /// editing branch drift outside the region on every other step, and the region would stop being
    /// local.
    /// </remarks>
    public Tensor<T> ApplyLatentStylization(
        Tensor<T> editLatent, Tensor<T> contentLatent, Tensor<T> styleLatent, Tensor<T> mask,
        double timestepFraction)
    {
        if (editLatent == null) throw new ArgumentNullException(nameof(editLatent));
        if (contentLatent == null) throw new ArgumentNullException(nameof(contentLatent));
        if (styleLatent == null) throw new ArgumentNullException(nameof(styleLatent));
        if (mask == null) throw new ArgumentNullException(nameof(mask));

        var latent = Stylization.IsLatentAdaInActive(timestepFraction)
            ? Stylization.AdaIn(editLatent, styleLatent)
            : editLatent;

        return Stylization.ApplyMask(latent, contentLatent, mask);
    }

    /// <summary>
    /// Prepares <see cref="QkvTransform"/> for a denoising step by pointing it at this step's content
    /// and style projections.
    /// </summary>
    /// <remarks>
    /// Null references are legitimate and mean "do not blend this projection at this step", which is
    /// why they are not rejected here: the alternative — retaining the previous step's tensors — would
    /// blend against stale references.
    /// </remarks>
    public void PrepareAttentionStep(
        double timestepFraction, Tensor<T>? contentQuery, Tensor<T>? styleKey, Tensor<T>? styleValue)
    {
        QkvTransform.TimestepFraction = timestepFraction;
        QkvTransform.ContentQuery = contentQuery;
        QkvTransform.StyleKey = styleKey;
        QkvTransform.StyleValue = styleValue;
    }

    // NOTE: Predict is deliberately NOT overridden. It stays in latent space, matching every
    // sibling latent-diffusion model (InstantStyle, TLoRA, StyleAligned, ...), which is this
    // library's convention for diffusion Predict.
    //
    // An earlier revision decoded back to pixels so a [3,H,W] frame returned [3,H,W]. That is the
    // more intuitive contract for a video model, but it exposed a defect in the shared VAE rather
    // than in UniVST: on a randomly-initialized StandardVAE the DECODER rails 47.2% of its outputs
    // at exactly +/-1 through the output tanh, so two latents differing by meanAbs 0.673 decode to
    // byte-identical images. Encoding is healthy (latent meanAbs 0.24 scaled / 1.32 unscaled) --
    // the information is destroyed on the way out. That defect is tracked separately; decoding here
    // would only bury it inside this model.
    //
    // UniVST's actual stylization does not go through Predict in any case: it needs a style
    // reference and a region mask, which Predict has no way to supply. See ApplyLatentStylization,
    // QkvTransform and Smoothing.

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = "UniVST",
            Version = "1.0",
            Description = "Training-free localized video style transfer over a frozen latent diffusion model",
            FeatureCount = (int)Math.Min(int.MaxValue, ParameterCount),
            Complexity = ParameterCount,
        };
        m.SetProperty("architecture", "training-free-localized-video-style-transfer");
        m.SetProperty("base_model", "Stable Diffusion v1.5");
        m.SetProperty("training_free", true);
        m.SetProperty("mask_propagation", "point-matching over DDIM-inversion features");
        m.SetProperty("ddim_steps", _univstOptions.DdimSteps);
        return m;
    }



}
