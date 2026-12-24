using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Diffusion;

/// <summary>
/// Base class for latent diffusion models that operate in a compressed latent space.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class provides common functionality for all latent diffusion models,
/// including encoding/decoding, text-to-image generation, image-to-image transformation, and inpainting.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation for latent diffusion models like Stable Diffusion.
/// It combines a VAE (for compression), a noise predictor (for denoising), and optional conditioning
/// (for guided generation from text or images).
/// </para>
/// </remarks>
public abstract partial class LatentDiffusionModelBase<T> : DiffusionModelBase<T>, ILatentDiffusionModel<T>
{
    /// <summary>
    /// The default guidance scale for classifier-free guidance.
    /// </summary>
    private double _guidanceScale = 7.5;

    /// <inheritdoc />
    public abstract IVAEModel<T> VAE { get; }

    /// <inheritdoc />
    public abstract INoisePredictor<T> NoisePredictor { get; }

    /// <inheritdoc />
    /// <remarks>
    /// A scheduler whose model timesteps are continuous (<see cref="Schedulers.IContinuousModelTimesteps"/>, EDM) maps
    /// each integer timestep to the value the denoiser embeds; any other scheduler removes a map a previous one left.
    /// </remarks>
    private protected override void OnSchedulerTimestepsSet()
    {
        if (NoisePredictor is NoisePredictors.NoisePredictorBase<T> predictor)
            predictor.SetContinuousTimestepMap(Scheduler is Schedulers.IContinuousModelTimesteps continuous
                ? continuous.ModelTimestep
                : null);
    }

    /// <inheritdoc />
    /// <remarks>The continuous model timestep <see cref="OnSchedulerTimestepsSet"/> installs on the denoiser.</remarks>
    private protected override double TrainingModelTimestep(int timestep) =>
        NoisePredictor is NoisePredictors.NoisePredictorBase<T>
        && Scheduler is Schedulers.IContinuousModelTimesteps continuous
            ? continuous.ModelTimestep(timestep)
            : timestep;

    /// <summary>
    /// Streams the network's trainable weight tensors per-tensor without
    /// materialising a flat aggregate, mirroring PyTorch's
    /// <c>nn.Module.parameters()</c> generator pattern. Yields every live
    /// registry component in stable manifest order, preserving each component's
    /// own per-tensor chunking. Foundation-
    /// scale latent diffusion stacks (HiDream Full, SD3.5 Large, Sora,
    /// HunyuanVideo, Flux 2, Veo) overflow <see cref="int.MaxValue"/> in
    /// the aggregate <see cref="ParameterCount"/>; callers walking these
    /// chunks accumulate length into a <see cref="long"/>.
    /// </summary>
    public override IEnumerable<Tensor<T>> GetParameterChunks()
    {
#if AIDN_LEGACY_TFM
        // On net462, net471 and netstandard2.0 IParameterizable has no chunked members (default interface
        // methods need .NET Standard 2.1 runtime support), so the registry-driven chunking below is unavailable.
        // Yield the base's single flat chunk rather than nothing: SaveState and Clone walk these chunks, and an
        // empty enumeration wrote and copied a model with no parameters.
        foreach (var chunk in base.GetParameterChunks()) yield return chunk;
#else
        // DRIVEN BY THE COMPONENT REGISTRY, not by a hand-written list of the three sub-models
        // this base happens to know about.
        //
        // ParameterCount and GetParameters already come from that registry, so hand-listing the
        // members here made the chunk surface a SECOND definition of the same thing, and a subclass
        // registering anything else silently fell outside it. ControlNet++ registers a control
        // encoder in addition to the inherited members: it had to override both chunk methods to
        // reach its encoder, that override then dropped the VAE, and the clone path failed with
        // "Expected 28804275 parameters, got 28800532" -- a difference of 3,743, exactly the
        // registry's VAE entry. Following the registry makes the surfaces agree by construction and
        // removes the reason for such an override to exist.
        foreach (var component in ParameterComponents)
        {
            if (component is null) continue;
            if (component is IParameterizable<T, Tensor<T>, Tensor<T>> parameterizable)
            {
                foreach (var chunk in parameterizable.GetParameterChunks())
                    yield return chunk;
                continue;
            }

            // A module that is not a model but streams its own chunks (a ControlNet copying a
            // foundation-scale transformer can exceed int.MaxValue parameters) keeps the long path.
            if (component is IStreamingParameterSource<T> streaming)
            {
                foreach (var chunk in streaming.GetParameterChunks())
                    yield return chunk;
                continue;
            }

            // A component that owns parameters without implementing the chunked API still belongs
            // in the stream; it travels as one chunk rather than being skipped.
            var flat = component.GetParameters();
            if (flat.Length > 0)
                yield return new Tensor<T>(new[] { flat.Length }, flat);
        }
#endif
    }

    /// <summary>
    /// Streaming counterpart to <see cref="SetParameters"/>: distributes per-tensor chunks to the
    /// live registry component in the SAME stable manifest order
    /// <see cref="GetParameterChunks"/> yields them — without materializing a flat aggregate. Each
    /// sub-model consumes exactly as many chunks as its own <see cref="GetParameterChunks"/> emits.
    /// This is the set-side of the #1624 foundation-scale streaming path: FLUX/Sora/SD3.5-Large-class
    /// stacks cannot round-trip through the flat <see cref="SetParameters"/> vector.
    /// </summary>
    public override void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));
        // Detach copy-on-write-shared weights before streaming chunks straight into the sub-models'
        // layers (this override bypasses the base flat SetParameters path), so a sibling clone isn't
        // corrupted. Per-element null tensors are rejected by each sub-model's own SetParameterChunks.
        EnsureOwnWeights();
#if AIDN_LEGACY_TFM
        // Chunked API is unavailable through the interface on net471 (see GetParameterChunks above);
        // fall back to the base flat buffer-and-SetParameters path.
        base.SetParameterChunks(chunks);
#else
        // Pull from a SINGLE shared enumerator so each sub-model draws exactly its own chunks off the
        // front of the stream — one chunk in flight at a time. Never buffer the whole stream (that would
        // re-create the flat-aggregate OOM as a pile of per-block copies for FLUX/Sora-scale predictors).
        using var e = chunks.GetEnumerator();

        // Same registry, same order as GetParameterChunks. The read and write halves must walk one
        // enumeration or a model can be written back in an order it was never read in.
        foreach (var component in ParameterComponents)
        {
            if (component is null) continue;
            if (component is IParameterizable<T, Tensor<T>, Tensor<T>> parameterizable)
            {
                PullInto(parameterizable, e, component.ParameterCount);
                continue;
            }

            long width = component.ParameterCount;
            if (component is IStreamingParameterSource<T> streaming)
            {
                if (width <= 0) continue;
                if (!e.MoveNext() || e.Current is null)
                    throw new ArgumentException(
                        "SetParameterChunks ran out of chunks before every registered component was "
                        + "restored.", nameof(chunks));
                var first = e.Current;
                // Checkpoints written before the control component streamed per layer carry it as ONE flat chunk
                // (the read side's flat fallback). A chunk that already spans the whole component is restored through
                // SetParameters; anything shorter is the first of its per-layer chunks.
                if (first.Length == width)
                    component.SetParameters(first.ToVector());
                else
                    streaming.SetParameterChunks(TakeFrom(e, width, first));
                continue;
            }

            // The single-chunk counterpart of the read side's flat fallback.
            if (width <= 0) continue;
            if (!e.MoveNext() || e.Current is null)
                throw new ArgumentException(
                    "SetParameterChunks ran out of chunks before every registered component was "
                    + "restored.", nameof(chunks));
            component.SetParameters(e.Current.ToVector());
        }

        if (e.MoveNext())
            throw new ArgumentException(
                "SetParameterChunks received more chunks than the model's registered components "
                + "consume.", nameof(chunks));
#endif
    }

#if !AIDN_LEGACY_TFM
    private static void PullInto(
        IParameterizable<T, Tensor<T>, Tensor<T>>? sub,
        IEnumerator<Tensor<T>> source,
        long expectedScalarCount)
    {
        if (sub is null || expectedScalarCount == 0) return;

        // Frame the component by its canonical scalar width. Counting its chunks by enumerating the
        // read surface first performed every materialization/allocation twice and made restore O(n)
        // extra work before it copied a value. The receiving component still validates exact tensor
        // boundaries; this layer only prevents it from consuming the following component's chunks.
        sub.SetParameterChunks(TakeFrom(source, expectedScalarCount));
    }

    private static IEnumerable<Tensor<T>> TakeFrom(
        IEnumerator<Tensor<T>> source,
        long expectedScalarCount,
        Tensor<T>? alreadyTaken = null)
    {
        long actualScalarCount = 0;
        while (actualScalarCount < expectedScalarCount)
        {
            Tensor<T> chunk;
            if (alreadyTaken is not null)
            {
                chunk = alreadyTaken;
                alreadyTaken = null;
            }
            else
            {
                if (!source.MoveNext())
                    throw new ArgumentException(
                        "SetParameterChunks received fewer chunks than the model's sub-models expect.",
                        nameof(source));
                chunk = source.Current;
            }
            if (chunk is null || chunk.Length == 0)
                throw new ArgumentException(
                    "SetParameterChunks received a null or empty chunk.", nameof(source));
            actualScalarCount = checked(actualScalarCount + chunk.Length);
            if (actualScalarCount > expectedScalarCount)
                throw new ArgumentException(
                    "SetParameterChunks received a chunk that crosses a registered component boundary.",
                    nameof(source));
            yield return chunk;
        }
    }
#endif

    /// <inheritdoc />
    public abstract IConditioningModule<T>? Conditioner { get; }

    /// <inheritdoc />
    public abstract int LatentChannels { get; }

    /// <inheritdoc />
    public virtual double GuidanceScale => _guidanceScale;

    /// <inheritdoc />
    public virtual bool SupportsNegativePrompt => Conditioner != null && NoisePredictor.SupportsCFG;

    /// <inheritdoc />
    public virtual bool SupportsInpainting => true;

    /// <inheritdoc />
    /// <remarks>
    /// Latent-diffusion variants (Stable Diffusion, ControlNet family,
    /// Pix2PixZero, StyleAligned, InstantStyle, ReferenceOnly, Lumina-T2X,
    /// SeedEdit3, Upscale-A-Video, AudioLDM, DiffSeg, …) each wrap a
    /// <see cref="NoisePredictor"/> with a paper-specific
    /// <see cref="INoisePredictor{T}.InputChannels"/> contract:
    /// <list type="bullet">
    /// <item>Stable Diffusion 1.x (Rombach et al. 2022): 4 latent channels.</item>
    /// <item>SD Inpainting (HuggingFace SD-Inpainting): 4 noisy + 1 mask +
    /// 4 masked_image_latent = 9.</item>
    /// <item>ControlNet (Zhang et al. 2023): base UNet takes 4 latent
    /// channels; the conditioning signal is injected via the ControlNet
    /// encoder at each skip connection, not by channel-concatenation.</item>
    /// <item>SD 3 / Flux (MMDiT): 16 latent channels.</item>
    /// <item>AudioLDM (Liu et al. 2023): single-channel mel-latent.</item>
    /// </list>
    /// The test harness passes arbitrary inputs such as [3, 64, 64] or
    /// [1, 4]; routing those directly into Generate → UNet throws
    /// "Expected input depth X, got Y". Canonicalize the generation shape
    /// to match the predictor's <c>InputChannels</c>, preserving batch and
    /// spatial dims from the user's tensor, so every variant's paper
    /// contract is honored without per-model overrides.
    /// </remarks>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        int[] genShape = CanonicalizeGenShape(input._shape, NoisePredictor);
        if (genShape.Length == input._shape.Length)
        {
            bool equal = true;
            for (int i = 0; i < genShape.Length; i++)
                if (genShape[i] != input._shape[i]) { equal = false; break; }
            if (equal) return base.Predict(input);
        }

        // Rebuild a shape-canonical input by copying the original values
        // into the leading prefix of the canonical-shape buffer (any extra
        // channels picked up by the canonicalization stay zero). The base
        // DiffusionModelBase.Predict no longer hashes the input to derive
        // a seed — the prior commit in this branch
        // (predict-treats-input-as-noisy-sample) wired Predict to forward
        // the input as the initial sample to Generate so the prior comment
        // about "seed-derivation hash" was stale once that landed.
        var shapedInput = new Tensor<T>(genShape);
        int copyLen = Math.Min(input.Length, shapedInput.Length);
        input.AsSpan().Slice(0, copyLen).CopyTo(shapedInput.AsWritableSpan());
        return base.Predict(shapedInput);
    }

    /// <summary>
    /// Maps a user-supplied input shape to the canonical generation shape
    /// that <paramref name="predictor"/> can consume, preserving batch and
    /// spatial dims from the input. Accepted input rank forms:
    /// <list type="bullet">
    /// <item><c>[C]</c>         -&gt; <c>[predictor.InputChannels]</c></item>
    /// <item><c>[B, C]</c>      -&gt; <c>[B, predictor.InputChannels]</c></item>
    /// <item><c>[C, H, W]</c>   -&gt; <c>[predictor.InputChannels, H, W]</c></item>
    /// <item><c>[B, C, H, W]</c>-&gt; <c>[B, predictor.InputChannels, H, W]</c></item>
    /// </list>
    /// Higher-rank or zero-channel predictors pass through unchanged.
    /// </summary>
    protected int[] CanonicalizeGenShape(int[] inputShape, INoisePredictor<T> predictor)
    {
        if (predictor is null)
            return (int[])inputShape.Clone();

        // The denoising loop tracks the LATENT (LatentChannels-deep), not the
        // UNet input. For SD inpainting variants the UNet inputChannels is
        // LatentChannels + 1 (mask) + LatentChannels (masked_image_latent) = 9
        // (HF SD-Inpainting) or 12 (mask + 8-channel masked_image when the VAE
        // is upcast). The denoising sample at every step is still 4-channel —
        // PredictNoise pads the sample to inputChannels internally and strips
        // the result back to LatentChannels (see PredictNoise override). If we
        // canonicalize to predictor.InputChannels here, base.Generate
        // allocates a 12-channel sample, the PredictNoise override returns a
        // 4-channel result, and the denoising loop throws
        // "PredictNoise output length (16384) does not match the latent /
        // sample length (49152)" after the first step — which is exactly the
        // CatVTON / IPAdapterPlus / SDXLInpainting test failure.
        int targetChannels = LatentChannels > 0 ? LatentChannels : predictor.InputChannels;
        if (targetChannels <= 0)
            return (int[])inputShape.Clone();

        int rank = inputShape.Length;
        if (rank == 1)
            return new[] { targetChannels };
        if (rank == 2)
            return new[] { inputShape[0], targetChannels };
        if (rank == 3)
            return new[] { targetChannels, inputShape[1], inputShape[2] };
        if (rank == 4)
            return new[] { inputShape[0], targetChannels, inputShape[2], inputShape[3] };

        return (int[])inputShape.Clone();
    }

    /// <summary>
    /// Initializes a new instance of the LatentDiffusionModelBase class.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="architecture">Optional neural network architecture for custom layer configuration.</param>
    protected LatentDiffusionModelBase(
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        NeuralNetworkArchitecture<T>? architecture = null)
        : base(options, scheduler, architecture)
    {
    }

    /// <summary>
    /// Initializes a latent diffusion model whose layer-seed scope falls back to <paramref name="constructionSeed"/> (the
    /// derived model's own <c>seed</c> parameter) when neither the architecture nor the options name a seed.
    /// </summary>
    private protected LatentDiffusionModelBase(
        DiffusionModelOptions<T>? options,
        INoiseScheduler<T>? scheduler,
        NeuralNetworkArchitecture<T>? architecture,
        int? constructionSeed)
        : base(options, scheduler, architecture, constructionSeed)
    {
    }

    #region ILatentDiffusionModel<T> Implementation

    /// <inheritdoc />
    public virtual Tensor<T> EncodeToLatent(Tensor<T> image, bool sampleMode = true)
    {
        var latent = VAE.Encode(image, sampleMode);
        return VAE.ScaleLatent(latent);
    }

    /// <summary>
    /// What this model's training samples are: images its VAE encodes (the default), or latents already encoded.
    /// </summary>
    /// <remarks>
    /// Reads and writes <see cref="DiffusionModelOptions{T}.TrainingSampleSpace"/> on the options this model was
    /// built with, so a clone, which copies those options, keeps the setting.
    /// </remarks>
    public DiffusionTrainingSampleSpace TrainingSampleSpace
    {
        get => DiffusionOptions.TrainingSampleSpace;
        set => DiffusionOptions.TrainingSampleSpace = value;
    }

    /// <summary>
    /// Prepares the clean sample for a training step: the latent z = E(x) of an image, as latent
    /// diffusion trains its denoiser (Rombach et al. 2022, section 3.3).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A model with a text encoder also trains on captions: pass their token ids, <c>[batch, tokens]</c> or <c>[tokens]</c>
    /// as the encoder's <see cref="IConditioningModule{T}.TokenizeBatch"/> returns them, as the input and the images as the
    /// expected output. Without captions the sample is the input, and the denoiser is trained without text.
    /// </para>
    /// <para>
    /// A denoiser that reads images beside the noisy latent trains on them the same way: an inpainting model takes the masks,
    /// <c>[batch, 1, height, width]</c>, as the input and the images as the expected output, an editing model the source images
    /// and the edited ones. An inpainting model that gets images only draws the masks (see
    /// <see cref="DiffusionInpaintingOptions.RandomTrainingMasks"/>). On latents, the input for a mask is the mask followed by the
    /// latent of the image without the masked area.
    /// </para>
    /// <para>
    /// With <see cref="TrainingSampleSpace"/> at <see cref="DiffusionTrainingSampleSpace.Image"/>, the sample
    /// <c>[batch, VAE.InputChannels, height, width]</c> (or <c>[VAE.InputChannels, height, width]</c>) is encoded
    /// by the frozen first stage with a posterior sample and scaled, exactly as <see cref="EncodeToLatent"/> does
    /// for inference. At <see cref="DiffusionTrainingSampleSpace.Latent"/> it is noised as it is.
    /// </para>
    /// <para>
    /// The space is stated, not inferred from the tensor: an image and a latent can have the same depth
    /// (Imagen, DALL-E 2 and DeepFloyd IF use three channels for both), so a shape test would send those images
    /// to the denoiser as pixels while <c>Generate</c> runs it on latents and decodes the result.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">An image sample is not laid out with the VAE's input channels, or a
    /// latent sample does not have <see cref="LatentChannels"/> channels.</exception>
    /// <exception cref="InvalidOperationException"><see cref="TrainingSampleSpace"/> holds a value that is not a
    /// <see cref="DiffusionTrainingSampleSpace"/>.</exception>
    protected override Tensor<T> PrepareTrainingSample(Tensor<T> input, Tensor<T> expectedOutput)
    {
        _trainingChannels = null;
        var sample = TrainingLatent(input, expectedOutput, out bool imageCondition);
        if (_trainingCondition is { } given)
            _trainingChannels = EncodeImageCondition(given.Condition, given.Image);
        else if (imageCondition)
            _trainingChannels = EncodeImageCondition(input, expectedOutput);
        else if (ReadsMask && sample.Rank is 3 or 4 && this is not VideoDiffusionModelBase<T> && PredictsThroughTheDenoiser(GetType()))
            _trainingChannels = ChannelsWithoutAMask(sample, IsCaptioned(input, expectedOutput) ? expectedOutput : input);

        return sample;
    }

    // An inpainting step that got no mask: random ones, or, for latents, whose masked images can't be made here, one over everything.
    private Tensor<T>? ChannelsWithoutAMask(Tensor<T> latent, Tensor<T> image)
    {
        var settings = DiffusionOptions.Inpainting;
        settings.Validate();
        int batch = latent.Rank == 4 ? latent.Shape[0] : 1;
        if (TrainingSampleSpace == DiffusionTrainingSampleSpace.Image && settings.RandomTrainingMasks)
        {
            var masks = RandomMasks(batch, image.Shape[image.Rank - 2], image.Shape[image.Rank - 1]);
            return EncodeImageCondition(image.Rank == 4 ? masks : Engine.Reshape(masks, new[] { 1, masks.Shape[2], masks.Shape[3] }), image);
        }

        var channels = NoImageChannels(new[] { batch, LatentChannels, latent.Shape[latent.Rank - 2], latent.Shape[latent.Rank - 1] });
        return channels is null ? null
            : Engine.TensorBroadcastTo(channels, new[] { batch, channels.Shape[1], channels.Shape[2], channels.Shape[3] }).Contiguous();
    }

    private protected Tensor<T> TrainingLatent(Tensor<T> input, Tensor<T> expectedOutput, out bool imageCondition)
    {
        RequirePublishedModel();
        _trainingText = null;
        bool captioned = IsCaptioned(input, expectedOutput);
        imageCondition = !captioned && IsImageCondition(input, expectedOutput);
        var sample = captioned || imageCondition ? expectedOutput : base.PrepareTrainingSample(input, expectedOutput);
        if (captioned) _trainingText = EncodeCaptions(input, expectedOutput.Rank == 4 ? expectedOutput.Shape[0] : 1);
        var space = TrainingSampleSpace;
        if (space != DiffusionTrainingSampleSpace.Image && space != DiffusionTrainingSampleSpace.Latent)
            throw new InvalidOperationException(
                $"{nameof(TrainingSampleSpace)} is {(int)space}, which is not a {nameof(DiffusionTrainingSampleSpace)}.");

        if (space == DiffusionTrainingSampleSpace.Latent)
        {
            // A flattened latent ([B, C*H*W] or one [C*H*W] row) is reshaped per row by the noise predictor's
            // EnsureLatentShape, as it was before the space was stated, so it is accepted when it splits into
            // LatentChannels evenly.
            if (sample.Rank <= 2)
            {
                int width = sample.Shape[sample.Rank - 1];
                if (width <= 0 || width % LatentChannels != 0)
                    throw new ArgumentException(
                        $"A flattened latent training sample needs a width divisible by {LatentChannels} (LatentChannels); got {width}.",
                        nameof(input));
                return sample;
            }

            RequireChannels(sample, LatentChannels, "a latent", "LatentChannels",
                $"or set {nameof(TrainingSampleSpace)} to {nameof(DiffusionTrainingSampleSpace.Image)} to train on images");
            return sample;
        }

        var vae = VAE;
        RequireChannels(sample, vae.InputChannels, "an image", "VAE.InputChannels",
            $"or set {nameof(TrainingSampleSpace)} to {nameof(DiffusionTrainingSampleSpace.Latent)} if the samples are already encoded");
        if (sample.Rank == 3)
        {
            var batched = EncodeToLatent(
                Engine.Reshape(sample, new[] { 1, sample.Shape[0], sample.Shape[1], sample.Shape[2] }), sampleMode: true);
            return Engine.Reshape(batched, new[] { batched.Shape[1], batched.Shape[2], batched.Shape[3] });
        }

        return EncodeToLatent(sample, sampleMode: true);
    }

    /// <summary>Sets what the denoiser reads beside the noisy latent in the current training step.</summary>
    private protected void SetTrainingChannels(Tensor<T>? channels) => _trainingChannels = channels;

    // The captions of the current training step: the states the denoiser attends to, with their pooled text attached.
    [Scratch]
    private Tensor<T>? _trainingText;

    /// <inheritdoc />
    /// <remarks>The first stage and the text encoder: only the denoiser is trained (Rombach et al. 2022, section 3.3).</remarks>
    private protected override IEnumerable<object> FrozenTrainingParts
    {
        get
        {
            yield return VAE;
            if (Conditioner is { } conditioner) yield return conditioner;
            if (NoisePredictor is NoisePredictors.NoisePredictorBase<T> denoiser)
                foreach (var part in denoiser.FrozenParts) yield return part;
        }
    }

    /// <inheritdoc />
    private protected override void PrepareTrainingParameters() =>
        (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.PrepareForTraining();

    /// <summary>The share of captions a training step replaces by the unconditional text, for classifier-free guidance.</summary>
    private protected virtual double CaptionDropoutProbability =>
        (DiffusionOptions as TextToImage.TextToImageOptions<T>)?.UnconditionalProbability ?? DefaultUnconditionalProbability;

    /// <summary>The number of denoising steps the published model samples with.</summary>
    /// <remarks>Generation uses it when neither the call nor
    /// <see cref="DiffusionModelOptions{T}.DefaultInferenceSteps"/> sets a number.</remarks>
    protected virtual int PublishedInferenceSteps => 50;

    /// <summary>The steps of a generation: the call's own number, else the options', else the published one.</summary>
    internal int InferenceSteps(int? requested) =>
        requested ?? (DiffusionOptions.DefaultInferenceSteps != 0 ? DiffusionOptions.DefaultInferenceSteps : PublishedInferenceSteps);

    // Ten steps keep Predict quick; a model made for fewer takes its own number.
    private protected override int PredictionSteps =>
        DiffusionOptions.DefaultInferenceSteps != 0 ? DiffusionOptions.DefaultInferenceSteps : Math.Min(10, PublishedInferenceSteps);

    /// <summary>The share of captions the next training step drops.</summary>
    internal double TrainingCaptionDropout => CaptionDropoutProbability;

    /// <summary>The rate <see cref="CaptionDropoutProbability"/> has unless the options set one.</summary>
    private protected virtual double DefaultUnconditionalProbability => 0.0;

    // Token ids have at most a batch axis and a token axis; an image or latent to pair them with has at least three axes. The
    // input of a step without captions is itself the sample, so it has the target's rank.
    private bool IsCaptioned(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null || expectedOutput is null || input.Rank > 2 || expectedOutput.Rank < 3) return false;
        if (Conditioner is { ConditioningType: ConditioningType.Text or ConditioningType.MultiModal }) return true;
        return TrainingSampleSpace == DiffusionTrainingSampleSpace.Latent
            ? false
            : throw new InvalidOperationException(
                $"{GetType().Name} has no text encoder, so it cannot train on captions. Pass a conditioner, or pass the images as the input.");
    }

    /// <summary>Trains one step on images with the images, and optionally the captions, the denoiser reads.</summary>
    /// <param name="captions">
    /// The captions' token ids, as the text encoder's <see cref="IConditioningModule{T}.TokenizeBatch"/> returns them, or null
    /// to train without text.
    /// </param>
    /// <param name="images">
    /// The images the denoiser reads: a mask for an inpainting model (its source image is <paramref name="expectedOutput"/>
    /// unless set), or a source image for an editing model. When <see cref="TrainingSampleSpace"/> is
    /// <see cref="DiffusionTrainingSampleSpace.Latent"/>, these are latents too: the source image of a mask is then the latent of
    /// the image without the masked area, and is required.
    /// </param>
    /// <param name="expectedOutput">The images to learn to generate.</param>
    /// <exception cref="ArgumentNullException"><paramref name="images"/> or <paramref name="expectedOutput"/> is null.</exception>
    /// <exception cref="ArgumentException">An image is missing, does not fit, or is not read by the model.</exception>
    public virtual void Train(Tensor<T>? captions, DiffusionImageConditions<T> images, Tensor<T> expectedOutput)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        if (captions is not null && !IsCaptioned(captions, expectedOutput))
            throw new ArgumentException(
                $"Captions are token ids [batch, tokens] for images [batch, channels, height, width]; got [{string.Join(", ", captions._shape)}] for "
                + $"[{string.Join(", ", expectedOutput._shape)}].", nameof(captions));
        RefuseUnreadImages(images);
        _trainingCondition = StepCondition(images, expectedOutput);
        try
        {
            Train(captions ?? expectedOutput, expectedOutput);
        }
        finally
        {
            _trainingCondition = null;
        }
    }

    // The images of one training step in the form Train(input, expectedOutput) takes them.
    private (Tensor<T> Condition, Tensor<T> Image) StepCondition(DiffusionImageConditions<T> images, Tensor<T> expectedOutput)
    {
        bool latent = TrainingSampleSpace == DiffusionTrainingSampleSpace.Latent;
        Tensor<T> condition;
        if (ReadsMask)
        {
            var mask = images.Mask ?? throw new ArgumentException($"{ModelName} inpaints: set {nameof(images.Mask)}.", nameof(images));
            if (expectedOutput.Rank == 4 && mask.Rank == 4 && mask.Shape[0] == 1 && expectedOutput.Shape[0] > 1)
                mask = Engine.TensorConcatenate(Enumerable.Repeat(mask, expectedOutput.Shape[0]).ToArray(), 0);
            condition = !latent ? mask
                : images.SourceImage is { } kept ? Engine.TensorConcatenate(new[] { mask, kept }, axis: mask.Rank - 3)
                : throw new ArgumentException($"Training on latents, a mask needs {nameof(images.SourceImage)}: the latent of the image "
                    + "without the masked area.", nameof(images));
        }
        else if (images.Mask is not null)
        {
            throw new ArgumentException($"The denoiser of {ModelName} does not read a mask.", nameof(images));
        }
        else
        {
            condition = images.SourceImage
                ?? throw new ArgumentException($"Set the image {ModelName} reads: {nameof(images.SourceImage)}.", nameof(images));
        }

        var image = ReadsMask && !latent && images.SourceImage is { } source ? source : expectedOutput;
        return IsImageCondition(condition, expectedOutput) && (ReferenceEquals(image, expectedOutput) || IsImageCondition(condition, image))
            ? (condition, image)
            : throw new ArgumentException(
                $"The denoiser of {ModelName} does not read these images: got [{string.Join(", ", condition._shape)}] for expected images "
                + $"[{string.Join(", ", expectedOutput._shape)}].", nameof(images));
    }

    [Scratch]
    private (Tensor<T> Condition, Tensor<T> Image)? _trainingCondition;

    // The random masks of the published inpainting training: some cover everything, the others are a rectangle or an ellipse of
    // random size and place (random_mask in diffusers' train_dreambooth_inpaint.py, where the size is at most the image's).
    private Tensor<T> RandomMasks(int batch, int height, int width)
    {
        double full = DiffusionOptions.Inpainting.FullTrainingMaskProbability;
        var values = new T[batch * height * width];
        for (int b = 0; b < batch; b++)
        {
            bool everything = RandomGenerator.NextDouble() < full;
            int halfHeight = RandomGenerator.Next(height + 1) / 2, halfWidth = RandomGenerator.Next(width + 1) / 2;
            int centerRow = halfHeight + RandomGenerator.Next(height - (2 * halfHeight) + 1);
            int centerColumn = halfWidth + RandomGenerator.Next(width - (2 * halfWidth) + 1);
            bool ellipse = RandomGenerator.Next(2) == 1;
            for (int row = 0; row < height; row++)
                for (int column = 0; column < width; column++)
                {
                    double dr = Math.Abs(row - centerRow), dc = Math.Abs(column - centerColumn);
                    bool inside = everything || (dr <= halfHeight && dc <= halfWidth
                        && (!ellipse || (Square(dr / Math.Max(halfHeight, 0.5)) + Square(dc / Math.Max(halfWidth, 0.5)) <= 1.0)));
                    if (inside) values[(((b * height) + row) * width) + column] = NumOps.One;
                }
        }

        return new Tensor<T>(new[] { batch, 1, height, width }, new Vector<T>(values));

        static double Square(double value) => value * value;
    }

    /// <inheritdoc />
    internal override bool TrainsOnConditions(Tensor<T> input, Tensor<T> expectedOutput) =>
        IsCaptioned(input, expectedOutput) || IsImageCondition(input, expectedOutput);

    private Tensor<T> EncodeCaptions(Tensor<T> tokenIds, int batch)
    {
        if (!PredictsThroughTheDenoiser(GetType()))
            throw new NotSupportedException($"{GetType().Name} predicts noise in its own way, which does not take captions.");
        var ids = tokenIds.Rank == 1 ? Engine.Reshape(tokenIds, new[] { 1, tokenIds.Length }) : tokenIds;
        if (ids.Shape[0] != batch)
            throw new ArgumentException($"There are {ids.Shape[0]} captions for {batch} images.", nameof(tokenIds));
        // The text encoders are frozen, as in the published training.
        using var noGrad = new NoGradScope<T>();
        var text = EncodeCaptionTokens(ids);
        if (text.Rank != 3 || text.Shape[0] != batch)
            throw new InvalidOperationException(
                $"The text encoder returned [{string.Join(", ", text.Shape.ToArray())}] for {batch} captions; expected [batch, tokens, width].");
        return DropCaptions(text);
    }

    /// <summary>
    /// The text the denoiser reads for token ids <c>[batch, tokens]</c>, the same as generation gives it, with its pooled text
    /// attached when the denoiser reads one.
    /// </summary>
    private protected virtual Tensor<T> EncodeCaptionTokens(Tensor<T> tokenIds) =>
        (Conditioner ?? throw new InvalidOperationException("There is no text encoder.")).EncodeText(tokenIds);

    /// <summary>The text of a dropped caption, <c>[1, tokens, width]</c>: what guidance steers away from.</summary>
    private protected virtual Tensor<T> EncodeDroppedCaption(Tensor<T> text) =>
        (Conditioner ?? throw new InvalidOperationException("There is no text encoder.")).GetUnconditionalEmbedding(1);

    private Tensor<T> DropCaptions(Tensor<T> text)
    {
        double probability = CaptionDropoutProbability;
        if (probability <= 0) return text;
        int batch = text.Shape[0];
        var dropped = new bool[batch];
        for (int b = 0; b < batch; b++) dropped[b] = RandomGenerator.NextDouble() < probability;
        if (!dropped.Contains(true)) return text;

        var empty = EncodeDroppedCaption(text);
        var result = ReplaceRows(text, empty, dropped);
        if (Conditioning.PooledText<T>.For(text) is { } pooled)
            Conditioning.PooledText<T>.Attach(result, ReplaceRows(pooled, Conditioning.PooledText<T>.For(empty)
                ?? throw new InvalidOperationException("The unconditional text has no pooled text."), dropped));
        return result;
    }

    private static Tensor<T> ReplaceRows(Tensor<T> rows, Tensor<T> replacement, bool[] replaced)
    {
        int width = rows.Length / rows.Shape[0];
        if (replacement.Length != width)
            throw new InvalidOperationException(
                $"The unconditional text has {replacement.Length} values and a caption {width}; the encoder must return one length.");
        var result = new Tensor<T>(rows._shape);
        var target = result.AsWritableSpan();
        var kept = rows.Contiguous();
        var other = replacement.Contiguous();
        kept.AsSpan().CopyTo(target);
        for (int b = 0; b < replaced.Length; b++)
            if (replaced[b]) other.AsSpan().CopyTo(target.Slice(b * width, width));
        return result;
    }

    private static Tensor<T> Attached(Tensor<T> text, Tensor<T>? pooled)
    {
        if (pooled is not null) Conditioning.PooledText<T>.Attach(text, pooled);
        return text;
    }

    private static void RequireChannels(Tensor<T> sample, int channels, string what, string source, string remedy)
    {
        if (sample.Rank != 3 && sample.Rank != 4)
            throw new ArgumentException(
                $"A training sample for {what} must be [C, H, W] or [B, C, H, W]; got rank {sample.Rank}.", nameof(sample));
        int found = sample.Shape[sample.Rank - 3];
        if (found != channels)
            throw new ArgumentException(
                $"A training sample for {what} needs {channels} channels ({source}); got {found}. Pass {what} {remedy}.",
                nameof(sample));
    }

    /// <summary>Builds the negative conditioning for the shared classifier-free guidance paths.</summary>
    internal virtual Tensor<T> EncodeGuidanceNegative(string? negativePrompt, Tensor<T> promptEmbedding)
    {
        var conditioner = Conditioner ?? throw new InvalidOperationException("Guidance requires a conditioning module.");
        return string.IsNullOrEmpty(negativePrompt)
            ? conditioner.GetUnconditionalEmbedding(1)
            : conditioner.EncodeText(conditioner.Tokenize(negativePrompt ?? string.Empty));
    }

    /// <inheritdoc />
    public virtual Tensor<T> DecodeFromLatent(Tensor<T> latent)
    {
        var unscaled = VAE.UnscaleLatent(latent);
        return VAE.Decode(unscaled);
    }

    /// <inheritdoc />
    public virtual Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
        => GenerateBeside(null, prompt, negativePrompt,
            new[] { 1, LatentChannels, height / VAE.DownsampleFactor, width / VAE.DownsampleFactor }, InferenceSteps(numInferenceSteps), guidanceScale, seed);

    /// <summary>Generates from a prompt and the images the denoiser reads.</summary>
    /// <param name="images">
    /// The images. A source image with a mask is inpainted as <see cref="Inpaint"/> does. A source image alone is edited by a
    /// model whose denoiser reads it, starting from noise.
    /// </param>
    /// <param name="prompt">The text prompt, or the edit instruction.</param>
    /// <param name="negativePrompt">Optional negative prompt.</param>
    /// <param name="numInferenceSteps">Number of denoising steps.</param>
    /// <param name="guidanceScale">Classifier-free guidance scale, or null for the model's default. How closely an edit keeps to
    /// the source image is set by <see cref="DiffusionModelOptions{T}.ImageGuidanceScale"/>.</param>
    /// <param name="seed">Optional random seed.</param>
    /// <returns>The generated image.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="images"/> is null.</exception>
    /// <exception cref="ArgumentException">An image is missing, or the model does not read one that is set.</exception>
    public virtual Tensor<T> GenerateFromImages(
        DiffusionImageConditions<T> images,
        string prompt,
        string? negativePrompt = null,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        RequirePublishedModel();
        if (images is null) throw new ArgumentNullException(nameof(images));
        RefuseUnreadImages(images);
        if (images.SourceImage is not { } source)
            throw new ArgumentException($"Set {nameof(images.SourceImage)}. To generate from text alone, use {nameof(GenerateFromText)}.", nameof(images));
        if (images.Mask is { } mask)
            return Inpaint(source, mask, prompt, negativePrompt, numInferenceSteps, guidanceScale, seed);
        if (!ReadsSourceImage)
            throw new ArgumentException(
                $"The denoiser of {ModelName} does not read a source image. Add a {nameof(images.Mask)} to inpaint, or use {nameof(ImageToImage)} "
                + "to start from the image.", nameof(images));

        var latents = EncodeToLatent(source, sampleMode: false);
        return GenerateBeside(SourceChannels(latents), prompt, negativePrompt, latents._shape, InferenceSteps(numInferenceSteps), guidanceScale, seed);
    }

    private string ModelName => GetType().Name.Split('`')[0];

    /// <summary>
    /// What the published model has and this class does not yet, as "it ...", or null when it computes what its paper describes.
    /// </summary>
    internal virtual string? MissingFromPaper => null;

    // A result that is not the published model's must not look like one.
    private void RequirePublishedModel()
    {
        if (MissingFromPaper is { } missing)
            throw new NotSupportedException($"{ModelName} can't be used yet: the published model {missing}.");
    }

    private void RefuseUnreadImages(DiffusionImageConditions<T> images)
    {
        foreach (var (name, image) in new[] { (nameof(images.ReferenceImage), images.ReferenceImage), (nameof(images.PoseImage), images.PoseImage) })
            if (image is not null) throw new ArgumentException($"{ModelName} does not read a {name}.", nameof(images));
    }

    private Tensor<T> GenerateBeside(
        Tensor<T>? beside,
        string prompt,
        string? negativePrompt,
        int[] latentShape,
        int numInferenceSteps,
        double? guidanceScale,
        int? seed)
    {
        RequirePublishedModel();
        if (Conditioner == null)
            throw new InvalidOperationException("Text-to-image generation requires a conditioning module.");

        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;
        var useCFG = effectiveGuidanceScale > 1.0 && NoisePredictor.SupportsCFG;
        // A guidance-distilled denoiser reads the scale itself.
        using var guidance = (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.BeginGuidance(effectiveGuidanceScale);

        // Encode text prompts
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        var negativeEmbedding = useCFG ? EncodeGuidanceNegative(negativePrompt, promptEmbedding) : null;

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = SampleNoiseTensor(latentShape, rng);

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max
        SetSchedulerTimesteps(numInferenceSteps, latents._shape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        beside ??= NoImageChannels(latentShape);
        foreach (var timestep in Scheduler.Timesteps)
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            var noisePrediction = PredictGuided(modelInput, timestep, promptEmbedding, negativeEmbedding, effectiveGuidanceScale, beside);

            // Scheduler step
            var latentVector = latents.ToVector();
            var noiseVector = noisePrediction.ToVector();
            latentVector = TakeSchedulerStep(noiseVector, timestep, latentVector, () => SampleNoiseTensor(latentShape, rng).ToVector());
            latents = new Tensor<T>(latentShape, latentVector);
        }

        // Decode to image
        return DecodeFromLatent(latents);
    }

    /// <inheritdoc />
    public virtual Tensor<T> ImageToImage(
        Tensor<T> inputImage,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.8,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        int steps = InferenceSteps(numInferenceSteps);
        RequirePublishedModel();
        if (Conditioner == null)
            throw new InvalidOperationException("Image-to-image generation requires a conditioning module.");

        strength = MathPolyfill.Clamp(strength, 0.0, 1.0);

        // If strength is 0, no modification is needed - return the input image
        if (strength <= 0.0)
        {
            return inputImage;
        }

        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;
        var useCFG = effectiveGuidanceScale > 1.0 && NoisePredictor.SupportsCFG;
        // A guidance-distilled denoiser reads the scale itself.
        using var guidance = (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.BeginGuidance(effectiveGuidanceScale);

        // Encode input image to latent
        var latents = EncodeToLatent(inputImage, sampleMode: false);
        var latentShape = latents._shape;

        // Encode text prompts
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        var negativeEmbedding = useCFG ? EncodeGuidanceNegative(negativePrompt, promptEmbedding) : null;

        // Calculate starting timestep based on strength
        SetSchedulerTimesteps(steps, latents._shape);
        double requestedSteps = steps * strength;
        int startStep = steps - (int)Math.Ceiling(requestedSteps);

        // If startStep equals the number of steps, there's nothing to denoise
        if (startStep >= steps)
        {
            return DecodeFromLatent(latents);
        }

        int startIndex = ScheduleStartIndex(Scheduler.Timesteps, startStep);
        if (startIndex >= Scheduler.Timesteps.Length)
        {
            return DecodeFromLatent(latents);
        }

        var timesteps = Scheduler.Timesteps;
        int startTimestep = timesteps[startIndex];
        double partialStep = requestedSteps - Math.Floor(requestedSteps);
        if (partialStep > 0.0 && Scheduler is DDIMScheduler<T>)
        {
            // DDIM reads both alpha and the next level from this grid. Move only the first
            // active level within its interval, keeping the configured step count intact.
            int next = startIndex + 1 < timesteps.Length ? timesteps[startIndex + 1] : -1;
            startTimestep = next + Math.Max(1, (int)Math.Round(partialStep * (startTimestep - next)));
            timesteps[startIndex] = startTimestep;
        }

        // Add noise to latents at starting timestep, in the scheduler's sampling coordinates
        var rng = CreateInferenceRng(seed);
        var noise = SampleNoiseTensor(latentShape, rng);
        var cleanLatents = latents;
        var noisy = NoiseToTimestep(latents, noise, startTimestep);
        if (partialStep > 0.0 && Scheduler is not DDIMScheduler<T>)
        {
            // Other schedulers can maintain separate sigma tables. Keep their grid intact
            // and interpolate the two forward samples using the same draw of noise.
            int nextIndex = ScheduleStartIndex(timesteps, startStep + 1);
            var lower = nextIndex < timesteps.Length ? NoiseToTimestep(latents, noise, timesteps[nextIndex]) : latents;
            noisy = Engine.TensorAdd(lower, Engine.TensorMultiplyScalar(Engine.TensorSubtract(noisy, lower), NumOps.FromDouble(partialStep)));
        }
        latents = noisy;

        // A network that edits a source image also reads that image at every step.
        var beside = ReadsSourceImage ? SourceChannels(cleanLatents) : NoImageChannels(latentShape);

        // Denoising loop (starting from startStep)
        foreach (var timestep in timesteps.Skip(startIndex))
        {
            var modelInput = ScaleModelInputForStep(latents, timestep);
            var noisePrediction = PredictGuided(modelInput, timestep, promptEmbedding, negativeEmbedding, effectiveGuidanceScale, beside);

            var latentVector = latents.ToVector();
            var noiseVector = noisePrediction.ToVector();
            latentVector = TakeSchedulerStep(noiseVector, timestep, latentVector, () => SampleNoiseTensor(latentShape, rng).ToVector());
            latents = new Tensor<T>(latentShape, latentVector);
        }

        return DecodeFromLatent(latents);
    }

    /// <inheritdoc />
    private protected override string SavedArchitectureNote =>
        (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.SavedArchitectureNote ?? string.Empty;

    /// <inheritdoc />
    public virtual Tensor<T> Inpaint(
        Tensor<T> inputImage,
        Tensor<T> mask,
        string prompt,
        string? negativePrompt = null,
        int? numInferenceSteps = null,
        double? guidanceScale = null,
        int? seed = null)
    {
        RequirePublishedModel();
        if (Conditioner == null)
            throw new InvalidOperationException("Inpainting requires a conditioning module.");
        if (inputImage is null) throw new ArgumentNullException(nameof(inputImage));
        if (inputImage.Rank != 4)
            throw new ArgumentException(
                $"The image must be [batch, channels, height, width]; got {inputImage.Rank} dimensions.", nameof(inputImage));
        var settings = DiffusionOptions.Inpainting;
        settings.Validate();

        int batch = inputImage.Shape[0], height = inputImage.Shape[2], width = inputImage.Shape[3];
        var softMask = InpaintingImages<T>.Blur(InpaintingImages<T>.FitMask(mask, batch, height, width), settings.MaskBlurRadius);
        Tensor<T> Paint(Tensor<T> image, Tensor<T> imageMask) => InpaintWholeImage(image,
            settings.MaskThreshold is double threshold ? InpaintingImages<T>.Binarize(imageMask, threshold) : imageMask,
            prompt, negativePrompt, InferenceSteps(numInferenceSteps), guidanceScale, seed);

        if (settings.MaskCropPadding is not int padding)
        {
            var painted = Paint(inputImage, softMask);
            return settings.PreserveUnmaskedPixels ? InpaintingImages<T>.Overlay(inputImage, painted, PasteMask(softMask, settings)) : painted;
        }

        int generationHeight = settings.MaskCropGenerationHeight ?? height, generationWidth = settings.MaskCropGenerationWidth ?? width;
        int patch = Math.Max(LatentPatchSize, (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.SpatialPatchSize ?? 1);
        int multiple = VAE.DownsampleFactor * patch;
        if (generationHeight % multiple != 0 || generationWidth % multiple != 0)
            throw new ArgumentException(
                $"{GetType().Name.Split('`')[0]} generates images whose height and width are multiples of {multiple}; the area around the mask "
                + $"would be {generationHeight} x {generationWidth}. Set {nameof(settings.MaskCropGenerationHeight)} and "
                + $"{nameof(settings.MaskCropGenerationWidth)} to multiples of {multiple}.", nameof(inputImage));

        // Each image's own area, all generated at one size
        var regions = Enumerable.Range(0, batch).Select(index =>
            InpaintingImages<T>.CropRegion(softMask, index, padding, generationHeight, generationWidth)).ToArray();
        Tensor<T> CutOut(Tensor<T> images) => Engine.TensorConcatenate(regions.Select((region, index) =>
            InpaintingImages<T>.CutOut(Engine.TensorNarrow(images, 0, index, 1), region, generationHeight, generationWidth)).ToArray(), 0);
        var generated = Paint(CutOut(inputImage), CutOut(softMask));
        var placed = Engine.TensorConcatenate(regions.Select((region, index) =>
            InpaintingImages<T>.PutBack(Engine.TensorNarrow(generated, 0, index, 1).Clone(), region, height, width)).ToArray(), 0);
        return InpaintingImages<T>.Overlay(inputImage, placed, PasteMask(softMask, settings));
    }

    private Tensor<T> InpaintWholeImage(
        Tensor<T> inputImage,
        Tensor<T> mask,
        string prompt,
        string? negativePrompt,
        int numInferenceSteps,
        double? guidanceScale,
        int? seed)
    {
        if (Conditioner == null)
            throw new InvalidOperationException("Inpainting requires a conditioning module.");

        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;
        var useCFG = effectiveGuidanceScale > 1.0 && NoisePredictor.SupportsCFG;
        // A guidance-distilled denoiser reads the scale itself.
        using var guidance = (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.BeginGuidance(effectiveGuidanceScale);

        // Encode input image to latent
        var originalLatents = EncodeToLatent(inputImage, sampleMode: false);
        var latentShape = originalLatents._shape;

        // Resize mask to latent size
        var latentMask = ResizeMaskToLatent(mask, latentShape);

        // Encode text prompts
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        var negativeEmbedding = useCFG ? EncodeGuidanceNegative(negativePrompt, promptEmbedding) : null;

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var noise = SampleNoiseTensor(latentShape, rng);
        var latents = noise;

        // An inpainting network (Stable Diffusion Inpainting's U-Net, 9 channels) reads the mask and the latent of the image
        // without the masked area next to the noisy latent. Any other network doesn't know the mask, so the original is
        // put back around the area after every step instead.
        Tensor<T>? maskInput = null;
        if (NoisePredictor.InputChannels == 2 * latentShape[1] + 1)
        {
            maskInput = MaskChannels(KeepOutside(inputImage, mask), latentMask, rng);
        }

        // A network that edits a source image reads the image itself.
        var beside = maskInput ?? (ReadsSourceImage ? SourceChannels(originalLatents) : NoImageChannels(latentShape));

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max
        SetSchedulerTimesteps(numInferenceSteps, latents._shape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        var timesteps = Scheduler.Timesteps;
        for (int step = 0; step < timesteps.Length; step++)
        {
            int timestep = timesteps[step];
            var modelInput = ScaleModelInputForStep(latents, timestep);
            var noisePrediction = PredictGuided(modelInput, timestep, promptEmbedding, negativeEmbedding, effectiveGuidanceScale, beside);

            // Scheduler step
            var latentVector = latents.ToVector();
            var noiseVector = noisePrediction.ToVector();
            latentVector = TakeSchedulerStep(noiseVector, timestep, latentVector, () => SampleNoiseTensor(latentShape, rng).ToVector());
            latents = new Tensor<T>(latentShape, latentVector);

            if (maskInput is null)
            {
                // Keep the original outside the mask, at the noise level the next step starts from
                latents = BlendLatentsWithMask(latents, originalLatents, noise, latentMask,
                    step + 1 < timesteps.Length ? timesteps[step + 1] : null);
            }
        }

        return DecodeFromLatent(latents);
    }

    /// <summary>
    /// Samples latents of <paramref name="latentShape"/> with <paramref name="predictNoise"/> in place of the noise
    /// predictor, with the prompt's text conditioning and classifier-free guidance, and decodes the result: the
    /// denoising loop of <see cref="GenerateFromText"/> for models whose prediction takes a further input, such as a
    /// control image.
    /// </summary>
    /// <param name="prompt">The prompt; ignored without a conditioning module.</param>
    /// <param name="negativePrompt">The negative prompt for guidance, or null for the unconditional embedding.</param>
    /// <param name="latentShape">The shape of the latents to sample.</param>
    /// <param name="numInferenceSteps">The number of denoising steps.</param>
    /// <param name="guidanceScale">The guidance scale, or null for <see cref="GuidanceScale"/>.</param>
    /// <param name="seed">The noise seed.</param>
    /// <param name="predictNoise">Predicts noise for (latents, timestep, text conditioning).</param>
    /// <returns>The decoded image.</returns>
    private protected Tensor<T> SampleWithNoisePrediction(
        string prompt,
        string? negativePrompt,
        int[] latentShape,
        int numInferenceSteps,
        double? guidanceScale,
        int? seed,
        Func<Tensor<T>, int, Tensor<T>?, Tensor<T>> predictNoise)
    {
        if (latentShape is null) throw new ArgumentNullException(nameof(latentShape));
        if (predictNoise is null) throw new ArgumentNullException(nameof(predictNoise));

        Tensor<T>? promptEmbedding = null;
        Tensor<T>? negativeEmbedding = null;
        var effectiveGuidanceScale = guidanceScale ?? GuidanceScale;
        // A guidance-distilled denoiser reads the scale itself.
        using var guidance = (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.BeginGuidance(effectiveGuidanceScale);
        if (Conditioner != null)
        {
            promptEmbedding = Conditioner.EncodeText(Conditioner.Tokenize(prompt));
            if (effectiveGuidanceScale > 1.0 && NoisePredictor.SupportsCFG)
            {
                negativeEmbedding = EncodeGuidanceNegative(negativePrompt, promptEmbedding);
            }
        }

        var rng = CreateInferenceRng(seed);
        var latents = SampleNoiseTensor(latentShape, rng);
        SetSchedulerTimesteps(numInferenceSteps, latents._shape);
        latents = ScaleInitialNoise(latents);

        foreach (var timestep in Scheduler.Timesteps)
        {
            latents = DenoiseStep(latents, timestep, modelInput => negativeEmbedding != null
                ? ApplyGuidance(
                    predictNoise(modelInput, timestep, negativeEmbedding),
                    predictNoise(modelInput, timestep, promptEmbedding),
                    effectiveGuidanceScale)
                : predictNoise(modelInput, timestep, promptEmbedding));
        }

        return DecodeFromLatent(latents);
    }

    /// <inheritdoc />
    public virtual void SetGuidanceScale(double scale)
    {
        if (scale < 0)
            throw new ArgumentOutOfRangeException(nameof(scale), "Guidance scale must be non-negative.");
        _guidanceScale = scale;
    }

    #endregion

    #region IDiffusionModel<T> Override

    /// <inheritdoc />
    public override Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep)
    {
        RequirePublishedModel();
        // Ensure the sample has proper 4D [B, C, H, W] shape for the UNet.
        // Every shape op must go through Engine so the gradient tape records it —
        // direct Tensor<T>.Reshape calls bypass the tape and snap the gradient
        // chain between the UNet backbone and the diffusion training loss.
        var sample = ToPredictorInput(noisySample);
        return FromPredictorOutput(NoisePredictor.PredictNoise(sample, timestep, null), noisySample);
    }

    /// <summary>
    /// Whether training can feed timesteps as a tensor: the predictor takes one embedding row per element, and
    /// this model predicts noise through the base path rather than an override of its own.
    /// </summary>
    protected override bool CanPredictFromTimestepTensor =>
        NoisePredictor is NoisePredictors.NoisePredictorBase<T> { SupportsBatchedTimeEmbedding: true }
        && UsesBaseNoisePrediction(GetType());

    /// <inheritdoc />
    protected override Tensor<T> PredictTrainingNoise(
        Tensor<T> noisySample, Tensor<T> timesteps, Tensor<T> input, Tensor<T> expectedOutput) =>
        PredictTrainingNoiseWith(noisySample, timesteps, TrainingConditions, input, expectedOutput);

    // The text, its pooled text and the channels beside the noisy latent, as far as the step has them.
    private protected override IReadOnlyList<Tensor<T>> TrainingConditions
    {
        get
        {
            var conditions = new List<Tensor<T>>(3);
            if (_trainingText is { } text)
            {
                conditions.Add(text);
                if (Conditioning.PooledText<T>.For(text) is { } pooled) conditions.Add(pooled);
            }

            if (_trainingChannels is { } channels) conditions.Add(channels);
            return conditions;
        }
    }

    private protected override Tensor<T> PredictTrainingNoiseWith(Tensor<T> noisySample, Tensor<T> timesteps,
        IReadOnlyList<Tensor<T>> conditions, Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (NoisePredictor is not NoisePredictors.NoisePredictorBase<T> predictor)
            throw new NotSupportedException($"{GetType().Name}'s noise predictor cannot take a timestep tensor.");
        int texts = conditions.Count - (_trainingChannels is null ? 0 : 1);
        var sample = ToPredictorInput(noisySample, texts < conditions.Count ? conditions[texts] : null);
        var prediction = predictor.PredictNoiseWithEmbedding(sample, predictor.GetTimestepEmbedding(timesteps),
            texts == 0 ? null : Attached(conditions[0], texts > 1 ? conditions[1] : null));
        return FromPredictorOutput(prediction, noisySample);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictTrainingNoise(
        Tensor<T> noisySample, int[] timesteps, bool isBatched, Tensor<T> input, Tensor<T> expectedOutput)
    {
        var text = _trainingText;
        var channels = _trainingChannels;
        if (text is null && channels is null)
            return base.PredictTrainingNoise(noisySample, timesteps, isBatched, input, expectedOutput);

        // This path serves predictors that take one timestep for the whole batch: each sample runs on its own.
        var pooled = text is null ? null : Conditioning.PooledText<T>.For(text);
        if (!isBatched) return PredictWith(noisySample, timesteps[0], text, channels);
        var predictions = new Tensor<T>[timesteps.Length];
        for (int b = 0; b < predictions.Length; b++)
            predictions[b] = PredictWith(
                Engine.TensorNarrow(noisySample, 0, b, 1), timesteps[b],
                text is null ? null : Attached(Engine.TensorNarrow(text, 0, b, 1), pooled is null ? null : Engine.TensorNarrow(pooled, 0, b, 1)),
                channels is null ? null : Engine.TensorNarrow(channels, 0, b, 1));
        return predictions.Length == 1 ? predictions[0] : Engine.TensorConcatenate(predictions, 0);
    }

    private Tensor<T> PredictWith(Tensor<T> noisySample, int timestep, Tensor<T>? text, Tensor<T>? channels) =>
        FromPredictorOutput(NoisePredictor.PredictNoise(ToPredictorInput(noisySample, channels), timestep, text), noisySample);

    /// <summary>
    /// A rank-3 sample whose leading axis is the latent channels is one [C, H, W] latent, as
    /// <see cref="EnsureLatentShape"/> reads it, not a batch of C rows: counting it as C elements gave the timestep
    /// tensor C rows, and the predictor answered with C latents for one.
    /// </summary>
    protected override bool IsBatchedTrainingSample(Tensor<T> sample)
        => base.IsBatchedTrainingSample(sample) && !(sample.Rank == 3 && sample.Shape[0] == LatentChannels);

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> BaseNoisePredictionByType = new();

    // Captions go straight to the denoiser, so a model that changes the prediction would silently lose its change.
    private static bool PredictsThroughTheDenoiser(Type type)
    {
        const System.Reflection.BindingFlags flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public;
        var own = type.GetMethod(nameof(PredictNoise), flags, null, new[] { typeof(Tensor<T>), typeof(int) }, null)?.DeclaringType;
        return own is { IsGenericType: true } && own.GetGenericTypeDefinition() == typeof(LatentDiffusionModelBase<>);
    }

    // True when none of the int-timestep prediction hooks is overridden below LatentDiffusionModelBase: an
    // override can change what the model predicts, and the tensor path would silently bypass it.
    private static bool UsesBaseNoisePrediction(Type type) => BaseNoisePredictionByType.GetOrAdd(type, t =>
    {
        const System.Reflection.BindingFlags flags = System.Reflection.BindingFlags.Instance
            | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
        var hooks = new[]
        {
            t.GetMethod(nameof(PredictNoise), flags, null, new[] { typeof(Tensor<T>), typeof(int) }, null),
            t.GetMethod(nameof(PredictNoiseBatched), flags, null, new[] { typeof(Tensor<T>), typeof(int[]) }, null),
            t.GetMethod(nameof(PredictTrainingNoise), flags, null,
                new[] { typeof(Tensor<T>), typeof(int[]), typeof(bool), typeof(Tensor<T>), typeof(Tensor<T>) }, null),
        };
        return hooks
            .Select(hook => hook?.DeclaringType)
            .Select(declaring => declaring is not null && declaring.IsGenericType ? declaring.GetGenericTypeDefinition() : declaring)
            .All(open => open == typeof(LatentDiffusionModelBase<>) || open == typeof(DiffusionModelBase<>));
    });

    /// <summary>
    /// How strongly an edit keeps to its source image unless <see cref="DiffusionModelOptions{T}.ImageGuidanceScale"/> is set.
    /// 1 adds no guidance.
    /// </summary>
    private protected virtual double PublishedImageGuidanceScale => 1.0;

    // One guided prediction. A denoiser that reads a source image is guided by the text and by the image (Brooks et al. 2023,
    // eq. 3): e(0, 0) + s_I (e(I, 0) - e(0, 0)) + s_T (e(I, T) - e(I, 0)).
    private Tensor<T> PredictGuided(Tensor<T> latents, int timestep, Tensor<T> prompt, Tensor<T>? negative, double scale, Tensor<T>? beside)
    {
        int batch = latents.Shape[0];
        var input = WithChannels(latents, beside);
        var conditional = PredictStep(input, timestep, ForBatch(prompt, batch), textless: false);
        if (negative is null) return conditional;

        negative = ForBatch(negative, batch);
        var textless = PredictStep(input, timestep, negative, textless: true);
        var guided = ApplyGuidance(textless, conditional, scale);
        if (beside is null || !ReadsSourceImage) return guided;

        double imageScale = DiffusionOptions.ImageGuidanceScale ?? PublishedImageGuidanceScale;
        if (!(imageScale >= 0.0) || double.IsInfinity(imageScale))
            throw new ArgumentOutOfRangeException(nameof(DiffusionOptions.ImageGuidanceScale), imageScale,
                "The image guidance scale must be finite and not negative.");
        if (imageScale == 1.0) return guided;
        var imageless = PredictStep(WithChannels(latents, new Tensor<T>(beside._shape)), timestep, negative, textless: true);
        return Engine.TensorAdd(guided,
            Engine.TensorMultiplyScalar(Engine.TensorSubtract(textless, imageless), NumOps.FromDouble(imageScale - 1.0)));
    }

    private Tensor<T> PredictStep(Tensor<T> input, int timestep, Tensor<T> text, bool textless)
    {
        if (NoisePredictor is not NoisePredictors.NoisePredictorBase<T> denoiser) return NoisePredictor.PredictNoise(input, timestep, text);
        var timesteps = Scheduler.Timesteps;
        return denoiser.PredictSamplingStep(input, timestep, text, Math.Max(0, Array.IndexOf(timesteps, timestep)), Math.Max(1, timesteps.Length), textless);
    }

    // One prompt serves every image of the batch.
    private Tensor<T> ForBatch(Tensor<T> text, int batch)
    {
        if (batch == 1 || text.Rank == 0 || text.Shape[0] != 1) return text;
        Tensor<T> Repeat(Tensor<T> row) => Engine.TensorConcatenate(Enumerable.Repeat(row, batch).ToArray(), 0);
        return Attached(Repeat(text), Conditioning.PooledText<T>.For(text) is { } pooled ? Repeat(pooled) : null);
    }

    // Shapes a noisy latent for the predictor: [B, C, H, W], followed by what the predictor reads beside it.
    private Tensor<T> ToPredictorInput(Tensor<T> noisySample, Tensor<T>? beside = null)
    {
        var sample = EnsureLatentShape(noisySample);
        return sample.Rank == 4 ? WithChannels(sample, beside ?? NoImageChannels(sample._shape)) : sample;
    }

    private protected Tensor<T> WithChannels(Tensor<T> latents, Tensor<T>? beside)
    {
        if (beside is null) return latents;
        int batch = latents.Shape[0];
        if (beside.Shape[0] != batch)
            beside = Engine.TensorBroadcastTo(beside, new[] { batch, beside.Shape[1], beside.Shape[2], beside.Shape[3] });
        return Engine.TensorConcatenate(new[] { latents, beside }, axis: 1);
    }

    /// <summary>
    /// Whether the denoiser reads a mask and the latent of the image without the masked area beside the noisy latent, as
    /// Stable Diffusion Inpainting's does.
    /// </summary>
    private protected bool ReadsMask => LatentChannels > 0 && NoisePredictor.InputChannels == 2 * LatentChannels + 1;

    /// <summary>Whether the denoiser reads the latent of a source image beside the noisy latent, as InstructPix2Pix's does.</summary>
    private bool ReadsSourceImage => LatentChannels > 0 && NoisePredictor.InputChannels == 2 * LatentChannels;

    // The channels that tell the predictor there is no image, or null when it reads none. An inpainting network gets a mask over
    // the whole image, which its training includes (25% of the masks of Stable Diffusion Inpainting cover everything); a mask of
    // 0 would tell it to keep an image that isn't there. The others get zeros, the dropped image of InstructPix2Pix's training.
    private Tensor<T>? NoImageChannels(int[] latentShape)
    {
        if (latentShape[1] == NoisePredictor.InputChannels) return null;
        // Zeros in place of missing latent channels would hide a wrong input.
        if (latentShape[1] != LatentChannels)
            throw new ArgumentException(
                $"{ModelName} denoises latents of {LatentChannels} channels; got [{string.Join(", ", latentShape)}].", nameof(latentShape));
        int missing = NoisePredictor.InputChannels - LatentChannels;
        if (missing <= 0) return null;
        int height = latentShape[2], width = latentShape[3];
        if (!ReadsMask)
            return new Tensor<T>(new[] { latentShape[0], missing, height, width });
        if (_noImageChannels is { } known && known.Shape[2] == height && known.Shape[3] == width) return known;

        using var noGrad = new NoGradScope<T>();
        var vae = VAE;
        // The whole image is masked.
        return MaskChannels(Tensor<T>.CreateDefault(
                new[] { 1, vae.InputChannels, height * vae.DownsampleFactor, width * vae.DownsampleFactor }, NumOps.FromDouble(MaskedPixelValue)),
            Tensor<T>.CreateDefault(new[] { 1, 1, height, width }, NumOps.One), rng: null);
    }

    // A draw from the VAE's distribution as in the published pipelines and training, or its mean without a generator or when the
    // options ask for it.
    private protected Tensor<T> EncodeKeptImage(Tensor<T> image, Random? rng)
    {
        if (rng is null || !DiffusionOptions.Inpainting.SampleMaskedImage) return EncodeToLatent(image, sampleMode: false);
        var (mean, logVariance) = VAE.EncodeWithDistribution(image);
        var deviation = Engine.TensorExp(Engine.TensorMultiplyScalar(logVariance, NumOps.FromDouble(0.5)));
        return VAE.ScaleLatent(Engine.TensorAdd(mean, Engine.TensorMultiply(deviation, SampleNoiseTensor(mean._shape, rng))));
    }

    // The mask at the latent's size, then the latent of the image without the masked area.
    private Tensor<T> MaskChannels(Tensor<T> keptImage, Tensor<T> latentMask, Random? rng)
    {
        var kept = EncodeKeptImage(keptImage, rng);

        if (kept.Shape[2] != latentMask.Shape[2] || kept.Shape[3] != latentMask.Shape[3])
            throw new InvalidOperationException(
                $"The VAE returns latents of {kept.Shape[2]} x {kept.Shape[3]}, but its {nameof(IVAEModel<T>.DownsampleFactor)} of "
                + $"{VAE.DownsampleFactor} gives {latentMask.Shape[2]} x {latentMask.Shape[3]}.");
        return Engine.TensorConcatenate(new[] { latentMask, kept }, axis: 1);
    }

    // The image, with the value the network knows as "masked" inside the mask.
    private Tensor<T> KeepOutside(Tensor<T> image, Tensor<T> mask)
    {
        var kept = Engine.TensorMultiply(image, Engine.TensorBroadcastTo(Engine.ScalarMinusTensor(NumOps.One, mask), image._shape));
        double masked = MaskedPixelValue;
        return masked == 0.0 ? kept : Engine.TensorAdd(kept,
            Engine.TensorMultiplyScalar(Engine.TensorBroadcastTo(mask, image._shape), NumOps.FromDouble(masked)));
    }

    private double MaskedPixelValue => (NoisePredictor as NoisePredictors.NoisePredictorBase<T>)?.MaskedPixelValue ?? 0.0;

    // How much of the generated image each pixel gets when the original is put back: all of it inside the mask, and with a paste
    // blur a falling share around it, 1 - (1 - mask)(1 - blurred mask) as in BrushNet's test_brushnet.py.
    private Tensor<T> PasteMask(Tensor<T> mask, DiffusionInpaintingOptions settings)
    {
        if (settings.PasteBlurRadius == 0.0) return mask;
        var blurred = InpaintingImages<T>.Blur(mask, settings.PasteBlurRadius);
        return Engine.ScalarMinusTensor(NumOps.One,
            Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, mask), Engine.ScalarMinusTensor(NumOps.One, blurred)));
    }

    // What NoImageChannels gives, while one generation runs.
    [Scratch]
    private Tensor<T>? _noImageChannels;

    // What the denoiser reads beside the noisy latent in the current training step.
    [Scratch]
    private Tensor<T>? _trainingChannels;

    // Whether the input of a training step is the mask or source image of the expected output. A model that predicts in its own
    // way does not read them.
    private bool IsImageCondition(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null || expectedOutput is null || input.Rank is not (3 or 4)) return false;
        bool mask = ReadsMask;
        if ((!mask && !ReadsSourceImage) || this is VideoDiffusionModelBase<T> || !PredictsThroughTheDenoiser(GetType())) return false;

        bool latent = TrainingSampleSpace == DiffusionTrainingSampleSpace.Latent;
        int sampleChannels = latent ? LatentChannels : VAE.InputChannels;
        int conditionChannels = !mask ? sampleChannels : latent ? LatentChannels + 1 : 1;
        int channels = input.Shape[input.Rank - 3];
        if (channels != conditionChannels || (mask && channels == sampleChannels)) return false;

        bool matches = expectedOutput.Rank == input.Rank && expectedOutput.Shape[input.Rank - 3] == sampleChannels
            && (input.Rank == 3 || input.Shape[0] == expectedOutput.Shape[0])
            && input.Shape[input.Rank - 2] == expectedOutput.Shape[input.Rank - 2]
            && input.Shape[input.Rank - 1] == expectedOutput.Shape[input.Rank - 1];
        return matches ? true : throw new ArgumentException(
            $"{ModelName} trains on {(mask ? "masks and the images they belong to" : "source images and their edited images")}. "
            + $"For an input [{string.Join(", ", input._shape)}] the expected output needs {sampleChannels} channels at the same size; got "
            + $"[{string.Join(", ", expectedOutput._shape)}].", nameof(expectedOutput));
    }

    private protected Tensor<T> EncodeImageCondition(Tensor<T> input, Tensor<T> image, Random? rng = null, bool? encoded = null)
    {
        // The first stage is frozen, as in the published training.
        using var noGrad = new NoGradScope<T>();
        Tensor<T> Batched(Tensor<T> images) => images.Rank == 4 ? images
            : Engine.Reshape(images, new[] { 1, images.Shape[0], images.Shape[1], images.Shape[2] });
        var condition = Batched(input);
        bool latent = encoded ?? TrainingSampleSpace == DiffusionTrainingSampleSpace.Latent;
        if (!ReadsMask) return SourceChannels(latent ? condition : EncodeToLatent(condition, sampleMode: false));
        if (latent) return condition;

        image = Batched(image);
        var settings = DiffusionOptions.Inpainting;
        settings.Validate();
        var mask = InpaintingImages<T>.Blur(condition, settings.MaskBlurRadius);
        if (settings.MaskThreshold is double threshold) mask = InpaintingImages<T>.Binarize(mask, threshold);
        int factor = VAE.DownsampleFactor;
        return MaskChannels(KeepOutside(image, mask),
            ResizeMaskToLatent(mask, new[] { image.Shape[0], LatentChannels, image.Shape[2] / factor, image.Shape[3] / factor }), rng ?? RandomGenerator);
    }

    // InstructPix2Pix reads the source image's latent without the scaling its noisy latent has.
    private protected Tensor<T> SourceChannels(Tensor<T> latents) => VAE.UnscaleLatent(latents);

    // Strips any extra predicted channels and restores the caller's shape (see PredictNoise).
    private Tensor<T> FromPredictorOutput(Tensor<T> result, Tensor<T> noisySample)
    {
        // If the UNet returned a channel-augmented prediction (e.g. it mirrored
        // the 9-channel input), strip back to LatentChannels so the denoising
        // math downstream sees the expected latent shape.
        if (result.Rank == 4 && result.Shape[1] > LatentChannels)
        {
            result = Engine.TensorSlice(result,
                new[] { 0, 0, 0, 0 },
                new[] { result.Shape[0], LatentChannels, result.Shape[2], result.Shape[3] });
        }

        // Reshape output back to match input shape if we reshaped the input
        if (noisySample.Shape.Length < 4 && result.Shape.Length == 4)
        {
            return Engine.Reshape(result, noisySample._shape);
        }

        return result;
    }
    /// <summary>
    /// Ensures a tensor has proper 4D latent shape [B, C, H, W] for UNet processing.
    /// Flat or 2D tensors are reshaped to [1, C, H, W] where H*W*C matches the total elements.
    /// </summary>
    private Tensor<T> EnsureLatentShape(Tensor<T> tensor)
    {
        if (tensor.Shape.Length >= 4)
            return tensor;

        int totalElements = tensor.Length;
        int c = LatentChannels;

        // Try to determine spatial dimensions from total elements
        int spatialElements = totalElements / c;
        if (spatialElements <= 0 || totalElements % c != 0)
        {
            // Can't reshape cleanly — just return as-is and let it fail with a clear error
            return tensor;
        }

        int spatialSide = (int)Math.Sqrt(spatialElements);
        if (spatialSide * spatialSide != spatialElements)
        {
            // Non-square spatial — use 1D spatial
            return Engine.Reshape(tensor, new[] { 1, c, 1, spatialElements });
        }

        return Engine.Reshape(tensor, new[] { 1, c, spatialSide, spatialSide });
    }

    /// <summary>
    /// Translates a caller-supplied <paramref name="shape"/> into a latent-space
    /// shape suitable for the noise predictor's denoising loop. If the input
    /// already has the latent-channel dim (<c>shape[1] == LatentChannels</c>)
    /// it's preserved verbatim and <paramref name="inputIsLatent"/> is set so
    /// the caller can short-circuit the VAE decode tail; otherwise the spatial
    /// dims are divided by <c>VAE.DownsampleFactor</c>. A degenerate input
    /// (rank &lt; 4) falls back to the model's default <c>[1, LatentChannels, 64, 64]</c>.
    /// Shared between sync <see cref="Generate"/> and async <see cref="GenerateAsync"/>
    /// so the two paths cannot drift on shape semantics again.
    /// </summary>
    private (int[] latentShape, bool inputIsLatent) ResolveLatentShape(int[] shape)
    {
        if (shape.Length >= 4 && shape[1] == LatentChannels)
            return (shape, true);
        if (shape.Length >= 4)
        {
            return (new[]
            {
                shape[0],
                LatentChannels,
                shape[2] / VAE.DownsampleFactor,
                shape[3] / VAE.DownsampleFactor
            }, false);
        }
        return (new[] { 1, LatentChannels, 64, 64 }, false);
    }

    /// <summary>
    /// Replaces every NaN / Infinity element of <paramref name="tensor"/> with
    /// zero. Mirrors the sync Generate's per-call NaN/Inf guard so the async
    /// path's tail-decode result stays finite (Ho et al. 2020 §3.2 paper-
    /// minimum contract).
    /// </summary>
    private void SanitizeFiniteInPlace(Tensor<T> tensor)
    {
        // NaN and +/-infinity become zero
        var sanitized = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, tensor, 0.0, 0.0, 0.0);
        sanitized.AsSpan().CopyTo(tensor.AsWritableSpan());
    }

    /// <summary>
    /// Async overload of <see cref="Generate(int[], int, int?)"/> for latent
    /// diffusion (text encoder → noise predictor → VAE decode pipeline).
    /// Mirrors the synchronous <see cref="Generate"/> contract: pixel-shape
    /// inputs are translated to latent-shape, the latent denoising loop runs
    /// asynchronously through <see cref="GenerateAsyncCore"/>, and the result
    /// is decoded back to pixel space via the VAE unless the caller supplied
    /// a latent shape (channel dim == <see cref="LatentChannels"/>) — that
    /// preserves PyTorch's <c>output_type='latent'</c> semantics.
    /// </summary>
    public override async System.Threading.Tasks.ValueTask<Tensor<T>> GenerateAsync(
        int[] shape,
        int numInferenceSteps = 50,
        int? seed = null,
        System.Threading.CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        // Translate pixel shape → latent shape via the shared helper so the
        // sync and async paths can't drift on shape semantics. Without this
        // GenerateAsyncCore would allocate a sample at pixel shape, but
        // PredictNoise operates in latent-channel space.
        var (latentShape, inputIsLatent) = ResolveLatentShape(shape);

        var latentSample = await GenerateAsyncCore(
            latentShape, numInferenceSteps, seed, initialSample: null, cancellationToken)
            .ConfigureAwait(false);

        if (inputIsLatent)
        {
            SanitizeFiniteInPlace(latentSample);
            return latentSample;
        }

        // Pixel-space output: decode through the VAE.
        var decoded = DecodeFromLatent(latentSample);
        SanitizeFiniteInPlace(decoded);
        return decoded;
    }

    /// <inheritdoc />
    public override Tensor<T> Generate(int[] shape, int numInferenceSteps = 50, int? seed = null)
    {
        RequirePublishedModel();
        // For latent diffusion, shape should be image dimensions. The shared
        // helper preserves PyTorch's `pipeline(... output_type='latent')`
        // semantics when the caller passes a latent-channel shape: skip the
        // (expensive) VAE decode and return the latent directly. dotnet-trace
        // shows DecodeFromLatent dominates wall clock for latent input.
        var (latentShape, inputIsLatent) = ResolveLatentShape(shape);

        // Generate in latent space
        Tensor<T> latentSample;
        try
        {
            if (latentShape.Length == 4 && ReadsMask) _noImageChannels = NoImageChannels(latentShape);
            latentSample = base.Generate(latentShape, numInferenceSteps, seed);
        }
        finally
        {
            _noImageChannels = null;
        }

        if (inputIsLatent)
        {
            SanitizeFiniteInPlace(latentSample);
            return latentSample;
        }

        // Pixel-space output: decode the latent through the VAE. Final NaN/Inf
        // guard via the shared helper — Ho et al. 2020 §3.2 paper-minimum
        // "Predict returns a finite tensor" contract.
        var decoded = DecodeFromLatent(latentSample);
        SanitizeFiniteInPlace(decoded);
        return decoded;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Applies classifier-free guidance to combine conditional and unconditional predictions.
    /// </summary>
    /// <param name="unconditional">The unconditional noise prediction.</param>
    /// <param name="conditional">The conditional noise prediction.</param>
    /// <param name="scale">The guidance scale.</param>
    /// <returns>The guided noise prediction.</returns>
    protected virtual Tensor<T> ApplyGuidance(Tensor<T> unconditional, Tensor<T> conditional, double scale)
    {
        // guided = uncond + scale * (cond - uncond) using hardware-accelerated engine
        var scaleT = NumOps.FromDouble(scale);
        var diff = Engine.TensorSubtract<T>(conditional, unconditional);
        var scaled = Engine.TensorMultiplyScalar<T>(diff, scaleT);
        return Engine.TensorAdd<T>(unconditional, scaled);
    }

    /// <summary>
    /// Samples a noise tensor from standard normal distribution.
    /// </summary>
    /// <param name="shape">The shape of the tensor.</param>
    /// <param name="rng">Random number generator.</param>
    /// <returns>A tensor filled with Gaussian noise.</returns>
    protected virtual Tensor<T> SampleNoiseTensor(int[] shape, Random rng)
    {
        var noise = new Tensor<T>(shape);
        var noiseSpan = noise.AsWritableSpan();

        // Box-Muller transform
        var values = new double[noiseSpan.Length];
        for (int i = 0; i < values.Length; i += 2)
        {
            var u1 = rng.NextDouble();
            var u2 = rng.NextDouble();

            while (u1 <= double.Epsilon)
                u1 = rng.NextDouble();

            var mag = Math.Sqrt(-2.0 * Math.Log(u1));
            var z0 = mag * Math.Cos(2.0 * Math.PI * u2);
            var z1 = mag * Math.Sin(2.0 * Math.PI * u2);

            values[i] = z0;
            if (i + 1 < values.Length)
                values[i + 1] = z1;
        }

        ConversionsHelper.FromDoubles<T>(values, noiseSpan);

        return noise;
    }

    /// <summary>
    /// Resizes a mask tensor to match latent dimensions.
    /// </summary>
    /// <param name="mask">The original mask [batch, 1, height, width].</param>
    /// <param name="latentShape">The target latent shape.</param>
    /// <returns>The resized mask matching latent dimensions.</returns>
    protected virtual Tensor<T> ResizeMaskToLatent(Tensor<T> mask, int[] latentShape)
    {
        // Simple nearest-neighbor downsampling: latent (h, w) reads mask (floor(h * H / h_l), floor(w * W / w_l)),
        // clamped to the mask, from channel 0. One mask serves the whole batch.
        var latentHeight = latentShape[2];
        var latentWidth = latentShape[3];
        var maskShape = mask._shape;
        var inputHeight = maskShape[2];
        var inputWidth = maskShape[3];
        var scaleH = (double)inputHeight / latentHeight;
        var scaleW = (double)inputWidth / latentWidth;

        var rows = new int[latentHeight];
        for (int h = 0; h < latentHeight; h++)
            rows[h] = Math.Min((int)(h * scaleH), inputHeight - 1);
        var cols = new int[latentWidth];
        for (int w = 0; w < latentWidth; w++)
            cols[w] = Math.Min((int)(w * scaleW), inputWidth - 1);

        var masks = maskShape[0] == 1 ? mask : Engine.TensorNarrow(mask, 0, 0, latentShape[0]);
        var source = Engine.TensorNarrow(masks, 1, 0, 1);
        var picked = Engine.TensorIndexSelect(source, new Tensor<int>(new[] { latentHeight }, new Vector<int>(rows)), 2);
        return Engine.TensorIndexSelect(picked, new Tensor<int>(new[] { latentWidth }, new Vector<int>(cols)), 3);
    }

    /// <summary>
    /// Puts the original latents back outside the mask after a denoising step, as diffusers' inpainting pipelines do for
    /// a denoiser that does not read the mask.
    /// </summary>
    /// <param name="generated">The latents after the step.</param>
    /// <param name="original">The clean latents of the original image.</param>
    /// <param name="noise">The noise the run started from; every step noises the original with it.</param>
    /// <param name="mask">The mask (1 = inpaint, 0 = keep original), one for the batch or one per image.</param>
    /// <param name="nextTimestep">
    /// The timestep the next step starts from, whose noise level the original gets, or null after the last step, where
    /// the original stays clean.
    /// </param>
    /// <returns>Blended latents.</returns>
    protected virtual Tensor<T> BlendLatentsWithMask(
        Tensor<T> generated, Tensor<T> original, Tensor<T> noise, Tensor<T> mask, int? nextTimestep)
    {
        var kept = nextTimestep is int next ? NoiseToTimestep(original, noise, next) : original;

        // The [B, 1, H, W] mask covers every latent channel
        var maskAll = Engine.TensorBroadcastTo(Engine.TensorNarrow(mask, 1, 0, 1), generated._shape);
        return Engine.TensorAdd(
            Engine.TensorMultiply(maskAll, generated),
            Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, maskAll), kept));
    }

    /// <summary>
    /// The index in <paramref name="timesteps"/> at which an image-to-image run that skips its first
    /// <paramref name="startStep"/> denoising steps begins: the last entry of the <paramref name="startStep"/>-th
    /// distinct timestep, so a scheduler that repeats timesteps (Heun) starts at the predictor entry of the pair,
    /// as diffusers' <c>timesteps[t_start * scheduler.order:]</c>. Returns the length when nothing is left.
    /// </summary>
    private static int ScheduleStartIndex(int[] timesteps, int startStep)
    {
        int distinct = -1;
        int index = timesteps.Length;
        for (int i = 0; i < timesteps.Length; i++)
        {
            if (i == 0 || timesteps[i] != timesteps[i - 1])
                distinct++;
            if (distinct == startStep)
                index = i;
            else if (distinct > startStep)
                break;
        }

        return index;
    }

    #endregion
}
