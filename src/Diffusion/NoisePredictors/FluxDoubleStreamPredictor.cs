using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The transformer of FLUX.1 (Black Forest Labs), which predicts the flow of an image latent.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// 19 joint blocks give text and image weights of their own and one joint attention. 38 single-stream blocks then run over text
/// and image as one sequence, with attention and feed-forward network side by side. Queries and keys are normalized and turned by
/// the row and column of their patch. The timestep, CLIP's pooled text and, in FLUX.1 [dev], the guidance scale steer every
/// block. <see cref="FluxTransformerOptions"/> sets every size.
/// </para>
/// <para>
/// The text states and the pooled text come from <see cref="Conditioning.DualTextConditioner{T}"/>, or from the caller through
/// <see cref="PredictNoise(Tensor{T}, int, Tensor{T}, Tensor{T}, double)"/>. Without conditioning both are zeros.
/// </para>
/// <para>
/// <b>For Beginners:</b> The network first lets the words and the picture talk to each other in two lanes, then merges them into
/// one. It gets a noisy picture and answers in which direction the clean one lies.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var predictor = new FluxDoubleStreamPredictor&lt;float&gt;(inputChannels: 16);
/// var noisyLatent = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 16, 32, 32 });
/// var predicted = predictor.PredictNoise(noisyLatent, timestep: 500);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Denoising)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FLUX.1", "https://blackforestlabs.ai/announcing-black-forest-labs/")]
public class FluxDoubleStreamPredictor<T> : MMDiTNoisePredictor<T>
{
    /// <summary>FLUX.1's transformer width (3072).</summary>
    internal const int PaperHiddenSize = 3072;

    /// <summary>FLUX.1's number of double-stream (joint) blocks (19).</summary>
    internal const int PaperNumJointLayers = 19;

    /// <summary>FLUX.1's number of single-stream blocks (38).</summary>
    internal const int PaperNumSingleLayers = 38;

    /// <summary>FLUX.1's attention head count (24).</summary>
    internal const int PaperNumHeads = 24;

    // Retained for a type-correct Clone().
    private readonly FluxPredictorVariant _variant;
    private readonly int _fluxInputChannels;
    private readonly int _fluxHiddenSize;
    private readonly int _fluxNumJointLayers;
    private readonly int _fluxNumSingleLayers;
    private readonly int _fluxNumHeads;
    private readonly int _fluxPatchSize;
    private readonly int _fluxContextDim;
    private readonly int? _fluxSeed;

    /// <summary>Initializes the published network of a variant.</summary>
    /// <param name="variant">Schnell reads no guidance scale; V2 reads no pooled text. Default: Dev.</param>
    /// <param name="inputChannels">The latent channels (default: 16).</param>
    /// <param name="contextDim">The width of the text states (default: 4096, T5-XXL's).</param>
    /// <param name="seed">Seed of the random numbers.</param>
    public FluxDoubleStreamPredictor(
        FluxPredictorVariant variant = FluxPredictorVariant.Dev,
        int inputChannels = 16,
        int contextDim = 4096,
        int? seed = null)
        : this(
            inputChannels, PaperHiddenSize, PaperNumJointLayers,
            PaperNumSingleLayers, PaperNumHeads,
            patchSize: 2, contextDim: contextDim, variant: variant, seed: seed)
    {
    }

    /// <summary>
    /// Initializes a variant's network at other sizes.
    /// <see cref="FluxDoubleStreamPredictor{T}(FluxTransformerOptions, ILossFunction{T}, int?)"/> sets everything else as well.
    /// </summary>
    /// <param name="inputChannels">The latent channels.</param>
    /// <param name="hiddenSize">The width of the network.</param>
    /// <param name="numJointLayers">The number of joint blocks.</param>
    /// <param name="numSingleLayers">The number of single-stream blocks.</param>
    /// <param name="numHeads">The number of attention heads.</param>
    /// <param name="patchSize">The side of a latent patch (default: 2).</param>
    /// <param name="contextDim">The width of the text states (default: 4096, T5-XXL's).</param>
    /// <param name="variant">Schnell reads no guidance scale; V2 reads no pooled text. Default: Dev.</param>
    /// <param name="seed">Seed of the random numbers.</param>
    /// <remarks>The rotary axes keep FLUX.1's proportions, 16:56:56 of a head's channels.</remarks>
    public FluxDoubleStreamPredictor(
        int inputChannels,
        int hiddenSize,
        int numJointLayers,
        int numSingleLayers,
        int numHeads,
        int patchSize = 2,
        int contextDim = 4096,
        FluxPredictorVariant variant = FluxPredictorVariant.Dev,
        int? seed = null)
        : this(
            new FluxTransformerOptions(variant) { InputChannels = inputChannels, PatchSize = patchSize, ContextDimension = contextDim }
                .With(hiddenSize, numJointLayers, numSingleLayers, numHeads),
            lossFunction: null, seed)
    {
        _variant = variant;
    }

    /// <summary>Initializes the network of <paramref name="options"/>.</summary>
    /// <param name="options">The network to build. The defaults are FLUX.1 [dev]'s.</param>
    /// <param name="lossFunction">The training loss. Null uses the mean squared error.</param>
    /// <param name="seed">Seed of the random numbers. Null uses the options' seed.</param>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="ArgumentException">The options do not describe a network.</exception>
    /// <exception cref="InvalidDataException">The published weights lack a tensor of this network, hold another shape, or hold
    /// a tensor this network has no place for.</exception>
    public FluxDoubleStreamPredictor(FluxTransformerOptions options, ILossFunction<T>? lossFunction = null, int? seed = null)
        : base((options ?? throw new ArgumentNullException(nameof(options))).Network(), options.Design(), lossFunction, seed)
    {
        _variant = options.UseGuidanceEmbedding ? FluxPredictorVariant.Dev : FluxPredictorVariant.Schnell;
        _fluxInputChannels = options.InputChannels;
        _fluxHiddenSize = options.NumHeads * options.HeadDimension;
        _fluxNumJointLayers = options.NumJointLayers;
        _fluxNumSingleLayers = options.NumSingleLayers;
        _fluxNumHeads = options.NumHeads;
        _fluxPatchSize = options.PatchSize;
        _fluxContextDim = options.ContextDimension;
        _fluxSeed = seed ?? options.Seed;
    }

    /// <summary>Predicts the noise from text states, the pooled text that belongs to them and a guidance scale.</summary>
    /// <param name="noisySample">The noisy latent, <c>[batch, channels, height, width]</c>.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">The text states, <c>[batch, tokens, ContextDimension]</c>.</param>
    /// <param name="pooledText">The pooled text, <c>[batch, PooledTextDimension]</c>.</param>
    /// <param name="guidanceScale">The scale the network embeds in place of <see cref="FluxTransformerOptions.GuidanceScale"/>.</param>
    /// <returns>The prediction, shaped like the latent.</returns>
    /// <exception cref="InvalidOperationException">The network reads no guidance scale.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="guidanceScale"/> is not a finite number.</exception>
    public Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T> conditioning, Tensor<T> pooledText, double guidanceScale)
    {
        if (double.IsNaN(guidanceScale) || double.IsInfinity(guidanceScale))
            throw new ArgumentOutOfRangeException(nameof(guidanceScale), guidanceScale, "The guidance scale must be finite.");
        using var guidance = BeginGuidance(guidanceScale) ?? throw new InvalidOperationException(
            "This network reads no guidance scale (FluxTransformerOptions.UseGuidanceEmbedding is false).");
        return PredictNoise(noisySample, timestep, conditioning, pooledText);
    }
}
