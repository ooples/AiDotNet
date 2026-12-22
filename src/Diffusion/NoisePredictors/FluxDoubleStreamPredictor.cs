using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// FLUX.1 double-stream transformer noise predictor (Black Forest Labs).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FLUX.1 is a 12B rectified-flow transformer with a hybrid MMDiT design:
/// <b>19 double-stream blocks</b> (separate image/text streams with joint
/// concatenated self-attention and per-stream MLPs, à la SD3 MMDiT) followed by
/// <b>38 single-stream blocks</b> (text and image concatenated into one sequence
/// through a unified path), at hidden size 3072 with 24 attention heads and
/// adaptive-LayerNorm timestep modulation throughout. It is realized on the
/// faithful <see cref="MMDiTNoisePredictor{T}"/> backbone, which natively supports
/// the joint-block + single-block split (numJointLayers + numSingleLayers). This
/// replaces the previous Dense-only placeholder that had no attention, no
/// timestep conditioning, and no dual stream.
/// </para>
/// <para>
/// <b>For Beginners:</b> FLUX first lets image and text tokens interact in two
/// separate "lanes" that still attend to each other (double-stream), then merges
/// them into one lane for deeper fusion (single-stream). Every layer is steered by
/// the diffusion timestep. This is the real architecture, not a stand-in.
/// </para>
/// <para>
/// Reference: Black Forest Labs, "FLUX.1", 2024.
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
    // FLUX.1 scale: 19 double-stream (joint) + 38 single-stream blocks,
    // hidden 3072, 24 heads (3072 / 24 = 128 per head).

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

    /// <summary>
    /// Initializes a new FLUX.1 predictor on the faithful MMDiT dual-stream
    /// backbone (19 joint + 38 single blocks, hidden 3072, 24 heads).
    /// </summary>
    /// <param name="variant">FLUX variant (Dev / Schnell). Default: Dev.</param>
    /// <param name="inputChannels">Latent channels (default: 16).</param>
    /// <param name="contextDim">Text-conditioning dimension (default: 4096, T5-XXL).</param>
    /// <param name="seed">Optional random seed.</param>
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
    /// Initializes a configurable FLUX double-stream predictor while retaining paper-scale defaults
    /// on the established constructor.
    /// </summary>
    /// <param name="inputChannels">Latent channel count.</param>
    /// <param name="hiddenSize">Transformer width.</param>
    /// <param name="numJointLayers">Number of double-stream blocks.</param>
    /// <param name="numSingleLayers">Number of single-stream blocks.</param>
    /// <param name="numHeads">Attention head count.</param>
    /// <param name="patchSize">Latent patch size (default: 2).</param>
    /// <param name="contextDim">Text-conditioning dimension (default: 4096, T5-XXL).</param>
    /// <param name="variant">FLUX variant (Dev / Schnell). Default: Dev.</param>
    /// <param name="seed">Optional random seed.</param>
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
        : base(
            new MMDiTOptions
            {
                InputChannels = inputChannels,
                NumLayers = numJointLayers,
                NumHeads = numHeads,
                HeadDimension = MMDiTOptions.HeadWidth(hiddenSize, numHeads),
                PatchSize = patchSize,
                ContextDimension = contextDim,
                PooledTextDimension = 0,
                SampleSize = 64 * patchSize,
            },
            numSingleLayers: numSingleLayers, lossFunction: null, seed: seed)
    {
        _variant = variant;
        _fluxInputChannels = inputChannels;
        _fluxHiddenSize = hiddenSize;
        _fluxNumJointLayers = numJointLayers;
        _fluxNumSingleLayers = numSingleLayers;
        _fluxNumHeads = numHeads;
        _fluxPatchSize = patchSize;
        _fluxContextDim = contextDim;
        _fluxSeed = seed;
    }

}
