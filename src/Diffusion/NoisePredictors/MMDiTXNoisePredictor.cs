using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The multimodal diffusion transformer of Stable Diffusion 3.5 (MMDiT-X).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <see cref="MMDiTNoisePredictor{T}"/> with normalized queries and keys. Medium is 1536 wide with 24 blocks and 24 heads, has
/// a second, image-only attention in its first 13 blocks and positions for images of up to 384 patches a side. Large and Large
/// Turbo are 2432 wide with 38 blocks and 38 heads. The sizes are those of the published transformer configurations.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the network inside Stable Diffusion 3.5. Pick the size with the variant.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Denoising)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", "https://arxiv.org/abs/2403.03206")]
public class MMDiTXNoisePredictor<T> : MMDiTNoisePredictor<T>
{
    // Retained for a type-correct Clone().
    private readonly MMDiTXVariant _variant;
    private readonly int _mmxInputChannels;
    private readonly int _mmxPatchSize;
    private readonly int _mmxContextDim;
    private readonly int? _mmxSeed;
    // Keep constructor inputs under the generator's parameter-name convention. These values are
    // semantically different from the resolved base dimensions: zero means "use the variant
    // default", while a positive value is an explicit override that must survive configuration
    // reconstruction. Hiding them behind an unrelated `mmx` prefix made the clone plan emit the
    // declared defaults and silently rebuild a tiny injected predictor at foundation scale.
    private readonly int _hiddenSizeOverride;
    private readonly int _numLayersOverride;
    private readonly int _numHeadsOverride;

    /// <summary>
    /// Builds the published network of <paramref name="variant"/>, or one of its design at other sizes.
    /// </summary>
    /// <param name="variant">SD3.5 size variant (default: Medium).</param>
    /// <param name="inputChannels">Latent channels (default: 16).</param>
    /// <param name="patchSize">Patch size (default: 2).</param>
    /// <param name="contextDim">Text-conditioning dimension (default: 4096).</param>
    /// <param name="seed">Optional random seed.</param>
    /// <param name="hiddenSizeOverride">Override the variant hidden size (0 = use variant).</param>
    /// <param name="numLayersOverride">Override the variant joint-block count (0 = use variant).</param>
    /// <param name="numHeadsOverride">Override the variant head count (0 = use variant).</param>
    public MMDiTXNoisePredictor(
        MMDiTXVariant variant = MMDiTXVariant.Medium,
        int inputChannels = 16,
        int patchSize = 2,
        int contextDim = 4096,
        int? seed = null,
        int hiddenSizeOverride = 0,
        int numLayersOverride = 0,
        int numHeadsOverride = 0)
        : this(
            new MMDiTOptions(variant, Override(hiddenSizeOverride), Override(numLayersOverride), Override(numHeadsOverride))
            {
                InputChannels = inputChannels,
                PatchSize = patchSize,
                ContextDimension = contextDim,
                SampleSize = 64 * patchSize,
            },
            seed: seed)
    {
        _variant = variant;
        _mmxInputChannels = inputChannels;
        _mmxPatchSize = patchSize;
        _mmxContextDim = contextDim;
        _mmxSeed = seed;
        _hiddenSizeOverride = hiddenSizeOverride;
        _numLayersOverride = numLayersOverride;
        _numHeadsOverride = numHeadsOverride;
    }

    /// <summary>
    /// Builds the network <paramref name="options"/> describe, with random weights or the published ones they name.
    /// </summary>
    /// <param name="options">The network; copied, so later changes have no effect.</param>
    /// <param name="lossFunction">The training loss. Null uses the mean squared error.</param>
    /// <param name="seed">Seed of the random numbers. Null uses the options' seed.</param>
    /// <exception cref="ArgumentException">The options do not describe a network.</exception>
    public MMDiTXNoisePredictor(MMDiTOptions options, ILossFunction<T>? lossFunction = null, int? seed = null)
        : base(options, lossFunction, seed)
    {
    }

    // 0 keeps the variant's value.
    private static int? Override(int value) => value > 0 ? value : null;
}
