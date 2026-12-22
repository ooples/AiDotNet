using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// Configuration options for SmartEdit: enhanced instruction understanding for complex image editing.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SmartEdit model. Default values follow the original paper settings.</para>
/// <para>
/// The settings of the diffusion process itself, such as the noise schedule, come from
/// <see cref="DiffusionModelOptions{T}"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class SmartEditOptions<T> : DiffusionModelOptions<T>
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SmartEditOptions()
    {
        LearningRate = 1e-4;
        TrainTimesteps = 1000;
        BetaStart = 0.00085;
        BetaEnd = 0.012;
        BetaSchedule = BetaSchedule.ScaledLinear;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SmartEditOptions(SmartEditOptions<T> other)
        : base(other)
    {
        ImageSize = other.ImageSize;
        VisionDim = other.VisionDim;
        DecoderDim = other.DecoderDim;
        NumVisionLayers = other.NumVisionLayers;
        NumDecoderLayers = other.NumDecoderLayers;
        EditHeadLayers = other.EditHeadLayers;
        NumHeads = other.NumHeads;
        VocabSize = other.VocabSize;
        MaxSequenceLength = other.MaxSequenceLength;
        MaxGenerationLength = other.MaxGenerationLength;
        DropoutRate = other.DropoutRate;
        ImageMean = (double[])other.ImageMean.Clone();
        ImageStd = (double[])other.ImageStd.Clone();
        OutputImageSize = other.OutputImageSize;
        NumDiffusionSteps = other.NumDiffusionSteps;
        GuidanceScale = other.GuidanceScale;
        WeightDecay = other.WeightDecay;
        EnableComplexReasoning = other.EnableComplexReasoning;
        UNetBaseChannels = other.UNetBaseChannels;
        UNetChannelMultipliers = (int[])other.UNetChannelMultipliers.Clone();
        UNetNumResBlocks = other.UNetNumResBlocks;
        UNetAttentionResolutions = (int[])other.UNetAttentionResolutions.Clone();
        CrossAttentionDim = other.CrossAttentionDim;
        VaeBaseChannels = other.VaeBaseChannels;
        VaeChannelMultipliers = (int[])other.VaeChannelMultipliers.Clone();
        VaeNumResBlocksPerLevel = other.VaeNumResBlocksPerLevel;
    }

    /// <summary>Gets or sets the edge length of the input image the model reports or reads, in pixels.</summary>
    public int ImageSize { get; set; } = 512;

    /// <summary>Gets or sets the width of the vision encoder. The default is CLIP ViT-L/14.</summary>
    public int VisionDim { get; set; } = 1024;

    /// <summary>Gets or sets the width of the language model. The default is LLaMA-7B.</summary>
    public int DecoderDim { get; set; } = 4096;

    /// <summary>Gets or sets the number of vision encoder layers. The default is CLIP ViT-L/14.</summary>
    public int NumVisionLayers { get; set; } = 24;

    /// <summary>Gets or sets the number of language model layers. The default is LLaMA-7B.</summary>
    public int NumDecoderLayers { get; set; } = 32;

    /// <summary>Gets or sets the number of transformer layers between the instruction and the diffusion model.</summary>
    public int EditHeadLayers { get; set; } = 4;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the number of tokens the instruction vocabulary holds.</summary>
    public int VocabSize { get; set; } = 32000;

    /// <summary>Gets or sets the longest token sequence the model reads.</summary>
    public int MaxSequenceLength { get; set; } = 512;

    /// <summary>Gets or sets the most tokens the language model writes for one instruction.</summary>
    public int MaxGenerationLength { get; set; } = 128;

    /// <summary>Gets or sets the dropout rate of the instruction layers during training.</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the mean of each colour channel that the vision encoder subtracts. The default is CLIP's.</summary>
    public double[] ImageMean { get; set; } = [0.48145466, 0.4578275, 0.40821073];

    /// <summary>
    /// Gets or sets the deviation of each colour channel that the vision encoder divides by. The default is CLIP's.
    /// </summary>
    public double[] ImageStd { get; set; } = [0.26862954, 0.26130258, 0.27577711];

    /// <summary>Gets or sets the edge length of the edited image, in pixels.</summary>
    public int OutputImageSize { get; set; } = 512;

    /// <summary>Gets or sets the number of denoising steps of an edit.</summary>
    public int NumDiffusionSteps { get; set; } = 50;

    /// <summary>Gets or sets how strongly the instruction steers the edit (classifier-free guidance).</summary>
    public double GuidanceScale { get; set; } = 7.5;

    /// <summary>
    /// Gets or sets the weight decay of the default optimizer, AdamW. An OptimizerFactory brings its own setting.
    /// </summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets whether to enable complex reasoning for editing instructions.</summary>
    public bool EnableComplexReasoning { get; set; } = true;

    /// <summary>
    /// Gets or sets the base channel width of the denoising U-Net. Defaults to Stable Diffusion's
    /// 320, which SmartEdit inherits from InstructPix2Pix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the single number that decides how big the image
    /// generator inside SmartEdit is. The paper's value builds the full Stable Diffusion U-Net -
    /// roughly 860 million weights - which is what you want for real editing but far more than a
    /// smoke test or an experiment on a laptop can hold. Lower it (32 or 64) to get the same
    /// architecture at a size that fits in memory.</para>
    /// </remarks>
    public int UNetBaseChannels { get; set; } = 320;

    /// <summary>
    /// Gets or sets the per-level channel multipliers of the denoising U-Net. Defaults to Stable
    /// Diffusion's four-level <c>{1, 2, 4, 4}</c>.
    /// </summary>
    /// <remarks>
    /// <para>The array length is the number of resolution levels, so each entry both widens the
    /// network and halves the spatial size once more. A latent smaller than
    /// <c>2^(length - 1)</c> collapses to a single pixel before the last level.</para>
    /// </remarks>
    public int[] UNetChannelMultipliers { get; set; } = new[] { 1, 2, 4, 4 };

    /// <summary>
    /// Gets or sets the number of residual blocks per U-Net level. Defaults to Stable Diffusion's 2.
    /// </summary>
    public int UNetNumResBlocks { get; set; } = 2;

    /// <summary>
    /// Gets or sets the spatial resolutions at which the U-Net applies self-attention. Defaults to
    /// Stable Diffusion's <c>{4, 2, 1}</c>.
    /// </summary>
    public int[] UNetAttentionResolutions { get; set; } = new[] { 4, 2, 1 };

    /// <summary>
    /// Gets or sets the cross-attention width shared by the U-Net's conditioning projections and
    /// the bidirectional interaction module. Defaults to Stable Diffusion's 768.
    /// </summary>
    /// <remarks>
    /// <para>This value must stay divisible by <c>NumHeads</c>, because the interaction module
    /// splits it across attention heads.</para>
    /// </remarks>
    public int CrossAttentionDim { get; set; } = 768;

    /// <summary>
    /// Gets or sets the base channel width of the VAE. Defaults to Stable Diffusion's 128.
    /// </summary>
    public int VaeBaseChannels { get; set; } = 128;

    /// <summary>
    /// Gets or sets the per-level channel multipliers of the VAE. Defaults to Stable Diffusion's
    /// <c>{1, 2, 4, 4}</c>.
    /// </summary>
    public int[] VaeChannelMultipliers { get; set; } = new[] { 1, 2, 4, 4 };

    /// <summary>
    /// Gets or sets the number of residual blocks per VAE level. Defaults to Stable Diffusion's 2.
    /// </summary>
    public int VaeNumResBlocksPerLevel { get; set; } = 2;
}
