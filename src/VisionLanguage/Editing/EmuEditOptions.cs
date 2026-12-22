using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// Configuration options for Emu Edit: precise image editing via recognition and generation tasks.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the EmuEdit model. Default values follow the original paper settings.</para>
/// <para>
/// The settings of the diffusion process itself, such as the noise schedule, come from
/// <see cref="DiffusionModelOptions{T}"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class EmuEditOptions<T> : DiffusionModelOptions<T>
{
    /// <summary>Initializes a new instance with default values.</summary>
    public EmuEditOptions()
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
    public EmuEditOptions(EmuEditOptions<T> other)
        : base(other)
    {
        ImageSize = other.ImageSize;
        EditHeadLayers = other.EditHeadLayers;
        NumHeads = other.NumHeads;
        VocabSize = other.VocabSize;
        MaxSequenceLength = other.MaxSequenceLength;
        DropoutRate = other.DropoutRate;
        OutputImageSize = other.OutputImageSize;
        NumDiffusionSteps = other.NumDiffusionSteps;
        GuidanceScale = other.GuidanceScale;
        WeightDecay = other.WeightDecay;
        EnablePreciseEditing = other.EnablePreciseEditing;
        UNetBaseChannels = other.UNetBaseChannels;
        UNetChannelMultipliers = (int[])other.UNetChannelMultipliers.Clone();
        UNetNumResBlocks = other.UNetNumResBlocks;
        UNetAttentionResolutions = (int[])other.UNetAttentionResolutions.Clone();
        CrossAttentionDim = other.CrossAttentionDim;
        VaeBaseChannels = other.VaeBaseChannels;
        VaeChannelMultipliers = (int[])other.VaeChannelMultipliers.Clone();
        VaeNumResBlocksPerLevel = other.VaeNumResBlocksPerLevel;
    }

    /// <summary>
    /// Gets or sets the edge length of the input images the model reports to its callers, in pixels. Images of any
    /// size are resized to OutputImageSize.
    /// </summary>
    public int ImageSize { get; set; } = 512;

    /// <summary>Gets or sets the number of transformer layers between the instruction and the diffusion model.</summary>
    public int EditHeadLayers { get; set; } = 4;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the number of tokens the instruction vocabulary holds.</summary>
    public int VocabSize { get; set; } = 32000;

    /// <summary>Gets or sets the longest token sequence the model reads.</summary>
    public int MaxSequenceLength { get; set; } = 512;

    /// <summary>Gets or sets the dropout rate of the instruction layers during training.</summary>
    public double DropoutRate { get; set; } = 0.1;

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

    /// <summary>
    /// Gets or sets whether the model works out which of the paper's sixteen editing and recognition tasks an instruction
    /// asks for, and steers the edit with that task's learned embedding (Sec. 3.2).
    /// </summary>
    /// <remarks>False leaves the task classifier and the task embeddings out of the model.</remarks>
    public bool EnablePreciseEditing { get; set; } = true;

    /// <summary>
    /// Gets or sets the base channel width of the denoising U-Net. Defaults to the 320 of the
    /// Stable Diffusion U-Net geometry Emu Edit's denoiser follows.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the single number that decides how big the image
    /// generator inside Emu Edit is. The default builds the full-size U-Net - roughly 860 million
    /// weights - which is what you want for real editing but far more than a smoke test or an
    /// experiment on a laptop can hold. Lower it (32 or 64) to get the same architecture at a size
    /// that fits in memory.</para>
    /// </remarks>
    public int UNetBaseChannels { get; set; } = 320;

    /// <summary>
    /// Gets or sets the per-level channel multipliers of the denoising U-Net. Defaults to the
    /// four-level <c>{1, 2, 4, 4}</c>.
    /// </summary>
    /// <remarks>
    /// <para>The array length is the number of resolution levels, so each entry both widens the
    /// network and halves the spatial size once more. A latent smaller than
    /// <c>2^(length - 1)</c> collapses to a single pixel before the last level.</para>
    /// </remarks>
    public int[] UNetChannelMultipliers { get; set; } = new[] { 1, 2, 4, 4 };

    /// <summary>
    /// Gets or sets the number of residual blocks per U-Net level. Defaults to 2.
    /// </summary>
    public int UNetNumResBlocks { get; set; } = 2;

    /// <summary>
    /// Gets or sets the spatial resolutions at which the U-Net applies self-attention. Defaults to
    /// <c>{4, 2, 1}</c>.
    /// </summary>
    public int[] UNetAttentionResolutions { get; set; } = new[] { 4, 2, 1 };

    /// <summary>
    /// Gets or sets the cross-attention width shared by the U-Net's conditioning projections and
    /// the edit head. Defaults to 768.
    /// </summary>
    /// <remarks>
    /// <para>This value must stay divisible by <c>NumHeads</c>, because the edit head splits it
    /// across attention heads.</para>
    /// </remarks>
    public int CrossAttentionDim { get; set; } = 768;

    /// <summary>
    /// Gets or sets the base channel width of the VAE. Defaults to 128.
    /// </summary>
    public int VaeBaseChannels { get; set; } = 128;

    /// <summary>
    /// Gets or sets the per-level channel multipliers of the VAE. Defaults to <c>{1, 2, 4, 4}</c>.
    /// </summary>
    public int[] VaeChannelMultipliers { get; set; } = new[] { 1, 2, 4, 4 };

    /// <summary>
    /// Gets or sets the number of residual blocks per VAE level. Defaults to 2.
    /// </summary>
    public int VaeNumResBlocksPerLevel { get; set; } = 2;
}
