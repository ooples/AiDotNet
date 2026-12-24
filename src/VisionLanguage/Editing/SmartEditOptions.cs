using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// Configuration options for SmartEdit: enhanced instruction understanding for complex image editing.
/// </summary>
/// <remarks>
/// <para>
/// The defaults are the published 7B model and the second stage of its training. The learning rate falls along a cosine
/// there; set an optimizer with a schedule to do the same, because the length of the training is not known here.
/// </para>
/// <para><b>For Beginners:</b> These options configure the SmartEdit model. The full language model needs about 28 GB of
/// memory in single precision. Smaller sizes are useful for experiments, but cannot use published weights.</para>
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
        LearningRate = 1e-5;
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
        ImageMean = other.ImageMean is { } mean ? (double[])mean.Clone()
            : throw new ArgumentException("ImageMean is required.", nameof(other.ImageMean));
        ImageStd = other.ImageStd is { } std ? (double[])std.Clone()
            : throw new ArgumentException("ImageStd is required.", nameof(other.ImageStd));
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
        ImageGuidanceScale = other.ImageGuidanceScale;
        GenerationTemperature = other.GenerationTemperature;
        ConditionDropoutProbability = other.ConditionDropoutProbability;
        LoraRank = other.LoraRank;
        LoraAlpha = other.LoraAlpha;
    }

    /// <summary>
    /// Gets or sets the edge length of the image the vision encoder reads, in pixels: a multiple of its 14-pixel patches.
    /// The default is LLaVA-1.1's 224. Images of other sizes are resized.
    /// </summary>
    [TestScaleValue(28)]
    public int ImageSize { get; set; } = 224;

    /// <summary>
    /// Gets or sets the width of the vision encoder and of the interaction module, a multiple of 16. The default is CLIP
    /// ViT-L/14's 1024.
    /// </summary>
    public int VisionDim { get; set; } = 1024;

    /// <summary>Gets or sets the width of the language model. The default is LLaMA-7B.</summary>
    public int DecoderDim { get; set; } = 4096;

    /// <summary>Gets or sets the number of vision encoder layers. The default is CLIP ViT-L/14.</summary>
    public int NumVisionLayers { get; set; } = 24;

    /// <summary>Gets or sets the number of language model layers. The default is LLaMA-7B.</summary>
    public int NumDecoderLayers { get; set; } = 32;

    /// <summary>Gets or sets the number of blocks of the bidirectional interaction module.</summary>
    [PaperDefault(2, Source = "Huang et al., arXiv:2312.06739; official model/DS_SmartEdit_model.py, init_BIM_module")]
    public int EditHeadLayers { get; set; } = 2;

    /// <summary>Gets or sets the number of attention heads of the language model. The default is LLaMA-7B.</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the number of tokens of the language model, without the 35 that SmartEdit adds.</summary>
    public int VocabSize { get; set; } = 32000;

    /// <summary>
    /// Gets or sets the longest conversation the language model reads, in tokens: its fixed wording, one token per image patch
    /// (256 at the defaults), the instruction, <see cref="MaxGenerationLength"/> tokens of answer and
    /// the image tokens. A longer one is refused.
    /// </summary>
    public int MaxSequenceLength { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the most tokens the language model writes for one instruction. If it has not written all 32 image tokens
    /// by then, the missing ones are added.
    /// </summary>
    public int MaxGenerationLength { get; set; } = 512;

    /// <summary>Gets or sets the dropout rate of the query transformer during training.</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the mean of each colour channel that the vision encoder subtracts. The default is CLIP's.</summary>
    public double[] ImageMean { get; set; } = [0.48145466, 0.4578275, 0.40821073];

    /// <summary>
    /// Gets or sets the deviation of each colour channel that the vision encoder divides by. The default is CLIP's.
    /// </summary>
    public double[] ImageStd { get; set; } = [0.26862954, 0.26130258, 0.27577711];

    /// <summary>Gets or sets the edge length of the edited image, in pixels.</summary>
    [PaperDefault(256, Source = "Huang et al., arXiv:2312.06739; official test/DS_SmartEdit_test.py, resize_resolution")]
    public int OutputImageSize { get; set; } = 256;

    /// <summary>Gets or sets the number of denoising steps of an edit.</summary>
    [PaperDefault(100, Source = "Huang et al., arXiv:2312.06739; official test/DS_SmartEdit_test.py, num_inference_steps")]
    public int NumDiffusionSteps { get; set; } = 100;

    /// <summary>Gets or sets how strongly the instruction steers the edit (classifier-free guidance).</summary>
    [PaperDefault(7.5, Source = "Huang et al., arXiv:2312.06739; official test/DS_SmartEdit_test.py, text_guidance_scale")]
    public double GuidanceScale { get; set; } = 7.5;

    /// <summary>
    /// Gets or sets the weight decay of the default optimizer, AdamW. An OptimizerFactory brings its own setting.
    /// </summary>
    [PaperDefault(0.0, Source = "Huang et al., arXiv:2312.06739; official scripts/SmartEdit_7b.sh")]
    public double WeightDecay { get; set; }

    /// <summary>
    /// Gets or sets whether the language model writes an answer in its own words before the image tokens. When it is off, the
    /// image tokens follow the instruction directly, which is faster and always gives the same result.
    /// </summary>
    public bool EnableComplexReasoning { get; set; } = true;

    /// <summary>Gets or sets how strongly the source image steers the edit.</summary>
    [PaperDefault(1.5, Source = "Huang et al., arXiv:2312.06739; official test/DS_SmartEdit_test.py, image_guidance_scale")]
    public double ImageGuidanceScale { get; set; } = 1.5;

    /// <summary>Gets or sets the sampling temperature of the answer; 0 always takes the likeliest token.</summary>
    public double GenerationTemperature { get; set; } = 0.7;

    /// <summary>
    /// Gets or sets the share of training examples without the instruction. The same share goes without the image, and the
    /// same again without both, so it is at most a third.
    /// </summary>
    [PaperDefault(0.05, Source = "Huang et al., arXiv:2312.06739; official model/DS_SmartEdit_model.py, InstructPix2Pix_dropout_prob")]
    public double ConditionDropoutProbability { get; set; } = 0.05;

    /// <summary>Gets or sets the rank of the language model's LoRA branches.</summary>
    public int LoraRank { get; set; } = 16;

    /// <summary>Gets or sets the LoRA scale; a branch counts alpha / rank.</summary>
    public double LoraAlpha { get; set; } = 27;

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
    /// <para>The query transformer has this width too, with one attention head per 64 of it.</para>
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

    /// <summary>The sizes of the language path: those set here, and the published ratios for the rest.</summary>
    /// <param name="denoiserWidth">The width of the denoiser's first features.</param>
    internal SmartEditConfiguration LanguagePath(int denoiserWidth)
    {
        const int patch = 14, headWidth = 64;
        void Positive(int value, string name)
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(name, value, "The value must be positive.");
        }
        Positive(NumVisionLayers, nameof(NumVisionLayers));
        Positive(NumDecoderLayers, nameof(NumDecoderLayers));
        Positive(EditHeadLayers, nameof(EditHeadLayers));
        Positive(NumDiffusionSteps, nameof(NumDiffusionSteps));
        Positive(CrossAttentionDim, nameof(CrossAttentionDim));
        Positive(VocabSize, nameof(VocabSize));
        Positive(OutputImageSize, nameof(OutputImageSize));
        if (ImageSize <= 0 || ImageSize % patch != 0)
            throw new ArgumentOutOfRangeException(nameof(ImageSize), ImageSize, $"The vision encoder reads patches of {patch} pixels; use a multiple of {patch}.");
        if (VisionDim <= 0 || VisionDim % 16 != 0)
            throw new ArgumentOutOfRangeException(nameof(VisionDim), VisionDim, "The interaction module needs a multiple of 16.");
        if (NumHeads <= 0 || DecoderDim <= 0 || DecoderDim % NumHeads != 0 || DecoderDim / NumHeads % 2 != 0)
            throw new ArgumentOutOfRangeException(nameof(DecoderDim), DecoderDim, $"The width must give each of the {NumHeads} heads an even number of values.");
        if (MaxGenerationLength < 0)
            throw new ArgumentOutOfRangeException(nameof(MaxGenerationLength), MaxGenerationLength, "The value cannot be negative.");
        if (!(ConditionDropoutProbability >= 0 && ConditionDropoutProbability <= 1.0 / 3.0))
            throw new ArgumentOutOfRangeException(nameof(ConditionDropoutProbability), ConditionDropoutProbability,
                "Each of the three conditioning drop cases needs a probability between zero and one third.");
        if (!(DropoutRate >= 0 && DropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(DropoutRate), DropoutRate, "The rate must be at least 0 and below 1.");
        static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
        if (ImageMean is not { Length: 3 } || ImageMean.Any(value => !Finite(value)))
            throw new ArgumentException("Give one finite mean per colour channel.", nameof(ImageMean));
        if (ImageStd is not { Length: 3 } || ImageStd.Any(value => !Finite(value) || value <= 0))
            throw new ArgumentException("Give one finite positive deviation per colour channel.", nameof(ImageStd));
        static int Heads(int width)
        {
            int heads = Math.Max(1, width / headWidth);
            while (width % heads != 0) heads--;
            return heads;
        }
        return new SmartEditConfiguration
        {
            Clip = new NeuralNetworks.ClipVisionConfiguration
            {
                ImageSize = ImageSize, PatchSize = patch, Hidden = VisionDim, Layers = NumVisionLayers, Heads = Heads(VisionDim),
                Intermediate = 4 * VisionDim,
            },
            Llm = new NeuralNetworks.LlamaConfiguration
            {
                VocabSize = 0, Hidden = DecoderDim, Layers = NumDecoderLayers, Heads = NumHeads, KeyValueHeads = NumHeads,
                // LLaMA's rule: two thirds of four widths, rounded up to a multiple of 256 (11008 at 4096).
                Intermediate = 256 * (((8 * DecoderDim / 3) + 255) / 256),
                RmsEpsilon = 1e-6, LoraRank = LoraRank, LoraAlpha = LoraAlpha, LoraDropout = 0.05, DeferAllocation = true,
            },
            Vocabulary = VocabSize, QueryWidth = CrossAttentionDim, QueryHeads = Heads(CrossAttentionDim), QueryDropout = DropoutRate,
            InteractionLayers = EditHeadLayers, DenoiserWidth = denoiserWidth,
        };
    }
}
