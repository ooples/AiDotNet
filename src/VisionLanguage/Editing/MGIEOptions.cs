using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// Configuration options for MGIE: MLLM-guided image editing with LLaVA-based instruction understanding.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the MGIE model. Default values follow the original paper settings.</para>
/// <para>
/// The settings of the diffusion process itself, such as the noise schedule, come from
/// <see cref="DiffusionModelOptions{T}"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class MGIEOptions<T> : DiffusionModelOptions<T>
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MGIEOptions()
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
    public MGIEOptions(MGIEOptions<T> other)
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
        EnableExpressiveInstructions = other.EnableExpressiveInstructions;
        VisionPatchSize = other.VisionPatchSize;
        EditHiddenDim = other.EditHiddenDim;
        EditNumHeads = other.EditNumHeads;
        EditTokenCount = other.EditTokenCount;
        EditQueryCount = other.EditQueryCount;
        ImageGuidanceScale = other.ImageGuidanceScale;
        ConditionDropoutProbability = other.ConditionDropoutProbability;
        InstructionLossWeight = other.InstructionLossWeight;
        EditLossWeight = other.EditLossWeight;
        TrainableLanguageModelScope = other.TrainableLanguageModelScope;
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

    /// <summary>
    /// Gets or sets the number of layers of the edit head, which turns language features into editing guidance. The
    /// paper uses 4 (arXiv 2309.17102, Sec. 3).
    /// </summary>
    public int EditHeadLayers { get; set; } = 4;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumHeads { get; set; } = 32;

    /// <summary>Gets or sets the number of tokens the instruction vocabulary holds.</summary>
    public int VocabSize { get; set; } = 32000;

    /// <summary>Gets or sets the longest token sequence the model reads.</summary>
    public int MaxSequenceLength { get; set; } = 2048;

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

    /// <summary>
    /// Gets or sets whether string editing requests first generate an expressive continuation
    /// with the native MLLM. Training/token-ID APIs consume the explicit caller-supplied tokens.
    /// Generation needs trained weights to produce meaningful language; construction does not load them.
    /// </summary>
    public bool EnableExpressiveInstructions { get; set; } = true;

    /// <summary>Vision encoder patch size; independent of the diffusion output resolution.</summary>
    public int VisionPatchSize { get; set; } = 14;

    /// <summary>Hidden width of the edit mapper, 512 in the released MGIE implementation.</summary>
    public int EditHiddenDim { get; set; } = 512;

    /// <summary>Attention heads in the mapper, independent of the language model's heads.</summary>
    public int EditNumHeads { get; set; } = 4;

    /// <summary>Learned edit tokens appended to the joint image/instruction stream.</summary>
    public int EditTokenCount { get; set; } = 8;

    /// <summary>Learned output queries, 77 in the released MGIE implementation.</summary>
    public int EditQueryCount { get; set; } = 77;

    /// <summary>Image-only classifier-free guidance scale; the text scale is GuidanceScale.</summary>
    public double ImageGuidanceScale { get; set; } = 1.5;

    /// <summary>
    /// Probability of dropping a training example's conditioning, for classifier-free guidance.
    /// </summary>
    /// <remarks>
    /// <para>Following InstructPix2Pix, MGIE removes the source image, the instruction guidance, or both for 5% of
    /// the training data (Fu et al. 2024, Sec. 3.3), so the denoiser also learns the image-only and unconditional
    /// branches that guided sampling combines.</para>
    /// <para><b>For Beginners:</b> occasionally hiding the hints teaches the model what an edit looks like without
    /// them, which is what lets guidance strengthen the edit at generation time.</para>
    /// </remarks>
    public double ConditionDropoutProbability { get; set; } = 0.05;

    /// <summary>Weight of the instruction (language-model) loss in the total objective.</summary>
    /// <remarks>
    /// <para>MGIE optimizes L_all = L_ins + 0.5 L_edit (Fu et al. 2024, Eq. 5), so this defaults to 1.</para>
    /// <para><b>For Beginners:</b> how strongly the language model is taught to write the expressive instruction.</para>
    /// </remarks>
    public double InstructionLossWeight { get; set; } = 1.0;

    /// <summary>Weight of the edit (diffusion noise-prediction) loss in the total objective.</summary>
    /// <remarks>
    /// <para>MGIE optimizes L_all = L_ins + 0.5 L_edit (Fu et al. 2024, Eq. 5), so this defaults to 0.5.</para>
    /// <para><b>For Beginners:</b> how strongly the image-editing part is taught to reproduce the target edit.</para>
    /// </remarks>
    public double EditLossWeight { get; set; } = 0.5;

    /// <summary>Which parts of the instruction language model training updates.</summary>
    /// <remarks>
    /// <para>MGIE keeps the MLLM frozen except its word embeddings and LM head (Fu et al. 2024, Sec. 4), which is the
    /// default.</para>
    /// <para>Set the scope before constructing the model. Changing it later would invalidate the
    /// optimizer's parameter set, so TrainEdit rejects a change before performing any update.</para>
    /// <para><b>For Beginners:</b> the large language model mostly stays as it is; only the pieces that read and
    /// write tokens learn during editing training.</para>
    /// </remarks>
    public AiDotNet.Enums.LanguageModelTrainableScope TrainableLanguageModelScope { get; set; } =
        AiDotNet.Enums.LanguageModelTrainableScope.WordEmbeddingsAndHead;
}
