using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>The SAM 2 sizes Medical SAM 2 releases configurations for.</summary>
public enum MedicalSAM2ModelSize
{
    /// <summary>SAM 2 Hiera-T.</summary>
    Tiny,

    /// <summary>SAM 2 Hiera-S, the official training scripts' choice.</summary>
    Small,
}

/// <summary>How <see cref="MedicalSAM2{T}"/> is trained.</summary>
/// <remarks><b>For Beginners:</b> The paper and the authors' published code train the model differently. Keep
/// <see cref="Paper"/> unless you want to reproduce the published code.</remarks>
public enum MedicalSAM2TrainingRecipe
{
    /// <summary>The paper's training, which is SAM 2's: focal, dice, IoU and occlusion losses, simulated clicks, and AdamW
    /// with a warmup, a cosine decay, weight decay and clipping.</summary>
    Paper = 0,

    /// <summary>The training code the authors published: cross-entropy with the structure's pixels weighted, and plain Adam
    /// at a fixed rate, without weight decay or clipping.</summary>
    /// <remarks>
    /// <para>
    /// It also changes how image sets are segmented, because the authors validate as they train: pixels stay in 0..1 instead
    /// of being normalized with ImageNet's mean and deviation, each image attends to memories drawn from the bank, and an
    /// image without a prompt gets no padding point. Volumes are normalized with both recipes.
    /// </para>
    /// <para>
    /// One difference from the published scripts is deliberate. For image sets they pass a click as (row, column), while
    /// SAM 2's prompt encoder reads (x, y), so their click lands mirrored across the image's diagonal. Here a click is
    /// (x, y) and lands where it is placed. Results differ from the scripts for every click off the diagonal.
    /// </para>
    /// </remarks>
    OfficialCode = 1,
}

/// <summary>
/// Configuration options for <see cref="MedicalSAM2{T}"/>, Medical SAM 2 (Zhu et al. 2024): SAM 2 with a self-sorting memory
/// bank for sets of medical images, and SAM 2's tracking for volumes.
/// </summary>
/// <remarks>
/// <para>
/// The paper fixes the 256-pixel input, the bank's update (keep the K most mutually dissimilar confident memories) and its
/// resampling (draws in proportion to similarity), AdamW with a linear warmup into cosine decay, and SAM 2's prompt
/// simulation. Where it is silent the defaults follow SAM 2's recipe (Ravi et al. 2024, Table 12b), which it builds on, and
/// the official code (the Hiera-S model, a 16-memory bank). The code's own bank rule and resampling are available as
/// <see cref="MemoryBankRule"/> and <see cref="MemoryResampling"/>, and its training as <see cref="TrainingRecipe"/>.
/// </para>
/// <para><b>For Beginners:</b> Leave these at their defaults, which follow the paper; set <see cref="ConfidenceThreshold"/>
/// only if you want low-quality predictions kept out of the bank. To reproduce the official code's behaviour instead,
/// set <see cref="TrainingRecipe"/>, <see cref="MemoryBankRule"/> and <see cref="MemoryResampling"/> to the code's choices
/// and <see cref="ImageSize"/> to its 1024.</para>
/// </remarks>
public class MedicalSAM2Options : SegmentationModelOptions, ISam2Settings
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MedicalSAM2Options()
    {
        NumClasses = 1;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MedicalSAM2Options(MedicalSAM2Options other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));
        foreach (var property in typeof(MedicalSAM2Options).GetProperties())
            if (property.CanRead && property.CanWrite) property.SetValue(this, property.GetValue(other));
    }

    /// <summary>The SAM 2 size (default: Small, as the official training scripts use).</summary>
    public MedicalSAM2ModelSize ModelSize { get; set; } = MedicalSAM2ModelSize.Small;

    /// <summary>K, the memories the self-sorting bank keeps and draws per image (the official code's 16; the paper gives no
    /// value).</summary>
    public int MemoryBankCapacity { get; set; } = 16;

    /// <summary>The predicted IoU a memory needs to be considered for the bank (the paper's c_thresh, for which it gives no
    /// value; null considers every memory).</summary>
    public double? ConfidenceThreshold { get; set; }

    /// <summary>How the bank decides what to keep (default: the paper's top-K total dissimilarity).</summary>
    public MemoryBankUpdateRule MemoryBankRule { get; set; } = MemoryBankUpdateRule.TopKDissimilarity;

    /// <summary>How the bank draws an image's memories (default: the paper's normalized similarity, eq. 4).</summary>
    /// <remarks>Set <see cref="MemoryBankResampling.Softmax"/> to draw as the official code does (a softmax over the
    /// cosine similarities) instead of the paper's equation. Both are well-defined for every bank.</remarks>
    [AiDotNet.Attributes.PaperDefault(MemoryBankResampling.NormalizedSimilarity, Source = "Zhu et al. 2024, eq. 4: memory sampling normalized by similarity.")]
    public MemoryBankResampling MemoryResampling { get; set; } = MemoryBankResampling.NormalizedSimilarity;

    /// <summary>The square size images are resized to for the image encoder (null: the paper's 256). Must be a multiple of
    /// 32.</summary>
    public int? ImageSize { get; set; }

    /// <summary>The memory bank: the prompted frames and up to <c>MemoryBankSize − 1</c> recent frames (default: 7).</summary>
    public int MemoryBankSize { get; set; } = 7;

    /// <summary>The Hiera stem width (null: Tiny's and Small's 96); it doubles per stage.</summary>
    public int? HieraEmbeddingDimension { get; set; }

    /// <summary>The Hiera blocks per stage (four values; null: the size's).</summary>
    public int[]? HieraStageDepths { get; set; }

    /// <summary>The first stage's attention heads (null: Tiny's and Small's 1); they double per stage.</summary>
    public int? HieraInitialHeadCount { get; set; }

    /// <summary>The windowed-attention size per stage (four values; null: the size's).</summary>
    public int[]? HieraWindowSizes { get; set; }

    /// <summary>The blocks (0-based over all stages) with global attention (null: the size's).</summary>
    public int[]? HieraGlobalAttentionBlockIndexes { get; set; }

    /// <summary>The FPN, prompt and mask-decoder width (null: 256).</summary>
    public int? ModelDimension { get; set; }

    /// <summary>The memory width (null: 64).</summary>
    public int? MemoryDimension { get; set; }

    /// <summary>The mask decoder's attention heads (null: 8).</summary>
    public int? DecoderHeadCount { get; set; }

    /// <summary>The mask decoder's MLP width (null: 2048).</summary>
    public int? MaskDecoderMlpDimension { get; set; }

    /// <summary>The memory attention layers (null: 4).</summary>
    public int? MemoryAttentionLayerCount { get; set; }

    /// <summary>The memory attention's feed-forward width (null: 2048).</summary>
    public int? MemoryAttentionFeedForwardDimension { get; set; }

    /// <summary>The memory fuser's hidden width (null: 1024).</summary>
    public int? MemoryFuserDimension { get; set; }

    /// <summary>How the model is trained (default: as the paper describes).</summary>
    /// <remarks>
    /// <para>
    /// <see cref="MedicalSAM2TrainingRecipe.OfficialCode"/> follows the authors' scripts. An image set is one pass with an
    /// update per image, all weights trained, and a click on the first image and every fifth one after it. A volume is one
    /// update that trains only the mask decoder and the memory layers, with a box on every second slice; a volume whose
    /// prompted slices all miss the structure is skipped. Without a value for <see cref="DropPath"/> there is no stochastic
    /// depth.
    /// </para>
    /// <para>
    /// Their image-set code also segments differently, so with this recipe image sets do too: images are not normalized,
    /// each image attends to one drawn memory instead of <see cref="MemoryBankCapacity"/>, and an image without a prompt
    /// gives the decoder no prompt token. One thing is not copied: their scripts swap a click's row and column.
    /// </para>
    /// <para>The settings of the other recipe have no effect, so <see cref="Validate"/> rejects them.</para>
    /// </remarks>
    public MedicalSAM2TrainingRecipe TrainingRecipe { get; set; } = MedicalSAM2TrainingRecipe.Paper;

    /// <summary>The learning rate of image sets with <see cref="MedicalSAM2TrainingRecipe.OfficialCode"/> (null: the
    /// authors' 1e-4). Zero trains nothing.</summary>
    public double? OfficialImageLearningRate { get; set; }

    /// <summary>The mask decoder's learning rate on volumes with <see cref="MedicalSAM2TrainingRecipe.OfficialCode"/> (null:
    /// the authors' 1e-4). Zero keeps it fixed.</summary>
    public double? OfficialMaskDecoderLearningRate { get; set; }

    /// <summary>The memory layers' learning rate on volumes with <see cref="MedicalSAM2TrainingRecipe.OfficialCode"/> (null:
    /// the authors' 1e-8). Zero keeps them fixed.</summary>
    public double? OfficialMemoryLearningRate { get; set; }

    /// <summary>The weight of the structure's pixels in the cross-entropy of
    /// <see cref="MedicalSAM2TrainingRecipe.OfficialCode"/> (null: the authors' 2).</summary>
    public double? OfficialPositiveWeight { get; set; }

    /// <summary>The learning rate of everything but the image encoder (paper: 3e-4).</summary>
    public double LearningRate { get; set; } = 3e-4;

    /// <summary>The image encoder's learning rate (paper: 6e-5).</summary>
    public double ImageEncoderLearningRate { get; set; } = 6e-5;

    /// <summary>The per-block layer-wise decay of the Hiera learning rates (null: the paper's 0.8 for Tiny and Small, 0.9
    /// for Base+, 0.925 for Large).</summary>
    public double? LayerDecay { get; set; }

    /// <summary>AdamW's decoupled weight decay (paper: 0.1).</summary>
    public double WeightDecay { get; set; } = 0.1;

    /// <summary>The gradient-norm clip (paper: 0.1).</summary>
    public double MaxGradientNorm { get; set; } = 0.1;

    /// <summary>The training steps the cosine schedule spans (paper: about 150k).</summary>
    public int TrainingSteps { get; set; } = 150_000;

    /// <summary>The linear warmup steps (paper: 7.5k).</summary>
    public int WarmupSteps { get; set; } = 7_500;

    /// <summary>The largest stochastic-depth rate of the Hiera blocks (null: the paper's 0.1 for Tiny and Small, 0.2 for
    /// Base+, 0.3 for Large).</summary>
    public double? DropPath { get; set; }

    /// <summary>The focal-loss weight (paper: 20).</summary>
    public double MaskFocalWeight { get; set; } = 20.0;

    /// <summary>The dice-loss weight (paper: 1).</summary>
    public double MaskDiceWeight { get; set; } = 1.0;

    /// <summary>The ℓ1 IoU-loss weight (paper: 1).</summary>
    public double IouLossWeight { get; set; } = 1.0;

    /// <summary>The occlusion cross-entropy weight (paper: 1).</summary>
    public double OcclusionLossWeight { get; set; } = 1.0;

    /// <summary>Focal loss's γ (2, the RetinaNet value SAM uses).</summary>
    public double FocalGamma { get; set; } = 2.0;

    /// <summary>Focal loss's α (0.25, the RetinaNet value SAM uses).</summary>
    public double FocalAlpha { get; set; } = 0.25;

    /// <summary>Corrective clicks per corrected training frame (paper: 7).</summary>
    public int CorrectionPoints { get; set; } = 7;

    /// <summary>Throws if a setting is out of range. Medical SAM 2 segments one prompted structure at a time, so
    /// <c>NumClasses</c> is 1, and <c>DropRate</c> stays 0 (its regularizer would be the stochastic depth
    /// <see cref="DropPath"/>).</summary>
    public void Validate()
    {
        if (NumClasses != 1) throw new ArgumentException("Medical SAM 2 segments one prompted structure at a time: NumClasses must be 1.", nameof(NumClasses));
        if (DropRate != 0) throw new ArgumentException("Medical SAM 2 regularizes with stochastic depth: set DropPath, not DropRate.", nameof(DropRate));
        if (MemoryBankCapacity < 1) throw new ArgumentOutOfRangeException(nameof(MemoryBankCapacity));
        if (ConfidenceThreshold is { } c && (double.IsNaN(c) || c < 0 || c > 1)) throw new ArgumentOutOfRangeException(nameof(ConfidenceThreshold));
        Sam2SettingsValidation.Validate(this);
        ValidateTrainingRecipe();
        ValidateIgnoreIndex();
    }

    private void ValidateTrainingRecipe()
    {
        foreach (var (value, name) in new[]
        {
            (OfficialImageLearningRate, nameof(OfficialImageLearningRate)), (OfficialMaskDecoderLearningRate, nameof(OfficialMaskDecoderLearningRate)),
            (OfficialMemoryLearningRate, nameof(OfficialMemoryLearningRate)), (OfficialPositiveWeight, nameof(OfficialPositiveWeight)),
        })
        {
            if (value is not { } given) continue;
            if (TrainingRecipe != MedicalSAM2TrainingRecipe.OfficialCode)
                throw new ArgumentException($"{name} belongs to the official code's training: set TrainingRecipe to OfficialCode.", name);
            if (double.IsNaN(given) || double.IsInfinity(given) || given < 0 || (given == 0 && name == nameof(OfficialPositiveWeight)))
                throw new ArgumentOutOfRangeException(name);
        }

        if (TrainingRecipe == MedicalSAM2TrainingRecipe.Paper) return;
        if (TrainingRecipe != MedicalSAM2TrainingRecipe.OfficialCode) throw new ArgumentOutOfRangeException(nameof(TrainingRecipe));
        var paper = new MedicalSAM2Options();
        foreach (var (changed, name) in new[]
        {
            (LearningRate != paper.LearningRate, nameof(LearningRate)), (ImageEncoderLearningRate != paper.ImageEncoderLearningRate, nameof(ImageEncoderLearningRate)),
            (LayerDecay != paper.LayerDecay, nameof(LayerDecay)), (WeightDecay != paper.WeightDecay, nameof(WeightDecay)),
            (MaxGradientNorm != paper.MaxGradientNorm, nameof(MaxGradientNorm)), (TrainingSteps != paper.TrainingSteps, nameof(TrainingSteps)),
            (WarmupSteps != paper.WarmupSteps, nameof(WarmupSteps)), (MaskFocalWeight != paper.MaskFocalWeight, nameof(MaskFocalWeight)),
            (MaskDiceWeight != paper.MaskDiceWeight, nameof(MaskDiceWeight)), (IouLossWeight != paper.IouLossWeight, nameof(IouLossWeight)),
            (OcclusionLossWeight != paper.OcclusionLossWeight, nameof(OcclusionLossWeight)), (FocalGamma != paper.FocalGamma, nameof(FocalGamma)),
            (FocalAlpha != paper.FocalAlpha, nameof(FocalAlpha)), (CorrectionPoints != paper.CorrectionPoints, nameof(CorrectionPoints)),
        })
            if (changed) throw new ArgumentException($"{name} belongs to the paper's training and has no effect with TrainingRecipe = OfficialCode.", name);
    }
}
