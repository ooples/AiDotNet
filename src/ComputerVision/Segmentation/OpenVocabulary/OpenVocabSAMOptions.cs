using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.OpenVocabulary;

/// <summary>
/// Configuration options for Open-Vocabulary SAM interactive recognition.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the OpenVocabSAM model. Default values follow the original paper settings.</para>
/// </remarks>
public class OpenVocabSAMOptions : TextQueriedSegmentationOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public OpenVocabSAMOptions()
    {
        NumClasses = 1;
        DropRate = 0;
        // OVSAMHead's logit scale: exp of the float32 buffer 4.6052 (about 100.003), as cosine × exp(logit_scale).
        Temperature = Math.Exp(-(double)4.6052f);
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OpenVocabSAMOptions(OpenVocabSAMOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        CopyTextQuerySettings(other);

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ChannelDimensions = (int[])other.ChannelDimensions.Clone();
        StageDepths = (int[])other.StageDepths.Clone();
        NeckEmbeddingDimension = other.NeckEmbeddingDimension;
        DecoderDimension = other.DecoderDimension;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
    }

    /// <summary>
    /// Gets or sets the four CLIP RN50x16 feature-stage channel dimensions.
    /// </summary>
    public int[] ChannelDimensions { get; set; } = [384, 768, 1536, 3072];

    /// <summary>
    /// Gets or sets the four CLIP RN50x16 residual-stage depths.
    /// </summary>
    public int[] StageDepths { get; set; } = [6, 8, 18, 8];

    /// <summary>
    /// Gets or sets the SAM2CLIP transformer-neck embedding dimension.
    /// </summary>
    public int NeckEmbeddingDimension { get; set; } = 1280;

    /// <summary>
    /// Gets or sets the CLIP2SAM FPN and mask-decoder channel dimension.
    /// </summary>
    public int DecoderDimension { get; set; } = 256;

    /// <summary>Gets or sets the AdamW learning rate.</summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the AdamW weight decay.</summary>
    public double WeightDecay { get; set; } = 1e-4;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1).
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        ValidateTextQuerySettings();
    }
}
