using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the SimCSE model.
/// </summary>
[PaperDefault(nameof(Temperature), 0.05, Source = "Gao et al. 2021, Appendix D: temperature 0.05")]
[PaperDefault(nameof(DropoutRate), 0.1, Source = "Gao et al. 2021, Sec. 3 and Table 3: dropout p = 0.1")]
[PaperDefault(nameof(EmbeddingPoolingStrategy), EmbeddingPoolingStrategy.ClsToken, Source = "Gao et al. 2021, Sec. 6.3: the [CLS] representation")]
public class SimCSEOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public SimCSEOptions()
    {
        VocabSize = 30522;
        EmbeddingDimension = 768;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        MaxGradNorm = 1.0;
        TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive;
        MaxSequenceLength = 32;
        DropoutRate = 0.1;
        EmbeddingPoolingStrategy = EmbeddingPoolingStrategy.ClsToken;
        Type = SimCSEType.Unsupervised;
        Temperature = 0.05;
    }

    /// <summary>
    /// Gets or sets the type.
    /// </summary>
    public SimCSEType Type { get; set; }

    /// <summary>
    /// Gets or sets the logit added to each text's own hard negative (0 by default; Gao et al. 2021, Sec. 4.3 write its
    /// exponential as alpha).
    /// </summary>
    public double HardNegativeWeight { get; set; }

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        if (double.IsNaN(HardNegativeWeight) || double.IsInfinity(HardNegativeWeight))
            throw new ArgumentException($"HardNegativeWeight must be a finite number; got {HardNegativeWeight}.");
        if (Type == SimCSEType.Unsupervised && DropoutRate == 0)
            throw new ArgumentException("Unsupervised SimCSE learns from the difference two dropout masks make; DropoutRate must be above 0.");
    }
}
