using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the BGE (BAAI General Embedding) model.
/// </summary>
[PaperDefault(nameof(EmbeddingDimension), 768, Source = "Xiao et al. 2024, Table 3: BGE (base) has 768 dimensions")]
public class BGEOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public BGEOptions()
    {
        VocabSize = 30522;
        EmbeddingDimension = 768;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        MaxGradNorm = 1.0;
        TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive;
        MaxSequenceLength = 512;
        EmbeddingPoolingStrategy = EmbeddingPoolingStrategy.ClsToken;
        Temperature = 0.02;
    }

    /// <summary>
    /// Gets or sets the instruction put before search queries. The default is that of the published English models.
    /// </summary>
    public string QueryInstruction { get; set; } = "Represent this sentence for searching relevant passages: ";

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        if (QueryInstruction is null)
            throw new ArgumentException("QueryInstruction must not be null; use an empty text for none.");
    }
}
