using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the Instructor Embedding model.
/// </summary>
[PaperDefault(nameof(Temperature), 0.01, Source = "Su et al. 2023, Sec. 3.1: a softmax temperature of 0.01")]
[PaperDefault(nameof(EmbeddingPoolingStrategy), EmbeddingPoolingStrategy.Mean, Source = "Su et al. 2023, Sec. 2.1: mean pooling over the tokens of the text")]
public class InstructorEmbeddingOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public InstructorEmbeddingOptions()
    {
        VocabSize = 30522;
        EmbeddingDimension = 768;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        MaxGradNorm = 1.0;
        TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive;
        MaxSequenceLength = 512;
        EmbeddingPoolingStrategy = EmbeddingPoolingStrategy.Mean;
        Temperature = 0.01;
    }

    /// <summary>
    /// Gets or sets the instruction put before a text when none is given.
    /// </summary>
    public string DefaultInstruction { get; set; } = "Represent this text for retrieval: ";

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        if (string.IsNullOrWhiteSpace(DefaultInstruction))
            throw new ArgumentException("DefaultInstruction must not be empty.");
    }
}
