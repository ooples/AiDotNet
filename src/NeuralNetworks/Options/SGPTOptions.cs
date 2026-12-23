using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the SGPT model.
/// </summary>
[PaperDefault(nameof(Temperature), 0.05, Source = "Muennighoff 2022, Sec. 4.1: cosine similarities scaled by 20")]
[PaperDefault(nameof(MaxSequenceLength), 300, Source = "Muennighoff 2022, Sec. 4.2: a model sequence length of 300 tokens for search")]
[PaperDefault(nameof(EmbeddingPoolingStrategy), EmbeddingPoolingStrategy.WeightedMean, Source = "Muennighoff 2022, Sec. 4.1: position-weighted mean pooling")]
public class SGPTOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public SGPTOptions()
    {
        VocabSize = 50257;
        EmbeddingDimension = 768;
        MaxSequenceLength = 300;
        MaxPositionEmbeddings = 2048;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        PadTokenId = 50256;
        EmbeddingPoolingStrategy = EmbeddingPoolingStrategy.WeightedMean;
        MaxGradNorm = 1.0;
        TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive;
        Temperature = 0.05;
        DropoutRate = 0.0;
    }

    /// <summary>
    /// Gets or sets how many tokens every second block's attention sees (256 by default, as in GPT-Neo).
    /// </summary>
    public int LocalAttentionWindow { get; set; } = 256;

    /// <summary>
    /// Gets or sets whether training changes only the biases (true by default; Muennighoff 2022 uses BitFit). False trains every
    /// weight.
    /// </summary>
    [PaperDefault(true, Source = "Muennighoff 2022, Sec. 4.1: only bias parameters are fine-tuned (BitFit)")]
    public bool TrainOnlyBiases { get; set; } = true;

    /// <summary>
    /// Gets or sets whether queries are put in <c>[ ]</c> and documents in <c>{ }</c>, which tells the model apart what searches
    /// and what is searched (true by default, as in the published search models). Turn it off to compare texts of one kind.
    /// </summary>
    public bool UseSpecialBrackets { get; set; } = true;

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        Require(LocalAttentionWindow, nameof(LocalAttentionWindow));
        if (MaxSequenceLength < 3)
            throw new ArgumentException($"MaxSequenceLength must be at least 3; got {MaxSequenceLength}.");
    }
}
