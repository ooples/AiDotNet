using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the Matryoshka Embedding model.
/// </summary>
public class MatryoshkaEmbeddingOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public MatryoshkaEmbeddingOptions()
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
    }

    /// <summary>
    /// Gets or sets the sizes at which the first values of an embedding must work on their own. The default is the paper's
    /// list for BERT (Kusupati et al. 2022, Table 7).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Like nesting dolls: the first 12 numbers are already a small embedding, the first 24 a
    /// better one, and so on. Cut an embedding to one of these sizes to save memory.</para>
    /// </remarks>
    [PaperDefault(new[] { 12, 24, 48, 96, 192, 384, 768 }, Source = "Kusupati et al. 2022, Sec. 4.1: M for BERT-Base")]
    public int[] NestedDimensions { get; set; } = [12, 24, 48, 96, 192, 384, 768];

    /// <summary>
    /// Gets or sets how much each size counts in training, one value per nested dimension; null (default) counts all the
    /// same, as the paper does.
    /// </summary>
    public double[]? RelativeImportance { get; set; }

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        if (NestedDimensions is null || NestedDimensions.Length == 0)
            throw new ArgumentException("NestedDimensions must name at least one size.");
        foreach (int dimension in NestedDimensions)
        {
            if (dimension < 1 || dimension > EmbeddingDimension)
                throw new ArgumentException($"NestedDimensions must lie in [1, EmbeddingDimension={EmbeddingDimension}]; got {dimension}.");
        }

        if (RelativeImportance is not null && (RelativeImportance.Length != NestedDimensions.Length
            || RelativeImportance.Any(value => !(value >= 0) || double.IsInfinity(value))))
            throw new ArgumentException("RelativeImportance needs one number of 0 or more for each nested dimension.");
    }
}
