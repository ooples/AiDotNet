using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the SPLADE model.
/// </summary>
[PaperDefault(nameof(VocabSize), 30522, Source = "Formal et al. 2021, Sec. 3.1: the BERT WordPiece vocabulary, |V| = 30522")]
[PaperDefault(nameof(MaxSequenceLength), 256, Source = "Formal et al. 2021, Sec. 4: a maximum length of 256 for input sequences")]
public class SPLADEOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public SPLADEOptions()
    {
        VocabSize = 30522;
        EmbeddingDimension = 768;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        MaxGradNorm = 1.0;
        TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive;
        MaxSequenceLength = 256;
        Pooling = SpladePooling.Sum;
        Temperature = 1.0;
        NormalizeEmbeddings = false;
    }

    /// <summary>
    /// Gets or sets how a word's weight over the text's tokens is combined: their sum (default; Formal et al. 2021, Eq. 4)
    /// or their maximum, as in the later published checkpoints.
    /// </summary>
    public SpladePooling Pooling { get; set; }

    /// <summary>
    /// Gets or sets how strongly training pushes queries to use few words. The paper reports values from 1e-1 to 1e-4
    /// without naming one; the default is 1e-3.
    /// </summary>
    public double QuerySparsityWeight { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets how strongly training pushes documents to use few words (1e-3 by default, see
    /// <see cref="QuerySparsityWeight"/>).
    /// </summary>
    public double DocumentSparsityWeight { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets over how many training steps the sparsity weights grow, quadratically, to their full value (50,000 by
    /// default; Formal et al. 2021, Sec. 4). 0 applies them in full from the start.
    /// </summary>
    [PaperDefault(50000, Source = "Formal et al. 2021, Sec. 4: lambda grows quadratically until step 50k")]
    public int SparsityWarmupSteps { get; set; } = 50000;

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        if (EmbeddingPoolingStrategy != EmbeddingPoolingStrategy.Mean)
            throw new ArgumentException("SPLADE pools word weights with its Pooling option; EmbeddingPoolingStrategy must stay Mean.");
        if (!Enum.IsDefined(typeof(SpladePooling), Pooling))
            throw new ArgumentException($"{Pooling} is not a pooling of SPLADE.");
        if (!(QuerySparsityWeight >= 0) || !(DocumentSparsityWeight >= 0)
            || double.IsInfinity(QuerySparsityWeight) || double.IsInfinity(DocumentSparsityWeight))
            throw new ArgumentException("The sparsity weights must be 0 or positive numbers.");
        if (SparsityWarmupSteps < 0)
            throw new ArgumentException($"SparsityWarmupSteps must be 0 or more; got {SparsityWarmupSteps}.");
    }
}
