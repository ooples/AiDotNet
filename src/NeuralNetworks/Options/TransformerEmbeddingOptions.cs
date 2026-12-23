using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the TransformerEmbeddingNetwork.
/// </summary>
public class TransformerEmbeddingOptions : EmbeddingModelOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public TransformerEmbeddingOptions()
    {
        VocabSize = 30522;
        EmbeddingDimension = 768;
        MaxSequenceLength = 512;
        MaxPositionEmbeddings = 512;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        EmbeddingPoolingStrategy = EmbeddingPoolingStrategy.Mean;
        MaxGradNorm = 1.0;
    }

    /// <summary>
    /// Gets or sets the number of stacked transformer blocks.
    /// </summary>
    public int NumLayers { get; set; }

    /// <summary>
    /// Gets or sets the number of attention heads per block.
    /// </summary>
    [ModelDimensionRole(ModelDimensionRole.AttentionHeadCount)]
    public int NumHeads { get; set; }

    /// <summary>
    /// Gets or sets the width of the feed-forward sub-layer inside each block.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each block briefly widens its representation to do more
    /// computation, then narrows it again. In BERT-base this is 3072, four times the 768-wide
    /// representation.</para>
    /// </remarks>
    public int FeedForwardDim { get; set; }

    /// <summary>
    /// Gets or sets how many positions the learned position table holds (BERT's 512 by default). Texts are cut to
    /// <see cref="EmbeddingModelOptions.MaxSequenceLength"/>, which may be shorter.
    /// </summary>
    public int MaxPositionEmbeddings { get; set; }

    /// <summary>
    /// Gets or sets how the token vectors become one vector.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A transformer gives one vector per word piece. This says how they are combined: their
    /// average, their maximum, or the vector of one particular token.</para>
    /// </remarks>
    public EmbeddingPoolingStrategy EmbeddingPoolingStrategy { get; set; }

    /// <summary>
    /// Gets or sets whether embeddings are scaled to length 1 (true by default), so their dot product is the cosine
    /// similarity.
    /// </summary>
    public bool NormalizeEmbeddings { get; set; } = true;

    /// <summary>
    /// Gets or sets the token id that fills up short texts. It is hidden from attention and pooling. The default 0 is
    /// BERT's <c>[PAD]</c>; null treats every id as text.
    /// </summary>
    public int? PadTokenId { get; set; } = 0;

    /// <summary>
    /// Gets or sets the number of segment types the embedding knows (BERT's 2 by default). Every token gets type 0.
    /// </summary>
    public int TypeVocabSize { get; set; } = 2;

    /// <summary>
    /// Gets or sets the dropout rate in training, on hidden values and attention weights (BERT's 0.1 by default).
    /// </summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets what training learns from groups of texts. The default is SBERT's classification objective.
    /// </summary>
    /// <remarks>
    /// Groups arrive as token ids <c>[batch, texts per group, length]</c>. The target holds a class per group
    /// (<see cref="EmbeddingTrainingObjective.Classification"/>) or a score per group
    /// (<see cref="EmbeddingTrainingObjective.CosineRegression"/>); the other objectives don't read it. Single texts,
    /// <c>[batch, length]</c>, are trained towards target embeddings with the model's loss function.
    /// </remarks>
    public EmbeddingTrainingObjective TrainingObjective { get; set; } = EmbeddingTrainingObjective.Classification;

    /// <summary>
    /// Gets or sets the number of classes of the classification objective (3 by default: entailment, neutral,
    /// contradiction).
    /// </summary>
    [PaperDefault(3, Source = "Reimers and Gurevych 2019, Sec. 3.1: a 3-way softmax classifier")]
    public int NumClasses { get; set; } = 3;

    /// <summary>
    /// Gets or sets how much nearer a positive must be than a negative in the triplet objective (1 by default).
    /// </summary>
    [PaperDefault(1.0, Source = "Reimers and Gurevych 2019, Sec. 3: Euclidean distance and a margin of 1")]
    public double TripletMargin { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the temperature that divides the similarities of the contrastive objective.
    /// </summary>
    public double Temperature { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets a folder with a Hugging Face BERT checkpoint (safetensors) to start from; null starts from random
    /// weights.
    /// </summary>
    public string? PretrainedModelPath { get; set; }

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public virtual void Validate()
    {
        ValidateCore();
        Require(NumLayers, nameof(NumLayers));
        Require(NumHeads, nameof(NumHeads));
        Require(FeedForwardDim, nameof(FeedForwardDim));
        Require(TypeVocabSize, nameof(TypeVocabSize));
        Require(NumClasses, nameof(NumClasses));
        Require(TripletMargin, nameof(TripletMargin));
        Require(Temperature, nameof(Temperature));
        if (MaxPositionEmbeddings < MaxSequenceLength)
            throw new ArgumentException($"MaxPositionEmbeddings ({MaxPositionEmbeddings}) must be at least MaxSequenceLength ({MaxSequenceLength}).");
        if (EmbeddingDimension % NumHeads != 0)
            throw new ArgumentException($"EmbeddingDimension ({EmbeddingDimension}) must be a multiple of NumHeads ({NumHeads}).");
        if (!(DropoutRate >= 0 && DropoutRate < 1))
            throw new ArgumentException($"DropoutRate must be at least 0 and below 1; got {DropoutRate}.");
        if (PadTokenId is { } pad && (pad < 0 || pad >= VocabSize))
            throw new ArgumentException($"PadTokenId ({pad}) must be an id below VocabSize ({VocabSize}).");
        if (!Enum.IsDefined(typeof(EmbeddingPoolingStrategy), EmbeddingPoolingStrategy))
            throw new ArgumentException($"{EmbeddingPoolingStrategy} is not a pooling strategy.");
        if (!Enum.IsDefined(typeof(EmbeddingTrainingObjective), TrainingObjective))
            throw new ArgumentException($"{TrainingObjective} is not a training objective.");
    }

    /// <summary>Whether a training objective may be chosen; the published models each have their own.</summary>
    private protected void RequireContrastive()
    {
        if (TrainingObjective != EmbeddingTrainingObjective.InBatchContrastive)
            throw new ArgumentException($"{GetType().Name} trains its own contrastive objective; {nameof(TrainingObjective)} must stay InBatchContrastive.");
    }
}
