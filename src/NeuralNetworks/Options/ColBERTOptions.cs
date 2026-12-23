using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the ColBERT model.
/// </summary>
public class ColBERTOptions : TransformerEmbeddingOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public ColBERTOptions()
    {
        VocabSize = 30522;
        EmbeddingDimension = 768;
        NumLayers = 12;
        NumHeads = 12;
        FeedForwardDim = 3072;
        MaxGradNorm = 1.0;
        TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive;
        MaxSequenceLength = 512;
        OutputDimension = 128;
        Temperature = 1.0;
        MaxQueryLength = 32;
    }

    /// <summary>
    /// Gets or sets the output dimension.
    /// </summary>
    public int OutputDimension { get; set; }

    /// <summary>
    /// Gets or sets the fixed number of tokens a query is encoded as (N<sub>q</sub>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// ColBERT's query encoder (Khattab &amp; Zaharia 2020, section 3.2) truncates a query to N<sub>q</sub>
    /// tokens and pads a shorter one with [MASK] tokens up to N<sub>q</sub>. The paper calls this query
    /// augmentation: the encoder learns to fill the masks with terms that expand the query. The default
    /// is the paper's 32.
    /// </para>
    /// <para><b>For Beginners:</b> Every search query becomes exactly this many token vectors. Short
    /// queries get placeholder tokens that the model learns to use for related words.</para>
    /// </remarks>
    [PaperDefault(32, Source = "Khattab and Zaharia 2020, Sec. 4.1.2: the number of embeddings per query is fixed at Nq = 32")]
    public int MaxQueryLength { get; set; }

    /// <summary>
    /// Gets or sets the longest document in tokens, special tokens included (220 by default, as in the official program).
    /// </summary>
    public int MaxDocumentLength { get; set; } = 220;

    /// <summary>
    /// Gets or sets whether the vectors of punctuation are left out of documents (true by default; Khattab and Zaharia
    /// 2020, Sec. 3.2).
    /// </summary>
    public bool MaskPunctuation { get; set; } = true;

    /// <summary>
    /// Gets or sets whether a query's own tokens attend to the <c>[MASK]</c> tokens that fill it up (false by default).
    /// </summary>
    public bool AttendToMaskTokens { get; set; }

    /// <summary>
    /// Gets or sets the id of the <c>[Q]</c> token that marks a query (1 by default: BERT's <c>[unused0]</c>).
    /// </summary>
    public int QueryMarkerTokenId { get; set; } = 1;

    /// <summary>
    /// Gets or sets the id of the <c>[D]</c> token that marks a document (2 by default: BERT's <c>[unused1]</c>).
    /// </summary>
    public int DocumentMarkerTokenId { get; set; } = 2;

    /// <summary>
    /// Gets or sets the id of the <c>[MASK]</c> token that fills up queries (103 by default, as in BERT).
    /// </summary>
    public int MaskTokenId { get; set; } = 103;

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        RequireContrastive();
        if (EmbeddingPoolingStrategy != EmbeddingPoolingStrategy.Mean)
            throw new ArgumentException("ColBERT keeps one vector per token; EmbeddingPoolingStrategy must stay Mean, which Embed uses for its single vector.");
        Require(OutputDimension, nameof(OutputDimension));
        if (MaxQueryLength < 4 || MaxQueryLength > MaxSequenceLength)
            throw new ArgumentException($"MaxQueryLength must be in [4, MaxSequenceLength={MaxSequenceLength}]; got {MaxQueryLength}.");
        if (MaxDocumentLength < 4 || MaxDocumentLength > MaxSequenceLength)
            throw new ArgumentException($"MaxDocumentLength must be in [4, MaxSequenceLength={MaxSequenceLength}]; got {MaxDocumentLength}.");
        foreach (int id in new[] { QueryMarkerTokenId, DocumentMarkerTokenId, MaskTokenId })
        {
            if (id < 0 || id >= VocabSize)
                throw new ArgumentException($"The marker and mask ids must be below VocabSize ({VocabSize}); got {id}.");
        }
    }
}
