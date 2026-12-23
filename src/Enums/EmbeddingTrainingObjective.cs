namespace AiDotNet.Enums;

/// <summary>
/// What a sentence embedding model learns from groups of texts.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A sentence embedding model learns by comparing texts. This says what the comparison is:
/// which of three relations two texts have, how similar they are, or which text belongs to which.</para>
/// </remarks>
public enum EmbeddingTrainingObjective
{
    /// <summary>
    /// Pairs with a class, such as entailment or contradiction: softmax over <c>(u, v, |u - v|)</c>
    /// (Reimers and Gurevych 2019).
    /// </summary>
    Classification,

    /// <summary>
    /// Pairs with a similarity score: squared error between the cosine similarity and the score
    /// (Reimers and Gurevych 2019).
    /// </summary>
    CosineRegression,

    /// <summary>
    /// Anchor, positive and negative: the positive must be nearer than the negative by a margin
    /// (Reimers and Gurevych 2019).
    /// </summary>
    Triplet,

    /// <summary>
    /// A text and its match, and optionally hard negatives: the match must score highest among all texts of the batch.
    /// </summary>
    InBatchContrastive
}
