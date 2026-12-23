namespace AiDotNet.Models.Results;

/// <summary>
/// A live part of an <see cref="AiModelResult{T, TInput, TOutput}"/> that a saved file names but cannot contain.
/// </summary>
/// <remarks>
/// <para>
/// These parts are objects with connections, indexes or code of their own, so a file holds only their names. After
/// loading, <see cref="AiModelResult{T, TInput, TOutput}.MissingComponents"/> lists the ones to attach again.
/// </para>
/// <para><b>For Beginners:</b> A saved model is like a recipe box: it can say "needs the search index", but the index
/// itself lives elsewhere. These are the names it can write down.</para>
/// </remarks>
public enum ResultComponent
{
    /// <summary>The retriever that finds documents for a question.</summary>
    RagRetriever = 0,

    /// <summary>The reranker that orders the retrieved documents.</summary>
    RagReranker = 1,

    /// <summary>The generator that writes the answer.</summary>
    RagGenerator = 2,

    /// <summary>The processors that rewrite a question before retrieval.</summary>
    QueryProcessors = 3,

    /// <summary>The strategy that splits documents into passages.</summary>
    ChunkingStrategy = 4,

    /// <summary>The compressor that shortens the retrieved context.</summary>
    ContextCompressor = 5,

    /// <summary>The detector that looks for bias in predictions.</summary>
    BiasDetector = 6,

    /// <summary>The evaluator that computes fairness metrics.</summary>
    FairnessEvaluator = 7,

    /// <summary>
    /// The LoRA configuration. The library's own configuration is saved and restored; only a custom configuration or
    /// adapter is listed as missing.
    /// </summary>
    LoRAConfiguration = 8,

    /// <summary>
    /// The fitted vectorizer that turns text into the model's features. The library's own ones are saved and restored; only
    /// a custom vectorizer, or one with a custom tokenizer, is listed as missing.
    /// </summary>
    TextVectorizer = 9,

    /// <summary>The model that turns text into vectors.</summary>
    EmbeddingModel = 10
}
