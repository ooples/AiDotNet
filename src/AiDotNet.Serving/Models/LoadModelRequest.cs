using AiDotNet.Serving.Configuration;

namespace AiDotNet.Serving.Models;

/// <summary>
/// Request to load a new model.
/// </summary>
public class LoadModelRequest
{
    /// <summary>
    /// Gets or sets the unique name for the model.
    /// </summary>
    public string Name { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the file path to the serialized model.
    /// </summary>
    public string Path { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the numeric type used by the model.
    /// Default is Double.
    /// </summary>
    public NumericType NumericType { get; set; } = NumericType.Double;

    /// <summary>
    /// Gets or sets an optional tokenizer source (a local directory/file such as <c>tokenizer.json</c>,
    /// or a HuggingFace model id). When set, a tokenizer is loaded and associated with this model so it
    /// can be served through the OpenAI-compatible API (<c>/v1/chat/completions</c>, <c>/v1/completions</c>).
    /// </summary>
    public string? TokenizerPath { get; set; }

    /// <summary>
    /// Gets or sets whether this model should be loaded as an autoregressive text-generation model
    /// with the KV-cached incremental generation path enabled. Default is <c>false</c>.
    /// </summary>
    public bool EnableTextGeneration { get; set; }

    /// <summary>
    /// Gets or sets whether to enable int8 weight-only quantization for KV-cached incremental
    /// generation. Only takes effect when <see cref="EnableTextGeneration"/> is <c>true</c>.
    /// </summary>
    public bool QuantizeKvCacheWeights { get; set; }

    /// <summary>
    /// Gets or sets whether to enable paged KV cache allocation. Incremental text generation
    /// requires this to be <c>true</c> (the default).
    /// </summary>
    public bool EnablePagedKvCache { get; set; } = true;

    /// <summary>
    /// Gets or sets the paged KV cache block size (in tokens) when
    /// <see cref="EnableTextGeneration"/> and <see cref="EnablePagedKvCache"/> are <c>true</c>.
    /// Must be positive. Default is 16.
    /// </summary>
    public int PagedKvCacheBlockSize { get; set; } = 16;

    internal static string? ValidateGenerationCache(bool enableTextGeneration, bool paged, int blockSize)
    {
        if (!enableTextGeneration) return null;
        if (!paged) return "EnablePagedKvCache must be true when EnableTextGeneration is enabled.";
        if (blockSize <= 0) return "PagedKvCacheBlockSize must be positive when EnableTextGeneration is enabled.";
        return null;
    }
}

