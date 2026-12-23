namespace AiDotNet.Helpers;

/// <summary>
/// The model classes that no longer exist and what to use instead, if anything, for the error when a saved file names one.
/// </summary>
/// <remarks>This changes the text of that error only, not how a type is found or created.
/// Removed members that no saved file can name, and that nothing replaces: <c>GloVe.CreateBertCompatible</c>, and the
/// protected <c>EncodeTokenIds</c>, <c>EmbedTokenIds</c>, <c>PoolOutput</c> and <c>PoolBatchOutput</c> of
/// <c>TransformerEmbeddingNetwork</c>.</remarks>
internal static class RemovedModels
{
    // The class name without namespace or type parameters, and what replaces it; null when nothing does.
    private static readonly Dictionary<string, string?> Replacements = new(StringComparer.Ordinal)
    {
        ["ClaudeVision"] = "AnthropicChatClient<T>",
        ["GeminiVision"] = "GeminiChatClient<T>",
        ["GrokVision"] = "OpenAIChatClient<T> with xAI's endpoint",
        ["FastTextEmbeddingLayer"] = null,
        ["SiameseNeuralNetwork"] = "TransformerEmbeddingNetwork<T>",
        ["Gpt4VisionNeuralNetwork"] = "OpenAIChatClient<T>",
    };

    /// <summary>What to do about a saved model of a removed class, or null when the class is not one of those.</summary>
    /// <param name="typeName">The type name in the file, such as <c>ClaudeVision`1</c>.</param>
    public static string? Advice(string typeName)
    {
        int end = typeName.IndexOfAny(new[] { '`', '[', ',', '<' });
        string name = end < 0 ? typeName : typeName.Substring(0, end);
        name = name.Substring(name.LastIndexOf('.') + 1);
        if (!Replacements.TryGetValue(name, out string? replacement))
            return null;
        return $"{name} was removed from AiDotNet, and its saved files cannot be loaded or converted. " +
            (replacement is null ? "It has no replacement" : $"Use {replacement} instead") +
            "; a model you trained has to be trained again.";
    }
}
