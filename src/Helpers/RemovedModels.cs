namespace AiDotNet.Helpers;

/// <summary>
/// The model classes that no longer exist and what to use instead, for the error when a saved file names one.
/// </summary>
/// <remarks>This changes the text of that error only, not how a type is found or created.</remarks>
internal static class RemovedModels
{
    // The class name without namespace or type parameters, and what replaces it.
    private static readonly Dictionary<string, string> Replacements = new(StringComparer.Ordinal)
    {
        ["ClaudeVision"] = "AnthropicChatClient<T>",
        ["GeminiVision"] = "GeminiChatClient<T>",
        ["GrokVision"] = "OpenAIChatClient<T> with xAI's endpoint",
        ["Gpt4VisionNeuralNetwork"] = "OpenAIChatClient<T>",
        ["AutoIntBase"] = "AutoIntNetwork<T>",
        ["AutoIntClassifier"] = "AutoIntNetwork<T>",
        ["AutoIntRegression"] = "AutoIntNetwork<T>",
        ["FTTransformerBase"] = "FTTransformerNetwork<T>",
        ["FTTransformerClassifier"] = "FTTransformerNetwork<T>",
        ["FTTransformerRegression"] = "FTTransformerNetwork<T>",
        ["GANDALFBase"] = "GANDALFNetwork<T>",
        ["GANDALFClassifier"] = "GANDALFNetwork<T>",
        ["GANDALFRegression"] = "GANDALFNetwork<T>",
        ["NODEBase"] = "NODENetwork<T>",
        ["NODEClassifier"] = "NODENetwork<T>",
        ["NODERegression"] = "NODENetwork<T>",
        ["SAINTBase"] = "SAINTNetwork<T>",
        ["SAINTClassifier"] = "SAINTNetwork<T>",
        ["SAINTRegression"] = "SAINTNetwork<T>",
        ["TabFlowGenerator"] = "TabDDPMGenerator<T> with Process = TabularGenerationProcess.VariationalFlowMatching",
        ["TabMBase"] = "TabMNetwork<T>",
        ["TabMClassifier"] = "TabMNetwork<T>",
        ["TabMRegression"] = "TabMNetwork<T>",
        ["TabNetBase"] = "TabNetNetwork<T>",
        ["TabNetClassifier"] = "TabNetNetwork<T>",
        ["TabNetRegression"] = "TabNetNetwork<T>",
        ["TabRBase"] = "TabRNetwork<T>",
        ["TabRClassifier"] = "TabRNetwork<T>",
        ["TabRRegression"] = "TabRNetwork<T>",
        ["TabTransformerBase"] = "TabTransformerNetwork<T>",
        ["TabTransformerClassifier"] = "TabTransformerNetwork<T>",
        ["TabTransformerRegression"] = "TabTransformerNetwork<T>",
        ["TabTransformerGenGenerator"] = "TabDDPMGenerator<T>",
    };

    /// <summary>What to do about a saved model of a removed class, or null when the class is not one of those.</summary>
    /// <param name="typeName">The type name in the file, such as <c>ClaudeVision`1</c>.</param>
    public static string? Advice(string typeName)
    {
        int end = typeName.IndexOfAny(new[] { '`', '[', ',', '<' });
        string name = end < 0 ? typeName : typeName.Substring(0, end);
        name = name.Substring(name.LastIndexOf('.') + 1);
        return Replacements.TryGetValue(name, out string? replacement)
            ? $"{name} was removed from AiDotNet, and its saved files cannot be loaded or converted. " +
              $"Use {replacement} instead; a model you trained has to be trained again."
            : null;
    }
}
