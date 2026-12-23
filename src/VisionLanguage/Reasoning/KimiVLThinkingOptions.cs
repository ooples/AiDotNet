namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>Options for Kimi-VL-Thinking. The defaults are <c>moonshotai/Kimi-VL-A3B-Thinking-2506</c>.</summary>
public class KimiVLThinkingOptions : KimiVLOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public KimiVLThinkingOptions(KimiVLThinkingOptions other) : base(other)
    {
    }

    /// <summary>Initializes a new instance with the published model's values.</summary>
    public KimiVLThinkingOptions()
    {
        // in_token_limit in preprocessor_config.json is 16384 patches, four to a token.
        MaxVisualTokens = 4096;
        // max_new_tokens in the model card's example.
        MaxGenerationLength = 32768;
    }
}
