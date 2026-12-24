using AiDotNet.Serving.ContinuousBatching;

namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>A text a model wrote, with how likely the model found it.</summary>
/// <remarks><b>For Beginners:</b> The log-probabilities say how sure the model was: 0 is certain, and the further below 0,
/// the less likely. Compare texts of different length by <see cref="AverageLogProbability"/>.</remarks>
public sealed class GeneratedText
{
    internal GeneratedText(string text, StopReason stopReason, IReadOnlyList<GeneratedToken> tokens)
    {
        Text = text;
        StopReason = stopReason;
        Tokens = tokens;
        LogProbability = tokens.Sum(token => token.LogProbability);
    }

    /// <summary>The text, without the prompt and without the end token.</summary>
    public string Text { get; }

    /// <summary>The number of tokens written, the end token included.</summary>
    public int TokenCount => Tokens.Count;

    /// <summary>The sum of the tokens' natural-log probabilities, from the model's own scores before temperature, penalties
    /// and limits are applied.</summary>
    public double LogProbability { get; }

    /// <summary><see cref="LogProbability"/> per token.</summary>
    public double AverageLogProbability => Tokens.Count == 0 ? 0.0 : LogProbability / Tokens.Count;

    /// <summary>Why the text ended. A stop sequence counts as <see cref="StopReason.StopToken"/>.</summary>
    public StopReason StopReason { get; }

    /// <summary>The tokens in order, the end token included.</summary>
    public IReadOnlyList<GeneratedToken> Tokens { get; }
}
