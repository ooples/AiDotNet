namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>One token of a <see cref="GeneratedText"/>.</summary>
/// <remarks><b>For Beginners:</b> The pieces of text that the tokens cover follow each other without gaps, so together they
/// give the whole text. A token can cover nothing: the end token, or the first part of a character that needs several
/// tokens.</remarks>
public sealed class GeneratedToken
{
    internal GeneratedToken(int id, double logProbability, int textStart, int textLength, IReadOnlyList<AlternativeToken> alternatives)
    {
        Id = id;
        LogProbability = logProbability;
        TextStart = textStart;
        TextLength = textLength;
        Alternatives = alternatives;
    }

    /// <summary>The token's id in the model's vocabulary.</summary>
    public int Id { get; }

    /// <summary>The natural-log probability the model gave this token after the ones before it.</summary>
    public double LogProbability { get; }

    /// <summary>Where the token's piece starts in <see cref="GeneratedText.Text"/>.</summary>
    public int TextStart { get; }

    /// <summary>The length of the token's piece in <see cref="GeneratedText.Text"/>.</summary>
    public int TextLength { get; }

    /// <summary>The likeliest other tokens at this position, likeliest first; empty unless
    /// <see cref="TextGenerationOptions.AlternativeTokenCount"/> asked for them.</summary>
    public IReadOnlyList<AlternativeToken> Alternatives { get; }
}

/// <summary>A token the model could have written instead of the one it chose.</summary>
/// <remarks><b>For Beginners:</b> If the chosen token was "cat" and an alternative is "dog" with a log-probability almost as
/// high, the model was unsure between the two.</remarks>
public sealed class AlternativeToken
{
    internal AlternativeToken(int id, string text, double logProbability)
    {
        Id = id;
        Text = text;
        LogProbability = logProbability;
    }

    /// <summary>The token's id in the model's vocabulary.</summary>
    public int Id { get; }

    /// <summary>The token's text on its own.</summary>
    public string Text { get; }

    /// <summary>The natural-log probability the model gave it.</summary>
    public double LogProbability { get; }
}
