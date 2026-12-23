namespace AiDotNet.NeuralNetworks.Generation;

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
