namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>The error a text front end throws at a step this version does not contain.</summary>
internal static class UnavailableTextStep
{
    /// <summary>The exception to throw.</summary>
    /// <param name="step">The step, as the subject of a sentence ("The reading of numbers in Japanese").</param>
    /// <param name="instead">What the caller can do instead, as a full sentence.</param>
    public static NotSupportedException Error(string step, string instead) =>
        new($"{step} is not available in this version of AiDotNet. {instead}");
}
