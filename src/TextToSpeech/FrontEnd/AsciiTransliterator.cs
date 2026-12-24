namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>The step that writes text in ASCII before an English-only tokenizer. ASCII text passes unchanged; writing other
/// characters in ASCII is not available in this version.</summary>
internal static class AsciiTransliterator
{
    internal static string Convert(string text)
    {
        foreach (char c in text)
            if (c >= 128)
                throw UnavailableTextStep.Error($"Writing non-ASCII text (here U+{(int)c:X4}) in ASCII letters",
                    "Write the text with ASCII characters only.");
        return text;
    }
}

/// <summary>The error a text front end throws at a step this version does not contain.</summary>
internal static class UnavailableTextStep
{
    /// <summary>The exception to throw.</summary>
    /// <param name="step">The step, as the subject of a sentence ("The reading of numbers in Japanese").</param>
    /// <param name="instead">What the caller can do instead, as a full sentence.</param>
    public static NotSupportedException Error(string step, string instead) =>
        new($"{step} is not available in this version of AiDotNet. {instead}");
}
