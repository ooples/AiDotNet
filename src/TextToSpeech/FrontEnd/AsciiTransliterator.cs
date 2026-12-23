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
