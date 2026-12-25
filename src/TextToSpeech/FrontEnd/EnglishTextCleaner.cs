using System.Text.RegularExpressions;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>The text cleaners of the Tacotron family (keithito/tacotron, MIT; also in NVIDIA/tacotron2, Glow-TTS, Grad-TTS
/// and VITS).</summary>
internal static class EnglishTextCleaner
{
    private static readonly Regex WhiteSpace = new(@"\s+", RegexOptions.CultureInvariant);
    private static readonly (Regex Pattern, string Word)[] Abbreviations = new[]
    {
        ("mrs", "misess"), ("mr", "mister"), ("dr", "doctor"), ("st", "saint"), ("co", "company"), ("jr", "junior"), ("maj", "major"),
        ("gen", "general"), ("drs", "doctors"), ("rev", "reverend"), ("lt", "lieutenant"), ("hon", "honorable"), ("sgt", "sergeant"),
        ("capt", "captain"), ("esq", "esquire"), ("ltd", "limited"), ("col", "colonel"), ("ft", "fort"),
    }.Select(a => (new Regex($@"\b{a.Item1}\.", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant), a.Item2)).ToArray();

    /// <param name="text">The text.</param>
    /// <param name="cleaner">The cleaner.</param>
    /// <param name="endMark">Whether the English cleaner ends every text with a punctuation mark, as r9y9/deepvoice3_pytorch's
    /// does (there also before a phoneme in braces).</param>
    internal static string Clean(string text, TextCleaner cleaner, bool endMark = false) => cleaner switch
    {
        TextCleaner.None => text,
        TextCleaner.Basic => CollapseWhiteSpace(text.ToLowerInvariant()),
        TextCleaner.Transliteration => CollapseWhiteSpace(ToAscii(text).ToLowerInvariant()),
        TextCleaner.English => CollapseWhiteSpace(ExpandAbbreviations(G2pEnNumbers.Normalize((endMark ? End(ToAscii(text)) : ToAscii(text)).ToLowerInvariant()))),
        _ => throw new ArgumentOutOfRangeException(nameof(cleaner), cleaner, "Unknown text cleaner."),
    };

    private static string End(string text) => text.Length == 0 || "!,.:;?".IndexOf(text[text.Length - 1]) >= 0 ? text : text + ".";

    /// <summary>ASCII text unchanged; other characters give a clear error, as in the TorToiSe cleaner.</summary>
    internal static string ToAscii(string text) => AsciiTransliterator.Convert(text);

    internal static string ExpandAbbreviations(string text)
    {
        foreach (var (pattern, word) in Abbreviations) text = pattern.Replace(text, word);
        return text;
    }

    internal static string CollapseWhiteSpace(string text) => WhiteSpace.Replace(text, " ");
}
