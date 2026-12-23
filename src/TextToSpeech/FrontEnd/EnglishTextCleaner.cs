using System.Globalization;
using System.Text;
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

    // Letters and punctuation without a Unicode decomposition to ASCII.
    private static readonly Dictionary<char, string> Plain = new()
    {
        ['\u2018'] = "'", ['\u2019'] = "'", ['\u201A'] = ",", ['\u201C'] = "\"", ['\u201D'] = "\"", ['\u201E'] = "\"",
        ['\u00AB'] = "\"", ['\u00BB'] = "\"", ['\u2010'] = "-", ['\u2011'] = "-", ['\u2012'] = "-", ['\u2013'] = "-", ['\u2014'] = "--",
        ['\u2212'] = "-", ['\u2044'] = "/", ['\u00DF'] = "ss", ['\u00C6'] = "AE", ['\u00E6'] = "ae", ['\u0152'] = "OE", ['\u0153'] = "oe",
        ['\u00D8'] = "O", ['\u00F8'] = "o", ['\u0141'] = "L", ['\u0142'] = "l", ['\u0110'] = "D", ['\u0111'] = "d", ['\u00D0'] = "D",
        ['\u00F0'] = "d", ['\u00DE'] = "Th", ['\u00FE'] = "th", ['\u0131'] = "i",
    };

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

    /// <summary>Text without accents; a character with no ASCII form stays, for the caller to report.</summary>
    internal static string ToAscii(string text)
    {
        var result = new StringBuilder(text.Length);
        foreach (char c in text.Normalize(NormalizationForm.FormKD))
        {
            if (Plain.TryGetValue(c, out var plain)) result.Append(plain);
            else if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark) result.Append(c);
        }
        return result.ToString();
    }

    internal static string ExpandAbbreviations(string text)
    {
        foreach (var (pattern, word) in Abbreviations) text = pattern.Replace(text, word);
        return text;
    }

    internal static string CollapseWhiteSpace(string text) => WhiteSpace.Replace(text, " ");
}
