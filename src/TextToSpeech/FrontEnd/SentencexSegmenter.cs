using System.Text;
using System.Text.RegularExpressions;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// sentencex 0.6.1's sentence segmenter (<c>sentencex.segment</c>), English rules: FireRedTTS's <c>text_split</c> segments
/// with it for English and, by sentencex's language fallback (zh \u2192 zh-hans \u2192 en), for Chinese too.
/// </summary>
internal static class SentencexSegmenter
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(1);
    private static readonly HashSet<int> Terminators = new(FireRedTtsTextData.SentenceTerminators);
    private static readonly HashSet<string> Abbreviations = new(FireRedTtsTextData.EnglishAbbreviations, StringComparer.Ordinal);
    private static readonly HashSet<string> ExclamationWords = new(FireRedTtsTextData.ExclamationWords, StringComparer.Ordinal);
    private static readonly Regex Quotes = new(string.Join("|", FireRedTtsTextData.QuotePairs.Select(p => Regex.Escape(p[0]) + @"(\n|.)*?" + Regex.Escape(p[1]))) + "+",
        RegexOptions.CultureInvariant, Timeout);
    private static readonly Regex Parens = new(@"([\(\uff08<{\[])(?:\\\1|.)*?[\)\]}\uff09]", RegexOptions.CultureInvariant, Timeout);
    private static readonly Regex Email = new(@"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}", RegexOptions.CultureInvariant, Timeout);
    private static readonly Regex Paragraphs = new(@"(\n{2,})", RegexOptions.CultureInvariant, Timeout);
    private static readonly Regex NumberedReference = new(@"^(\[\d+])+", RegexOptions.CultureInvariant, Timeout);
    private static readonly Regex WordSeparators = new(@"[" + PythonText.WhitespaceClass + @"\.]+", RegexOptions.CultureInvariant, Timeout);
    private static readonly Regex ContinuesInNextWord = new("^[0-9a-z]", RegexOptions.CultureInvariant, Timeout);

    /// <summary>The sentences of <paramref name="text"/>.</summary>
    public static List<string> Segment(string text)
    {
        var sentences = new List<string>();
        foreach (var paragraph in Paragraphs.Split(text))
        {
            var boundaries = new List<int> { 0 };
            var skippable = Quotes.Matches(paragraph).Cast<Match>().Concat(Parens.Matches(paragraph).Cast<Match>())
                .Concat(Email.Matches(paragraph).Cast<Match>()).Select(m => (Start: m.Index, End: m.Index + m.Length)).ToList();
            foreach (var (start, length) in BreakRuns(paragraph))
            {
                int? found = FindBoundary(paragraph, start, length);
                if (found is null) continue;
                int boundary = found.Value;
                bool inRange = false;
                foreach (var (qstart, qend) in skippable)
                {
                    if (boundary > qstart && boundary < qend)
                    {
                        // is_punctuation_between_quotes() is false for English: inside a quote is never a boundary.
                        inRange = true;
                        break;
                    }
                }
                if (inRange) continue;
                boundaries.Add(boundary);
            }
            for (int b = 0; b < boundaries.Count; b++)
            {
                int i = boundaries[b];
                int j = b + 1 < boundaries.Count ? boundaries[b + 1] : paragraph.Length;
                // paragraph[i:j]: Python slicing clamps, and a later boundary before an earlier one yields "".
                if (j <= i) continue;
                string sentence = paragraph.Substring(i, Math.Min(j, paragraph.Length) - i);
                if (sentence.Length > 0) sentences.Add(sentence.Trim(' '));
            }
        }
        return sentences;
    }

    // Runs of sentence terminators (the GLOBAL_SENTENCE_BOUNDARY_REGEX's matches), as UTF-16 (start, length).
    private static IEnumerable<(int Start, int Length)> BreakRuns(string text)
    {
        int i = 0;
        while (i < text.Length)
        {
            if (!Terminators.Contains(PointAt(text, i)))
            {
                i += Width(text, i);
                continue;
            }
            int start = i;
            while (i < text.Length && Terminators.Contains(PointAt(text, i))) i += Width(text, i);
            yield return (start, i - start);
        }
    }

    private static int PointAt(string text, int i) => Width(text, i) == 2 ? char.ConvertToUtf32(text[i], text[i + 1]) : text[i];

    private static int Width(string text, int i) =>
        char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]) ? 2 : 1;

    private static int? FindBoundary(string text, int start, int length)
    {
        // tail = text[match.start() + 1:] (after the run's first code point), head = text[:match.start()].
        int first = Width(text, start);
        string tail = text.Substring(start + first);
        string head = text.Substring(0, start);
        var reference = NumberedReference.Match(tail);
        if (reference.Success) return start + first + reference.Length;
        if (ContinuesInNextWord.IsMatch(tail)) return null;
        string separator = text.Substring(start, length);
        if (IsAbbreviation(head, separator)) return null;
        if (ExclamationWords.Contains(LastWord(head) + "!")) return null;
        return start + length;
    }

    private static bool IsAbbreviation(string head, string separator)
    {
        if (separator != ".") return false;
        string last = LastWord(head);
        if (last.Length == 0) return false;
        return Abbreviations.Contains(last) || Abbreviations.Contains(char.ToLowerInvariant(last[0]) + last.Substring(1))
            || Abbreviations.Contains(last.ToUpperInvariant());
    }

    private static string LastWord(string text)
    {
        var parts = WordSeparators.Split(text);
        return parts[parts.Length - 1];
    }
}
