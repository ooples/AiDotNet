using System.Text;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// The rule stage of lingua 2.0.2 (lingua-rs 1.6.2, <c>detect_language_with_rules</c> then
/// <c>filter_languages_by_rules</c>), restricted to English and Chinese as FireRedTTS's text normalizer builds it.
/// </summary>
/// <remarks>
/// <para>The text is lowercased and split into words: each Han, Hangul, Hiragana or Katakana character alone, every
/// other run of letters as one. With only English and Chinese, a word votes Chinese when one of its characters is Han and
/// counts as unknown otherwise (Latin has no single-language alphabet among the two); unknown words are dropped when
/// fewer than half, and a clear majority decides. Otherwise the alphabet with the most characters (over words wholly in
/// one alphabet) keeps the languages written in it.</para>
/// <para>When that leaves both languages (alphabets tied in character count), lingua scores character n-grams with its
/// language models, which are not ported: the port returns English when a word is in the Latin alphabet and no language
/// otherwise. Measured against lingua, ties of Han symbols with Latin letters give English as lingua does; a tie of a
/// symbol the Chinese model knows (U+3005) with Greek or Hangul gives Chinese in lingua and none here. Ties among the
/// top alphabets when a third differs follow lingua's hash order there; here Latin wins.</para>
/// </remarks>
internal static class FireRedTtsLanguageDetector
{
    private static readonly (string Name, HashSet<int> Set)[] Alphabets = FireRedTtsTextData.LinguaAlphabets
        .Select(a => (a.Name, Expand(a.Ranges))).ToArray();
    private static readonly HashSet<int> Han = Alphabets.First(a => a.Name == "Han").Set;
    private static readonly HashSet<int> SingleCharacterWords = new(new[] { "Han", "Hangul", "Hiragana", "Katakana" }
        .SelectMany(n => Alphabets.First(a => a.Name == n).Set));
    private static readonly HashSet<int> Japanese = new(new[] { "Hiragana", "Katakana", "Han" }.SelectMany(n => Alphabets.First(a => a.Name == n).Set));

    private static HashSet<int> Expand(int[] ranges)
    {
        var set = new HashSet<int>();
        for (int i = 0; i < ranges.Length; i += 2)
            for (int c = ranges[i]; c <= ranges[i + 1]; c++) set.Add(c);
        return set;
    }

    private enum Vote { Unknown, Chinese, Japanese }

    /// <summary>"en", "zh", or null where lingua detects no language.</summary>
    public static string? Detect(string text)
    {
        var words = Words(text);
        if (words.Count == 0) return null;
        double half = words.Count * 0.5;

        // detect_language_with_rules
        var totals = new Dictionary<Vote, int>();
        foreach (var word in words)
        {
            int chinese = 0, japanese = 0;
            foreach (int c in word)
            {
                if (Han.Contains(c)) chinese++;
                else if (Japanese.Contains(c)) japanese++;
            }
            Vote vote;
            if (chinese == 0 && japanese == 0) vote = Vote.Unknown;
            else if (chinese > 0 && japanese > 0) vote = Vote.Japanese;      // both counted: Japanese, outside the two
            else vote = chinese > 0 ? Vote.Chinese : Vote.Japanese;
            // Japanese is not among the detector's languages: the word is unknown.
            if (vote == Vote.Japanese) vote = Vote.Unknown;
            totals[vote] = (totals.TryGetValue(vote, out int n) ? n : 0) + 1;
        }
        if (totals.TryGetValue(Vote.Unknown, out int unknown) && unknown < half) totals.Remove(Vote.Unknown);
        if (totals.Count == 1)
        {
            if (totals.ContainsKey(Vote.Chinese)) return "zh";
        }
        else if (totals.Count == 2 && totals[Vote.Chinese] > totals[Vote.Unknown])
        {
            return "zh";
        }

        // filter_languages_by_rules
        var counts = new List<(string Name, int Count)>();
        foreach (var word in words)
        {
            foreach (var (name, set) in Alphabets)
            {
                if (word.All(set.Contains))
                {
                    int i = counts.FindIndex(c => c.Name == name);
                    if (i < 0) counts.Add((name, word.Length));
                    else counts[i] = (name, counts[i].Count + word.Length);
                    break;
                }
            }
        }
        bool latinWord = counts.Any(c => c.Name == "Latin");
        if (counts.Count == 0 || (counts.Count > 1 && counts.Select(c => c.Count).Distinct().Count() == 1))
            return latinWord ? "en" : null;                                           // both languages remain: n-gram stage
        int best = counts.Max(c => c.Count);
        string alphabet = counts.Any(c => c.Count == best && c.Name == "Latin") ? "Latin" : counts.First(c => c.Count == best).Name;
        return alphabet == "Latin" ? "en" : alphabet == "Han" ? "zh" : null;
    }

    // split_text_into_words: \p{Han}|\p{Hangul}|\p{Hiragana}|\p{Katakana}|\p{L}+ over the trimmed, lowercased text, as code
    // points.
    private static List<int[]> Words(string text)
    {
        var points = CodePoints(PythonText.Lower(PythonText.Strip(text)));
        var words = new List<int[]>();
        var run = new List<int>();
        foreach (int c in points)
        {
            if (SingleCharacterWords.Contains(c))
            {
                if (run.Count > 0) { words.Add(run.ToArray()); run.Clear(); }
                words.Add(new[] { c });
            }
            else if (IsLetter(c))
            {
                run.Add(c);
            }
            else if (run.Count > 0)
            {
                words.Add(run.ToArray());
                run.Clear();
            }
        }
        if (run.Count > 0) words.Add(run.ToArray());
        return words;
    }

    private static bool IsLetter(int c)
    {
        var category = CharUnicodeInfo.GetUnicodeCategory(char.ConvertFromUtf32(c), 0);
        return category is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter or UnicodeCategory.TitlecaseLetter
            or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter;
    }

    internal static List<int> CodePoints(string text)
    {
        var points = new List<int>(text.Length);
        for (int i = 0; i < text.Length; i++)
        {
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                points.Add(char.ConvertToUtf32(text[i], text[i + 1]));
                i++;
            }
            else
            {
                points.Add(text[i]);
            }
        }
        return points;
    }
}
