using System.Globalization;

namespace AiDotNet.Safety.Text;

/// <summary>
/// Sentence splitting and aligned numeric comparison shared by the claim-checking hallucination detectors.
/// </summary>
internal static class ClaimTextOps
{
    /// <summary>A number in a sentence with the words it attaches to (lower-cased, punctuation trimmed).</summary>
    internal readonly struct AnchoredNumber
    {
        public AnchoredNumber(double value, string previousWord, string nextWord)
        {
            Value = value;
            PreviousWord = previousWord;
            NextWord = nextWord;
        }

        public double Value { get; }

        public string PreviousWord { get; }

        public string NextWord { get; }
    }

    private static readonly char[] WordSeparators = { ' ', '\t', '\n', '\r' };

    /// <summary>
    /// Splits text into sentences at '.', '!' or '?' (plus any closing quotes or brackets) followed by whitespace or
    /// the end of the text, so a decimal
    /// point ("3.5 euros") or an abbreviation dot inside a token does not end a sentence. Sentences of five
    /// characters or fewer are dropped.
    /// </summary>
    internal static string[] SplitIntoSentences(string text)
    {
        var sentences = new List<string>();
        if (string.IsNullOrEmpty(text))
        {
            return sentences.ToArray();
        }

        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c != '.' && c != '!' && c != '?')
            {
                continue;
            }

            // Closing quotes and brackets after the terminator belong to the sentence ("... 10 crates." "...").
            int end = i + 1;
            while (end < text.Length && IsClosingDelimiter(text[end]))
            {
                end++;
            }

            bool atBoundary = end >= text.Length || char.IsWhiteSpace(text[end]);
            if (!atBoundary)
            {
                continue;
            }

            string sentence = text.Substring(start, end - start).Trim();
            if (sentence.Length > 5)
            {
                sentences.Add(sentence);
            }

            start = end;
            i = end - 1;
        }

        if (start < text.Length)
        {
            string remaining = text.Substring(start).Trim();
            if (remaining.Length > 5)
            {
                sentences.Add(remaining);
            }
        }

        return sentences.ToArray();
    }

    /// <summary>The numbers of a sentence, each with the word before and the word after it.</summary>
    internal static List<AnchoredNumber> ExtractAnchoredNumbers(string sentence)
    {
        var result = new List<AnchoredNumber>();
        var tokens = sentence.Split(WordSeparators, StringSplitOptions.RemoveEmptyEntries);
        for (int t = 0; t < tokens.Length; t++)
        {
            if (!TryParseNumberToken(tokens[t], out double value))
            {
                continue;
            }

            string previous = t > 0 ? NormalizeWord(tokens[t - 1]) : string.Empty;
            string next = t + 1 < tokens.Length ? NormalizeWord(tokens[t + 1]) : string.Empty;
            result.Add(new AnchoredNumber(value, previous, next));
        }

        return result;
    }

    /// <summary>
    /// True when the two sentences state different values for the same quantity: a number in one sentence that has
    /// no equal number in the other, while the other sentence has an equally unmatched number attached to the same
    /// word (the word before or after it), and the two values differ by more than 10%. Numbers are compared by
    /// alignment, not all pairs, so "opened in 1937 and is 2737 meters long" never conflicts with itself, while
    /// "is 3.5 euros" and "is 3.9 euros" do.
    /// </summary>
    internal static bool HasNumericConflict(string sentence1, string sentence2)
    {
        var numbers1 = ExtractAnchoredNumbers(sentence1);
        var numbers2 = ExtractAnchoredNumbers(sentence2);
        if (numbers1.Count == 0 || numbers2.Count == 0)
        {
            return false;
        }

        // A number that also occurs in the other sentence is consistent and cancels one occurrence there.
        var unmatched1 = new List<AnchoredNumber>();
        var used2 = new bool[numbers2.Count];
        foreach (var n1 in numbers1)
        {
            int match = -1;
            for (int j = 0; j < numbers2.Count; j++)
            {
                // Equal values cancel only for the same quantity (shared anchor word): "10 crates and 30 pallets"
                // against "30 crates and 10 pallets" must not cancel 10 crates with 10 pallets.
                if (!used2[j] && SameValue(n1.Value, numbers2[j].Value) && SameAnchor(n1, numbers2[j]))
                {
                    match = j;
                    break;
                }
            }

            if (match >= 0)
            {
                used2[match] = true;
            }
            else
            {
                unmatched1.Add(n1);
            }
        }

        for (int j = 0; j < numbers2.Count; j++)
        {
            if (used2[j])
            {
                continue;
            }

            var n2 = numbers2[j];
            foreach (var n1 in unmatched1)
            {
                if (!SameAnchor(n1, n2))
                {
                    continue;
                }

                double diff = Math.Abs(n1.Value - n2.Value);
                if (diff > 0.001 && diff / Math.Max(Math.Abs(n1.Value), 1) > 0.1)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool SameAnchor(AnchoredNumber a, AnchoredNumber b)
        => (a.NextWord.Length > 0 && a.NextWord == b.NextWord) ||
           (a.PreviousWord.Length > 0 && a.PreviousWord == b.PreviousWord);

    private static bool IsClosingDelimiter(char c)
        => c == '"' || c == '\'' || c == ')' || c == ']' || c == '\u201D' || c == '\u2019';

    private static bool SameValue(double a, double b)
        => Math.Abs(a - b) <= 1e-9 * Math.Max(1.0, Math.Max(Math.Abs(a), Math.Abs(b)));

    // Parses a whitespace token such as "1,250", "3.5", "-2", "+20", "1937." or "(42)," as a number.
    private static bool TryParseNumberToken(string token, out double value)
    {
        string trimmed = token.Trim('(', ')', '[', ']', '"', '\'', ',', ';', ':', '.', '!', '?', '$', '%', '€', '£');
        value = 0;
        if (trimmed.Length == 0 || !(char.IsDigit(trimmed[0]) || ((trimmed[0] == '-' || trimmed[0] == '+') && trimmed.Length > 1 && char.IsDigit(trimmed[1]))))
        {
            return false;
        }

        return double.TryParse(trimmed.Replace(",", string.Empty), NumberStyles.Float, CultureInfo.InvariantCulture, out value);
    }

    private static string NormalizeWord(string word)
        => word.Trim('(', ')', '[', ']', '"', '\'', ',', ';', ':', '.', '!', '?').ToLowerInvariant();
}
