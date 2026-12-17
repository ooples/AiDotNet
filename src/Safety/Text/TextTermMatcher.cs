namespace AiDotNet.Safety.Text;

/// <summary>
/// Whole-term search shared by the context-driven PII detectors.
/// </summary>
/// <remarks>
/// A term matches only where it is not glued to a neighbouring word: the character before it and the character after
/// it are not letters, digits or underscores (a side whose term character is itself punctuation, such as the '.' of
/// "dr." or the ':' of "path:", needs no boundary). Plain substring search let short clues fire inside ordinary words
/// ("id" in "said", "row" in "tomorrow", "date" in "update", "ms." in "items.").
/// </remarks>
internal static class TextTermMatcher
{
    /// <summary>The first whole-term occurrence of <paramref name="term"/> at or after <paramref name="start"/>, or -1.</summary>
    internal static int IndexOfTerm(string text, string term, int start = 0)
    {
        if (term.Length == 0 || start >= text.Length) return -1;
        int index = text.IndexOf(term, start, StringComparison.OrdinalIgnoreCase);
        while (index >= 0)
        {
            int end = index + term.Length;
            bool startsWord = index == 0 || !IsWordChar(text[index - 1]) || !IsWordChar(term[0]);
            bool endsWord = end >= text.Length || !IsWordChar(text[end]) || !IsWordChar(term[term.Length - 1]);
            if (startsWord && endsWord) return index;
            index = index + 1 < text.Length ? text.IndexOf(term, index + 1, StringComparison.OrdinalIgnoreCase) : -1;
        }

        return -1;
    }

    /// <summary>Whether <paramref name="text"/> contains <paramref name="term"/> as a whole term.</summary>
    internal static bool ContainsTerm(string text, string term) => IndexOfTerm(text, term) >= 0;

    /// <summary>A letter, digit or underscore: the characters a word boundary separates.</summary>
    internal static bool IsWordChar(char c) => char.IsLetterOrDigit(c) || c == '_';
}
