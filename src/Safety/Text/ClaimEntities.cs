namespace AiDotNet.Safety.Text;

/// <summary>
/// The entity-like tokens of a claim (names and numbers) and whether a reference states them.
/// </summary>
/// <remarks>
/// Surface overlap alone cannot tell "located in Paris" from "located in Rome": every other word of the claim still
/// matches. Reference-checking methods (RefChecker, Hu et al. 2024; HHEM) treat a claim whose object entity is absent
/// from the reference as not supported, whatever its overlap. The entity-like tokens are the capitalised words after
/// the first word of the text when that word is a common sentence starter ("The", "It", ...; its capital comes from
/// position, not from naming something), every other capitalised word, and every token that contains a digit. Grouped
/// integers ("1,889") are read as one number and typographic apostrophes and dashes split words like their ASCII
/// forms, so a claim and a reference that write the same value or name differently still agree.
/// </remarks>
internal static class ClaimEntities
{
    private static readonly char[] Separators =
    {
        ' ', '\t', '\n', '\r', ',', '.', ';', ':', '!', '?', '(', ')', '"', '\'',
        '\u2018', '\u2019', '\u201C', '\u201D', '\u2010', '\u2011', '\u2012', '\u2013', '\u2014', '\u2015'
    };

    // A thousands-grouped integer ("1,889", "12,000,000") not embedded in a longer token. Its commas are removed before
    // splitting so the value stays one token; the full digits are kept, so different numbers never become equal.
    private static readonly System.Text.RegularExpressions.Regex GroupedInteger = new(
        @"(?<![\p{L}\p{N},])[0-9]{1,3}(?:,[0-9]{3})+(?![\p{L}\p{N},])",
        System.Text.RegularExpressions.RegexOptions.CultureInvariant,
        TimeSpan.FromSeconds(1));

    // Capitalised only because they open a sentence; a first word outside this set (a name such as "Rome") is kept.
    private static readonly HashSet<string> SentenceStarters = new(StringComparer.OrdinalIgnoreCase)
    {
        "The", "A", "An", "It", "Its", "This", "That", "These", "Those", "There", "Here", "In", "On", "At", "By", "For",
        "From", "With", "After", "Before", "During", "However", "He", "She", "They", "We", "I", "You", "His", "Her",
        "Their", "Our", "My", "Your", "Some", "Many", "Most", "All", "Each", "Every", "One", "When", "While", "If"
    };

    private static string[] Tokenize(string text) =>
        GroupedInteger.Replace(text, m => m.Value.Replace(",", ""))
            .Split(Separators, StringSplitOptions.RemoveEmptyEntries);

    /// <summary>The lower-cased entity tokens of <paramref name="text"/>.</summary>
    /// <param name="text">The claim, or the part of it to inspect.</param>
    /// <param name="skipFirstWord">Whether the text starts a sentence, so a first word that is a common sentence
    /// starter is not evidence of a name. A first word that is not a starter (a name such as "Rome") is kept.</param>
    public static List<string> Extract(string text, bool skipFirstWord)
    {
        var entities = new List<string>();
        string[] words = Tokenize(text);
        for (int i = 0; i < words.Length; i++)
        {
            string w = words[i];
            bool hasDigit = w.Any(char.IsDigit);
            bool named = char.IsUpper(w[0]) && !(skipFirstWord && i == 0 && SentenceStarters.Contains(w));
            if (hasDigit || named) entities.Add(w.ToLowerInvariant());
        }

        return entities;
    }

    /// <summary>The lower-cased word tokens of a reference document.</summary>
    public static HashSet<string> Words(string document) =>
        new(Tokenize(document.ToLowerInvariant()), StringComparer.Ordinal);

    /// <summary>Whether every entity is among the document's words.</summary>
    public static bool AllPresent(IReadOnlyList<string> entities, HashSet<string> documentWords) =>
        entities.All(documentWords.Contains);
}
