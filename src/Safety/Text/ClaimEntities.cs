namespace AiDotNet.Safety.Text;

/// <summary>
/// The entity-like tokens of a claim (names and numbers) and whether a reference states them.
/// </summary>
/// <remarks>
/// Surface overlap alone cannot tell "located in Paris" from "located in Rome": every other word of the claim still
/// matches. Reference-checking methods (RefChecker, Hu et al. 2024; HHEM) treat a claim whose object entity is absent
/// from the reference as not supported, whatever its overlap. The entity-like tokens are the capitalised words after
/// the first word of the text (the first is capitalised by position, not because it names something) and every token
/// that contains a digit.
/// </remarks>
internal static class ClaimEntities
{
    private static readonly char[] Separators = { ' ', '\t', '\n', '\r', ',', '.', ';', ':', '!', '?', '(', ')', '"', '\'' };

    /// <summary>The lower-cased entity tokens of <paramref name="text"/>.</summary>
    /// <param name="text">The claim, or the part of it to inspect.</param>
    /// <param name="skipFirstWord">Whether the first word starts a sentence, so its capital is not evidence.</param>
    public static List<string> Extract(string text, bool skipFirstWord)
    {
        var entities = new List<string>();
        string[] words = text.Split(Separators, StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < words.Length; i++)
        {
            string w = words[i];
            bool hasDigit = w.Any(char.IsDigit);
            bool named = char.IsUpper(w[0]) && !(skipFirstWord && i == 0);
            if (hasDigit || named) entities.Add(w.ToLowerInvariant());
        }

        return entities;
    }

    /// <summary>The lower-cased word tokens of a reference document.</summary>
    public static HashSet<string> Words(string document) =>
        new(document.ToLowerInvariant().Split(Separators, StringSplitOptions.RemoveEmptyEntries), StringComparer.Ordinal);

    /// <summary>Whether every entity is among the document's words.</summary>
    public static bool AllPresent(IReadOnlyList<string> entities, HashSet<string> documentWords) =>
        entities.All(documentWords.Contains);
}
