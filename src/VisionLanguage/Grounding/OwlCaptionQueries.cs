namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// The queries OWLv2's self-training takes from the text that comes with an image: every run of up to ten words, after
/// dropping words that say nothing about the picture, and without runs of stop words only (Minderer et al. 2023, appendix A.2,
/// whose word lists these are).
/// </summary>
internal static class OwlCaptionQueries
{
    private static readonly HashSet<string> StopWords = new(StringComparer.Ordinal)
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at", "be",
        "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "did", "do", "does", "doing",
        "don", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
        "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
        "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
        "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she", "should", "so", "some", "such", "t",
        "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
    };

    private static readonly HashSet<string> GenericWords = new(StringComparer.Ordinal)
    {
        "alibaba", "aliexpress", "amazon", "available", "background", "blog", "buy", "co", "com", "description", "diy",
        "download", "facebook", "free", "gif", "hd", "ideas", "illustration", "illustrations", "image", "images", "img",
        "instagram", "jpg", "online", "org", "original", "page", "pdf", "photo", "photography", "photos", "picclick",
        "picture", "pictures", "png", "porn", "premium", "resolution", "royalty", "sale", "sex", "shutterstock", "stock",
        "svg", "thumbnail", "tumblr", "tumgir", "twitter", "uk", "uploaded", "vector", "vectors", "video", "videos",
        "wallpaper", "wallpapers", "wholesale", "www", "xxx", "youtube",
    };

    public static List<string> Of(string caption, int maxQueries, int maxWords)
    {
        if (caption is null) throw new ArgumentNullException(nameof(caption));
        if (maxQueries < 1) throw new ArgumentOutOfRangeException(nameof(maxQueries), maxQueries, "At least one query is needed.");
        if (maxWords < 1) throw new ArgumentOutOfRangeException(nameof(maxWords), maxWords, "A query needs at least one word.");
        var words = caption.ToLowerInvariant().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Where(w => !GenericWords.Contains(w)).ToArray();
        var queries = new List<string>();
        for (int start = 0; start < words.Length; start++)
        {
            bool meaningful = false;
            for (int end = start; end < Math.Min(words.Length, start + maxWords); end++)
            {
                meaningful |= !StopWords.Contains(words[end]);
                if (!meaningful) continue;
                queries.Add(string.Join(" ", words, start, end - start + 1));
                if (queries.Count == maxQueries) return queries;
            }
        }
        return queries;
    }
}
