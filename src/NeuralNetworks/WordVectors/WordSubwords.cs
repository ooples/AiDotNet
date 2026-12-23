using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>
/// The character n-grams of a word and their hash buckets (Bojanowski et al. 2017, Sec. 3.2). Lengths count Unicode
/// characters, not UTF-16 units, and the hash runs over UTF-8 bytes, as in the official fastText program.
/// </summary>
internal static class WordSubwords
{
    /// <summary>The n-grams of <c>&lt;word&gt;</c>; none when <paramref name="maxLength"/> is 0.</summary>
    public static List<string> NGrams(string word, int minLength, int maxLength)
    {
        var grams = new List<string>();
        if (maxLength <= 0)
            return grams;

        string marked = "<" + word + ">";
        var starts = new List<int>(marked.Length + 1);
        for (int i = 0; i < marked.Length; i++)
        {
            starts.Add(i);
            if (char.IsHighSurrogate(marked[i]) && i + 1 < marked.Length && char.IsLowSurrogate(marked[i + 1]))
                i++;
        }

        int length = starts.Count;
        starts.Add(marked.Length);
        for (int i = 0; i < length; i++)
        {
            for (int n = Math.Max(1, minLength); n <= maxLength && i + n <= length; n++)
            {
                // The boundary marks alone say nothing about the word.
                if (n == 1 && (i == 0 || i + 1 == length))
                    continue;
                grams.Add(marked.Substring(starts[i], starts[i + n] - starts[i]));
            }
        }

        return grams;
    }

    /// <summary>The hash bucket of every n-gram of the word.</summary>
    public static int[] Buckets(string word, int minLength, int maxLength, int bucketCount)
        => NGrams(word, minLength, maxLength).Select(gram => StableHash.Index(gram, bucketCount)).ToArray();
}
