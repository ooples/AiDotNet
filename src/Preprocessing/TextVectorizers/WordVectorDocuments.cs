using AiDotNet.Helpers;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>
/// The steps the word vector vectorizers share: counting a vocabulary, turning word vectors into document vectors, and
/// comparing words.
/// </summary>
internal static class WordVectorDocuments
{
    /// <summary>The words that occur at least <paramref name="minCount"/> times, in order of appearance.</summary>
    public static (string[] Words, double[] Counts, Dictionary<string, int> Index) Vocabulary(
        IEnumerable<IReadOnlyList<string>> documents, int minCount)
    {
        var order = new List<string>();
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var tokens in documents)
        {
            foreach (string token in tokens)
            {
                if (!counts.TryGetValue(token, out int count)) order.Add(token);
                counts[token] = count + 1;
            }
        }

        var words = order.Where(word => counts[word] >= minCount).ToArray();
        return (words, words.Select(word => (double)counts[word]).ToArray(), IndexOf(words));
    }

    public static Dictionary<string, int> IndexOf(string[] words)
    {
        var index = new Dictionary<string, int>(words.Length, StringComparer.Ordinal);
        for (int i = 0; i < words.Length; i++) index[words[i]] = i;
        return index;
    }

    /// <summary>In how many documents each word of the vocabulary occurs.</summary>
    public static int[] DocumentFrequency(IEnumerable<IReadOnlyList<string>> documents, Dictionary<string, int> index)
    {
        var frequency = new int[index.Count];
        foreach (var tokens in documents)
        {
            foreach (string token in new HashSet<string>(tokens))
            {
                if (index.TryGetValue(token, out int word)) frequency[word]++;
            }
        }

        return frequency;
    }

    /// <summary>The word ids of a document; unknown words are left out.</summary>
    public static int[] Ids(IEnumerable<string> tokens, Dictionary<string, int> index)
        => tokens.Where(index.ContainsKey).Select(token => index[token]).ToArray();

    public static Dictionary<string, double[]> VectorsByWord(string[] words, double[][] vectors)
    {
        var table = new Dictionary<string, double[]>(words.Length, StringComparer.Ordinal);
        for (int i = 0; i < words.Length; i++) table[words[i]] = vectors[i];
        return table;
    }

    /// <summary>The smoothed inverse document frequency scikit-learn uses; it is always positive.</summary>
    public static double InverseDocumentFrequency(int documents, int frequency)
        => Math.Log((1.0 + documents) / (1.0 + frequency)) + 1.0;

    /// <summary>Combines the vectors of one document's words. A document without known words gives a zero vector.</summary>
    /// <param name="vectors">The word vectors.</param>
    /// <param name="weights">The weights of a TF-IDF weighted mean; not read otherwise.</param>
    /// <param name="aggregation">How to combine them.</param>
    /// <param name="result">Receives the document vector; must start at zero.</param>
    public static void Combine(IReadOnlyList<double[]> vectors, IReadOnlyList<double>? weights,
        Word2VecAggregation aggregation, Span<double> result)
    {
        if (vectors.Count == 0)
            return;
        if (aggregation == Word2VecAggregation.Max)
        {
            vectors[0].CopyTo(result);
            for (int v = 1; v < vectors.Count; v++)
            {
                for (int i = 0; i < result.Length; i++) result[i] = Math.Max(result[i], vectors[v][i]);
            }

            return;
        }

        double total = 0;
        for (int v = 0; v < vectors.Count; v++)
        {
            double weight = aggregation == Word2VecAggregation.TfidfWeighted
                ? (weights ?? throw new InvalidOperationException("TF-IDF weights are missing."))[v]
                : 1.0;
            total += weight;
            for (int i = 0; i < result.Length; i++) result[i] += weight * vectors[v][i];
        }

        if (aggregation == Word2VecAggregation.Sum)
            return;
        for (int i = 0; i < result.Length; i++) result[i] /= total;
    }

    public static Matrix<T> ToMatrix<T>(double[] values, int rows, int columns)
    {
        var matrix = new Matrix<T>(rows, columns);
        ConversionsHelper.FromDoubles<T>(values, matrix.AsWritableSpan());
        return matrix;
    }

    /// <summary>The words whose vectors have the highest cosine similarity with <paramref name="word"/>'s.</summary>
    public static List<(string Word, double Similarity)> MostSimilar(Dictionary<string, double[]> table, string word, int topN)
    {
        if (!table.TryGetValue(word, out var target))
            return new List<(string, double)>();

        double norm = Math.Sqrt(Dot(target, target));
        return table.Where(entry => entry.Key != word)
            .Select(entry =>
            {
                double scale = norm * Math.Sqrt(Dot(entry.Value, entry.Value));
                return (entry.Key, scale > 0 ? Dot(target, entry.Value) / scale : 0.0);
            })
            .OrderByDescending(entry => entry.Item2)
            .Take(topN)
            .ToList();
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>The options shared by every training vectorizer.</summary>
    public static void RequireTrainingOptions(int vectorSize, int windowSize, int epochs, double learningRate)
    {
        if (vectorSize < 1) throw new ArgumentException("Vector size must be at least 1.", nameof(vectorSize));
        if (windowSize < 1) throw new ArgumentException("Window size must be at least 1.", nameof(windowSize));
        if (epochs < 1) throw new ArgumentException("Epochs must be at least 1.", nameof(epochs));
        if (!(learningRate > 0) || double.IsInfinity(learningRate))
            throw new ArgumentException("Learning rate must be positive.", nameof(learningRate));
    }

    /// <summary>The options of negative sampling and hierarchical softmax; at least one must be on.</summary>
    public static void RequireSamplingOptions(int negativeSamples, bool useHierarchicalSoftmax, double subsamplingThreshold)
    {
        if (negativeSamples < 0)
            throw new ArgumentException("Negative samples must be non-negative.", nameof(negativeSamples));
        if (negativeSamples == 0 && !useHierarchicalSoftmax)
            throw new ArgumentException("Training needs negative samples, hierarchical softmax or both.", nameof(negativeSamples));
        if (!(subsamplingThreshold >= 0) || double.IsInfinity(subsamplingThreshold))
            throw new ArgumentException("The subsampling threshold must be 0 or positive.", nameof(subsamplingThreshold));
    }

    /// <summary>Checks a saved word table: distinct words, and one finite vector of the right size for each.</summary>
    public static void RequireWordTable(string[]? words, double[][]? vectors, int vectorSize)
    {
        if (words is null || words.Any(word => word is null) || words.Distinct(StringComparer.Ordinal).Count() != words.Length)
            throw new ArgumentException("The saved vocabulary is missing or holds an empty or repeated word.");
        RequireRows(vectors, words.Length, vectorSize, "word vectors");
    }

    /// <summary>Checks a saved table: the expected number of rows, each finite and of the right size.</summary>
    public static void RequireRows(double[][]? rows, int count, int width, string name)
    {
        if (rows is null || rows.Length != count
            || rows.Any(row => row is null || row.Length != width || row.Any(x => double.IsNaN(x) || double.IsInfinity(x))))
            throw new ArgumentException($"The saved {name} must be {count} rows of {width} finite numbers.");
    }

    /// <summary>Checks saved counts: one non-negative number per word.</summary>
    public static void RequireCounts(int[]? counts, int length, string name)
    {
        if (counts is null || counts.Length != length || counts.Any(count => count < 0))
            throw new ArgumentException($"The saved {name} must hold {length} non-negative counts.");
    }

    /// <summary>Checks a saved array: the expected length and only finite numbers.</summary>
    public static void RequireNumbers(double[]? values, long length, string name)
    {
        if (values is null || values.Length != length || values.Any(x => double.IsNaN(x) || double.IsInfinity(x)))
            throw new ArgumentException($"The saved {name} must hold {length} finite numbers.");
    }
}
