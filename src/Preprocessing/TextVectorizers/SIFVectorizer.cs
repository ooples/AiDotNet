using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>
/// Converts text documents to sentence embeddings using Smooth Inverse Frequency (SIF).
/// </summary>
/// <remarks>
/// <para>
/// SIF is a simple but effective method for creating sentence embeddings from word vectors.
/// It computes a weighted average of word vectors using smooth inverse frequency weights,
/// then removes the first principal component to create better sentence representations.
/// </para>
/// <para>
/// The algorithm:
/// 1. Compute weighted average: v_s = (1/|s|) * Σ (a / (a + p(w))) * v_w
/// 2. Remove first principal component: v_s = v_s - u * u^T * v_s
/// </para>
/// <para><b>For Beginners:</b> SIF creates sentence embeddings that are surprisingly good:
/// - Simple: just weighted averaging of word vectors
/// - Effective: often competitive with complex deep learning methods
/// - Fast: no neural network inference required
/// - Requires pre-trained word vectors (Word2Vec, GloVe, etc.)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SIFVectorizer<T> : TextVectorizerBase<T>
{
    private readonly double _alpha;
    private readonly bool _removePrincipalComponent;
    private readonly int _nPrincipalComponents;

    private readonly Dictionary<string, double[]> _wordVectors;
    private Dictionary<string, double>? _wordFrequencies;
    private double[][] _principalComponents = [];
    private readonly int _vectorSize;

    /// <summary>
    /// Gets the vector dimensionality.
    /// </summary>
    public int VectorSize => _vectorSize;

    /// <summary>
    /// Creates a new instance of <see cref="SIFVectorizer{T}"/>.
    /// </summary>
    /// <param name="wordVectors">Pre-trained word vectors (e.g., from Word2Vec, GloVe).</param>
    /// <param name="alpha">SIF weighting parameter. Defaults to 1e-3.</param>
    /// <param name="removePrincipalComponent">Whether to remove principal components. Defaults to true.</param>
    /// <param name="nPrincipalComponents">Number of principal components to remove. Defaults to 1.</param>
    /// <param name="lowercase">Convert all text to lowercase. Defaults to true.</param>
    /// <param name="tokenizer">Custom tokenizer function. Null for default.</param>
    /// <param name="stopWords">Words to exclude. Null for no filtering.</param>
    /// <param name="advancedTokenizer">Optional ITokenizer for subword tokenization.</param>
    public SIFVectorizer(
        Dictionary<string, double[]> wordVectors,
        double alpha = 1e-3,
        bool removePrincipalComponent = true,
        int nPrincipalComponents = 1,
        bool lowercase = true,
        Func<string, IEnumerable<string>>? tokenizer = null,
        HashSet<string>? stopWords = null,
        ITokenizer? advancedTokenizer = null)
        : base(1, 1.0, null, (1, 1), lowercase, tokenizer, stopWords, advancedTokenizer)
    {
        if (wordVectors is null || wordVectors.Count == 0)
            throw new ArgumentException("Word vectors cannot be null or empty.", nameof(wordVectors));

        _wordVectors = wordVectors;
        _vectorSize = wordVectors.Values.First().Length;
        if (wordVectors.Values.Any(v => v.Length != _vectorSize))
            throw new ArgumentException("All word vectors must have the same dimensionality.", nameof(wordVectors));
        if (!(alpha > 0))
            throw new ArgumentException("Alpha must be positive.", nameof(alpha));
        if (nPrincipalComponents < 1)
            throw new ArgumentException("Remove at least 1 component, or set removePrincipalComponent to false.", nameof(nPrincipalComponents));

        _alpha = alpha;
        _removePrincipalComponent = removePrincipalComponent;
        _nPrincipalComponents = nPrincipalComponents;
    }

    /// <inheritdoc/>
    public override bool IsFitted => _wordFrequencies is not null;

    /// <inheritdoc/>
    public override int FeatureCount => _vectorSize;

    /// <summary>
    /// Fits the SIF vectorizer by computing word frequencies and principal components.
    /// </summary>
    /// <param name="documents">The text documents to fit on.</param>
    public override void Fit(IEnumerable<string> documents)
    {
        var list = documents.ToList();
        var frequencies = new Dictionary<string, double>(StringComparer.Ordinal);
        double total = 0;
        foreach (string token in list.SelectMany(Tokenize))
        {
            frequencies.TryGetValue(token, out double count);
            frequencies[token] = count + 1;
            total++;
        }

        foreach (string word in frequencies.Keys.ToList()) frequencies[word] /= total;
        SetFitted(frequencies, [], list.Count);

        // With no more documents than components, removing them would erase every document.
        if (_removePrincipalComponent && list.Count > _nPrincipalComponents)
            _principalComponents = SingularVectors(WeightedAverages(list), _vectorSize, _nPrincipalComponents);
    }

    private void SetFitted(Dictionary<string, double> frequencies, double[][] principalComponents, int documents)
    {
        _nDocs = documents;
        _wordFrequencies = frequencies;
        _principalComponents = principalComponents;
        _vocabulary = WordVectorDocuments.IndexOf(_wordVectors.Keys.Where(frequencies.ContainsKey).ToArray());
        _featureNames = Enumerable.Range(0, _vectorSize).Select(i => $"sif_dim_{i}").ToArray();
    }

    /// <summary>The frequency-weighted averages, one row per document.</summary>
    private double[] WeightedAverages(IReadOnlyList<string> documents)
    {
        var averages = new double[checked(documents.Count * _vectorSize)];
        for (int d = 0; d < documents.Count; d++)
        {
            var row = averages.AsSpan(d * _vectorSize, _vectorSize);
            int count = 0;
            foreach (string token in Tokenize(documents[d]))
            {
                if (!_wordVectors.TryGetValue(token, out var vector))
                    continue;

                // A word the fit never saw has frequency 0 and so the full weight 1.
                double frequency = _wordFrequencies is not null && _wordFrequencies.TryGetValue(token, out double p) ? p : 0;
                double weight = _alpha / (_alpha + frequency);
                for (int i = 0; i < row.Length; i++) row[i] += weight * vector[i];
                count++;
            }

            if (count > 0)
            {
                for (int i = 0; i < row.Length; i++) row[i] /= count;
            }
        }

        return averages;
    }

    /// <summary>
    /// The first right singular vectors of the averages. The data is not centered: the common direction to remove is
    /// mostly their mean (Arora et al. 2017, Algorithm 1).
    /// </summary>
    private static double[][] SingularVectors(double[] averages, int width, int count)
    {
        int rows = averages.Length / width;
        var gram = new double[checked(width * width)];
        for (int r = 0; r < rows; r++)
        {
            var row = averages.AsSpan(r * width, width);
            for (int i = 0; i < width; i++)
            {
                double value = row[i];
                if (value == 0) continue;
                for (int j = 0; j < width; j++) gram[i * width + j] += value * row[j];
            }
        }

        var found = new List<double[]>();
        var random = RandomHelper.CreateSeededRandom(0);
        for (int c = 0; c < Math.Min(count, width); c++)
        {
            var vector = new double[width];
            for (int i = 0; i < width; i++) vector[i] = random.NextDouble() - 0.5;
            if (!Orthonormalize(vector, found)) break;

            bool inRange = true;
            for (int iteration = 0; iteration < 10000; iteration++)
            {
                var next = new double[width];
                for (int i = 0; i < width; i++) next[i] = Dot(gram.AsSpan(i * width, width), vector);
                inRange = Orthonormalize(next, found);
                if (!inRange) break;
                double change = 0;
                for (int i = 0; i < width; i++) change = Math.Max(change, Math.Abs(next[i] - vector[i]));
                vector = next;
                if (change < 1e-13) break;
            }

            // The remaining data is zero in every other direction, so there is nothing left to remove.
            if (!inRange) break;
            found.Add(vector);
        }

        return found.ToArray();
    }

    private static bool Orthonormalize(double[] vector, List<double[]> basis)
    {
        double before = Math.Sqrt(Dot(vector, vector));
        for (int pass = 0; pass < 2; pass++)
        {
            foreach (var other in basis)
            {
                double projection = Dot(vector, other);
                for (int i = 0; i < vector.Length; i++) vector[i] -= projection * other[i];
            }
        }

        double norm = Math.Sqrt(Dot(vector, vector));
        if (!(norm > 1e-12 * before)) return false;
        for (int i = 0; i < vector.Length; i++) vector[i] /= norm;
        return true;
    }

    private static double Dot(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>
    /// Transforms documents to SIF sentence embeddings.
    /// </summary>
    /// <param name="documents">The documents to transform.</param>
    /// <returns>Matrix where each row is a document's SIF embedding.</returns>
    public override Matrix<T> Transform(IEnumerable<string> documents)
    {
        if (_wordFrequencies is null)
            throw new InvalidOperationException("SIFVectorizer has not been fitted. Call Fit() or FitTransform() first.");

        var list = documents.ToList();
        var result = WeightedAverages(list);
        for (int d = 0; d < list.Count; d++)
        {
            var row = result.AsSpan(d * _vectorSize, _vectorSize);
            foreach (var component in _principalComponents)
            {
                double projection = Dot(row, component);
                for (int i = 0; i < row.Length; i++) row[i] -= projection * component[i];
            }
        }

        return WordVectorDocuments.ToMatrix<T>(result, list.Count, _vectorSize);
    }

    /// <summary>The options and fitted values, or null when it is not fitted or uses a tokenizer that cannot be saved.</summary>
    internal SIFVectorizerState? ToState()
    {
        if (_wordFrequencies is null || _tokenizer is not null || _advancedTokenizer is not null)
            return null;
        var words = _wordVectors.Keys.OrderBy(word => word, StringComparer.Ordinal).ToArray();
        var counted = _wordFrequencies.Keys.OrderBy(word => word, StringComparer.Ordinal).ToArray();
        return new SIFVectorizerState
        {
            Alpha = _alpha,
            RemovePrincipalComponent = _removePrincipalComponent,
            PrincipalComponentCount = _nPrincipalComponents,
            VectorSize = _vectorSize,
            Words = words,
            Vectors = words.Select(word => _wordVectors[word]).ToArray(),
            CountedWords = counted,
            Frequencies = counted.Select(word => _wordFrequencies[word]).ToArray(),
            PrincipalComponents = _principalComponents,
            Documents = _nDocs,
            Lowercase = _lowercase,
            StopWords = _stopWords?.OrderBy(word => word, StringComparer.Ordinal).ToArray(),
        };
    }

    /// <summary>Restores a fitted vectorizer. Throws <see cref="ArgumentException"/> when the values don't fit together.</summary>
    internal static SIFVectorizer<T> FromState(SIFVectorizerState state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        WordVectorDocuments.RequireWordTable(state.Words, state.Vectors, state.VectorSize);
        if (state.CountedWords is null || state.CountedWords.Any(word => word is null)
            || state.CountedWords.Distinct().Count() != state.CountedWords.Length)
            throw new ArgumentException("The saved word frequencies are missing or hold a repeated word.");
        WordVectorDocuments.RequireNumbers(state.Frequencies, state.CountedWords.Length, "word frequencies");
        WordVectorDocuments.RequireRows(state.PrincipalComponents, state.PrincipalComponents?.Length ?? 0, state.VectorSize,
            "principal components");
        var vectorizer = new SIFVectorizer<T>(WordVectorDocuments.VectorsByWord(state.Words, state.Vectors), state.Alpha,
            state.RemovePrincipalComponent, state.PrincipalComponentCount, state.Lowercase,
            stopWords: state.StopWords is null ? null : new HashSet<string>(state.StopWords));
        var frequencies = new Dictionary<string, double>(StringComparer.Ordinal);
        for (int i = 0; i < state.CountedWords.Length; i++) frequencies[state.CountedWords[i]] = state.Frequencies[i];
        vectorizer.SetFitted(frequencies, state.PrincipalComponents, state.Documents);
        return vectorizer;
    }
}
