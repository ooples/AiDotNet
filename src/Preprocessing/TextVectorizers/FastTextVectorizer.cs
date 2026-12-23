using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.WordVectors;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>
/// Converts text documents to dense vectors using FastText-style subword embeddings.
/// </summary>
/// <remarks>
/// <para>
/// FastText extends Word2Vec by representing each word as a bag of character n-grams.
/// This allows the model to:
/// - Handle out-of-vocabulary (OOV) words by composing subword vectors
/// - Capture morphological information (prefixes, suffixes, roots)
/// - Be more robust to spelling variations and typos
/// </para>
/// <para>
/// For example, "where" with n-grams (3,6) includes: "&lt;wh", "whe", "her", "ere", "re&gt;",
/// "&lt;whe", "wher", "here", "ere&gt;", "&lt;wher", "where", "here&gt;", "&lt;where", "where&gt;", "&lt;where&gt;"
/// </para>
/// <para><b>For Beginners:</b> FastText is Word2Vec that understands word parts:
/// - Can generate vectors for words it has never seen before
/// - "unhappiness" can be understood from "un-", "happy", "-ness" patterns
/// - Better for languages with rich morphology (German, Turkish, Finnish)
/// - Handles typos and spelling variations better than Word2Vec
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FastTextVectorizer<T> : TextVectorizerBase<T>
{
    // fastText draws its input vectors from (-1/dimension, 1/dimension).
    private const double InitialRange = 1.0;

    private readonly int _vectorSize;
    private readonly int _windowSize;
    private readonly int _minCount;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _negativeSamples;
    private readonly (int Min, int Max) _subwordNGramRange;
    private readonly int _buckets;
    private readonly Word2VecAggregation _aggregation;
    private readonly int? _randomState;
    private readonly Word2VecType _architecture;
    private readonly double _subsamplingThreshold;
    private readonly bool _useHierarchicalSoftmax;
    private readonly bool _useDynamicWindow;

    private Dictionary<string, double[]>? _wordVectors;
    private Dictionary<int, double[]> _bucketVectors = new();
    private int _fittedSeed;

    /// <summary>
    /// Gets the learned word vectors for known words.
    /// </summary>
    public Dictionary<string, double[]>? WordVectors => _wordVectors;

    /// <summary>
    /// Gets the vector dimensionality.
    /// </summary>
    public int VectorSize => _vectorSize;

    /// <summary>
    /// Creates a new instance of <see cref="FastTextVectorizer{T}"/>.
    /// </summary>
    /// <param name="vectorSize">Dimensionality of word vectors. Defaults to 100.</param>
    /// <param name="windowSize">Largest distance between a word and its context. Defaults to 5.</param>
    /// <param name="minCount">Minimum word frequency to include. Defaults to 5.</param>
    /// <param name="epochs">Number of training epochs. Defaults to 5.</param>
    /// <param name="learningRate">Initial learning rate, which falls linearly to nearly 0. Defaults to 0.05.</param>
    /// <param name="negativeSamples">Number of negative samples; 0 turns negative sampling off. Defaults to 5.</param>
    /// <param name="subwordNGramRange">Character n-gram range for subwords. Defaults to (3, 6); a maximum of 0 turns
    /// subwords off.</param>
    /// <param name="buckets">Number of hash buckets for subwords. Defaults to 2000000. Only buckets that occur take memory.</param>
    /// <param name="aggregation">How to combine word vectors into document vectors. Defaults to Mean.</param>
    /// <param name="lowercase">Convert all text to lowercase. Defaults to true.</param>
    /// <param name="randomState">Random seed for reproducibility. Null for random.</param>
    /// <param name="tokenizer">Custom tokenizer function. Null for default.</param>
    /// <param name="stopWords">Words to exclude. Null for no filtering.</param>
    /// <param name="advancedTokenizer">Optional ITokenizer for subword tokenization.</param>
    /// <param name="architecture">Skip-gram (default) or CBOW.</param>
    /// <param name="subsamplingThreshold">Frequent words are skipped at random above this share of the corpus; 0 keeps
    /// every word. Defaults to 1e-4.</param>
    /// <param name="useHierarchicalSoftmax">Also train with hierarchical softmax. Defaults to false.</param>
    /// <param name="useDynamicWindow">Draw each window's size between 1 and <paramref name="windowSize"/>, so near words
    /// count more. Defaults to true.</param>
    public FastTextVectorizer(
        int vectorSize = 100,
        int windowSize = 5,
        int minCount = 5,
        int epochs = 5,
        double learningRate = 0.05,
        int negativeSamples = 5,
        (int Min, int Max)? subwordNGramRange = null,
        int buckets = 2000000,
        Word2VecAggregation aggregation = Word2VecAggregation.Mean,
        bool lowercase = true,
        int? randomState = null,
        Func<string, IEnumerable<string>>? tokenizer = null,
        HashSet<string>? stopWords = null,
        ITokenizer? advancedTokenizer = null,
        Word2VecType architecture = Word2VecType.SkipGram,
        double subsamplingThreshold = 1e-4,
        bool useHierarchicalSoftmax = false,
        bool useDynamicWindow = true)
        : base(minCount, 1.0, null, (1, 1), lowercase, tokenizer, stopWords, advancedTokenizer)
    {
        WordVectorDocuments.RequireTrainingOptions(vectorSize, windowSize, epochs, learningRate);
        WordVectorDocuments.RequireSamplingOptions(negativeSamples, useHierarchicalSoftmax, subsamplingThreshold);
        if (buckets < 1)
            throw new ArgumentOutOfRangeException(nameof(buckets), "Buckets must be at least 1.");
        var range = subwordNGramRange ?? (3, 6);
        if (range.Item2 != 0 && (range.Item1 < 1 || range.Item2 < range.Item1))
            throw new ArgumentException("The subword range needs 1 <= Min <= Max, or Max = 0 for no subwords.", nameof(subwordNGramRange));
        if (aggregation == Word2VecAggregation.TfidfWeighted)
            throw new NotSupportedException("TfidfWeighted aggregation is not supported by FastTextVectorizer.");

        _vectorSize = vectorSize;
        _windowSize = windowSize;
        _minCount = minCount;
        _epochs = epochs;
        _learningRate = learningRate;
        _negativeSamples = negativeSamples;
        _subwordNGramRange = range;
        _buckets = buckets;
        _aggregation = aggregation;
        _randomState = randomState;
        _architecture = architecture;
        _subsamplingThreshold = subsamplingThreshold;
        _useHierarchicalSoftmax = useHierarchicalSoftmax;
        _useDynamicWindow = useDynamicWindow;
    }

    /// <inheritdoc/>
    public override bool IsFitted => _wordVectors is not null;

    /// <inheritdoc/>
    public override int FeatureCount => _vectorSize;

    /// <summary>
    /// Trains FastText embeddings on the corpus. Each document is one sentence: windows don't cross documents.
    /// </summary>
    /// <param name="documents">The text documents to train on.</param>
    public override void Fit(IEnumerable<string> documents)
    {
        var tokens = documents.Select(document => Tokenize(document).ToList()).ToList();
        var (words, counts, index) = WordVectorDocuments.Vocabulary(tokens, _minCount);
        int seed = _randomState ?? RandomHelper.CreateSecureRandom().Next();

        // A word's rows are its own vector and one row per n-gram. Buckets no word uses would only hold their random
        // start, so they get no row; StartOfBucket gives the same start again when an unknown word needs one.
        var rowOfBucket = new Dictionary<int, int>();
        var bucketOrder = new List<int>();
        var features = new int[words.Length][];
        for (int word = 0; word < words.Length; word++)
        {
            var rows = new List<int> { word };
            foreach (int bucket in Buckets(words[word]))
            {
                if (!rowOfBucket.TryGetValue(bucket, out int row))
                {
                    row = words.Length + bucketOrder.Count;
                    rowOfBucket[bucket] = row;
                    bucketOrder.Add(bucket);
                }

                rows.Add(row);
            }

            features[word] = rows.ToArray();
        }

        var input = new double[checked((words.Length + bucketOrder.Count) * _vectorSize)];
        WordVectorTrainer.FillUniform(input.AsSpan(0, words.Length * _vectorSize), _vectorSize, InitialRange,
            RandomHelper.CreateSeededRandom(unchecked(seed + 1)));
        for (int b = 0; b < bucketOrder.Count; b++)
            StartOfBucket(seed, bucketOrder[b]).CopyTo(input, (words.Length + b) * _vectorSize);

        var trainer = new WordVectorTrainer(new WordVectorSettings
        {
            Objective = _architecture == Word2VecType.CBOW ? WordVectorObjective.ContinuousBagOfWords : WordVectorObjective.SkipGram,
            Dimension = _vectorSize,
            Window = _windowSize,
            DynamicWindow = _useDynamicWindow,
            NegativeSamples = _negativeSamples,
            HierarchicalSoftmax = _useHierarchicalSoftmax,
            SubsamplingThreshold = _subsamplingThreshold,
            NoisePower = 0.5,
            FastTextConvention = true,
            Epochs = _epochs,
            LearningRate = _learningRate,
            InitialRange = InitialRange,
            Seed = seed,
        }, counts, features, input);
        trainer.Train(tokens.Select(document => WordVectorDocuments.Ids(document, index)).ToList());

        double[] Row(int row) => trainer.Input.AsSpan(row * _vectorSize, _vectorSize).ToArray();
        var vectors = features.Select(rows => Mean(rows.Select(Row).ToList())).ToArray();
        var buckets = bucketOrder.ToDictionary(bucket => bucket, bucket => Row(rowOfBucket[bucket]));
        SetFitted(words, vectors, buckets, seed, tokens.Count);
    }

    private void SetFitted(string[] words, double[][] vectors, Dictionary<int, double[]> buckets, int seed, int documents)
    {
        _nDocs = documents;
        _vocabulary = WordVectorDocuments.IndexOf(words);
        _featureNames = Enumerable.Range(0, _vectorSize).Select(i => $"fasttext_dim_{i}").ToArray();
        _wordVectors = WordVectorDocuments.VectorsByWord(words, vectors);
        _bucketVectors = buckets;
        _fittedSeed = seed;
    }

    private int[] Buckets(string word) => WordSubwords.Buckets(word, _subwordNGramRange.Min, _subwordNGramRange.Max, _buckets);

    private double[] StartOfBucket(int seed, int bucket)
        => WordVectorTrainer.UniformRows(1, _vectorSize, InitialRange,
            RandomHelper.CreateSeededRandom(StableHash.Seed($"{seed}/{bucket}")));

    private double[] Mean(IReadOnlyList<double[]> vectors)
    {
        var mean = new double[_vectorSize];
        WordVectorDocuments.Combine(vectors, null, Word2VecAggregation.Mean, mean);
        return mean;
    }

    /// <summary>
    /// Gets the vector for any word: a known word's learned vector, or the mean of an unknown word's n-gram vectors.
    /// </summary>
    /// <param name="word">The word to look up.</param>
    /// <returns>The word vector; zeros for an unknown word without n-grams.</returns>
    public double[] GetWordVector(string word)
    {
        if (_wordVectors is null)
            throw new InvalidOperationException("FastTextVectorizer has not been fitted.");

        string key = _lowercase ? word.ToLowerInvariant() : word;
        return _wordVectors.TryGetValue(key, out var known)
            ? known
            : Mean(Buckets(key).Select(bucket =>
                _bucketVectors.TryGetValue(bucket, out var vector) ? vector : StartOfBucket(_fittedSeed, bucket)).ToList());
    }

    /// <summary>
    /// Transforms documents to dense vectors by combining their word vectors, unknown words included.
    /// </summary>
    /// <param name="documents">The documents to transform.</param>
    /// <returns>One row per document; an empty document gives a zero row.</returns>
    public override Matrix<T> Transform(IEnumerable<string> documents)
    {
        if (_wordVectors is null)
            throw new InvalidOperationException("FastTextVectorizer has not been fitted. Call Fit() or FitTransform() first.");

        var list = documents.ToList();
        var result = new double[checked(list.Count * _vectorSize)];
        for (int d = 0; d < list.Count; d++)
        {
            WordVectorDocuments.Combine(Tokenize(list[d]).Select(GetWordVector).ToList(), null, _aggregation,
                result.AsSpan(d * _vectorSize, _vectorSize));
        }

        return WordVectorDocuments.ToMatrix<T>(result, list.Count, _vectorSize);
    }

    /// <summary>The options and fitted values, or null when it is not fitted or uses a tokenizer that cannot be saved.</summary>
    internal FastTextVectorizerState? ToState()
    {
        if (_wordVectors is null || _vocabulary is null || _tokenizer is not null || _advancedTokenizer is not null)
            return null;
        var words = _vocabulary.OrderBy(entry => entry.Value).Select(entry => entry.Key).ToArray();
        var buckets = _bucketVectors.Keys.OrderBy(bucket => bucket).ToArray();
        return new FastTextVectorizerState
        {
            VectorSize = _vectorSize,
            WindowSize = _windowSize,
            MinCount = _minCount,
            Epochs = _epochs,
            LearningRate = _learningRate,
            NegativeSamples = _negativeSamples,
            MinSubwordLength = _subwordNGramRange.Min,
            MaxSubwordLength = _subwordNGramRange.Max,
            BucketCount = _buckets,
            Aggregation = _aggregation,
            RandomState = _randomState,
            Architecture = _architecture,
            SubsamplingThreshold = _subsamplingThreshold,
            UseHierarchicalSoftmax = _useHierarchicalSoftmax,
            UseDynamicWindow = _useDynamicWindow,
            Words = words,
            Vectors = words.Select(word => _wordVectors[word]).ToArray(),
            Buckets = buckets,
            BucketVectors = buckets.Select(bucket => _bucketVectors[bucket]).ToArray(),
            FittedSeed = _fittedSeed,
            Documents = _nDocs,
            Lowercase = _lowercase,
            StopWords = _stopWords?.OrderBy(word => word, StringComparer.Ordinal).ToArray(),
        };
    }

    /// <summary>Restores a fitted vectorizer. Throws <see cref="ArgumentException"/> when the values don't fit together.</summary>
    internal static FastTextVectorizer<T> FromState(FastTextVectorizerState state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        var vectorizer = new FastTextVectorizer<T>(state.VectorSize, state.WindowSize, state.MinCount, state.Epochs,
            state.LearningRate, state.NegativeSamples, (state.MinSubwordLength, state.MaxSubwordLength), state.BucketCount,
            state.Aggregation, state.Lowercase, state.RandomState,
            stopWords: state.StopWords is null ? null : new HashSet<string>(state.StopWords),
            architecture: state.Architecture, subsamplingThreshold: state.SubsamplingThreshold,
            useHierarchicalSoftmax: state.UseHierarchicalSoftmax, useDynamicWindow: state.UseDynamicWindow);
        WordVectorDocuments.RequireWordTable(state.Words, state.Vectors, state.VectorSize);
        if (state.Buckets is null || state.Buckets.Distinct().Count() != state.Buckets.Length
            || state.Buckets.Any(bucket => bucket < 0 || bucket >= state.BucketCount))
            throw new ArgumentException("The saved subword buckets are missing, repeated or out of range.");
        WordVectorDocuments.RequireRows(state.BucketVectors, state.Buckets.Length, state.VectorSize, "subword vectors");
        var buckets = new Dictionary<int, double[]>();
        for (int i = 0; i < state.Buckets.Length; i++) buckets[state.Buckets[i]] = state.BucketVectors[i];
        vectorizer.SetFitted(state.Words, state.Vectors, buckets, state.FittedSeed, state.Documents);
        return vectorizer;
    }
}
