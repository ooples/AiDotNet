using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.WordVectors;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>
/// Converts text documents to dense vectors using GloVe-style word embeddings.
/// </summary>
/// <remarks>
/// <para>
/// GloVe (Global Vectors for Word Representation) learns word vectors by factorizing
/// the word-word co-occurrence matrix. Unlike Word2Vec which uses local context windows,
/// GloVe leverages global corpus statistics for potentially better embeddings.
/// </para>
/// <para>
/// The objective function is:
/// <code>
/// J = Σ f(Xij) * (wi · wj + bi + bj - log(Xij))²
/// </code>
/// Where Xij is the co-occurrence count and f is a weighting function.
/// </para>
/// <para><b>For Beginners:</b> GloVe combines the best of both worlds:
/// - Uses global word co-occurrence statistics (like LSA)
/// - Produces dense vectors (like Word2Vec)
/// - Often produces high-quality embeddings with less training time
/// - The resulting word relationships are mathematically meaningful
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GloVeVectorizer<T> : TextVectorizerBase<T>
{
    private readonly int _vectorSize;
    private readonly int _windowSize;
    private readonly int _minCount;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly double _xMax;
    private readonly double _alpha;
    private readonly Word2VecAggregation _aggregation;
    private readonly int? _randomState;
    private readonly bool _symmetric;
    private readonly double _gradientClip;

    private Dictionary<string, double[]>? _wordVectors;
    private int[] _documentFrequency = [];

    /// <summary>
    /// Gets the learned word vectors.
    /// </summary>
    public Dictionary<string, double[]>? WordVectors => _wordVectors;

    /// <summary>
    /// Gets the vector dimensionality.
    /// </summary>
    public int VectorSize => _vectorSize;

    /// <summary>
    /// Creates a new instance of <see cref="GloVeVectorizer{T}"/>.
    /// </summary>
    /// <param name="vectorSize">Dimensionality of word vectors. Defaults to 100.</param>
    /// <param name="windowSize">Context window size for co-occurrence. Defaults to 10.</param>
    /// <param name="minCount">Minimum word frequency to include. Defaults to 5.</param>
    /// <param name="epochs">Number of training epochs. Defaults to 25.</param>
    /// <param name="learningRate">Learning rate for AdaGrad. Defaults to 0.05.</param>
    /// <param name="xMax">Maximum co-occurrence count for weighting. Defaults to 100.</param>
    /// <param name="alpha">Power for weighting function. Defaults to 0.75.</param>
    /// <param name="aggregation">How to combine word vectors into document vectors. Defaults to Mean.</param>
    /// <param name="lowercase">Convert all text to lowercase. Defaults to true.</param>
    /// <param name="randomState">Random seed for reproducibility. Null for random.</param>
    /// <param name="tokenizer">Custom tokenizer function. Null for default.</param>
    /// <param name="stopWords">Words to exclude. Null for no filtering.</param>
    /// <param name="advancedTokenizer">Optional ITokenizer for subword tokenization.</param>
    /// <param name="symmetric">Count the words on both sides (default) or only those to the left.</param>
    /// <param name="gradientClip">Largest size of one gradient value. Defaults to 100, as in the official program.</param>
    public GloVeVectorizer(
        int vectorSize = 100,
        int windowSize = 10,
        int minCount = 5,
        int epochs = 25,
        double learningRate = 0.05,
        double xMax = 100,
        double alpha = 0.75,
        Word2VecAggregation aggregation = Word2VecAggregation.Mean,
        bool lowercase = true,
        int? randomState = null,
        Func<string, IEnumerable<string>>? tokenizer = null,
        HashSet<string>? stopWords = null,
        ITokenizer? advancedTokenizer = null,
        bool symmetric = true,
        double gradientClip = 100)
        : base(minCount, 1.0, null, (1, 1), lowercase, tokenizer, stopWords, advancedTokenizer)
    {
        WordVectorDocuments.RequireTrainingOptions(vectorSize, windowSize, epochs, learningRate);
        if (!(xMax > 0)) throw new ArgumentException("xMax must be positive.", nameof(xMax));
        if (!(alpha >= 0)) throw new ArgumentException("Alpha must be 0 or positive.", nameof(alpha));
        if (!(gradientClip > 0)) throw new ArgumentException("The gradient clip must be positive.", nameof(gradientClip));

        _vectorSize = vectorSize;
        _windowSize = windowSize;
        _minCount = minCount;
        _epochs = epochs;
        _learningRate = learningRate;
        _xMax = xMax;
        _alpha = alpha;
        _aggregation = aggregation;
        _randomState = randomState;
        _symmetric = symmetric;
        _gradientClip = gradientClip;
    }

    /// <inheritdoc/>
    public override bool IsFitted => _wordVectors is not null;

    /// <inheritdoc/>
    public override int FeatureCount => _vectorSize;

    /// <summary>
    /// Trains GloVe embeddings on the corpus. Windows don't cross documents.
    /// </summary>
    /// <param name="documents">The text documents to train on.</param>
    public override void Fit(IEnumerable<string> documents)
    {
        var tokens = documents.Select(document => Tokenize(document).ToList()).ToList();
        var (words, _, index) = WordVectorDocuments.Vocabulary(tokens, _minCount);
        var trainer = new GloVeTrainer(new GloVeSettings
        {
            Dimension = _vectorSize,
            Window = _windowSize,
            Symmetric = _symmetric,
            Epochs = _epochs,
            LearningRate = _learningRate,
            XMax = _xMax,
            Alpha = _alpha,
            GradientClip = _gradientClip,
            Seed = _randomState ?? RandomHelper.CreateSecureRandom().Next(),
        }, words.Length);
        trainer.Train(GloVeTrainer.Count(tokens.Select(document => WordVectorDocuments.Ids(document, index)), words.Length,
            _windowSize, _symmetric));
        SetFitted(words, Enumerable.Range(0, words.Length).Select(trainer.Vector).ToArray(),
            WordVectorDocuments.DocumentFrequency(tokens, index), tokens.Count);
    }

    private void SetFitted(string[] words, double[][] vectors, int[] documentFrequency, int documents)
    {
        _nDocs = documents;
        _vocabulary = WordVectorDocuments.IndexOf(words);
        _featureNames = Enumerable.Range(0, _vectorSize).Select(i => $"glove_dim_{i}").ToArray();
        _wordVectors = WordVectorDocuments.VectorsByWord(words, vectors);
        _documentFrequency = documentFrequency;
    }

    /// <summary>
    /// Transforms documents to dense vectors by combining their word vectors.
    /// </summary>
    /// <param name="documents">The documents to transform.</param>
    /// <returns>One row per document; a document without known words gives a zero row.</returns>
    public override Matrix<T> Transform(IEnumerable<string> documents)
    {
        if (_wordVectors is null || _vocabulary is null)
            throw new InvalidOperationException("GloVeVectorizer has not been fitted. Call Fit() or FitTransform() first.");

        var list = documents.ToList();
        var result = new double[checked(list.Count * _vectorSize)];
        for (int d = 0; d < list.Count; d++)
        {
            var known = Tokenize(list[d]).Where(_wordVectors.ContainsKey).ToList();
            WordVectorDocuments.Combine(known.Select(token => _wordVectors[token]).ToList(),
                known.Select(token => WordVectorDocuments.InverseDocumentFrequency(_nDocs, _documentFrequency[_vocabulary[token]])).ToList(),
                _aggregation, result.AsSpan(d * _vectorSize, _vectorSize));
        }

        return WordVectorDocuments.ToMatrix<T>(result, list.Count, _vectorSize);
    }

    /// <summary>
    /// Gets the vector for a specific word.
    /// </summary>
    /// <param name="word">The word to look up.</param>
    /// <returns>The word vector, or null if not in vocabulary.</returns>
    public double[]? GetWordVector(string word)
        => _wordVectors is not null && _wordVectors.TryGetValue(_lowercase ? word.ToLowerInvariant() : word, out var vector)
            ? vector
            : null;

    /// <summary>
    /// Finds the most similar words to a given word.
    /// </summary>
    /// <param name="word">The target word.</param>
    /// <param name="topN">Number of similar words to return.</param>
    /// <returns>List of (word, similarity) tuples.</returns>
    public List<(string Word, double Similarity)> MostSimilar(string word, int topN = 10)
        => WordVectorDocuments.MostSimilar(
            _wordVectors ?? throw new InvalidOperationException("GloVeVectorizer has not been fitted."),
            _lowercase ? word.ToLowerInvariant() : word, topN);

    /// <summary>The options and fitted values, or null when it is not fitted or uses a tokenizer that cannot be saved.</summary>
    internal GloVeVectorizerState? ToState()
    {
        if (_wordVectors is null || _vocabulary is null || _tokenizer is not null || _advancedTokenizer is not null)
            return null;
        var words = _vocabulary.OrderBy(entry => entry.Value).Select(entry => entry.Key).ToArray();
        return new GloVeVectorizerState
        {
            VectorSize = _vectorSize,
            WindowSize = _windowSize,
            MinCount = _minCount,
            Epochs = _epochs,
            LearningRate = _learningRate,
            XMax = _xMax,
            Alpha = _alpha,
            Aggregation = _aggregation,
            RandomState = _randomState,
            Symmetric = _symmetric,
            GradientClip = _gradientClip,
            Words = words,
            Vectors = words.Select(word => _wordVectors[word]).ToArray(),
            DocumentFrequency = _documentFrequency,
            Documents = _nDocs,
            Lowercase = _lowercase,
            StopWords = _stopWords?.OrderBy(word => word, StringComparer.Ordinal).ToArray(),
        };
    }

    /// <summary>Restores a fitted vectorizer. Throws <see cref="ArgumentException"/> when the values don't fit together.</summary>
    internal static GloVeVectorizer<T> FromState(GloVeVectorizerState state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        var vectorizer = new GloVeVectorizer<T>(state.VectorSize, state.WindowSize, state.MinCount, state.Epochs,
            state.LearningRate, state.XMax, state.Alpha, state.Aggregation, state.Lowercase, state.RandomState,
            stopWords: state.StopWords is null ? null : new HashSet<string>(state.StopWords),
            symmetric: state.Symmetric, gradientClip: state.GradientClip);
        WordVectorDocuments.RequireWordTable(state.Words, state.Vectors, state.VectorSize);
        WordVectorDocuments.RequireCounts(state.DocumentFrequency, state.Words.Length, "document frequencies");
        vectorizer.SetFitted(state.Words, state.Vectors, state.DocumentFrequency, state.Documents);
        return vectorizer;
    }
}
