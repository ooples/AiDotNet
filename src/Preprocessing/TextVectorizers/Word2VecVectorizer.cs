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
/// Converts text documents to dense vectors using Word2Vec-style word embeddings.
/// </summary>
/// <remarks>
/// <para>
/// Word2Vec learns dense vector representations of words where semantically similar words
/// have similar vectors. This vectorizer trains word embeddings and represents documents
/// as the average (or weighted average) of their word vectors.
/// </para>
/// <para>
/// Two architectures are supported:
/// - CBOW (Continuous Bag of Words): Predicts target word from context
/// - Skip-gram: Predicts context words from target word
/// </para>
/// <para><b>For Beginners:</b> Word2Vec captures word meaning in numbers:
/// - "king" - "man" + "woman" ≈ "queen" (famous example)
/// - Similar words have similar vectors
/// - Documents become the average of their word vectors
/// - Much smaller dimensions than bag-of-words (typically 100-300)
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Word2VecVectorizer<T> : TextVectorizerBase<T>
{
    private readonly int _vectorSize;
    private readonly int _windowSize;
    private readonly int _minCount;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _negativeSamples;
    private readonly Word2VecType _architecture;
    private readonly Word2VecAggregation _aggregation;
    private readonly int? _randomState;
    private readonly double _subsamplingThreshold;
    private readonly bool _useHierarchicalSoftmax;
    private readonly bool _useDynamicWindow;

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
    /// Creates a new instance of <see cref="Word2VecVectorizer{T}"/>.
    /// </summary>
    /// <param name="vectorSize">Dimensionality of word vectors. Defaults to 100.</param>
    /// <param name="windowSize">Largest distance between a word and its context. Defaults to 5.</param>
    /// <param name="minCount">Minimum word frequency to include. Defaults to 5.</param>
    /// <param name="epochs">Number of training passes. Defaults to 5.</param>
    /// <param name="learningRate">Initial learning rate, which falls linearly to nearly 0. Null for the official
    /// default: 0.025 for skip-gram, 0.05 for CBOW.</param>
    /// <param name="negativeSamples">Number of negative samples; 0 turns negative sampling off. Defaults to 5.</param>
    /// <param name="architecture">Skip-gram (default) or CBOW.</param>
    /// <param name="aggregation">How to combine word vectors into document vectors. Defaults to Mean.</param>
    /// <param name="lowercase">Convert all text to lowercase. Defaults to true.</param>
    /// <param name="randomState">Random seed for reproducibility. Null for random.</param>
    /// <param name="tokenizer">Custom tokenizer function. Null for default.</param>
    /// <param name="stopWords">Words to exclude. Null for no filtering.</param>
    /// <param name="advancedTokenizer">Optional ITokenizer for subword tokenization.</param>
    /// <param name="subsamplingThreshold">Frequent words are skipped at random above this share of the corpus; 0 keeps
    /// every word. Defaults to 1e-3.</param>
    /// <param name="useHierarchicalSoftmax">Also train with hierarchical softmax. Defaults to false.</param>
    /// <param name="useDynamicWindow">Draw each window's size between 1 and <paramref name="windowSize"/>, so near words
    /// count more. Defaults to true.</param>
    public Word2VecVectorizer(
        int vectorSize = 100,
        int windowSize = 5,
        int minCount = 5,
        int epochs = 5,
        double? learningRate = null,
        int negativeSamples = 5,
        Word2VecType architecture = Word2VecType.SkipGram,
        Word2VecAggregation aggregation = Word2VecAggregation.Mean,
        bool lowercase = true,
        int? randomState = null,
        Func<string, IEnumerable<string>>? tokenizer = null,
        HashSet<string>? stopWords = null,
        ITokenizer? advancedTokenizer = null,
        double subsamplingThreshold = 1e-3,
        bool useHierarchicalSoftmax = false,
        bool useDynamicWindow = true)
        : base(minCount, 1.0, null, (1, 1), lowercase, tokenizer, stopWords, advancedTokenizer)
    {
        double rate = learningRate ?? (architecture == Word2VecType.CBOW ? 0.05 : 0.025);
        WordVectorDocuments.RequireTrainingOptions(vectorSize, windowSize, epochs, rate);
        WordVectorDocuments.RequireSamplingOptions(negativeSamples, useHierarchicalSoftmax, subsamplingThreshold);

        _vectorSize = vectorSize;
        _windowSize = windowSize;
        _minCount = minCount;
        _epochs = epochs;
        _learningRate = rate;
        _negativeSamples = negativeSamples;
        _architecture = architecture;
        _aggregation = aggregation;
        _randomState = randomState;
        _subsamplingThreshold = subsamplingThreshold;
        _useHierarchicalSoftmax = useHierarchicalSoftmax;
        _useDynamicWindow = useDynamicWindow;
    }

    /// <inheritdoc/>
    public override bool IsFitted => _wordVectors is not null;

    /// <inheritdoc/>
    public override int FeatureCount => _vectorSize;

    /// <summary>
    /// Trains Word2Vec embeddings on the corpus. Each document is one sentence: windows don't cross documents.
    /// </summary>
    /// <param name="documents">The text documents to train on.</param>
    public override void Fit(IEnumerable<string> documents)
    {
        var tokens = documents.Select(document => Tokenize(document).ToList()).ToList();
        var (words, counts, index) = WordVectorDocuments.Vocabulary(tokens, _minCount);
        int seed = _randomState ?? RandomHelper.CreateSecureRandom().Next();
        var settings = new WordVectorSettings
        {
            Objective = _architecture == Word2VecType.CBOW ? WordVectorObjective.ContinuousBagOfWords : WordVectorObjective.SkipGram,
            Dimension = _vectorSize,
            Window = _windowSize,
            DynamicWindow = _useDynamicWindow,
            NegativeSamples = _negativeSamples,
            HierarchicalSoftmax = _useHierarchicalSoftmax,
            SubsamplingThreshold = _subsamplingThreshold,
            Epochs = _epochs,
            LearningRate = _learningRate,
            Seed = seed,
        };
        var input = WordVectorTrainer.UniformRows(words.Length, _vectorSize, settings.InitialRange,
            RandomHelper.CreateSeededRandom(unchecked(seed + 1)));
        var trainer = new WordVectorTrainer(settings, counts, null, input);
        trainer.Train(tokens.Select(document => WordVectorDocuments.Ids(document, index)).ToList());

        var vectors = Enumerable.Range(0, words.Length)
            .Select(word => trainer.Input.AsSpan(word * _vectorSize, _vectorSize).ToArray()).ToArray();
        SetFitted(words, vectors, WordVectorDocuments.DocumentFrequency(tokens, index), tokens.Count);
    }

    private void SetFitted(string[] words, double[][] vectors, int[] documentFrequency, int documents)
    {
        _nDocs = documents;
        _vocabulary = WordVectorDocuments.IndexOf(words);
        _featureNames = Enumerable.Range(0, _vectorSize).Select(i => $"w2v_dim_{i}").ToArray();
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
            throw new InvalidOperationException("Word2VecVectorizer has not been fitted. Call Fit() or FitTransform() first.");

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
            _wordVectors ?? throw new InvalidOperationException("Word2VecVectorizer has not been fitted."),
            _lowercase ? word.ToLowerInvariant() : word, topN);

    /// <summary>The options and fitted values, or null when it is not fitted or uses a tokenizer that cannot be saved.</summary>
    internal Word2VecVectorizerState? ToState()
    {
        if (_wordVectors is null || _vocabulary is null || _tokenizer is not null || _advancedTokenizer is not null)
            return null;
        var words = _vocabulary.OrderBy(entry => entry.Value).Select(entry => entry.Key).ToArray();
        return new Word2VecVectorizerState
        {
            VectorSize = _vectorSize,
            WindowSize = _windowSize,
            MinCount = _minCount,
            Epochs = _epochs,
            LearningRate = _learningRate,
            NegativeSamples = _negativeSamples,
            Architecture = _architecture,
            Aggregation = _aggregation,
            RandomState = _randomState,
            SubsamplingThreshold = _subsamplingThreshold,
            UseHierarchicalSoftmax = _useHierarchicalSoftmax,
            UseDynamicWindow = _useDynamicWindow,
            Words = words,
            Vectors = words.Select(word => _wordVectors[word]).ToArray(),
            DocumentFrequency = _documentFrequency,
            Documents = _nDocs,
            Lowercase = _lowercase,
            StopWords = _stopWords?.OrderBy(word => word, StringComparer.Ordinal).ToArray(),
        };
    }

    /// <summary>Restores a fitted vectorizer. Throws <see cref="ArgumentException"/> when the values don't fit together.</summary>
    internal static Word2VecVectorizer<T> FromState(Word2VecVectorizerState state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        var vectorizer = new Word2VecVectorizer<T>(state.VectorSize, state.WindowSize, state.MinCount, state.Epochs,
            state.LearningRate, state.NegativeSamples, state.Architecture, state.Aggregation, state.Lowercase, state.RandomState,
            stopWords: state.StopWords is null ? null : new HashSet<string>(state.StopWords),
            subsamplingThreshold: state.SubsamplingThreshold, useHierarchicalSoftmax: state.UseHierarchicalSoftmax,
            useDynamicWindow: state.UseDynamicWindow);
        WordVectorDocuments.RequireWordTable(state.Words, state.Vectors, state.VectorSize);
        WordVectorDocuments.RequireCounts(state.DocumentFrequency, state.Words.Length, "document frequencies");
        vectorizer.SetFitted(state.Words, state.Vectors, state.DocumentFrequency, state.Documents);
        return vectorizer;
    }
}
