using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.WordVectors;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>
/// Converts text documents to dense vectors using Doc2Vec (Paragraph Vector).
/// </summary>
/// <remarks>
/// <para>
/// Doc2Vec extends Word2Vec to learn fixed-length representations for documents.
/// Two architectures are supported:
/// - PV-DM (Distributed Memory): Uses document vector with context words to predict target, averaged or side by side
/// - PV-DBOW (Distributed Bag of Words): Uses document vector alone to predict words
/// </para>
/// <para>
/// Unlike Word2Vec averaging, Doc2Vec learns document-specific vectors that capture
/// document-level semantics beyond just word averages.
/// </para>
/// <para><b>For Beginners:</b> Doc2Vec is Word2Vec for whole documents:
/// - Each document gets its own unique learned vector
/// - Captures document meaning, not just word averages
/// - Great for document similarity, classification, and clustering
/// - Better than averaging word vectors for longer documents
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class Doc2VecVectorizer<T> : TextVectorizerBase<T>
{
    private readonly int _vectorSize;
    private readonly int _windowSize;
    private readonly int _minCount;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _negativeSamples;
    private readonly Doc2VecArchitecture _architecture;
    private readonly int? _randomState;
    private readonly int _inferenceEpochs;
    private readonly double _subsamplingThreshold;
    private readonly bool _useHierarchicalSoftmax;
    private readonly bool _useDynamicWindow;

    private Dictionary<string, double[]>? _wordVectors;
    private Dictionary<int, double[]>? _docVectors;
    private double[] _counts = [];
    private double[] _input = [];
    private double[] _output = [];
    private double[] _nodeOutput = [];
    private int _fittedSeed;

    /// <summary>
    /// Gets the learned word vectors. PV-DBOW has no input word vectors, so its softmax weights are returned.
    /// </summary>
    public Dictionary<string, double[]>? WordVectors => _wordVectors;

    /// <summary>
    /// Gets the learned document vectors (indexed by training order).
    /// </summary>
    public Dictionary<int, double[]>? DocVectors => _docVectors;

    /// <summary>
    /// Gets the vector dimensionality.
    /// </summary>
    public int VectorSize => _vectorSize;

    /// <summary>
    /// Creates a new instance of <see cref="Doc2VecVectorizer{T}"/>.
    /// </summary>
    /// <param name="vectorSize">Dimensionality of document vectors. Defaults to 100.</param>
    /// <param name="windowSize">Largest distance between a word and its context. Defaults to 5.</param>
    /// <param name="minCount">Minimum word frequency to include. Defaults to 5.</param>
    /// <param name="epochs">Number of training epochs. Defaults to 10.</param>
    /// <param name="learningRate">Initial learning rate, which falls linearly to nearly 0. Defaults to 0.025.</param>
    /// <param name="negativeSamples">Number of negative samples; 0 turns negative sampling off. Defaults to 5.</param>
    /// <param name="architecture">Doc2Vec architecture. Defaults to PV_DM.</param>
    /// <param name="lowercase">Convert all text to lowercase. Defaults to true.</param>
    /// <param name="randomState">Random seed for reproducibility. Null for random.</param>
    /// <param name="tokenizer">Custom tokenizer function. Null for default.</param>
    /// <param name="stopWords">Words to exclude. Null for no filtering.</param>
    /// <param name="advancedTokenizer">Optional ITokenizer for subword tokenization.</param>
    /// <param name="inferenceEpochs">Number of passes when a new document's vector is inferred. Null for
    /// <paramref name="epochs"/>.</param>
    /// <param name="subsamplingThreshold">Frequent words are skipped at random above this share of the corpus; 0 (default)
    /// keeps every word, as the paper does.</param>
    /// <param name="useHierarchicalSoftmax">Also train with hierarchical softmax, the paper's method. Defaults to false.</param>
    /// <param name="useDynamicWindow">Draw each window's size between 1 and <paramref name="windowSize"/>. Concatenation
    /// always reads the full window. Defaults to false, as in the paper.</param>
    public Doc2VecVectorizer(
        int vectorSize = 100,
        int windowSize = 5,
        int minCount = 5,
        int epochs = 10,
        double learningRate = 0.025,
        int negativeSamples = 5,
        Doc2VecArchitecture architecture = Doc2VecArchitecture.PV_DM,
        bool lowercase = true,
        int? randomState = null,
        Func<string, IEnumerable<string>>? tokenizer = null,
        HashSet<string>? stopWords = null,
        ITokenizer? advancedTokenizer = null,
        int? inferenceEpochs = null,
        double subsamplingThreshold = 0,
        bool useHierarchicalSoftmax = false,
        bool useDynamicWindow = false)
        : base(minCount, 1.0, null, (1, 1), lowercase, tokenizer, stopWords, advancedTokenizer)
    {
        WordVectorDocuments.RequireTrainingOptions(vectorSize, windowSize, epochs, learningRate);
        WordVectorDocuments.RequireSamplingOptions(negativeSamples, useHierarchicalSoftmax, subsamplingThreshold);
        if (inferenceEpochs is < 1)
            throw new ArgumentException("Inference epochs must be at least 1.", nameof(inferenceEpochs));

        _vectorSize = vectorSize;
        _windowSize = windowSize;
        _minCount = minCount;
        _epochs = epochs;
        _learningRate = learningRate;
        _negativeSamples = negativeSamples;
        _architecture = architecture;
        _randomState = randomState;
        _inferenceEpochs = inferenceEpochs ?? epochs;
        _subsamplingThreshold = subsamplingThreshold;
        _useHierarchicalSoftmax = useHierarchicalSoftmax;
        _useDynamicWindow = useDynamicWindow;
    }

    /// <inheritdoc/>
    public override bool IsFitted => _wordVectors is not null;

    /// <inheritdoc/>
    public override int FeatureCount => _vectorSize;

    private WordVectorSettings Settings(int seed, int epochs) => new()
    {
        Objective = _architecture switch
        {
            Doc2VecArchitecture.PV_DBOW => WordVectorObjective.DocumentBagOfWords,
            Doc2VecArchitecture.PV_DM_Concatenation => WordVectorObjective.DocumentConcatenation,
            _ => WordVectorObjective.DocumentMean,
        },
        Dimension = _vectorSize,
        Window = _windowSize,
        DynamicWindow = _useDynamicWindow,
        NegativeSamples = _negativeSamples,
        HierarchicalSoftmax = _useHierarchicalSoftmax,
        SubsamplingThreshold = _subsamplingThreshold,
        Epochs = epochs,
        LearningRate = _learningRate,
        Seed = seed,
    };

    /// <summary>
    /// Trains Doc2Vec on the corpus.
    /// </summary>
    /// <param name="documents">The text documents to train on.</param>
    public override void Fit(IEnumerable<string> documents)
    {
        var tokens = documents.Select(document => Tokenize(document).ToList()).ToList();
        var (words, counts, index) = WordVectorDocuments.Vocabulary(tokens, _minCount);
        int seed = _randomState ?? RandomHelper.CreateSecureRandom().Next();
        var settings = Settings(seed, _epochs);
        var start = RandomHelper.CreateSeededRandom(unchecked(seed + 1));

        // One extra row pads the windows of the concatenation at the ends of a document.
        var input = WordVectorTrainer.UniformRows(words.Length + 1, _vectorSize, settings.InitialRange, start);
        var vectors = WordVectorTrainer.UniformRows(tokens.Count, _vectorSize, settings.InitialRange, start);
        var trainer = new WordVectorTrainer(settings, counts, null, input);
        trainer.Train(tokens.Select(document => WordVectorDocuments.Ids(document, index)).ToList(), vectors);

        SetFitted(words, counts, trainer.Input, trainer.Output, trainer.NodeOutput, seed, tokens.Count);
        _docVectors = Enumerable.Range(0, tokens.Count)
            .ToDictionary(d => d, d => vectors.AsSpan(d * _vectorSize, _vectorSize).ToArray());
    }

    private void SetFitted(string[] words, double[] counts, double[] input, double[] output, double[] nodeOutput, int seed,
        int documents)
    {
        _nDocs = documents;
        _vocabulary = WordVectorDocuments.IndexOf(words);
        _featureNames = Enumerable.Range(0, _vectorSize).Select(i => $"doc2vec_dim_{i}").ToArray();
        _counts = counts;
        _input = input;
        _output = output;
        _nodeOutput = nodeOutput;
        _fittedSeed = seed;
        var source = _architecture == Doc2VecArchitecture.PV_DBOW && output.Length > 0 ? output : input;
        _wordVectors = WordVectorDocuments.VectorsByWord(words, Enumerable.Range(0, words.Length)
            .Select(word => source.AsSpan(word * _vectorSize, _vectorSize).ToArray()).ToArray());
    }

    /// <summary>
    /// Infers a vector for each document by gradient descent on that vector alone, with every trained weight fixed
    /// (Le and Mikolov 2014, Sec. 2.2).
    /// </summary>
    /// <param name="documents">The documents to transform.</param>
    /// <returns>One row per document; a document without known words gives a zero row. The same document always gets the
    /// same vector.</returns>
    public override Matrix<T> Transform(IEnumerable<string> documents)
    {
        if (_wordVectors is null || _vocabulary is null)
            throw new InvalidOperationException("Doc2VecVectorizer has not been fitted. Call Fit() or FitTransform() first.");

        var list = documents.ToList();
        var result = new double[checked(list.Count * _vectorSize)];
        var settings = Settings(_fittedSeed, _inferenceEpochs);
        var trainer = new WordVectorTrainer(settings, _counts, null, _input, _output, _nodeOutput);
        for (int d = 0; d < list.Count; d++)
        {
            var ids = WordVectorDocuments.Ids(Tokenize(list[d]), _vocabulary);
            if (ids.Length == 0)
                continue;
            var vector = WordVectorTrainer.UniformRows(1, _vectorSize, settings.InitialRange,
                RandomHelper.CreateSeededRandom(unchecked(_fittedSeed + 2)));
            trainer.Train(new[] { ids }, vector, freezeWords: true);
            vector.CopyTo(result, d * _vectorSize);
        }

        return WordVectorDocuments.ToMatrix<T>(result, list.Count, _vectorSize);
    }

    /// <summary>The options and fitted values, or null when it is not fitted or uses a tokenizer that cannot be saved.</summary>
    internal Doc2VecVectorizerState? ToState()
    {
        if (_wordVectors is null || _vocabulary is null || _tokenizer is not null || _advancedTokenizer is not null)
            return null;
        return new Doc2VecVectorizerState
        {
            VectorSize = _vectorSize,
            WindowSize = _windowSize,
            MinCount = _minCount,
            Epochs = _epochs,
            LearningRate = _learningRate,
            NegativeSamples = _negativeSamples,
            Architecture = _architecture,
            RandomState = _randomState,
            InferenceEpochs = _inferenceEpochs,
            SubsamplingThreshold = _subsamplingThreshold,
            UseHierarchicalSoftmax = _useHierarchicalSoftmax,
            UseDynamicWindow = _useDynamicWindow,
            Words = _vocabulary.OrderBy(entry => entry.Value).Select(entry => entry.Key).ToArray(),
            Counts = _counts,
            InputWeights = _input,
            OutputWeights = _output,
            NodeWeights = _nodeOutput,
            FittedSeed = _fittedSeed,
            Documents = _nDocs,
            Lowercase = _lowercase,
            StopWords = _stopWords?.OrderBy(word => word, StringComparer.Ordinal).ToArray(),
        };
    }

    /// <summary>
    /// Restores a fitted vectorizer. The training documents' own vectors are not part of the state, so
    /// <see cref="DocVectors"/> is null. Throws <see cref="ArgumentException"/> when the values don't fit together.
    /// </summary>
    internal static Doc2VecVectorizer<T> FromState(Doc2VecVectorizerState state)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        var vectorizer = new Doc2VecVectorizer<T>(state.VectorSize, state.WindowSize, state.MinCount, state.Epochs,
            state.LearningRate, state.NegativeSamples, state.Architecture, state.Lowercase, state.RandomState,
            stopWords: state.StopWords is null ? null : new HashSet<string>(state.StopWords),
            inferenceEpochs: state.InferenceEpochs, subsamplingThreshold: state.SubsamplingThreshold,
            useHierarchicalSoftmax: state.UseHierarchicalSoftmax, useDynamicWindow: state.UseDynamicWindow);
        if (state.Words is null || state.Words.Any(word => word is null) || state.Words.Distinct().Count() != state.Words.Length)
            throw new ArgumentException("The saved vocabulary is missing or holds an empty or repeated word.");
        long hidden = state.Architecture == Doc2VecArchitecture.PV_DM_Concatenation
            ? state.VectorSize * (2L * state.WindowSize + 1)
            : state.VectorSize;
        long words = state.Words.Length;
        WordVectorDocuments.RequireNumbers(state.Counts, words, "word counts");
        WordVectorDocuments.RequireNumbers(state.InputWeights, (words + 1) * state.VectorSize, "word vectors");
        WordVectorDocuments.RequireNumbers(state.OutputWeights, state.NegativeSamples > 0 ? words * hidden : 0, "output weights");
        WordVectorDocuments.RequireNumbers(state.NodeWeights,
            state.UseHierarchicalSoftmax ? Math.Max(0, words - 1) * hidden : 0, "hierarchical softmax weights");
        vectorizer.SetFitted(state.Words, state.Counts, state.InputWeights, state.OutputWeights, state.NodeWeights,
            state.FittedSeed, state.Documents);
        return vectorizer;
    }
}
