using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>
/// The steps the word vector networks share: reading a corpus of token ids, moving table rows in and out of a trainer,
/// and turning text into words.
/// </summary>
internal static class WordVectorNetwork
{
    /// <summary>A corpus over only the words that occur in it.</summary>
    internal sealed class Corpus
    {
        /// <summary>The token id of each word.</summary>
        public int[] Words { get; init; } = [];

        /// <summary>How often each word occurs.</summary>
        public double[] Counts { get; init; } = [];

        /// <summary>Sentences of positions in <see cref="Words"/>.</summary>
        public int[][] Sentences { get; init; } = [];
    }

    /// <summary>Reads sentences of token ids, one per row, without the padding.</summary>
    public static Corpus Read<T>(Tensor<T> input, int vocabSize, int? padTokenId)
    {
        var sentences = WordEmbeddingCorpus.ReadSentences(input, vocabSize, nameof(input));
        var words = new SortedSet<int>(sentences.SelectMany(sentence => sentence));
        if (padTokenId is { } pad) words.Remove(pad);
        var ids = words.ToArray();
        var position = new Dictionary<int, int>(ids.Length);
        for (int i = 0; i < ids.Length; i++) position[ids[i]] = i;

        var counts = new double[ids.Length];
        var compact = sentences
            .Select(sentence => sentence.Where(position.ContainsKey).Select(id => position[id]).ToArray()).ToArray();
        foreach (var sentence in compact)
        {
            foreach (int word in sentence) counts[word]++;
        }

        if (compact.All(sentence => sentence.Length < 2))
            throw new ArgumentException("Training word vectors needs a sentence of at least two words.", nameof(input));
        return new Corpus { Words = ids, Counts = counts, Sentences = compact };
    }

    /// <summary>The model's table at <paramref name="index"/>, checked to be an embedding table of the expected size.</summary>
    public static EmbeddingLayer<T> Table<T>(IReadOnlyList<ILayer<T>> layers, int index, int rows, int width)
    {
        if (index < layers.Count && layers[index] is EmbeddingLayer<T> table
            && table.VocabularySize == rows && table.EmbeddingDimension == width)
            return table;
        throw new InvalidOperationException(
            $"Layer {index} of this model must be an EmbeddingLayer with {rows} rows of {width} values. Custom layers must have "
            + "the same tables as the default ones.");
    }

    /// <summary>Copies rows of a table, one after another.</summary>
    public static double[] Gather<T>(EmbeddingLayer<T> table, IReadOnlyList<int> rows)
    {
        int width = table.EmbeddingDimension;
        var source = table.GetMaterializedEmbeddingTable().Contiguous().Data.Span;
        var result = new double[checked(rows.Count * width)];
        for (int r = 0; r < rows.Count; r++)
            ConversionsHelper.ToDoubles<T>(source.Slice(rows[r] * width, width), result.AsSpan(r * width, width));
        return result;
    }

    /// <summary>Writes rows back into a table; the inverse of <see cref="Gather"/>.</summary>
    public static void Scatter<T>(EmbeddingLayer<T> table, IReadOnlyList<int> rows, double[] values)
    {
        int width = table.EmbeddingDimension;
        var weights = table.GetMaterializedEmbeddingTable();
        var target = weights.AsWritableSpan();
        for (int r = 0; r < rows.Count; r++)
            ConversionsHelper.FromDoubles<T>(values.AsSpan(r * width, width), target.Slice(rows[r] * width, width));
        weights.IncrementVersion();
        AiDotNetEngine.Current.InvalidatePersistentTensor(weights);
    }

    /// <summary>The words of a text, at most <paramref name="maxTokens"/>, without special tokens.</summary>
    public static List<string> Words(ITokenizer? tokenizer, string text, int maxTokens)
        => string.IsNullOrWhiteSpace(text)
            ? new List<string>()
            : RequireTokenizer(tokenizer).Tokenize(text).Take(maxTokens).ToList();

    public static ITokenizer RequireTokenizer(ITokenizer? tokenizer) => tokenizer ?? new MissingTokenizer(null);

    /// <summary>
    /// The normalized mean of the vectors of a text's known words. Unknown words have no vector and are left out; a text
    /// without known words gives a zero vector.
    /// </summary>
    public static Vector<T> EmbedKnownWords<T>(ITokenizer? tokenizer, string text, int maxTokens, int dimension,
        Func<Tensor<T>, Tensor<T>> wordVectors)
    {
        var words = Words(tokenizer, text, maxTokens);
        if (words.Count == 0)
            return new Vector<T>(dimension);
        var vocabulary = RequireTokenizer(tokenizer).Vocabulary;
        var ids = words.Where(vocabulary.ContainsToken).Select(vocabulary.GetTokenId).ToArray();
        if (ids.Length == 0)
            return new Vector<T>(dimension);

        var vectors = ConversionsHelper.ToDoubles<T>(
            wordVectors(new Tensor<int>(ids, [ids.Length]).Cast<T>()).Contiguous().Data.Span);
        var mean = new double[dimension];
        for (int i = 0; i < vectors.Length; i++) mean[i % dimension] += vectors[i] / ids.Length;
        Normalize(mean);
        return new Vector<T>(ConversionsHelper.FromDoubles<T>(mean));
    }

    /// <summary>Scales a vector to length 1. Returns false and leaves it when it is zero.</summary>
    public static bool Normalize(double[] vector)
    {
        double norm = 0;
        foreach (double value in vector) norm += value * value;
        norm = Math.Sqrt(norm);
        if (!(norm > 0)) return false;
        for (int i = 0; i < vector.Length; i++) vector[i] /= norm;
        return true;
    }

    /// <summary>One embedding per row.</summary>
    public static Matrix<T> EmbedBatch<T>(IEnumerable<string> texts, int dimension, Func<string, Vector<T>> embed)
    {
        var list = texts.ToList();
        var matrix = new Matrix<T>(list.Count, dimension);
        var rows = matrix.AsWritableSpan();
        for (int i = 0; i < list.Count; i++)
            embed(list[i]).AsSpan().CopyTo(rows.Slice(i * dimension, dimension));
        return matrix;
    }

    /// <summary>Passes a trainer's epochs on to whoever follows the training.</summary>
    public static Func<int, double, bool>? Report<T>(Func<TrainingProgress<T>, bool>? callback, int epochs)
    {
        if (callback is null)
            return null;
        var numOps = MathHelper.GetNumericOperations<T>();
        var watch = System.Diagnostics.Stopwatch.StartNew();
        return (epoch, loss) => callback(new TrainingProgress<T>(epoch, epochs, numOps.FromDouble(loss), metrics: null, watch.Elapsed));
    }
}
