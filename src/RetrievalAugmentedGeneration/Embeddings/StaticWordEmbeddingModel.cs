using System.Globalization;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.RetrievalAugmentedGeneration.Embeddings;

/// <summary>
/// Implements a static word embedding model (e.g., GloVe, Word2Vec, FastText).
/// </summary>
/// <typeparam name="T">The numeric type for vector operations.</typeparam>
/// <remarks>
/// <para>
/// This model loads pre-trained word vectors from a file (standard text format where each line is "word val1 val2 ...")
/// and computes sentence embeddings by averaging the vectors of the words in the sentence. Unknown words are skipped.
/// </para>
/// <para><b>For Beginners:</b> Before Transformers (like BERT), we used "static" embeddings.
/// - "Static" means a word always has the same vector, regardless of context.
/// - "bank" in "river bank" and "bank account" gets the same vector.
/// - Transformer models generate "contextual" embeddings where "bank" would differ based on the sentence.
/// 
/// Despite being older, these models are:
/// - Very fast (simple lookup + average)
/// - Low memory (if vocabulary is pruned)
/// - Good baselines for simple tasks
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public class StaticWordEmbeddingModel<T> : EmbeddingModelBase<T>
{
    private readonly Dictionary<string, Vector<T>> _wordVectors;
    private readonly int _dimension;

    /// <inheritdoc />
    public override int EmbeddingDimension => _dimension;

    // Static models don't really have a token limit like transformers, but we set a reasonable default
    /// <inheritdoc />
    public override int MaxTokens => 10000;

    /// <summary>
    /// Initializes a new instance of the <see cref="StaticWordEmbeddingModel{T}"/> class.
    /// </summary>
    /// <param name="wordVectors">A dictionary mapping words to their vector representations.</param>
    /// <param name="dimension">The dimension of the embedding vectors.</param>
    public StaticWordEmbeddingModel(Dictionary<string, Vector<T>> wordVectors, int dimension)
    {
        if (wordVectors == null || wordVectors.Count == 0)
            throw new ArgumentException("Word vector dictionary cannot be empty", nameof(wordVectors));
        if (wordVectors.FirstOrDefault(pair => pair.Value is null || pair.Value.Length != dimension) is { Key: not null } wrong)
            throw new ArgumentException($"The vector of \"{wrong.Key}\" does not have {dimension} values.", nameof(wordVectors));

        _wordVectors = wordVectors;
        _dimension = dimension;
    }

    /// <summary>
    /// Loads word vectors from a text file in the format of word2vec, GloVe and fastText: a word and its numbers per line, after
    /// an optional first line with the counts.
    /// </summary>
    /// <param name="filePath">The file.</param>
    /// <exception cref="FormatException">A line does not hold a word and as many numbers as the first line states or shows.</exception>
    public StaticWordEmbeddingModel(string filePath)
        : this(ReadVectors(filePath, null, out int dimension), dimension)
    {
    }

    /// <summary>
    /// Loads the first word vectors of such a text file. Published files start with the most frequent words.
    /// </summary>
    /// <param name="filePath">The file.</param>
    /// <param name="vocabLimit">How many words to read.</param>
    /// <exception cref="FormatException">A line does not hold a word and as many numbers as the first line states or shows.</exception>
    public StaticWordEmbeddingModel(string filePath, int vocabLimit)
        : this(ReadVectors(filePath, vocabLimit, out int dimension), dimension)
    {
    }

    private static Dictionary<string, Vector<T>> ReadVectors(string filePath, int? vocabLimit, out int dimension)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"Embedding file not found: {filePath}", filePath);
        if (vocabLimit is < 1)
            throw new ArgumentOutOfRangeException(nameof(vocabLimit), vocabLimit, "The limit must be at least 1.");

        var wordVectors = new Dictionary<string, Vector<T>>();
        dimension = 0;
        using var reader = new StreamReader(filePath);
        int number = 0;
        while (reader.ReadLine() is { } line && !(wordVectors.Count >= vocabLimit))
        {
            number++;
            var parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 0) continue;
            if (number == 1 && parts.Length == 2
                && long.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out _)
                && int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int stated))
            {
                dimension = stated;
                continue;
            }

            if (dimension == 0) dimension = parts.Length - 1;

            // A few published words contain spaces, so the numbers are counted from the end.
            int start = parts.Length - dimension;
            var values = new double[dimension];
            bool valid = dimension > 0 && start >= 1;
            for (int i = 0; valid && i < dimension; i++)
                valid = double.TryParse(parts[start + i], NumberStyles.Float, CultureInfo.InvariantCulture, out values[i]);
            // "word 1 2 3" in a file of two numbers per word has one too many; it is not the word "word 1".
            if (valid && start > 1)
                valid = !double.TryParse(parts[start - 1], NumberStyles.Float, CultureInfo.InvariantCulture, out _);
            if (!valid)
                throw new FormatException($"Line {number} of {filePath} does not hold a word and {dimension} numbers.");
            wordVectors[string.Join(" ", parts, 0, start)] = new Vector<T>(RagScoreConversion<T>.FromDouble(values));
        }

        return wordVectors;
    }

    /// <inheritdoc />
    protected override Vector<T> EmbedCore(string text)
    {
        var words = Tokenize(text);
        if (words.Count == 0) return new Vector<T>(_dimension);

        var sumVector = new Vector<T>(_dimension);
        int validWords = 0;

        foreach (var word in words)
        {
            if (_wordVectors.TryGetValue(word, out var vector))
            {
                sumVector = sumVector.Add(vector);
                validWords++;
            }
            else if (_wordVectors.TryGetValue(word.ToLowerInvariant(), out var lowerVector))
            {
                sumVector = sumVector.Add(lowerVector);
                validWords++;
            }
        }

        if (validWords == 0) return new Vector<T>(_dimension);

        // Compute mean
        var meanVector = sumVector.Divide(NumOps.FromDouble(validWords));

        // Normalize
        return meanVector.Normalize();
    }

    private List<string> Tokenize(string text)
    {
        // Simple whitespace tokenizer for static embeddings
        return text.Split(new[] { ' ', '\t', '\n', '\r', '.', ',', '!', '?', ';', ':', '(', ')', '[', ']', '"', '\'' },
            StringSplitOptions.RemoveEmptyEntries).ToList();
    }
}
