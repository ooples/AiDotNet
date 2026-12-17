using System;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Reads the token-id corpus that the count- and window-based word embedding models (Word2Vec, GloVe) train on.
/// </summary>
/// <remarks>
/// A rank-1 tensor is one sentence. A tensor of rank 2 or more is a batch of sentences: the first axis indexes the
/// sentences and the remaining axes hold each sentence's tokens. Context windows never cross a sentence boundary,
/// as in word2vec and the GloVe co-occurrence tool, which both window within a line.
/// </remarks>
internal static class WordEmbeddingCorpus
{
    /// <summary>Splits <paramref name="input"/> into sentences of token ids, each checked against the vocabulary.</summary>
    internal static int[][] ReadSentences<T>(Tensor<T> input, int vocabSize, string paramName)
    {
        if (input is null) throw new ArgumentNullException(paramName);
        if (input.Length == 0)
            throw new ArgumentException("The training corpus is empty.", paramName);

        int rows = input.Rank <= 1 ? 1 : input.Shape[0];
        if (rows == 0)
            throw new ArgumentException("The training corpus is empty.", paramName);
        int length = input.Length / rows;

        var flat = input.Cast<double>().ToArray();
        var sentences = new int[rows][];
        for (int r = 0; r < rows; r++)
        {
            var sentence = new int[length];
            for (int t = 0; t < length; t++)
            {
                double value = flat[r * length + t];
                double rounded = Math.Round(value);
                // NaN and infinities fail every comparison below, so they are rejected first.
                if (double.IsNaN(value) || double.IsInfinity(value)
                    || Math.Abs(value - rounded) > 1e-6 || rounded < 0 || rounded >= vocabSize)
                    throw new ArgumentOutOfRangeException(paramName,
                        $"Token ids must be integers in [0, {vocabSize}); got {value} at sentence {r}, position {t}.");
                sentence[t] = (int)rounded;
            }

            sentences[r] = sentence;
        }

        return sentences;
    }
}
