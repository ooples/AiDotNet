using System;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// MemoryNetwork encodes a fact and a question as the bag-of-words sum <c>Σ_j A x_j</c> of their token embeddings
/// (Sukhbaatar et al. 2015, Sec. 4.1) and gives one answer per question (#3005 item 3).
/// </summary>
/// <remarks>
/// The checks are the algebraic identities of that encoding: every token of a fact reaches memory, the encoding does
/// not depend on word order, and repeating a word counts it twice (a sum, not a mean).
/// </remarks>
public class MemoryNetworkSentenceEncodingTests
{
    private const int Vocab = 10, Answers = 5;

    private static Tensor<double> Ids(params int[] ids)
    {
        var values = new double[ids.Length];
        for (int i = 0; i < ids.Length; i++) values[i] = ids[i];
        return new Tensor<double>(values, new[] { ids.Length });
    }

    private static MemoryNetwork<double> NewNetwork() =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: Vocab, outputSize: Answers), memorySize: 6, embeddingSize: 8);

    private static MemoryNetwork<double> CopyOf(MemoryNetwork<double> source)
    {
        var copy = NewNetwork();
        copy.Deserialize(source.Serialize());
        return copy;
    }

    private static double MaxAbsDiff(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Length, b.Length);
        var x = a.ToArray();
        var y = b.ToArray();
        double max = 0;
        for (int i = 0; i < x.Length; i++) max = Math.Max(max, Math.Abs(x[i] - y[i]));
        return max;
    }

    [Fact]
    public void Predict_GivesOneAnswerPerQuestion()
    {
        var network = NewNetwork();
        Assert.Equal(Answers, network.Predict(Ids(1, 3, 7, 2)).Length);
        Assert.Equal(Answers, network.Predict(Ids(4)).Length);
    }

    [Fact]
    public void StoreFact_StoresEveryWordOfTheFact()
    {
        var a = NewNetwork();
        var b = CopyOf(a);
        a.StoreFact(Ids(5, 6, 1, 9));
        b.StoreFact(Ids(5, 0, 0, 0));
        // Before the fix only the first token reached memory, so the two facts gave identical answers (max diff 0).
        Assert.True(MaxAbsDiff(a.Predict(Ids(1, 3, 7, 2)), b.Predict(Ids(1, 3, 7, 2))) > 1e-9);
    }

    [Fact]
    public void StoreFact_BatchTakesDistinctSlots()
    {
        // Two one-word facts in one [2, L] batch. Their encodings can have a smaller norm than the untouched slots,
        // so ranking the slots again after the first write would pick the slot it just filled. Each fact takes its own.
        var network = NewNetwork();
        var memoryField = typeof(MemoryNetwork<double>).GetField("_memory",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(memoryField);
        Matrix<double> Memory() => (Matrix<double>)(memoryField?.GetValue(network) ?? throw new InvalidOperationException("_memory"));
        var before = Memory().Clone();

        network.StoreFact(new Tensor<double>(new double[] { 5, 0, 0, 0, 6, 0, 0, 0 }, new[] { 2, 4 }));

        var after = Memory();
        int changedRows = 0;
        for (int r = 0; r < after.Rows; r++)
        {
            bool changed = false;
            for (int c = 0; c < after.Columns; c++) changed |= Math.Abs(after[r, c] - before[r, c]) > 0;
            if (changed) changedRows++;
        }

        Assert.Equal(2, changedRows);
    }

    [Fact]
    public void FactAndQuestionEncodings_AreOrderFreeSums()
    {
        var a = NewNetwork();
        var b = CopyOf(a);
        a.StoreFact(Ids(5, 6, 1, 9));
        b.StoreFact(Ids(9, 1, 6, 5));

        var question = Ids(1, 3, 7, 2);
        Assert.True(MaxAbsDiff(a.Predict(question), b.Predict(question)) < 1e-12, "The fact encoding depends on word order.");
        Assert.True(MaxAbsDiff(a.Predict(question), a.Predict(Ids(2, 7, 3, 1))) < 1e-12, "The question encoding depends on word order.");

        // A sum counts a repeated word twice; a mean (or a first-token read) would not tell these apart.
        Assert.True(MaxAbsDiff(a.Predict(Ids(4, 4)), a.Predict(Ids(4))) > 1e-9);
    }
}
