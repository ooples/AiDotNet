using System;
using System.IO;
using AiDotNet.RetrievalAugmentedGeneration.Embeddings;
using Xunit;

namespace AiDotNet.Tests.UnitTests.RAG.Embeddings;

public class StaticWordEmbeddingModelTests
{
    private static StaticWordEmbeddingModel<double> Load(string content, int? limit = null)
    {
        string path = Path.Combine(Path.GetTempPath(), $"aidotnet-vectors-{Guid.NewGuid():N}.txt");
        try
        {
            File.WriteAllText(path, content);
            return limit is { } words ? new StaticWordEmbeddingModel<double>(path, words) : new StaticWordEmbeddingModel<double>(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void AssertVector(StaticWordEmbeddingModel<double> model, string text, params double[] expected)
    {
        var actual = model.Embed(text);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Theory]
    [InlineData("king 3 4\nqueen 1\n", 2)]
    [InlineData("king 3 4\nqueen 1 x\n", 2)]
    [InlineData("king 3 4\nqueen 1 2 3\n", 2)]
    [InlineData("king 3 4\n\nqueen\n", 3)]
    [InlineData("king\n", 1)]
    [InlineData("2 2\nking 3 4\nqueen 1\n", 3)]
    [InlineData("2 3\nking 3 4\n", 2)]
    public void AMalformedLine_IsNamedInTheError(string content, int line)
    {
        var error = Assert.Throws<FormatException>(() => Load(content));
        Assert.StartsWith($"Line {line} of ", error.Message);
    }

    [Theory]
    [InlineData("king 3 4\nnew york 1 0\nqueen 0 2\n")]
    [InlineData("3 2\nnew york 1 0\nking 3 4\nqueen 0 2\n")]
    public void AWordWithSpaces_LeavesItsVectorAndTheOthersIntact(string content)
    {
        var model = Load(content);
        Assert.Equal(2, model.EmbeddingDimension);
        AssertVector(model, "king", 0.6, 0.8);
        AssertVector(model, "queen", 0, 1);
        // Embed looks up single words, so the two halves of the entry are unknown and are skipped.
        AssertVector(model, "new york king", 0.6, 0.8);
    }

    [Fact]
    public void TheLimit_StopsReadingBeforeLaterLines()
    {
        var model = Load("2 2\nking 3 4\nqueen broken\n", limit: 1);
        AssertVector(model, "king queen", 0.6, 0.8);
        Assert.Throws<ArgumentOutOfRangeException>(() => Load("king 3 4\n", limit: 0));
    }
}
