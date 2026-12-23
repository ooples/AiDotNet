using System;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// FastText's subword range is an option (Bojanowski et al. 2017, 3 &lt;= n &lt;= 6), not a constant (#2396).
/// </summary>
public class FastTextNgramOptionTests
{
    private const int VocabSize = 8;

    private static FastText<double> Create(int minN, int maxN) =>
        new FastText<double>(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: 32, outputSize: 16),
            new FastTextOptions
            {
                VocabSize = VocabSize, BucketSize = 1024, EmbeddingDimension = 16, MaxSequenceLength = 32,
                MinNgramLength = minN, MaxNgramLength = maxN, Seed = 3,
            },
            TinyTextTokenizers.Words("whereabouts"));

    /// <summary>The weights of <paramref name="source"/>, cut to the rows <paramref name="target"/> has.</summary>
    private static void CopyWords(FastText<double> source, FastText<double> target)
    {
        var from = ((ILayeredModel<double>)source).Layers[0].GetParameters();
        var table = ((ILayeredModel<double>)target).Layers[0];
        table.SetParameters(from.GetSubVector(0, table.GetParameters().Length));
    }

    [Fact]
    public void Defaults_AreThePapersRange()
    {
        var options = new FastTextOptions();
        Assert.Equal(3, options.MinNgramLength);
        Assert.Equal(6, options.MaxNgramLength);
    }

    [Fact]
    public void Embed_UsesTheConfiguredNgramRange()
    {
        var paper = Create(3, 6);
        var trigramsOnly = Create(3, 3);
        var wordsOnly = Create(3, 0);
        // Same weights everywhere, so only the subword range can separate the embeddings.
        CopyWords(paper, trigramsOnly);
        CopyWords(paper, wordsOnly);

        const string text = "whereabouts";
        var a = paper.Embed(text);
        var b = trigramsOnly.Embed(text);
        var c = wordsOnly.Embed(text);

        Assert.True(MaxAbsDifference(a, b) > 1e-9, "3..3 n-grams embedded exactly like 3..6, so the range was ignored.");
        Assert.True(MaxAbsDifference(a, c) > 1e-9, "MaxNgramLength = 0 still added subwords.");
    }

    [Fact]
    public void SubwordsOff_IgnoresTheMinimumLength()
    {
        // Validate accepts any MinNgramLength once MaxNgramLength = 0; a minimum of 0 must not add empty n-grams.
        var reference = Create(3, 0);
        var zeroMinimum = Create(0, 0);
        CopyWords(reference, zeroMinimum);

        Assert.Equal(0.0, MaxAbsDifference(reference.Embed("whereabouts"), zeroMinimum.Embed("whereabouts")));
    }

    [Fact]
    public void AModelWithSubwordsButNoTokenizer_SaysWhatIsMissing()
    {
        var model = new FastText<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 32, outputSize: 16),
            new FastTextOptions { VocabSize = VocabSize, BucketSize = 1024, EmbeddingDimension = 16 });
        Assert.Contains("tokenizer", Assert.ThrowsAny<Exception>(() => model.Embed("whereabouts")).Message);
    }

    [Theory]
    [InlineData(0, 6)]
    [InlineData(5, 4)]
    public void Validate_RejectsAnEmptyOrInvertedRange(int minN, int maxN)
    {
        var options = new FastTextOptions { MinNgramLength = minN, MaxNgramLength = maxN };
        Assert.Throws<ArgumentException>(() => options.Validate());
    }

    private static double MaxAbsDifference(AiDotNet.Tensors.LinearAlgebra.Vector<double> x, AiDotNet.Tensors.LinearAlgebra.Vector<double> y)
    {
        double max = 0;
        for (int i = 0; i < x.Length; i++)
        {
            max = Math.Max(max, Math.Abs(x[i] - y[i]));
        }

        return max;
    }
}
