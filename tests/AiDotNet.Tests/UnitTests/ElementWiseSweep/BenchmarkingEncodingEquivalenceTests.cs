using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Benchmarking;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The federated benchmark token encoders now build each row in double and convert it once. These check the ids,
/// padding and unknown-token fallback for float and double.
/// </summary>
public class BenchmarkingEncodingEquivalenceTests
{
    private static readonly Dictionary<string, int> Vocabulary = new()
    {
        [TokenSequenceFederatedBenchmarkingHelper.PadToken] = 0,
        [TokenSequenceFederatedBenchmarkingHelper.UnknownToken] = 1,
        ["a"] = 2,
        ["b"] = 3,
        ["c"] = 4,
    };

    [Fact]
    public void EncodeSequences_Double_MatchesIds() => AssertEncoding<double>();

    [Fact]
    public void EncodeSequences_Float_MatchesIds() => AssertEncoding<float>();

    private static void AssertEncoding<T>()
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var sequences = new List<string[]> { new[] { "a", "b", "zzz" }, new[] { "c" }, Array.Empty<string>(), new[] { "b", "a", "c", "a", "b" } };
        var expected = new[,] { { 2, 3, 1, 0 }, { 4, 0, 0, 0 }, { 0, 0, 0, 0 }, { 3, 2, 4, 2 } };

        var matrix = TokenSequenceFederatedBenchmarkingHelper.EncodeSequencesToMatrix(sequences, Vocabulary, 4, ops, CancellationToken.None);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) Assert.Equal(expected[r, c], Convert.ToDouble(matrix[r, c]));

        var labels = TokenSequenceFederatedBenchmarkingHelper.EncodeLabelsToVector(new[] { "c", "nope", "a" }, Vocabulary, ops);
        Assert.Equal(new[] { 4.0, 1.0, 2.0 }, new[] { Convert.ToDouble(labels[0]), Convert.ToDouble(labels[1]), Convert.ToDouble(labels[2]) });
    }
}
