using System;
using AiDotNet.NER;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The NER models now pad and truncate sequences and labels through row copies. These compare the helpers with the
/// per-element loops they replaced, for float and double, rank 2 and rank 3, padding and truncation.
/// </summary>
public class NERTensorOpsEquivalenceTests
{
    [Theory]
    [InlineData(5, 3)]
    [InlineData(3, 5)]
    public void FitSequence_Double_MatchesLoop(int seqLen, int maxLen) => AssertSequence<double>(seqLen, maxLen, v => v);

    [Theory]
    [InlineData(5, 3)]
    [InlineData(3, 5)]
    public void FitSequence_Float_MatchesLoop(int seqLen, int maxLen) => AssertSequence<float>(seqLen, maxLen, v => (float)v);

    [Theory]
    [InlineData(6, 4)]
    [InlineData(4, 6)]
    public void FitLabels_Double_MatchesLoop(int length, int target) => AssertLabels<double>(length, target, v => v);

    [Theory]
    [InlineData(6, 4)]
    [InlineData(4, 6)]
    public void FitLabels_Float_MatchesLoop(int length, int target) => AssertLabels<float>(length, target, v => (float)v);

    private static void AssertSequence<T>(int seqLen, int maxLen, Func<double, T> convert)
    {
        const int width = 4;
        const int featureDim = 3;
        const int batch = 2;

        var rank2 = new Tensor<T>(new[] { seqLen, width });
        var rank3 = new Tensor<T>(new[] { batch, seqLen, width });
        for (int s = 0; s < seqLen; s++)
        {
            for (int d = 0; d < width; d++)
            {
                rank2[s, d] = convert((s * 10) + d + 0.5);
                for (int b = 0; b < batch; b++)
                {
                    rank3[b, s, d] = convert((b * 100) + (s * 10) + d - 0.25);
                }
            }
        }

        var fitted2 = NERTensorOps.FitSequence(rank2, maxLen, featureDim);
        Assert.Equal(new[] { maxLen, featureDim }, fitted2.Shape.ToArray());
        for (int s = 0; s < maxLen; s++)
        {
            for (int d = 0; d < featureDim; d++)
            {
                T expected = s < seqLen ? rank2[s, d] : convert(0.0);
                Assert.Equal(expected, fitted2[s, d]);
            }
        }

        var fitted3 = NERTensorOps.FitSequence(rank3, maxLen, featureDim);
        Assert.Equal(new[] { batch, maxLen, featureDim }, fitted3.Shape.ToArray());
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < maxLen; s++)
            {
                for (int d = 0; d < featureDim; d++)
                {
                    T expected = s < seqLen ? rank3[b, s, d] : convert(0.0);
                    Assert.Equal(expected, fitted3[b, s, d]);
                }
            }
        }
    }

    private static void AssertLabels<T>(int length, int target, Func<double, T> convert)
    {
        const int batch = 3;
        var rank1 = new Tensor<T>(new[] { length });
        var rank2 = new Tensor<T>(new[] { batch, length });
        for (int t = 0; t < length; t++)
        {
            rank1[t] = convert(t + 1);
            for (int b = 0; b < batch; b++)
            {
                rank2[b, t] = convert((b * 10) + t + 1);
            }
        }

        var fitted1 = NERTensorOps.FitLabels(rank1, target);
        Assert.Equal(new[] { target }, fitted1.Shape.ToArray());
        for (int t = 0; t < target; t++)
        {
            Assert.Equal(t < length ? rank1[t] : convert(0.0), fitted1[t]);
        }

        var fitted2 = NERTensorOps.FitLabels(rank2, target);
        Assert.Equal(new[] { batch, target }, fitted2.Shape.ToArray());
        for (int b = 0; b < batch; b++)
        {
            for (int t = 0; t < target; t++)
            {
                Assert.Equal(t < length ? rank2[b, t] : convert(0.0), fitted2[b, t]);
            }
        }
    }
}
