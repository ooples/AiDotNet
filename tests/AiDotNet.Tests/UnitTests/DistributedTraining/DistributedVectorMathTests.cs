using System;
using System.Collections.Generic;
using AiDotNet.DistributedTraining;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.DistributedTraining;

/// <summary>
/// The distributed backends, models and optimizers now reduce vectors with one engine op per rank instead of
/// per-element NumOps calls. This compares the shared reduction with a direct per-element fold, for float and double.
/// </summary>
public class DistributedVectorMathTests
{
    private static readonly double[][] Ranks =
    {
        new[] { 0.5, -1.25, 3.0, 0.1, -0.7 },
        new[] { 1.5, 2.0, -0.5, 0.3, -0.2 },
        new[] { -2.0, 0.75, 1.0, 0.9, 0.4 }
    };

    [Theory]
    [InlineData(ReductionOperation.Sum)]
    [InlineData(ReductionOperation.Average)]
    [InlineData(ReductionOperation.Product)]
    [InlineData(ReductionOperation.Min)]
    [InlineData(ReductionOperation.Max)]
    public void Reduce_Double_MatchesPerElementFold(ReductionOperation operation)
    {
        var vectors = new List<Vector<double>>();
        foreach (var rank in Ranks) vectors.Add(new Vector<double>((double[])rank.Clone()));

        var result = DistributedVectorMath.Reduce(vectors, operation);

        var expected = Fold(Ranks, operation);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], result[i], 12);
    }

    [Theory]
    [InlineData(ReductionOperation.Sum)]
    [InlineData(ReductionOperation.Average)]
    [InlineData(ReductionOperation.Product)]
    [InlineData(ReductionOperation.Min)]
    [InlineData(ReductionOperation.Max)]
    public void Reduce_Float_MatchesPerElementFold(ReductionOperation operation)
    {
        var vectors = new List<Vector<float>>();
        foreach (var rank in Ranks) vectors.Add(new Vector<float>(Array.ConvertAll(rank, v => (float)v)));

        var result = DistributedVectorMath.Reduce(vectors, operation);

        var expected = Fold(Ranks, operation);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], result[i], 5);
    }

    [Fact]
    public void DivideInPlace_And_CopyInto_MatchDirectValues()
    {
        var values = new[] { 3.0, -6.0, 1.5 };
        DistributedVectorMath.DivideInPlace<double>(values, 3);
        Assert.Equal(new[] { 1.0, -2.0, 0.5 }, values);

        var destination = new Vector<double>(2);
        DistributedVectorMath.CopyInto(destination, new Vector<double>(new[] { 7.0, 8.0, 9.0 }));
        Assert.Equal(7.0, destination[0]);
        Assert.Equal(8.0, destination[1]);
    }

    [Fact]
    public void CopyInto_RunsTheWriteNotificationAfterTheCopy()
    {
        // Taking the writable span notifies before the write; the indexer notified after it. CopyInto must also
        // notify after the copy, so a reader cannot cache the old values under the new state.
        var destination = new Vector<double>(3);
        double seenAtLastNotification = double.NaN;
        destination.SetWriteObserver(() => seenAtLastNotification = destination.AsSpan()[2]);

        DistributedVectorMath.CopyInto(destination, new Vector<double>(new[] { 1.0, 2.0, 3.0 }));

        Assert.Equal(3.0, seenAtLastNotification);
        Assert.Equal(3.0, destination[2]);
    }

    // The fold the backends used per element: start from rank 0, combine ranks in order; Average divides at the end.
    private static double[] Fold(double[][] ranks, ReductionOperation operation)
    {
        var result = (double[])ranks[0].Clone();
        for (int j = 1; j < ranks.Length; j++)
        {
            for (int i = 0; i < result.Length; i++)
            {
                double b = ranks[j][i];
                result[i] = operation switch
                {
                    ReductionOperation.Product => result[i] * b,
                    ReductionOperation.Min => Math.Min(result[i], b),
                    ReductionOperation.Max => Math.Max(result[i], b),
                    _ => result[i] + b
                };
            }
        }

        if (operation == ReductionOperation.Average)
            for (int i = 0; i < result.Length; i++) result[i] /= ranks.Length;
        return result;
    }
}
