using System;
using System.Linq;
using AiDotNet.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>Leaf curves, ensemble and risk of a survival forest: three trees on ten rows against scikit-survival 0.28.0.</summary>
public class SurvivalForestCurvesTests
{
    private static readonly double[] Times = { 5, 12, 5, 18, 9, 21, 9, 15, 11, 14 };
    private static readonly int[] Events = { 1, 0, 1, 1, 1, 0, 1, 0, 1, 1 };
    private static readonly double[] EventTimes = { 5, 9, 11, 14, 18 };

    private static readonly int[][] Leaves =
    {
        new[] { 0, 2, 6 }, new[] { 1, 3, 9 }, new[] { 4, 5, 7, 8 },
        new[] { 0, 2, 4, 6 }, new[] { 1, 3, 9 }, new[] { 5, 7, 8 },
        new[] { 0, 2, 4, 6 }, new[] { 1, 3, 9 }, new[] { 5, 7, 8 }
    };

    private static (double[] CumulativeHazard, double[] Survival) Leaf(int[] rows) => SurvivalForestCurves.Leaf(
        rows.Select(r => Times[r]).ToArray(), rows.Select(r => Events[r]).ToArray(), EventTimes);

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int k = 0; k < expected.Length; k++)
        {
            Assert.Equal(expected[k], actual[k], 13);
        }
    }

    [Fact]
    public void Leaves_MatchTheReference()
    {
        var hazards = new[]
        {
            new[] { 2 / 3.0, 5 / 3.0, 5 / 3.0, 5 / 3.0, 5 / 3.0 },
            new[] { 0, 0, 0, 0.5, 1.5 },
            new[] { 0, 0.25, 7 / 12.0, 7 / 12.0, 7 / 12.0 },
            new[] { 0.5, 1.5, 1.5, 1.5, 1.5 },
            new[] { 0, 0, 0, 0.5, 1.5 },
            new[] { 0, 0, 1 / 3.0, 1 / 3.0, 1 / 3.0 }
        };
        var survivals = new[]
        {
            new[] { 1 / 3.0, 0, 0, 0, 0 },
            new[] { 1, 1, 1, 0.5, 0 },
            new[] { 1, 0.75, 0.5, 0.5, 0.5 },
            new[] { 0.5, 0, 0, 0, 0 },
            new[] { 1, 1, 1, 0.5, 0 },
            new[] { 1, 1, 2 / 3.0, 2 / 3.0, 2 / 3.0 }
        };

        for (int leaf = 0; leaf < hazards.Length; leaf++)
        {
            var (hazard, survival) = Leaf(Leaves[leaf]);
            AssertClose(hazards[leaf], hazard);
            AssertClose(survivals[leaf], survival);
        }
    }

    [Fact]
    public void EnsembleAndRisk_MatchTheReference()
    {
        var hazards = new double[Leaves.Length, EventTimes.Length];
        var survivals = new double[Leaves.Length, EventTimes.Length];
        var leafOfSubject = Enumerable.Range(0, 3).Select(_ => new int[Times.Length]).ToArray();
        for (int leaf = 0; leaf < Leaves.Length; leaf++)
        {
            var (hazard, survival) = Leaf(Leaves[leaf]);
            for (int k = 0; k < EventTimes.Length; k++)
            {
                hazards[leaf, k] = hazard[k];
                survivals[leaf, k] = survival[k];
            }

            foreach (int row in Leaves[leaf])
            {
                leafOfSubject[leaf / 3][row] = leaf;
            }
        }

        double[,] ensembleHazard = SurvivalForestCurves.Average(hazards, leafOfSubject);
        double[,] ensembleSurvival = SurvivalForestCurves.Average(survivals, leafOfSubject);
        double[] Row(double[,] values, int row) => Enumerable.Range(0, 5).Select(k => values[row, k]).ToArray();

        AssertClose(new[] { 5 / 9.0, 14 / 9.0, 14 / 9.0, 14 / 9.0, 14 / 9.0 }, Row(ensembleHazard, 0));
        AssertClose(new[] { 1 / 3.0, 13 / 12.0, 43 / 36.0, 43 / 36.0, 43 / 36.0 }, Row(ensembleHazard, 4));
        AssertClose(new[] { 0, 1 / 12.0, 5 / 12.0, 5 / 12.0, 5 / 12.0 }, Row(ensembleHazard, 8));
        AssertClose(new[] { 4 / 9.0, 0, 0, 0, 0 }, Row(ensembleSurvival, 6));
        AssertClose(new[] { 2 / 3.0, 0.25, 1 / 6.0, 1 / 6.0, 1 / 6.0 }, Row(ensembleSurvival, 4));
        AssertClose(new[] { 1, 11 / 12.0, 11 / 18.0, 11 / 18.0, 11 / 18.0 }, Row(ensembleSurvival, 5));
        AssertClose(new[] { 61 / 9.0, 2, 61 / 9.0, 2, 5, 4 / 3.0, 61 / 9.0, 4 / 3.0, 4 / 3.0, 2 },
            SurvivalForestCurves.Risk(ensembleHazard));
    }

    [Fact]
    public void Leaf_IgnoresTheOrder_AndCountsRepeatedRows()
    {
        // At 5 two of four rows have the event, at 9 both rows still at risk do.
        var (hazard, survival) = SurvivalForestCurves.Leaf(
            new double[] { 9, 5, 9, 5 }, new[] { 1, 1, 1, 1 }, new double[] { 1, 5, 9, 30 });

        AssertClose(new[] { 0, 0.5, 1.5, 1.5 }, hazard);
        AssertClose(new[] { 1, 0.5, 0, 0 }, survival);
        var (flat, one) = SurvivalForestCurves.Leaf(new double[] { 3 }, new[] { 0 }, new double[] { 2, 4 });
        AssertClose(new double[] { 0, 0 }, flat);
        AssertClose(new double[] { 1, 1 }, one);
    }

    [Fact]
    public void WrongShapes_AreRejected()
    {
        Assert.Throws<ArgumentException>(
            () => SurvivalForestCurves.Leaf(Array.Empty<double>(), Array.Empty<int>(), EventTimes));
        Assert.Throws<ArgumentException>(() => SurvivalForestCurves.Average(new double[1, 1], Array.Empty<int[]>()));
        Assert.Throws<ArgumentException>(
            () => SurvivalForestCurves.Average(new double[1, 1], new[] { new[] { 0, 0 }, new[] { 0 } }));
    }
}
