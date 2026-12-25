using AiDotNet.Models.Options;
using System;
using System.Linq;
using AiDotNet.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;

/// <summary>
/// Regression tests for the log-rank split statistic of <see cref="RandomSurvivalForest{T}"/>.
/// The hypergeometric variance term N^2 (N - 1) was evaluated in 32-bit integers, which overflows
/// as soon as a node has 1,291 or more subjects at risk, producing negative variance contributions
/// and a wrong split score.
/// </summary>
public class RandomSurvivalForestPrecisionTests
{
    [Fact]
    public void LogRankStatistic_WithMoreThan1290SubjectsAtRisk_MatchesDoublePrecisionReference()
    {
        const int n = 1400;
        var times = new Vector<double>(n);
        var events = new Vector<int>(n);
        var left = new int[n / 2];
        var right = new int[n / 2];
        for (int i = 0; i < n; i++)
        {
            times[i] = i + 1;
            events[i] = 1;
            if (i % 2 == 0)
            {
                left[i / 2] = i;
            }
            else
            {
                right[i / 2] = i;
            }
        }

        // The feature puts the left rows first, and with half the rows as the smallest leaf only that split is allowed.
        int[] order = left.Concat(right).ToArray();
        var split = LogRankSplitRule.FindBest(
            Enumerable.Range(0, n).Select(i => i < n / 2 ? 0.0 : 1.0).ToArray(),
            order.Select(row => times[row]).ToArray(), order.Select(row => events[row]).ToArray(), minLeafSize: n / 2);
        Assert.NotNull(split);
        double actual = split.Value.Statistic;

        // Independent double-precision log-rank reference. With distinct times, one event occurs at
        // each time t = 1..n; subject i (time i + 1) is at risk at t while i + 1 >= t.
        double observed = 0, expected = 0, variance = 0;
        for (int t = 1; t <= n; t++)
        {
            double leftAtRisk = 0, rightAtRisk = 0;
            for (int i = 0; i < n; i++)
            {
                if (i + 1 < t) continue;
                if (i % 2 == 0) leftAtRisk++; else rightAtRisk++;
            }

            double total = leftAtRisk + rightAtRisk;
            if (total <= 1) continue;

            double leftEvents = (t - 1) % 2 == 0 ? 1 : 0;
            observed += leftEvents;
            expected += leftAtRisk / total;
            variance += leftAtRisk * rightAtRisk * (total - 1) / (total * total * (total - 1));
        }

        double reference = Math.Abs((observed - expected) / Math.Sqrt(variance));

        // Old int arithmetic gave 0.12597...; the correct statistic is 0.11383...
        Assert.Equal(reference, actual, 9);
    }
    /// <summary>
    /// scikit-survival 0.28.0 reference: RandomSurvivalForest(n_estimators=3, bootstrap=False,
    /// max_features=None, min_samples_leaf=3, min_samples_split=6, max_depth=None) on this toy set.
    /// Without bootstrap and with every feature considered, each tree is the same for any random_state
    /// (checked for random_state 0..5), so the forest is deterministic.
    /// </summary>
    private static (Matrix<double> X, Vector<double> Times, Vector<int> Events, Matrix<double> Query, Vector<double> QueryTimes) ScikitSurvivalToySet()
    {
        double[,] x =
        {
            { 3, 11 }, { 7, 2 }, { 1, 14 }, { 12, 5 }, { 9, 9 }, { 15, 1 }, { 4, 13 }, { 10, 7 },
            { 2, 16 }, { 13, 3 }, { 6, 12 }, { 16, 8 }, { 8, 4 }, { 11, 15 }, { 5, 6 }, { 14, 10 },
        };
        var times = new Vector<double>(new[] { 5.0, 12.0, 3.0, 18.0, 9.0, 21.0, 4.0, 14.0, 2.0, 20.0, 7.0, 16.0, 12.0, 10.0, 8.0, 17.0 });
        var events = new Vector<int>(new[] { 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1 });
        double[,] query = { { 3, 11 }, { 8, 8 }, { 14, 2 }, { 6, 15 } };

        // scikit-survival unique_times_ (event and censoring times)
        var queryTimes = new Vector<double>(new[] { 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0, 17.0, 18.0, 20.0, 21.0 });
        return (new Matrix<double>(x), times, events, new Matrix<double>(query), queryTimes);
    }

    private static RandomSurvivalForest<double> FitScikitSurvivalToyForest()
    {
        var (x, times, events, _, _) = ScikitSurvivalToySet();
        var forest = new RandomSurvivalForest<double>(
            new RandomSurvivalForestOptions { NumTrees = 3, MaxDepth = 50, MinSamplesLeaf = 3, MaxFeatures = 2, Seed = 0, Bootstrap = false });
        forest.FitSurvival(x, times, events);
        return forest;
    }

    [Fact]
    public void EnsembleMortality_MatchesScikitSurvival()
    {
        var (_, _, _, query, _) = ScikitSurvivalToySet();
        var risk = FitScikitSurvivalToyForest().PredictHazardRatio(query);

        // RandomSurvivalForest.predict: ensemble CHF summed over the event times (Ishwaran et al. 2008).
        double[] expected = { 17.666666666666668, 8.833333333333332, 2.0, 11.0 };
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], risk[i], 12);
    }

    /// <summary>The log-rank statistic of one split, written out from Ishwaran et al. (2008), section 3; null without a variance.</summary>
    private static double? LogRank(double[] times, int[] events, int left)
    {
        double numerator = 0, variance = 0;
        foreach (double t in times.Where((_, i) => events[i] != 0).Distinct())
        {
            double atRisk = times.Count(value => value >= t), leftAtRisk = times.Take(left).Count(value => value >= t);
            double deaths = times.Where((value, i) => value == t && events[i] != 0).Count();
            double leftDeaths = times.Where((value, i) => i < left && value == t && events[i] != 0).Count();
            double share = leftAtRisk / atRisk;
            numerator += leftDeaths - deaths * share;
            if (atRisk > 1) variance += share * (1 - share) * (atRisk - deaths) / (atRisk - 1) * deaths;
        }

        return variance > 1e-12 ? Math.Abs(numerator) / Math.Sqrt(variance) : null;
    }

    [Fact]
    public void SplitRule_FindsTheLargestLogRankStatisticOfAllSplits()
    {
        var random = new Random(11);
        for (int round = 0; round < 60; round++)
        {
            // Few distinct values and times, so that both have ties.
            int n = 12 + random.Next(20);
            var values = Enumerable.Range(0, n).Select(_ => (double)random.Next(8)).OrderBy(v => v).ToArray();
            var times = Enumerable.Range(0, n).Select(_ => 1.0 + random.Next(9)).ToArray();
            var events = Enumerable.Range(0, n).Select(_ => random.Next(3) == 0 ? 0 : 1).ToArray();
            double? largest = Enumerable.Range(3, n - 5).Where(left => values[left - 1] < values[left])
                .Select(left => LogRank(times, events, left)).Max();

            var split = LogRankSplitRule.FindBest(values, times, events, minLeafSize: 3);
            Assert.Equal(largest.HasValue, split.HasValue);
            if (split is not LogRankSplit found || largest is not double expected)
            {
                continue;
            }

            Assert.Equal(expected, found.Statistic, 8);
            Assert.Equal(LogRank(times, events, found.LeftCount) ?? double.NaN, found.Statistic, 8);
            Assert.True(values[found.LeftCount - 1] < values[found.LeftCount]);
        }
    }

    [Fact]
    public void SplitRule_KeepsASplitWhoseStatisticIsZero()
    {
        // Both sides have the same times, so the numerator is 0 and the variance is not.
        double[] values = { 0, 0, 0, 1, 1, 1 }, times = { 1, 2, 3, 1, 2, 3 };
        int[] events = { 1, 1, 1, 1, 1, 1 };
        var split = LogRankSplitRule.FindBest(values, times, events, minLeafSize: 3);
        Assert.NotNull(split);
        Assert.Equal(3, split.Value.LeftCount);
        Assert.Equal(0.0, split.Value.Statistic);

        // All die at once: there is no variance, so there is no split.
        Assert.Null(LogRankSplitRule.FindBest(values, new double[] { 1, 1, 1, 1, 1, 1 }, events, minLeafSize: 3));
    }

    [Fact]
    public void DecimalValuesThatAreEqualAsDoubles_StayDistinct()
    {
        const decimal step = 0.0000000000000000001m;
        Assert.Equal((double)1m, (double)(1m + 11 * step));

        // Rows 0-5 die at 1 and rows 6-11 one step later; the feature differs by single steps too.
        var x = new Matrix<decimal>(12, 1);
        var times = new Vector<decimal>(12);
        var events = new Vector<int>(12);
        for (int i = 0; i < 12; i++)
        {
            x[i, 0] = 1m + i * step;
            times[i] = i < 6 ? 1m : 1m + step;
            events[i] = 1;
        }

        var forest = new RandomSurvivalForest<decimal>(
            new RandomSurvivalForestOptions { NumTrees = 1, MaxDepth = 1, MinSamplesLeaf = 6, Seed = 0, Bootstrap = false });
        forest.FitSurvival(x, times, events);
        var survival = forest.PredictSurvivalProbability(x, new Vector<decimal>(new[] { 1m, 1m + step }));
        for (int i = 0; i < 12; i++)
        {
            Assert.Equal(i < 6 ? 0m : 1m, survival[i, 0]);
            Assert.Equal(0m, survival[i, 1]);
        }
    }

    [Fact]
    public void MissingValues_GoRightInTrainingAndInPrediction()
    {
        // The rows without a value die late; the split puts them on the right, where a prediction looks for them too.
        // Half the rows per leaf allow only the split between the two groups; smaller left groups score higher.
        const int n = 24;
        var x = new Matrix<double>(n, 1);
        var times = new Vector<double>(n);
        var events = new Vector<int>(n);
        for (int i = 0; i < n; i++)
        {
            bool missing = i % 2 == 0;
            x[i, 0] = missing ? double.NaN : i;
            times[i] = missing ? 100 + i : 1 + i;
            events[i] = 1;
        }

        var forest = new RandomSurvivalForest<double>(
            new RandomSurvivalForestOptions { NumTrees = 1, MaxDepth = 1, MinSamplesLeaf = n / 2, Seed = 0, Bootstrap = false });
        forest.FitSurvival(x, times, events);
        var survival = forest.PredictSurvivalProbability(x, new Vector<double>(new[] { 50.0 }));
        for (int i = 0; i < n; i++) Assert.Equal(i % 2 == 0 ? 1.0 : 0.0, survival[i, 0], 12);
    }

    [Fact]
    public void EnsembleCumulativeHazard_MatchesScikitSurvival()
    {
        var (_, _, _, query, queryTimes) = ScikitSurvivalToySet();
        var chf = FitScikitSurvivalToyForest().PredictCumulativeHazard(queryTimes, query);

        double[,] expected =
        {
            { 1.0 / 3, 0.8333333333333334, 0.8333333333333334, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333, 1.8333333333333333 },
            { 0, 0, 0, 0, 0, 0, 0.25, 0.25, 0.9166666666666666, 1.9166666666666667, 1.9166666666666667, 1.9166666666666667, 1.9166666666666667, 1.9166666666666667, 1.9166666666666667 },
            { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 1.5 },
            { 0, 0, 0, 0, 0.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5 },
        };
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                Assert.Equal(expected[i, j], chf[i, j], 12);
    }

    [Fact]
    public void EnsembleSurvival_MatchesScikitSurvival()
    {
        var (_, _, _, query, queryTimes) = ScikitSurvivalToySet();
        var survival = FitScikitSurvivalToyForest().PredictSurvivalProbability(query, queryTimes);

        double[,] expected =
        {
            { 2.0 / 3, 1.0 / 3, 1.0 / 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            { 1, 1, 1, 1, 1, 1, 0.75, 0.75, 0.25, 0, 0, 0, 0, 0, 0 },
            { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.5, 0 },
            { 1, 1, 1, 1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        };
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                Assert.Equal(expected[i, j], survival[i, j], 12);
    }
}
