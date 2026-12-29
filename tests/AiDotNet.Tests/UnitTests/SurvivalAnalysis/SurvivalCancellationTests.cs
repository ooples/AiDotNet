using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>Verifies that iterative survival analysis models honor <see cref="BuildCancellation"/> promptly.</summary>
public class SurvivalCancellationTests
{
    private static (Matrix<double> X, Vector<double> Times, Vector<double> Events) MakeSurvivalData(int n = 80, int p = 4)
    {
        var rng = new Random(42);
        var x = new Matrix<double>(n, p);
        var times = new Vector<double>(n);
        var events = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double linear = 0.0;
            for (int j = 0; j < p; j++)
            {
                double v = rng.NextDouble() * 2.0 - 1.0;
                x[i, j] = v;
                linear += (j == 0 ? 0.5 : -0.2) * v;
            }

            times[i] = Math.Max(0.1, Math.Exp(linear) * (0.5 + rng.NextDouble() * 5.0));
            events[i] = i % 4 == 0 ? 0 : 1;
        }

        return (x, times, events);
    }

    private static void AssertCancelsPromptly(Action fit)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        var sw = Stopwatch.StartNew();
        Assert.ThrowsAny<OperationCanceledException>(fit);
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}.");
    }

    [Fact]
    public void RandomSurvivalForest_CancelsPromptly()
    {
        var (x, times, events) = MakeSurvivalData();
        var model = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 500, Seed = 1 });
        AssertCancelsPromptly(() => model.Fit(times, events, x));
    }

    [Fact]
    public void CoxProportionalHazards_CancelsPromptly()
    {
        var (x, times, events) = MakeSurvivalData();
        var model = new CoxProportionalHazards<double>(new CoxProportionalHazardsOptions { MaxIterations = 500 });
        AssertCancelsPromptly(() => model.Fit(times, events, x));
    }

    [Fact]
    public void WeibullAFT_CancelsPromptly()
    {
        var (x, times, events) = MakeSurvivalData();
        var model = new WeibullAFT<double>(new WeibullAFTOptions { MaxIterations = 500 });
        AssertCancelsPromptly(() => model.Fit(times, events, x));
    }

    [Fact]
    public void LogNormalAFT_CancelsPromptly()
    {
        var (x, times, events) = MakeSurvivalData();
        var model = new LogNormalAFT<double>(new LogNormalAFTOptions { MaxIterations = 500 });
        AssertCancelsPromptly(() => model.Fit(times, events, x));
    }
}
