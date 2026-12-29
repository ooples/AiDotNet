using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>Verifies that iterative time-series models and optimizers honor <see cref="BuildCancellation"/> promptly.</summary>
public class TimeSeriesCancellationTests
{
    private static (Matrix<double> X, Vector<double> Y) MakeSeries(int n = 60)
    {
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = t;
            y[t] = 10.0 + 0.1 * t + 2.0 * Math.Sin(2.0 * Math.PI * t / 12.0) + 0.2 * Math.Cos(t);
        }

        return (x, y);
    }

    private static void AssertPreCancelledThrowsPromptly(Action train)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        var sw = Stopwatch.StartNew();
        Assert.ThrowsAny<OperationCanceledException>(train);
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}.");
    }

    [Fact]
    public void ARIMAModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { P = 2, D = 1, Q = 1, MaxIterations = 500 });
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void SARIMAModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new SARIMAModel<double>(new SARIMAOptions<double> { P = 1, D = 1, Q = 1, SeasonalP = 1, SeasonalD = 0, SeasonalQ = 1, SeasonalPeriod = 12, MaxIterations = 500 });
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void TBATSModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = [12], MaxIterations = 500 });
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void ProphetModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(new ProphetOptions<double, Matrix<double>, Vector<double>>());
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void GARCHModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new GARCHModel<double>(new GARCHModelOptions<double> { MaxIterations = 500 });
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void UnobservedComponentsModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 500 });
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void BayesianStructuralTimeSeriesModel_CancelsPromptly()
    {
        var (x, y) = MakeSeries();
        var model = new BayesianStructuralTimeSeriesModel<double>(new BayesianStructuralTimeSeriesOptions<double>());
        AssertPreCancelledThrowsPromptly(() => model.Train(x, y));
    }

    [Fact]
    public void StateSpaceEm_CancellationAfterSmoothingReturnsTheCompletedPass()
    {
        using var cts = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(cts.Token);
        double[][] observations = [[1.0], [2.0], [1.5], [3.0]];
        double[,] transition = { { 0.8 } }, observation = { { 1.0 } };
        double[,] processNoise = { { 0.1 } }, observationNoise = { { 0.2 } };
        int passes = 0;
        var fit = LinearGaussianStateSpaceEm.Estimate(observations, [0.0],
            transition, observation, processNoise, observationNoise, 20, 0.0,
            iteration =>
            {
                Assert.Equal(0, iteration);
                passes++;
                cts.Cancel();
            });

        Assert.Equal(1, passes);
        Assert.Equal(0, fit.Iterations);
        Assert.True(!double.IsNaN(fit.LogLikelihood) && !double.IsInfinity(fit.LogLikelihood));
        var expected = LinearGaussianStateSpaceEm.SmoothStates(observations, [0.0],
            transition, observation, processNoise, observationNoise);
        Assert.NotNull(expected);
        Assert.Equal(observations.Length, fit.Smoothed.Length);
        for (int i = 0; i < observations.Length; i++)
            Assert.Equal(expected![i], fit.Smoothed[i]);
    }

    [Fact]
    public void HoltWintersEstimation_CancelsDuringSimplexBeforeAnotherRestart()
    {
        using var cts = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(cts.Token);
        int calls = 0;
        var error = Assert.ThrowsAny<OperationCanceledException>(() =>
            HoltWintersEstimation.Minimize(point =>
            {
                // One start value, one vertex probe, two initial values, then reflection.
                if (++calls == 5) cts.Cancel();
                return point[0] * point[0];
            }, [1.0], [0.1], maxIterations: 100));
        Assert.Equal(cts.Token, error.CancellationToken);
        Assert.InRange(calls, 5, 6);
    }

    [Fact]
    public void HoltWintersEstimation_Minimize_CancelsPromptly()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        var sw = Stopwatch.StartNew();
        Assert.ThrowsAny<OperationCanceledException>(() =>
            HoltWintersEstimation.Minimize(v => v[0] * v[0] + v[1] * v[1], [1.0, 1.0], [0.1, 0.1], maxIterations: 10000));
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}.");
    }

    [Fact]
    public void BoundedLbfgsMinimizer_SkipsTheObjectiveWhenCancelledBeforeTheFirstIteration()
    {
        using var cts = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(cts.Token);
        cts.Cancel();

        var minimizer = new BoundedLbfgsMinimizer(1);
        Assert.ThrowsAny<OperationCanceledException>(() => minimizer.Minimize(
            (_, _) => throw new InvalidOperationException("Objective should not run."),
            [1.0], [-2.0], [2.0], [1.0], maxIterations: 0));
    }

    [Fact]
    public void BoundedLbfgsMinimizer_ObservesCancellationFromTheInitialEvaluation()
    {
        using var cts = new CancellationTokenSource();
        using var scope = BuildCancellation.Enter(cts.Token);
        int evaluations = 0;
        var minimizer = new BoundedLbfgsMinimizer(1);
        var error = Assert.ThrowsAny<OperationCanceledException>(() => minimizer.Minimize(
            (x, g) =>
            {
                evaluations++;
                g[0] = 2.0 * x[0];
                cts.Cancel();
                return x[0] * x[0];
            },
            [1.0], [-2.0], [2.0], [1.0]));
        Assert.Equal(cts.Token, error.CancellationToken);
        Assert.Equal(1, evaluations);
    }

    [Fact]
    public void BoundedLbfgsMinimizer_CancelsPromptly()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        var minimizer = new BoundedLbfgsMinimizer(2);
        var sw = Stopwatch.StartNew();
        Assert.ThrowsAny<OperationCanceledException>(() =>
            minimizer.Minimize(
                (double[] x, double[] g) =>
                {
                    g[0] = 2.0 * x[0];
                    g[1] = 2.0 * x[1];
                    return x[0] * x[0] + x[1] * x[1];
                },
                [1.0, 1.0],
                [-10.0, -10.0],
                [10.0, 10.0],
                [1.0, 1.0],
                maxIterations: 10000));
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed}.");
    }
}
