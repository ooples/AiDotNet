using System;
using System.Diagnostics;
using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// The state-space model fits by EM (Shumway &amp; Stoffer 1982). Its M-step left out the lag-one smoothed
/// covariance, so the transition estimate was biased toward zero. Its process-noise update was not the
/// maximiser. The observation loadings and the state scale were both free. EM then crept along the
/// unidentified ridge for its whole iteration budget, and every filter step paid for a column-by-column LU
/// inverse. Training a 200-point noisy series took over a minute.
/// </summary>
public class StateSpaceModelEmTests
{
    private static (Matrix<double> X, Vector<double> Y) LocalLevelAr1(int length, double phi, double processSd, double noiseSd, int seed)
    {
        var rng = new Random(seed);
        double Gaussian() => Math.Sqrt(-2.0 * Math.Log(1.0 - rng.NextDouble())) * Math.Cos(2.0 * Math.PI * rng.NextDouble());

        var x = new Matrix<double>(length, 1);
        var y = new Vector<double>(length);
        double state = 0.0;
        for (int t = 0; t < length; t++)
        {
            state = phi * state + processSd * Gaussian();
            x[t, 0] = t;
            y[t] = state + noiseSd * Gaussian();
        }
        return (x, y);
    }

    [Fact]
    public void Em_RecoversTheTransitionOfAnAr1SeenThroughNoise()
    {
        var (x, y) = LocalLevelAr1(600, phi: 0.8, processSd: 1.0, noiseSd: 0.5, seed: 3);
        var model = new StateSpaceModel<double>(new StateSpaceModelOptions<double>());
        model.Train(x, y);

        var transition = (Matrix<double>)(typeof(StateSpaceModel<double>)
            .GetField("_transitionMatrix", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model)
            ?? throw new InvalidOperationException("StateSpaceModel no longer has _transitionMatrix."));
        double phi = transition.GetRow(0)[0];
        Assert.True(Math.Abs(phi - 0.8) < 0.1, $"EM estimated the AR coefficient as {phi:F3}; the series was generated with 0.8.");
    }

    [Fact]
    public void Training_ANoisyTrendingSeries_FinishesInSeconds()
    {
        int n = 200;
        var rng = new Random(42);
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            double gaussian = Math.Sqrt(-2.0 * Math.Log(1.0 - rng.NextDouble())) * Math.Cos(2.0 * Math.PI * rng.NextDouble());
            y[i] = 0.5 * i + 3.0 * Math.Sin(2.0 * Math.PI * i / 20.0) + 0.5 * gaussian;
        }

        var watch = Stopwatch.StartNew();
        new StateSpaceModel<double>().Train(x, y);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(20),
            $"Training took {watch.Elapsed.TotalSeconds:F1} s; it took over 40 s before the EM and inverse fixes.");
    }

    [Fact]
    public void Em_KeepsIteratingWhileTheNoiseEstimatesAreStillMoving()
    {
        // On this series the first M-step leaves F at 0.9999999975 (barely moved from the identity it started at) and a
        // scalar model holds H fixed, while Q moves from 1 to about 0.745 and R from 1 to about 0.557. A convergence
        // check over F and H alone stopped EM right there; the second step moves F to about 1.115.
        var x = new Matrix<double>(4, 1);
        for (int t = 0; t < 4; t++) x[t, 0] = t;
        var y = new Vector<double>(new[] { 0.0, 0.60755865, 1.21511730, 1.82267595 });

        Matrix<double> Field(StateSpaceModel<double> model, string name)
            => (Matrix<double>)(typeof(StateSpaceModel<double>)
                .GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model)
                ?? throw new InvalidOperationException($"StateSpaceModel no longer has {name}."));
        StateSpaceModel<double> Train(int maxIterations)
        {
            var model = new StateSpaceModel<double>(new StateSpaceModelOptions<double>
            {
                Trend = AiDotNet.Enums.AutoRegressiveTrend.None,
                MaxIterations = maxIterations
            });
            model.Train(x, y);
            return model;
        }

        var oneStep = Train(1);
        var full = Train(1000);

        Assert.NotEqual(Field(oneStep, "_transitionMatrix")[0, 0], Field(full, "_transitionMatrix")[0, 0]);
        Assert.NotEqual(Field(oneStep, "_processNoise")[0, 0], Field(full, "_processNoise")[0, 0]);
    }

    [Fact]
    public void A_missing_value_in_another_observed_series_is_refused()
    {
        var x = new Matrix<double>(30, 1);
        var y = new Vector<double>(30);
        for (int t = 0; t < 30; t++)
        {
            x[t, 0] = Math.Cos(t);
            y[t] = Math.Sin(t);
        }

        x[4, 0] = double.NaN;
        var model = new StateSpaceModel<double>(new StateSpaceModelOptions<double> { ObservationSize = 2 });
        Assert.Contains("row 4, column 0", Assert.Throws<ArgumentException>(() => model.Train(x, y)).Message);
    }
}
