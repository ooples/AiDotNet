using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// A forecaster that cuts its lookback windows from a series trains on complete windows. Windows padded with the first
/// value ahead of the series used to be a quarter of the rows here, and whether the forecast followed the series then
/// depended on the seed.
/// </summary>
public class CompleteWindowTrainingTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void NLinear_ContinuesTrendAndCycle_WhateverTheSeed(int seed)
    {
        static double Series(int t) => (0.5 * t) + (3.0 * Math.Sin(2.0 * Math.PI * t / 20.0));
        const int trained = 100, ahead = 20;
        var times = new Matrix<double>(trained, 1);
        for (int t = 0; t < trained; t++) times[t, 0] = t;
        var values = new Vector<double>(Enumerable.Range(0, trained).Select(Series).ToArray());
        using var model = new NLinearModel<double>(new NLinearOptions<double>
        {
            LookbackWindow = 24, LearningRate = 0.01, Epochs = 50, Seed = seed,
        });

        model.Train(times, values);
        var forecast = model.Forecast(values, ahead).ToArray();

        double[] actual = Enumerable.Range(trained, ahead).Select(Series).ToArray();
        double rise = actual.Skip(ahead / 2).Average() - actual.Take(ahead / 2).Average();
        double forecastRise = forecast.Skip(ahead / 2).Average() - forecast.Take(ahead / 2).Average();
        Assert.InRange(forecastRise, rise / 2.0, rise * 1.5);
    }
}
