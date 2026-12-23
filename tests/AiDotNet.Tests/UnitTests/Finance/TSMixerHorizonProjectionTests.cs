using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TSMixer's temporal projection Linear(L -> H) acted on the hidden axis, so the network returned the 96-step lookback:
/// Predict gave [B, 96, 7], Forecast sliced the first 24 steps, and Train rejected a [B, 24, 7] target. The projection
/// now maps the time axis (Chen et al. 2023), and the documented construction works.
/// </summary>
public class TSMixerHorizonProjectionTests
{
    [Fact]
    public void Predict_Forecast_and_Train_use_the_horizon()
    {
        // The construction the class documentation shows.
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 7, outputSize: 7);
        var model = new TSMixer<double>(architecture, new TSMixerOptions<double>
        {
            Seed = 42, FeedForwardDimension = 8, NumBlocks = 1, Dropout = 0.0,
        });

        var x = Fill(new[] { 2, 96, 7 }, 0.0);
        Assert.Equal(new[] { 2, 24, 7 }, model.Predict(x).Shape.ToArray());
        Assert.Equal(new[] { 2, 24, 7 }, model.Forecast(x).Shape.ToArray());

        model.Train(Fill(new[] { 8, 96, 7 }, 0.0), Fill(new[] { 8, 24, 7 }, 96.0));
        var after = model.Predict(x);
        Assert.Equal(new[] { 2, 24, 7 }, after.Shape.ToArray());
        Assert.All(after.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    private static Tensor<double> Fill(int[] shape, double start)
    {
        int steps = shape[1], features = shape[2];
        var data = new double[shape[0] * steps * features];
        for (int b = 0; b < shape[0]; b++)
            for (int t = 0; t < steps; t++)
                for (int f = 0; f < features; f++)
                    data[(b * steps + t) * features + f] = Math.Sin(2.0 * Math.PI * (start + t + b) / 24.0 + f);
        return new Tensor<double>(data, shape);
    }
}
