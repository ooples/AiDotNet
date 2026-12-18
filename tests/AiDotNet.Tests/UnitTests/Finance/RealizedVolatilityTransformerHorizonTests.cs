using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Volatility;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// RealizedVolatilityTransformer had no horizon head: Predict and Forecast returned the [B, 90, 1] input window while
/// PredictionHorizon was 5, and Train rejected a [B, 5, 1] target. The encoder output is now pooled over time and a head
/// emits ForecastHorizon x NumAssets values.
/// </summary>
public class RealizedVolatilityTransformerHorizonTests
{
    [Fact]
    public void Predict_and_Forecast_return_the_horizon_and_Train_accepts_it()
    {
        // The construction the class documentation shows.
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 1);
        var model = new RealizedVolatilityTransformer<double>(architecture, new RealizedVolatilityTransformerOptions<double>
        {
            Seed = 42, HiddenSize = 8, NumHeads = 2, NumLayers = 1, DropoutRate = 0.0,
        });
        Assert.Equal(5, model.PredictionHorizon);

        var x = Returns(2, 0);
        Assert.Equal(new[] { 2, 5, 1 }, model.Predict(x).Shape.ToArray());
        Assert.Equal(new[] { 2, 5, 1 }, model.Forecast(x).Shape.ToArray());

        var target = new Tensor<double>(Enumerable.Repeat(0.02, 8 * 5).ToArray(), new[] { 8, 5, 1 });
        model.Train(Returns(8, 1), target);

        var after = model.Predict(x).ToArray();
        Assert.Equal(2 * 5, after.Length);
        Assert.All(after, v => Assert.True((!double.IsNaN(v) && !double.IsInfinity(v)) && v > 0.0));
        Assert.Equal(new[] { 3, 1 }, model.ForecastVolatility(x, 3).Shape.ToArray());
    }

    private static Tensor<double> Returns(int batch, int seed)
    {
        var random = new Random(seed);
        var data = new double[batch * 90];
        for (int i = 0; i < data.Length; i++)
            data[i] = 0.01 * (random.NextDouble() - 0.5);
        return new Tensor<double>(data, new[] { batch, 90, 1 });
    }
}
