using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TimesNet and TFT applied RevIN in Forecast only; Predict and the training forward skipped it, so after training
/// Forecast fed the network normalized input it had never seen (Forecast MSE 15.7 vs Predict 0.126 on 10 + sin).
/// All three now share ForecastCore's normalization.
/// </summary>
public class RevInSharedPathTests
{
    private const int Features = 2;

    [Fact]
    public void TimesNet_Forecast_equals_Predict_after_training_and_RevIN_reaches_Predict() =>
        AssertSharedPath(
            new TimesNet<double>(Architecture(), new TimesNetOptions<double>
            {
                SequenceLength = 16, PredictionHorizon = 4, NumFeatures = Features, ModelDimension = 8,
                FeedForwardDimension = 8, NumLayers = 1, TopK = 2, ConvKernelSize = 3, Dropout = 0.0, Seed = 7,
                LearningRate = 1e-3,
            }),
            length: 16, horizon: 4);

    [Fact]
    public void TFT_Forecast_equals_Predict_after_training_and_RevIN_reaches_Predict() =>
        AssertSharedPath(
            new TFT<double>(Architecture(), new TemporalFusionTransformerOptions<double>
            {
                LookbackWindow = 16, ForecastHorizon = 4, HiddenSize = 8, NumAttentionHeads = 2, NumLayers = 1,
                DropoutRate = 0.0, Seed = 7, LearningRate = 1e-3,
            }),
            length: 16, horizon: 4);

    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Features, outputSize: Features);

    private static void AssertSharedPath(ForecastingModelBase<double> model, int length, int horizon)
    {
        const int batch = 4;
        var x = Window(batch, 0, length, offset: 10.0);
        var y = Window(batch, length, horizon, offset: 10.0);
        for (int step = 0; step < 3; step++)
            model.Train(x, y);

        var predicted = model.Predict(x).ToArray();
        var forecast = model.Forecast(x).ToArray();
        Assert.Equal(batch * horizon * Features, predicted.Length);
        Assert.Equal(predicted.Length, forecast.Length);
        for (int i = 0; i < predicted.Length; i++)
            Assert.Equal(forecast[i], predicted[i], 10);

        // RevIN makes the forecast shift-equivariant: Predict(x + c) = Predict(x) + c. Without it in Predict, a level
        // shift of 25 goes through the raw-scale network and does not come out as +25.
        var shifted = model.Predict(Window(batch, 0, length, offset: 35.0)).ToArray();
        for (int i = 0; i < predicted.Length; i++)
            Assert.Equal(predicted[i] + 25.0, shifted[i], 6);
    }

    private static Tensor<double> Window(int batch, int start, int steps, double offset)
    {
        var data = new double[batch * steps * Features];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < steps; t++)
                for (int f = 0; f < Features; f++)
                    data[(b * steps + t) * Features + f] = offset + Math.Sin(2.0 * Math.PI * (start + t + 3 * b) / 12.0 + f);
        return new Tensor<double>(data, new[] { batch, steps, Features });
    }
}
