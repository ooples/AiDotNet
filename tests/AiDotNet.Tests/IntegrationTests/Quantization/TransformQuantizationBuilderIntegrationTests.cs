using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Enums;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Quantization;

/// <summary>
/// End-to-end facade tests: <c>new AiModelBuilder&lt;...&gt;()</c> + ConfigureModel + ConfigureQuantization with the
/// OSTQuant, FlatQuant and QTIPTrellis strategies and the PVTuning and QuEST QAT methods, through BuildAsync.
/// </summary>
/// <remarks>
/// Quantization (including the QAT conditioning step) is applied by the in-memory build pipeline after training.
/// The streaming training path does not apply quantization, so there is no streaming variant here.
/// </remarks>
public class TransformQuantizationBuilderIntegrationTests
{
    private static (Matrix<double> X, Vector<double> Y) LinearData(int samples)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        var x = new Matrix<double>(samples, 4);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = rng.NextDouble() * 2 - 1;
            y[i] = 1.5 * x[i, 0] - 2.0 * x[i, 1] + 0.75 * x[i, 2] + 0.25 * x[i, 3] + 0.5;
        }
        return (x, y);
    }

    private static async Task<(AiModelResult<double, Matrix<double>, Vector<double>> Result, Matrix<double> X)> BuildQuantizedAsync(
        QuantizationConfig config)
    {
        var (x, y) = LinearData(64);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureQuantization(config)
            .BuildAsync();
        return (result, x);
    }

    [Theory(Timeout = 120000)]
    [InlineData(QuantizationStrategy.OSTQuant)]
    [InlineData(QuantizationStrategy.FlatQuant)]
    [InlineData(QuantizationStrategy.QTIPTrellis)]
    public async Task BuildAsync_WithNewStrategy_AppliesQuantization_AndPredictsFiniteValues(QuantizationStrategy strategy)
    {
        var config = new QuantizationConfig
        {
            Mode = QuantizationMode.Int8,
            Strategy = strategy,
            TargetBitWidth = 4,
            QATTopKLogitCount = 4
        };

        var (result, x) = await BuildQuantizedAsync(config);

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.Equal(strategy, result.QuantizationInfo?.Strategy);

        var predictions = result.Predict(x);
        Assert.Equal(x.Rows, predictions.Length);
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.False(double.IsNaN(predictions[i]) || double.IsInfinity(predictions[i]), $"prediction {i} = {predictions[i]}");
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(QATMethod.PVTuning)]
    [InlineData(QATMethod.QuEST)]
    public async Task BuildAsync_WithNewQatMethod_RecordsQat_AndPredictsFiniteValues(QATMethod method)
    {
        var config = QuantizationConfig.ForQAT(targetBitWidth: 8, method: method);
        config.QATTrustClipFactor = 1.0;
        config.PVTuningScaleStepInterval = 2;

        var (result, x) = await BuildQuantizedAsync(config);

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.UsedQAT);
        Assert.Equal(method, result.QuantizationInfo?.QATMethod);

        var predictions = result.Predict(x);
        Assert.Equal(x.Rows, predictions.Length);
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.False(double.IsNaN(predictions[i]) || double.IsInfinity(predictions[i]), $"prediction {i} = {predictions[i]}");
        }
    }
}
