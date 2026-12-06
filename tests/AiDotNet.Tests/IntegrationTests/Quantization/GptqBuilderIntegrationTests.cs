using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Quantization;

/// <summary>
/// End-to-end facade test: <c>new AiModelBuilder&lt;...&gt;()</c> + ConfigureQuantization(new GPTQQuantizer(...)) with
/// ScaleFloorRatio, GroupSize and GPTQActOrder set on its QuantizationConfiguration, through BuildAsync.
/// </summary>
public class GptqBuilderIntegrationTests
{
    private static (Matrix<double> X, Vector<double> Y) LinearData(int samples)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(17);
        var x = new Matrix<double>(samples, 4);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = rng.NextDouble() * 2 - 1;
            y[i] = 1.5 * x[i, 0] - 2.0 * x[i, 1] + 0.75 * x[i, 2] + 0.25 * x[i, 3] + 0.5;
        }
        return (x, y);
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task BuildAsync_WithGptqOptions_QuantizesAndStaysCloseToFloatModel(bool actOrder)
    {
        var (x, y) = LinearData(64);

        var floatResult = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .BuildAsync();

        var config = QuantizationConfiguration.ForGPTQ(groupSize: 2, actOrder: actOrder);
        config.TargetBitWidth = 8;
        config.ScaleFloorRatio = 0.1;

        var quantResult = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureQuantization(new GPTQQuantizer<double, Matrix<double>, Vector<double>>(config))
            .BuildAsync();

        Assert.NotNull(quantResult.QuantizationInfo);
        Assert.True(quantResult.QuantizationInfo?.IsQuantized);
        Assert.Equal(QuantizationStrategy.GPTQ, quantResult.QuantizationInfo?.Strategy);

        var expected = floatResult.Predict(x);
        var actual = quantResult.Predict(x);
        double range = 0;
        for (int i = 0; i < expected.Length; i++) range = Math.Max(range, Math.Abs(expected[i]));
        for (int i = 0; i < actual.Length; i++)
        {
            Assert.False(double.IsNaN(actual[i]) || double.IsInfinity(actual[i]), $"prediction {i} = {actual[i]}");
            Assert.True(Math.Abs(actual[i] - expected[i]) <= 0.05 * range,
                $"prediction {i}: quantized {actual[i]} vs float {expected[i]}");
        }
    }
}
