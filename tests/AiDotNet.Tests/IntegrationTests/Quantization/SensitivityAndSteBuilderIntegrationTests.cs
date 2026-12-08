using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Enums;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Quantization;

/// <summary>
/// End-to-end facade tests verifying per-layer quantization sensitivity profiling and 2-stage
/// scale-invariant multiplicative + zero-state trust-region STE through
/// <c>new AiModelBuilder&lt;...&gt;().ConfigureQuantization(...)</c>.
/// </summary>
public class SensitivityAndSteBuilderIntegrationTests
{
    private static (Matrix<double> X, Vector<double> Y) LinearData(int samples)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(123);
        var x = new Matrix<double>(samples, 8);
        var y = new Vector<double>(samples);
        double[] trueWeights = [2.5, -1.8, 0.2, -0.1, 0.05, -0.05, 1.2, -2.2];
        for (int i = 0; i < samples; i++)
        {
            double sum = 0.25;
            for (int j = 0; j < 8; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
                sum += trueWeights[j] * x[i, j];
            }
            y[i] = sum;
        }
        return (x, y);
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithLayerSensitivityProfiling_PopulatesCustomLayerParamsAndPredictsFinite()
    {
        var (x, y) = LinearData(64);
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int4,
            TargetBitWidth = 4,
            GroupSize = 2,
            EnableLayerSensitivityProfiling = true,
            SensitivityMinBitWidth = 2,
            SensitivityMaxBitWidth = 8
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureQuantization(new Int4Quantizer<double, Matrix<double>, Vector<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.NotEmpty(config.CustomLayerParams);

        foreach (var kvp in config.CustomLayerParams)
        {
            Assert.True(kvp.Value.BitWidth.HasValue);
            Assert.InRange(kvp.Value.BitWidth ?? 0, 2, 8);
        }

        var predictions = result.Predict(x);
        Assert.Equal(x.Rows, predictions.Length);
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.False(double.IsNaN(predictions[i]) || double.IsInfinity(predictions[i]),
                $"prediction {i} = {predictions[i]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithTwoStageScaleInvariantSte_RecordsQatAndPredictsFinite()
    {
        var (x, y) = LinearData(64);
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 8,
            GroupSize = 4,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            EnableTwoStageScaleInvariantSte = true,
            SteRequantizeInterval = 4,
            SteTrustRegionRadius = 0.15
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureQuantization(new Int8Quantizer<double, Matrix<double>, Vector<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.True(result.QuantizationInfo?.UsedQAT);
        Assert.Equal(QATMethod.EfficientQAT, result.QuantizationInfo?.QATMethod);

        var predictions = result.Predict(x);
        Assert.Equal(x.Rows, predictions.Length);
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.False(double.IsNaN(predictions[i]) || double.IsInfinity(predictions[i]),
                $"prediction {i} = {predictions[i]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithSensitivityProfilingAndTwoStageSteCombined_Succeeds()
    {
        var (x, y) = LinearData(64);
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 4,
            GroupSize = 2,
            EnableLayerSensitivityProfiling = true,
            SensitivityMinBitWidth = 2,
            SensitivityMaxBitWidth = 8,
            UseQuantizationAwareTraining = true,
            QATMethod = QATMethod.EfficientQAT,
            EnableTwoStageScaleInvariantSte = true,
            SteRequantizeInterval = 5,
            SteTrustRegionRadius = 0.2
        };

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureQuantization(new Int8Quantizer<double, Matrix<double>, Vector<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.True(result.QuantizationInfo?.UsedQAT);
        Assert.NotEmpty(config.CustomLayerParams);

        var predictions = result.Predict(x);
        Assert.Equal(x.Rows, predictions.Length);
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.False(double.IsNaN(predictions[i]) || double.IsInfinity(predictions[i]),
                $"prediction {i} = {predictions[i]}");
        }
    }
}
