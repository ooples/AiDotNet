using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Quantization;

/// <summary>
/// End-to-end facade tests verifying per-layer quantization sensitivity profiling and 2-stage
/// scale-invariant multiplicative + zero-state trust-region STE through
/// <c>new AiModelBuilder&lt;...&gt;().ConfigureQuantization(...)</c>, on a layered network (the only kind the
/// per-layer widths apply to).
/// </summary>
public class SensitivityAndSteBuilderIntegrationTests
{
    private const int Features = 8;
    private const int Samples = 64;

    private static (Tensor<double> X, Tensor<double> Y) LinearData()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(123);
        var x = new double[Samples, Features];
        var y = new double[Samples, 1];
        double[] trueWeights = [2.5, -1.8, 0.2, -0.1, 0.05, -0.05, 1.2, -2.2];
        for (int i = 0; i < Samples; i++)
        {
            double sum = 0.25;
            for (int j = 0; j < Features; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
                sum += trueWeights[j] * x[i, j];
            }
            y[i, 0] = sum;
        }
        return (Tensor<double>.FromMatrix(new Matrix<double>(x)), Tensor<double>.FromMatrix(new Matrix<double>(y)));
    }

    // Three weighted layers; the middle one is a different type, so it has a name of its own to skip by.
    private static FeedForwardNeuralNetwork<double> Network()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(outputSize: 16, activationFunction: new ReLUActivation<double>()) { RandomSeed = 11 },
            new FullyConnectedLayer<double>(16, (IActivationFunction<double>)new ReLUActivation<double>()),
            new DenseLayer<double>(outputSize: 1, activationFunction: new IdentityActivation<double>()) { RandomSeed = 13 },
        };
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: Features,
            layers: layers)
        {
            RandomSeed = 7,
        };
        return new FeedForwardNeuralNetwork<double>(arch);
    }

    private static void AssertFinite(Tensor<double> predictions)
    {
        Assert.Equal(Samples, predictions.Shape[0]);
        var values = predictions.ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            Assert.False(double.IsNaN(values[i]) || double.IsInfinity(values[i]), $"prediction {i} = {values[i]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithLayerSensitivityProfiling_AllocatesWidthsByLayerIndexWithinBudget()
    {
        var (x, y) = LinearData();
        var network = Network();
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int4,
            TargetBitWidth = 4,
            GroupSize = 2,
            EnableLayerSensitivityProfiling = true,
            SensitivityMinBitWidth = 2,
            SensitivityMaxBitWidth = 8
        };

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(network)
            .ConfigureQuantization(new Int4Quantizer<double, Tensor<double>, Tensor<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);

        // The allocation lives apart from the caller's name-based overrides, one width per weighted layer.
        Assert.Empty(config.CustomLayerParams);
        var weighted = network.GetAllLayerInfo().Where(l => l.ParameterCount > 0).ToList();
        Assert.Equal(weighted.Select(l => l.Index).OrderBy(i => i), config.AllocatedLayerBitWidths.Keys.OrderBy(i => i));

        long totalBits = 0, totalParams = 0;
        foreach (var info in weighted)
        {
            int bits = config.AllocatedLayerBitWidths[info.Index];
            Assert.InRange(bits, 2, 8);
            Assert.Equal(bits, config.GetBitWidthForLayer(info));
            totalBits += (long)bits * info.ParameterCount;
            totalParams += info.ParameterCount;
        }
        Assert.True(totalBits <= 4L * totalParams, $"Budget exceeded: {totalBits} > {4L * totalParams}");

        AssertFinite(result.Predict(x));
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithTwoStageScaleInvariantSte_RecordsQatAndPredictsFinite()
    {
        var (x, y) = LinearData();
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

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(Network())
            .ConfigureQuantization(new Int8Quantizer<double, Tensor<double>, Tensor<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.True(result.QuantizationInfo?.UsedQAT);
        Assert.Equal(QATMethod.EfficientQAT, result.QuantizationInfo?.QATMethod);

        AssertFinite(result.Predict(x));
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithSensitivityProfilingAndTwoStageSte_LeavesSkippedLayersOutOfTheAllocation()
    {
        var (x, y) = LinearData();
        var network = Network();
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
        string skippedName = network.GetAllLayerInfo().Single(l => l.Layer is FullyConnectedLayer<double>).Name;
        config.SkipLayers.Add(skippedName);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(network)
            .ConfigureQuantization(new Int8Quantizer<double, Tensor<double>, Tensor<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.True(result.QuantizationInfo?.UsedQAT);

        var infos = network.GetAllLayerInfo().Where(l => l.ParameterCount > 0).ToList();
        var skipped = Assert.Single(infos, l => l.Name == skippedName);
        Assert.DoesNotContain(skipped.Index, config.AllocatedLayerBitWidths.Keys);
        Assert.Equal(32, config.GetBitWidthForLayer(skipped));
        foreach (var info in infos.Where(l => l.Index != skipped.Index))
        {
            Assert.InRange(config.AllocatedLayerBitWidths[info.Index], 2, 8);
        }

        AssertFinite(result.Predict(x));
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithLayerSensitivityProfiling_RefusesAModelWithoutLayers()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var x = new Matrix<double>(32, 4);
        var y = new Vector<double>(32);
        for (int i = 0; i < 32; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = rng.NextDouble();
            y[i] = x[i, 0] - x[i, 1];
        }
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 8,
            EnableLayerSensitivityProfiling = true
        };

        await Assert.ThrowsAsync<NotSupportedException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
                .ConfigureModel(new RidgeRegression<double>())
                .ConfigureQuantization(new Int8Quantizer<double, Matrix<double>, Vector<double>>(config))
                .BuildAsync());
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithLayerSensitivityProfiling_RefusesBoundsThatContradictEachOther()
    {
        var (x, y) = LinearData();
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 8,
            EnableLayerSensitivityProfiling = true,
            SensitivityMaxBitWidth = 4,
            SensitivityMinBitWidth = 6
        };

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .ConfigureModel(Network())
                .ConfigureQuantization(new Int8Quantizer<double, Tensor<double>, Tensor<double>>(config))
                .BuildAsync());
    }
}
