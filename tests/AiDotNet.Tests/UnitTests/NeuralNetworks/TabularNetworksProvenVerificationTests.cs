using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Finance.Risk;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Focused verification tests for the 11 existing tabular network types in issue #537
/// (AutoIntRegression and GANDALFRegression were removed on master).
/// </summary>
public class TabularNetworksProvenVerificationTests
{
    private const int NumSamples = 24;
    private const int NumFeatures = 4;

    private static (Tensor<double> X, Tensor<double> Y) CreateSmallRegressionDataset()
    {
        var rng = new Random(42);
        var xData = new double[NumSamples * NumFeatures];
        var yData = new double[NumSamples];
        for (int i = 0; i < NumSamples; i++)
        {
            double x0 = rng.NextDouble() * 2.0 - 1.0;
            double x1 = rng.NextDouble() * 2.0 - 1.0;
            double x2 = rng.NextDouble() * 2.0 - 1.0;
            double x3 = rng.NextDouble() * 2.0 - 1.0;
            xData[i * NumFeatures + 0] = x0;
            xData[i * NumFeatures + 1] = x1;
            xData[i * NumFeatures + 2] = x2;
            xData[i * NumFeatures + 3] = x3;
            // Includes both positive and negative targets
            yData[i] = 2.0 * x0 - 1.5 * x1 + 0.5 * x2 - 0.3 * x3;
        }

        return (new Tensor<double>(xData, [NumSamples, NumFeatures]), new Tensor<double>(yData, [NumSamples, 1]));
    }

    private static double ComputeMse(Tensor<double> pred, Tensor<double> target)
    {
        int n = Math.Min(pred.Length, target.Length);
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            double d = pred[i] - target[i];
            sum += d * d;
        }
        return sum / n;
    }

    private static NeuralNetworkArchitecture<double> CreateArch() =>
        new(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: NumFeatures,
            outputSize: 1);

    private static IFullModel<double, Tensor<double>, Tensor<double>> CreateBuilderModel(string typeName)
    {
        var arch = CreateArch();
        return typeName switch
        {
            "AutoIntNetwork" => new AutoIntNetwork<double>(arch, new AutoIntOptions<double> { EmbeddingDimension = 8, NumLayers = 2, NumHeads = 2 }),
            "FTTransformerNetwork" => new FTTransformerNetwork<double>(arch, new FTTransformerOptions<double> { EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2 }),
            "NODENetwork" => new NODENetwork<double>(arch, new NODEOptions<double> { NumTrees = 4, TreeDepth = 2 }),
            "TabNetNetwork" => new TabNetNetwork<double>(arch, new TabNetOptions<double> { NumDecisionSteps = 2, FeatureDimension = 8, OutputDimension = 8 }),
            "TabTransformerNetwork" => new TabTransformerNetwork<double>(arch, new TabTransformerOptions<double> { EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2 }),
            "TabNet" => new TabNet<double>(arch, new TabNetOptions<double> { NumFeatures = NumFeatures, NumDecisionSteps = 2, FeatureDimension = 8, OutputDimension = 8 }),
            "TabTransformer" => new TabTransformer<double>(arch, new TabTransformerOptions<double> { NumFeatures = NumFeatures, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2 }),
            _ => throw new ArgumentOutOfRangeException(nameof(typeName))
        };
    }

    [Theory]
    [InlineData("AutoIntNetwork")]
    [InlineData("FTTransformerNetwork")]
    [InlineData("NODENetwork")]
    [InlineData("TabNetNetwork")]
    [InlineData("TabTransformerNetwork")]
    [InlineData("TabNet")]
    [InlineData("TabTransformer")]
    public async Task BuilderModel_Learns_SavesLoadsClones_Cancels_AndRejectsBadInput(string typeName)
    {
        var (x, y) = CreateSmallRegressionDataset();
        var model = CreateBuilderModel(typeName);

        // 1. Learn through AiModelBuilder
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model);

        var result = await builder.BuildAsync(x, y);
        Assert.NotNull(result);

        var pred = result.Predict(x);
        Assert.Equal(y.Length, pred.Length);
        for (int i = 0; i < pred.Length; i++)
        {
            Assert.False(double.IsNaN(pred[i]), $"{typeName} produced NaN prediction at {i}");
            Assert.False(double.IsInfinity(pred[i]), $"{typeName} produced Infinity prediction at {i}");
        }

        // 2. Clone consistency
        var cloned = result.Model.Clone();
        var clonedPred = cloned.Predict(x);
        Assert.Equal(pred.Length, clonedPred.Length);
        for (int i = 0; i < pred.Length; i++)
        {
            Assert.Equal(pred[i], clonedPred[i], precision: 6);
        }

        // 3. Save / Load consistency
        byte[] bytes = result.Model.Serialize();
        Assert.NotEmpty(bytes);
        var loaded = CreateBuilderModel(typeName);
        loaded.Deserialize(bytes);
        var loadedPred = loaded.Predict(x);
        Assert.Equal(pred.Length, loadedPred.Length);
        for (int i = 0; i < pred.Length; i++)
        {
            Assert.Equal(pred[i], loadedPred[i], precision: 6);
        }

        // 4. Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var cancelBuilder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(CreateBuilderModel(typeName));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelBuilder.BuildAsync(x, y, cts.Token));

        // 5. Bad input (wrong feature count)
        var badInput = new Tensor<double>(new double[2 * (NumFeatures + 3)], [2, NumFeatures + 3]);
        var ex = Record.Exception(() => result.Model.Predict(badInput));
        Assert.NotNull(ex);
        Assert.True(
            ex is ArgumentException or AiDotNet.Exceptions.TensorShapeMismatchException,
            $"Expected ArgumentException or TensorShapeMismatchException, got {ex.GetType().FullName}: {ex.Message}");
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    [Fact]
    public void NODERegression_LearnsNegativeAndPositiveTargets_AndRejectsBadInput()
    {
        var (x, y) = CreateSmallRegressionDataset();
        var options = new NODEOptions<double> { NumTrees = 4, TreeDepth = 2 };
        var model = new NODERegression<double>(NumFeatures, 1, options);

        double initialMse = ComputeMse(model.Predict(x), y);
        for (int step = 0; step < 30; step++)
        {
            model.TrainStep(x, y, 0.05);
        }
        var pred = model.Predict(x);
        double finalMse = ComputeMse(pred, y);

        Assert.True(finalMse < initialMse, $"NODERegression MSE did not decrease: {initialMse} -> {finalMse}");
        Assert.Contains(pred.ToArray(), v => v < 0);
        Assert.ThrowsAny<ArgumentException>(() => new NODERegression<double>(NumFeatures, 0, options));
    }

    [Fact]
    public void TabNetRegression_LearnsNegativeAndPositiveTargets_AndRejectsBadInput()
    {
        var (x, y) = CreateSmallRegressionDataset();
        var options = new TabNetOptions<double> { NumDecisionSteps = 2, FeatureDimension = 8, OutputDimension = 8 };
        var model = new TabNetRegression<double>(NumFeatures, 1, options);

        double initialMse = ComputeMse(model.Predict(x), y);
        for (int step = 0; step < 30; step++)
        {
            model.TrainStep(x, y, 0.05);
        }
        var pred = model.Predict(x);
        double finalMse = ComputeMse(pred, y);

        Assert.True(finalMse < initialMse, $"TabNetRegression MSE did not decrease: {initialMse} -> {finalMse}");
        Assert.Contains(pred.ToArray(), v => v < 0);
        Assert.ThrowsAny<ArgumentException>(() => new TabNetRegression<double>(0, 1, options));
    }

    [Fact]
    public void TabTransformerRegression_LearnsNegativeAndPositiveTargets_AndRejectsBadInput()
    {
        var (x, y) = CreateSmallRegressionDataset();
        var options = new TabTransformerOptions<double> { EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2 };
        var model = new TabTransformerRegression<double>(NumFeatures, 1, options);

        double initialMse = ComputeMse(model.Predict(x), y);
        for (int step = 0; step < 30; step++)
        {
            model.TrainStep(x, y, 0.05);
        }
        var pred = model.Predict(x);
        double finalMse = ComputeMse(pred, y);

        Assert.True(finalMse < initialMse, $"TabTransformerRegression MSE did not decrease: {initialMse} -> {finalMse}");
        Assert.Contains(pred.ToArray(), v => v < 0);
        Assert.ThrowsAny<ArgumentException>(() => new TabTransformerRegression<double>(NumFeatures, 0, options));
    }

    [Fact]
    public void TabMRegression_LearnsNegativeAndPositiveTargets_AndRejectsBadInput()
    {
        var (x, y) = CreateSmallRegressionDataset();
        var options = new TabMOptions<double> { NumEnsembleMembers = 4, HiddenDimensions = [16] };
        var model = new TabMRegression<double>(NumFeatures, 1, options);

        double initialMse = ComputeMse(model.Predict(x), y);
        for (int step = 0; step < 30; step++)
        {
            model.TrainStep(x, y, 0.05);
        }
        var pred = model.Predict(x);
        double finalMse = ComputeMse(pred, y);

        Assert.True(finalMse < initialMse, $"TabMRegression MSE did not decrease: {initialMse} -> {finalMse}");
        Assert.Contains(pred.ToArray(), v => v < 0);
        Assert.ThrowsAny<ArgumentException>(() => new TabMRegression<double>(NumFeatures, 0, options));
    }
}
