using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Issue #3078, bug 1: a forecaster's <c>LearningRate</c> option reaches its optimizer. The paper recipe a model declares
/// with <c>[PaperOptimizer]</c> used to be built at the paper's rate whatever the option said, so the fallback that read
/// the option never ran.
/// </summary>
public class ForecasterLearningRateTests
{
    private static NeuralNetworkArchitecture<double> Univariate(int horizon) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: horizon);

    private static double OptimizerRate(AiDotNet.NeuralNetworks.NeuralNetworkBase<double> model)
    {
        var optimizer = model.TrainingOptimizer;
        Assert.NotNull(optimizer);
        return optimizer?.GetCurrentLearningRate() ?? double.NaN;
    }

    [Theory]
    [InlineData(1e-2)]
    [InlineData(1e-4)]
    public void ConfiguredLearningRate_ReachesTheOptimizer(double lr)
    {
        Assert.Equal(lr, OptimizerRate(new TCN<double>(Univariate(2), new TCNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, NumChannels = 3, KernelSize = 2, NumLayers = 2, DropoutRate = 0,
            LearningRate = lr, Seed = 3
        })), 12);
        Assert.Equal(lr, OptimizerRate(new TimesNet<double>(Univariate(4), new TimesNetOptions<double>
        {
            SequenceLength = 16, PredictionHorizon = 4, NumFeatures = 1, ModelDimension = 8, FeedForwardDimension = 16,
            NumLayers = 1, TopK = 2, LearningRate = lr
        })), 12);
        Assert.Equal(lr, OptimizerRate(new Informer<double>(Univariate(4), new InformerOptions<double>
        {
            LookbackWindow = 16, ForecastHorizon = 4, EmbeddingDim = 8, FeedForwardDim = 16, NumAttentionHeads = 2,
            NumEncoderLayers = 1, NumDecoderLayers = 1, LearningRate = lr
        })), 12);
        Assert.Equal(lr, OptimizerRate(new DeepAR<double>(Univariate(2), new DeepAROptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumLayers = 1, LearningRate = lr
        })), 12);
        Assert.Equal(lr, OptimizerRate(new DeepFactor<double>(Univariate(2), new DeepFactorOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, LearningRate = lr
        })), 12);
    }

    [Fact]
    public void DefaultLearningRate_IsThePaperRate()
    {
        // Bai et al. 2018, Sec. 5: Adam at 0.002 for TCN. The option's default is the paper's rate, so a model left at its
        // defaults trains at the published rate.
        Assert.Equal(0.002, new TCNOptions<double>().LearningRate);
        Assert.Equal(0.002, OptimizerRate(new TCN<double>(Univariate(2), new TCNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, NumChannels = 3, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3
        })), 12);
    }

    [Theory]
    [InlineData(1e-2)]
    [InlineData(1e-4)]
    public void TcnFirstAdamStep_MovesEachWeightByTheConfiguredRate(double lr)
    {
        // Adam's first step moves every weight with a nonzero gradient by lr * |g| / (|g| + eps), so the largest change is
        // lr (the issue measured 0.002 for both rates, the paper rate).
        var model = new TCN<double>(Univariate(2), new TCNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, NumChannels = 3, KernelSize = 2, NumLayers = 2, DropoutRate = 0,
            LearningRate = lr, Seed = 3
        });
        var x = new Tensor<double>(new[] { 3, 8, 1 }, new Vector<double>(Enumerable.Range(0, 24).Select(i => Math.Sin(0.3 + 0.75 * i)).ToArray()));
        var y = new Tensor<double>(new[] { 3, 2 }, new Vector<double>(Enumerable.Range(0, 6).Select(i => 0.5 * Math.Sin(0.9 + 0.75 * i)).ToArray()));
        model.SetTrainingMode(false);
        model.Predict(x);
        var before = model.GetParameters().ToArray();
        model.Train(x, y);
        var after = model.GetParameters().ToArray();

        double maxChange = before.Zip(after, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(Math.Abs(maxChange - lr) <= 1e-3 * lr, $"max |dw| = {maxChange}, expected {lr}");
    }

    // A one-node ONNX graph (Identity, float [1]); any valid model will do.
    private const string IdentityOnnx = "CAg6NwoQCgF4EgF5IghJZGVudGl0eRIBZ1oPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCBAoAEA0=";

    /// <summary>
    /// ONNX constructors open their session before building the optimizer; a rejected LearningRate must release it,
    /// because the half-built model is never returned to a caller who could dispose it.
    /// </summary>
    [Fact]
    public void RejectedLearningRate_ReleasesTheOnnxSessionOpenedBeforeIt()
    {
        var model = new TCN<double>(Univariate(2), new TCNOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 2, NumChannels = 3, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3
        });
        var session = typeof(AiDotNet.Finance.Base.FinancialModelBase<double>).GetField("OnnxSession",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("FinancialModelBase has no OnnxSession field.");
        var create = typeof(AiDotNet.Finance.Base.FinancialModelBase<double>).GetMethod("CreateRecipeOptimizer",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("FinancialModelBase has no CreateRecipeOptimizer.");
        session.SetValue(model, new Microsoft.ML.OnnxRuntime.InferenceSession(Convert.FromBase64String(IdentityOnnx)));

        var thrown = Assert.Throws<System.Reflection.TargetInvocationException>(() => create.Invoke(model, new object?[] { double.NaN, 0 }));
        Assert.IsType<ArgumentOutOfRangeException>(thrown.InnerException);
        Assert.Null(session.GetValue(model));
    }
}
