using System;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.Finance;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// A foundation model clips gradients where its published training does. The network and the optimizer each clip, at 1
/// unless told otherwise, and the smaller norm applies, so both have to carry the published value.
/// </summary>
public class FoundationGradientClippingTests
{
    [Theory]
    [InlineData(typeof(MGTSD<double>), 0.0)]
    [InlineData(typeof(TimeGrad<double>), 0.0)]
    [InlineData(typeof(CSDI<double>), 0.0)]
    [InlineData(typeof(TS2Vec<double>), 0.0)]
    [InlineData(typeof(TFC<double>), 0.0)]
    [InlineData(typeof(SimMTM<double>), 0.0)]
    [InlineData(typeof(TimeMAE<double>), 0.0)]
    [InlineData(typeof(TimeBridge<double>), 0.0)]
    [InlineData(typeof(CCDM<double>), 0.0)]
    [InlineData(typeof(TOTEM<double>), 0.0)]
    [InlineData(typeof(VisionTS<double>), 0.0)]
    [InlineData(typeof(TOTO<double>), 0.0)]
    [InlineData(typeof(TSDiff<double>), 0.5)]
    [InlineData(typeof(MOMENT<double>), 5.0)]
    [InlineData(typeof(FlowState<double>), 5.0)]
    [InlineData(typeof(GPT4TS<double>), 0.0)]
    [InlineData(typeof(GPT4TS<double>), 4.0, TimeSeriesFoundationModelTask.Classification)]
    public void DefaultTraining_ClipsAtThePublishedNorm(Type model, double norm, TimeSeriesFoundationModelTask? task = null)
    {
        var network = (NeuralNetworkBase<double>)FinanceModelTestFactory.CreateNativeModel<double>(model, options =>
        {
            if (task is { } chosen && options is GPT4TSOptions<double> gpt) gpt.Task = chosen;
        });

        Assert.Equal(norm, network.MaxGradNormValue);
        Assert.Equal(norm, OptimizerNorm(network));
    }

    [Fact]
    public void ACallersOptimizer_KeepsItsOwnNorm()
    {
        var options = new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxGradientNorm = 3.0 };
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        var network = new TimeGrad<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16),
            new TimeGradOptions<double>
            {
                ContextLength = 16, ForecastHorizon = 4, HiddenDimension = 8, NumRnnLayers = 1, NumDiffusionSteps = 5,
                LagsSeq = new[] { 1 }, Seed = 3,
            },
            optimizer);

        Assert.Same(optimizer, network.TrainingOptimizer);
        Assert.Equal(3.0, OptimizerNorm(network));
        Assert.Equal(0.0, network.MaxGradNormValue);
    }

    private static double OptimizerNorm(NeuralNetworkBase<double> network)
    {
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(network.TrainingOptimizer);
        return optimizer.TapeStepGradientClipNorm;
    }
}
