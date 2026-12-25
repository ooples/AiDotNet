using System;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// MOMENT's learning rate falls from 1e-4 to 1e-5 along a cosine over the epochs of the run, as in the authors' released
/// training code. It used to be stepped per batch over the default 100 iterations, so any run longer than 100 batches
/// spent the rest of its training at a tenth of the rate.
/// </summary>
public class MomentScheduleTests
{
    [Fact]
    public void Rate_HoldsWithinAnEpochAndFallsOverTheRunsEpochs()
    {
        using var model = new MOMENT<double>(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 12, outputSize: 1),
            options: new MOMENTOptions<double>
            {
                ContextLength = 12, ForecastHorizon = 1, PatchLength = 4, HiddenDimension = 16, NumLayers = 1,
                NumHeads = 2, IntermediateSize = 32, DropoutRate = 0.0, NumFeatures = 1, Seed = 7,
            });
        var optimizer = Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model));
        const int epochs = 20;
        optimizer.BeginTrainingRun(steps: 3 * epochs, epochs);

        for (int batch = 0; batch < 3 * epochs; batch++) optimizer.OnBatchEnd();
        Assert.Equal(1e-4, optimizer.GetCurrentLearningRate(), 12);

        for (int epoch = 1; epoch <= epochs; epoch++)
        {
            optimizer.OnEpochEnd();
            double expected = 1e-5 + 0.5 * (1e-4 - 1e-5) * (1.0 + Math.Cos(Math.PI * epoch / epochs));
            Assert.Equal(expected, optimizer.GetCurrentLearningRate(), 12);
        }
    }
}
