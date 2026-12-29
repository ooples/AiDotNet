using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

[Collection("FusedTrainingSerial")]
public sealed class MgtsdObjectiveTests
{
    private static MGTSD<double> Model(int hiddenDimension = 8)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 16, outputSize: 4) { RandomSeed = 5 },
            new MGTSDOptions<double>
            {
                ContextLength = 16, ForecastHorizon = 4, HiddenDimension = hiddenDimension,
                NumLayers = 1, NumHeads = 2, DiffusionSteps = 4, DropoutRate = 0.4, NumGranularities = 3, Seed = 3
            });

    [Fact]
    public void SingleFeatureDenoiserIsRejected()
        => Assert.Throws<ArgumentOutOfRangeException>(() => Model(1));

    [Fact]
    public void ObjectiveUsesActiveLossAndRestoresModeAcrossUnevenChunks()
    {
        // 23 windows * 3 levels * 32 draws exceeds one 2048-row denoiser chunk.
        static Tensor<double> Data(int width) => new(new[] { 23, width },
            new Vector<double>(Enumerable.Range(0, 23 * width).Select(i => Math.Sin(i * 0.006)).ToArray()));

        using var model = Model();
        var objective = (ITrainingObjectiveProvider<double>)model;
        var x = Data(16);
        var y = Data(4);
        model.SetTrainingMode(true);
        double mse = objective.EvaluateTrainingObjective(x, y);
        Assert.True(model.IsTrainingMode);
        Assert.Equal(mse, objective.EvaluateTrainingObjective(x, y), 8);
        Assert.Throws<ArgumentException>(() => objective.EvaluateTrainingObjective(x, new Tensor<double>(new[] { 1 })));
        Assert.True(model.IsTrainingMode);

        model.SetTrainingMode(false);
        model.SetLossFunction(new MeanAbsoluteErrorLoss<double>());
        double mae = objective.EvaluateTrainingObjective(x, y);
        Assert.NotEqual(mse, mae);
        Assert.False(model.IsTrainingMode);

        // A user-defined loss must receive all rows together. Its result checks chunk weighting.
        model.SetLossFunction(new FullBatchMae());
        Assert.Equal(mae, objective.EvaluateTrainingObjective(x, y), 8);
    }

    private sealed class FullBatchMae : MeanAbsoluteErrorLoss<double>
    {
        public override double CalculateLoss(Vector<double> predicted, Vector<double> actual)
        {
            Assert.Equal(23 * 3 * 32 * 4, predicted.Length);
            return base.CalculateLoss(predicted, actual);
        }
    }
}
