using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A batch split into micro-batches takes the step the whole batch takes, both when a batch in memory is split
/// (<c>TrainWithGradientAccumulation</c>) and when a stream's batches are collected (<c>TrainWithTapeAccumulated</c>):
/// also with a short last micro-batch, with labels the loss ignores, and with the gradient clipped.
/// </summary>
public class GradientAccumulationBatchEquivalenceTests
{
    private const int Rows = 7, Features = 4, Classes = 3, MicroBatch = 3, Ignored = -100;

    private static FeedForwardNeuralNetwork<double> Network(ILossFunction<double> loss, double networkClip, double optimizerClip, out StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> optimizer)
    {
        optimizer = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.5,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = optimizerClip > 0.0,
                MaxGradientNorm = optimizerClip > 0.0 ? optimizerClip : 1.0,
            });
        var layers = new List<ILayer<double>>
        {
            new InputLayer<double>(Features),
            new DenseLayer<double>(6, activationFunction: new TanhActivation<double>()),
            new DenseLayer<double>(Classes, activationFunction: new IdentityActivation<double>()),
        };
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: Features, outputSize: Classes, layers: layers);
        return new FeedForwardNeuralNetwork<double>(architecture, optimizer: optimizer, lossFunction: loss,
            options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = networkClip, Seed = 17 });
    }

    private static Tensor<double> Input()
    {
        var x = new Tensor<double>(new[] { Rows, Features });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(1.7 * i + 0.3) * (1 + i / 8);
        return x;
    }

    private static Tensor<double> Target(string objective)
    {
        if (objective == "mean squared error")
        {
            var y = new Tensor<double>(new[] { Rows, Classes });
            for (int i = 0; i < y.Length; i++) y[i] = Math.Cos(0.9 * i);
            return y;
        }

        // Micro-batches of 3, 3 and 1 rows: unevenly ignored labels, and a last (or middle) one with none left to learn.
        double[] labels = objective switch
        {
            "cross-entropy" => new double[] { 0, 2, 1, 1, 0, 2, 1 },
            "cross-entropy, uneven ignored labels" => new double[] { Ignored, Ignored, 1, 0, 2, 1, 2 },
            "cross-entropy, last ignored" => new double[] { 0, Ignored, 1, 0, 2, 1, Ignored },
            _ => new double[] { 0, Ignored, 1, Ignored, Ignored, Ignored, 2 },
        };
        return new Tensor<double>(new[] { Rows }, new Vector<double>(labels));
    }

    private static Tensor<double> Part(Tensor<double> all, int start, int count)
    {
        int width = all.Length / all.Shape[0];
        var shape = all.Shape.ToArray();
        shape[0] = count;
        return new Tensor<double>(shape, new Vector<double>(all.ToArray().Skip(start * width).Take(count * width).ToArray()));
    }

    private static (double[] Before, double[] After, double Loss) Step(string objective, string clip, string path)
    {
        ILossFunction<double> loss = objective == "mean squared error"
            ? new MeanSquaredErrorLoss<double>()
            : new CrossEntropyWithLogitsLoss<double>();
        // The gradient's norm is far above 0.01, so either limit scales it.
        var model = Network(loss, clip == "network" ? 0.01 : 1e9, clip == "optimizer" ? 0.01 : 0.0, out var optimizer);
        model.SetBaseTrainOptimizer(optimizer);
        var x = Input();
        var y = Target(objective);
        model.Predict(x);
        var before = model.GetParameters().ToArray();
        switch (path)
        {
            case "whole":
                model.Train(x, y);
                break;
            case "in memory":
                model.TrainWithGradientAccumulation(x, y, MicroBatch);
                break;
            default:
                model.TrainWithTapeAccumulated(new[] { 0, 3, 6 }
                    .Select(start => (Part(x, start, Math.Min(MicroBatch, Rows - start)), Part(y, start, Math.Min(MicroBatch, Rows - start))))
                    .ToList());
                break;
        }

        return (before, model.GetParameters().ToArray(), model.GetLastLoss());
    }

    public static IEnumerable<object[]> Cases()
        => from objective in new[]
            {
                "mean squared error", "cross-entropy", "cross-entropy, uneven ignored labels", "cross-entropy, last ignored",
                "cross-entropy, middle ignored",
            }
           from clip in new[] { "none", "network", "optimizer" }
           from path in new[] { "in memory", "streaming" }
           select new object[] { objective, clip, path };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task MicroBatches_TakeTheStepOfTheWholeBatch(string objective, string clip, string path)
    {
        await Task.Yield();
        var whole = Step(objective, clip, "whole");
        var split = Step(objective, clip, path);
        Assert.Equal(whole.Before, split.Before);
        double moved = whole.After.Zip(whole.Before, (after, before) => Math.Abs(after - before)).Max();
        Assert.True(moved > 1e-5, $"the whole batch moved no weight by more than {moved}");
        for (int i = 0; i < whole.After.Length; i++)
        {
            Assert.True(Math.Abs(whole.After[i] - split.After[i]) <= 1e-9 * Math.Max(1.0, moved),
                $"weight {i} moved by {whole.After[i] - whole.Before[i]:G9} for the whole batch and by "
                + $"{split.After[i] - split.Before[i]:G9} for its micro-batches");
        }

        Assert.Equal(whole.Loss, split.Loss, 9);
    }

    /// <summary>
    /// L-BFGS evaluates the loss again at every trial point of its line search. One number per row is a [rows] target for a
    /// [rows, 1] output, and each evaluation has to line the two up, not only the first.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("in memory")]
    [InlineData("streaming")]
    public async Task LineSearch_ReadsRankOneTargetsLikeTheFirstEvaluation(string path)
    {
        await Task.Yield();
        double[] Trained(string route)
        {
            var layers = new List<ILayer<double>>
            {
                new InputLayer<double>(Features),
                new DenseLayer<double>(6, activationFunction: new TanhActivation<double>()),
                new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
            };
            var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: Features, outputSize: 1, layers: layers);
            var model = new FeedForwardNeuralNetwork<double>(architecture, lossFunction: new MeanSquaredErrorLoss<double>(),
                options: new FeedForwardNeuralNetworkOptions { MaxGradNorm = 1e9, Seed = 17 });
            model.SetBaseTrainOptimizer(new LBFGSOptimizer<double, Tensor<double>, Tensor<double>>(null));
            var x = Input();
            var y = new Tensor<double>(new[] { Rows });
            for (int i = 0; i < Rows; i++) y[i] = Math.Cos(0.9 * i);
            model.Predict(x);
            var before = model.GetParameters().ToArray();
            for (int step = 0; step < 3; step++)
            {
                if (route == "whole") model.Train(x, y);
                else if (route == "in memory") model.TrainWithGradientAccumulation(x, y, MicroBatch);
                else
                    model.TrainWithTapeAccumulated(new[] { 0, 3, 6 }
                        .Select(start => (Part(x, start, Math.Min(MicroBatch, Rows - start)), Part(y, start, Math.Min(MicroBatch, Rows - start))))
                        .ToList());
            }

            var after = model.GetParameters().ToArray();
            Assert.True(after.Zip(before, (a, b) => Math.Abs(a - b)).Max() > 1e-5, $"{route} moved no weight");
            return after;
        }

        var whole = Trained("whole");
        var split = Trained(path);
        for (int i = 0; i < whole.Length; i++) Assert.Equal(whole[i], split[i], 7);
    }
}
