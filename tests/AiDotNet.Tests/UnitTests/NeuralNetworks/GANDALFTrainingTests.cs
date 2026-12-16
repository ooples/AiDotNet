using System;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// GANDALF's TrainStep used to compute the loss and then call UpdateParameters with no gradients, so the gating
/// network, the trees and the head never moved and the loss never fell. These pin that a step now trains.
/// </summary>
public class GANDALFTrainingTests
{
    private const int NumFeatures = 3;

    private static GANDALFOptions<double> Opts() => new()
    {
        NumTrees = 2,
        TreeDepth = 2,
        GatingHiddenDimension = 8,
        NumGatingLayers = 1,
        DropoutRate = 0.0,
        UseBatchNorm = false,
        InitScale = 0.1,
    };

    // Two separable classes: class = i % 2, encoded in feature[class] with tiny deterministic jitter.
    private static (Tensor<double> x, Vector<int> y) MakeSeparable(int n)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var x = new Tensor<double>(new[] { n, NumFeatures });
        var y = new Vector<int>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = i % 2;
            y[i] = cls;
            for (int f = 0; f < NumFeatures; f++)
                x[i, f] = (f == cls ? 1.0 : 0.0) + 0.01 * (rng.NextDouble() - 0.5);
        }
        return (x, y);
    }

    [Fact]
    public void ClassifierTrainStep_ChangesParameters_AndLowersTheLoss()
    {
        var model = new GANDALFClassifier<double>(NumFeatures, 2, Opts());
        var (x, y) = MakeSeparable(8);
        _ = model.PredictProbabilities(x);
        var before = model.GetParameters().ToArray();

        double firstLoss = Convert.ToDouble(model.TrainStep(x, y, 0.1));
        var after = model.GetParameters().ToArray();
        int changed = 0;
        for (int i = 0; i < before.Length; i++) if (before[i] != after[i]) changed++;
        Assert.True(changed > before.Length / 2, $"Only {changed} of {before.Length} parameters changed after a training step.");

        double lastLoss = firstLoss;
        for (int step = 0; step < 30; step++) lastLoss = Convert.ToDouble(model.TrainStep(x, y, 0.1));
        Assert.True(!double.IsNaN(lastLoss) && !double.IsInfinity(lastLoss), "Training loss became non-finite.");
        Assert.True(lastLoss < firstLoss, $"Cross-entropy did not fall: first {firstLoss}, last {lastLoss}.");
    }

    [Fact]
    public void RegressionTrainStep_ChangesParameters_AndLowersTheLoss()
    {
        var model = new GANDALFRegression<double>(NumFeatures, 1, Opts());
        var (x, labels) = MakeSeparable(8);
        var targets = new Tensor<double>(new[] { 8, 1 });
        for (int i = 0; i < 8; i++) targets[i, 0] = labels[i];
        _ = model.Predict(x);
        var before = model.GetParameters().ToArray();

        double firstLoss = Convert.ToDouble(model.TrainStep(x, targets, 0.05));
        var after = model.GetParameters().ToArray();
        int changed = 0;
        for (int i = 0; i < before.Length; i++) if (before[i] != after[i]) changed++;
        Assert.True(changed > before.Length / 2, $"Only {changed} of {before.Length} parameters changed after a training step.");

        double lastLoss = firstLoss;
        for (int step = 0; step < 30; step++) lastLoss = Convert.ToDouble(model.TrainStep(x, targets, 0.05));
        Assert.True(!double.IsNaN(lastLoss) && !double.IsInfinity(lastLoss), "Training loss became non-finite.");
        Assert.True(lastLoss < firstLoss, $"MSE did not fall: first {firstLoss}, last {lastLoss}.");
    }

    /// <summary>
    /// Issue #2982 item 5: with the old N(0, 0.01^2) split and leaf init every split sat at 0.5 and every leaf at
    /// 0, so the default classifier stayed at chance (0.333) on Iris for any learning rate. The reference GANDALF
    /// (pytorch_tabular) uses the default torch.nn.Linear init. A torch replica of this exact model (gating MLP,
    /// 20 soft trees of depth 6, LeafDimension 1, linear head; SGD, batch 32, lr 1.0, 300 steps on standardized
    /// Iris) reaches 0.973 with that init and 0.333 with the old one.
    /// </summary>
    [Fact]
    public void DefaultClassifier_LearnsIris()
    {
        var (x, y) = StandardizedIris();
        var model = new GANDALFClassifier<double>(4, 3, new GANDALFOptions<double> { Seed = 42 });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        const int batch = 32;
        for (int step = 0; step < 300; step++)
        {
            var bx = new Tensor<double>(new[] { batch, 4 });
            var by = new Vector<int>(batch);
            for (int b = 0; b < batch; b++)
            {
                int row = rng.Next(150);
                by[b] = y[row];
                for (int f = 0; f < 4; f++) bx[b, f] = x[row, f];
            }
            model.TrainStep(bx, by, 1.0);
        }

        var predicted = model.Predict(x);
        int correct = 0;
        for (int i = 0; i < 150; i++) if (predicted[i] == y[i]) correct++;
        Assert.True(correct >= 135, $"Default GANDALF reached only {correct}/150 on Iris.");
    }

    // Iris (scikit-learn load_iris), standardized per column with the population standard deviation.
    private static (Tensor<double> x, Vector<int> y) StandardizedIris()
    {
        var x = new Tensor<double>(new[] { 150, 4 });
        var y = new Vector<int>(150);
        for (int f = 0; f < 4; f++)
        {
            double mean = 0, sq = 0;
            for (int i = 0; i < 150; i++) mean += IrisRows[i * 5 + f];
            mean /= 150;
            for (int i = 0; i < 150; i++) sq += (IrisRows[i * 5 + f] - mean) * (IrisRows[i * 5 + f] - mean);
            double sd = Math.Sqrt(sq / 150);
            for (int i = 0; i < 150; i++) x[i, f] = (IrisRows[i * 5 + f] - mean) / sd;
        }
        for (int i = 0; i < 150; i++) y[i] = (int)IrisRows[i * 5 + 4];
        return (x, y);
    }

    private static readonly double[] IrisRows =
    {
        5.1, 3.5, 1.4, 0.2, 0, 4.9, 3, 1.4, 0.2, 0, 4.7, 3.2, 1.3, 0.2, 0, 4.6, 3.1, 1.5, 0.2, 0, 5, 3.6, 1.4, 0.2, 0,
        5.4, 3.9, 1.7, 0.4, 0, 4.6, 3.4, 1.4, 0.3, 0, 5, 3.4, 1.5, 0.2, 0, 4.4, 2.9, 1.4, 0.2, 0, 4.9, 3.1, 1.5, 0.1, 0,
        5.4, 3.7, 1.5, 0.2, 0, 4.8, 3.4, 1.6, 0.2, 0, 4.8, 3, 1.4, 0.1, 0, 4.3, 3, 1.1, 0.1, 0, 5.8, 4, 1.2, 0.2, 0,
        5.7, 4.4, 1.5, 0.4, 0, 5.4, 3.9, 1.3, 0.4, 0, 5.1, 3.5, 1.4, 0.3, 0, 5.7, 3.8, 1.7, 0.3, 0, 5.1, 3.8, 1.5, 0.3, 0,
        5.4, 3.4, 1.7, 0.2, 0, 5.1, 3.7, 1.5, 0.4, 0, 4.6, 3.6, 1, 0.2, 0, 5.1, 3.3, 1.7, 0.5, 0, 4.8, 3.4, 1.9, 0.2, 0,
        5, 3, 1.6, 0.2, 0, 5, 3.4, 1.6, 0.4, 0, 5.2, 3.5, 1.5, 0.2, 0, 5.2, 3.4, 1.4, 0.2, 0, 4.7, 3.2, 1.6, 0.2, 0,
        4.8, 3.1, 1.6, 0.2, 0, 5.4, 3.4, 1.5, 0.4, 0, 5.2, 4.1, 1.5, 0.1, 0, 5.5, 4.2, 1.4, 0.2, 0, 4.9, 3.1, 1.5, 0.2, 0,
        5, 3.2, 1.2, 0.2, 0, 5.5, 3.5, 1.3, 0.2, 0, 4.9, 3.6, 1.4, 0.1, 0, 4.4, 3, 1.3, 0.2, 0, 5.1, 3.4, 1.5, 0.2, 0,
        5, 3.5, 1.3, 0.3, 0, 4.5, 2.3, 1.3, 0.3, 0, 4.4, 3.2, 1.3, 0.2, 0, 5, 3.5, 1.6, 0.6, 0, 5.1, 3.8, 1.9, 0.4, 0,
        4.8, 3, 1.4, 0.3, 0, 5.1, 3.8, 1.6, 0.2, 0, 4.6, 3.2, 1.4, 0.2, 0, 5.3, 3.7, 1.5, 0.2, 0, 5, 3.3, 1.4, 0.2, 0,
        7, 3.2, 4.7, 1.4, 1, 6.4, 3.2, 4.5, 1.5, 1, 6.9, 3.1, 4.9, 1.5, 1, 5.5, 2.3, 4, 1.3, 1, 6.5, 2.8, 4.6, 1.5, 1,
        5.7, 2.8, 4.5, 1.3, 1, 6.3, 3.3, 4.7, 1.6, 1, 4.9, 2.4, 3.3, 1, 1, 6.6, 2.9, 4.6, 1.3, 1, 5.2, 2.7, 3.9, 1.4, 1,
        5, 2, 3.5, 1, 1, 5.9, 3, 4.2, 1.5, 1, 6, 2.2, 4, 1, 1, 6.1, 2.9, 4.7, 1.4, 1, 5.6, 2.9, 3.6, 1.3, 1,
        6.7, 3.1, 4.4, 1.4, 1, 5.6, 3, 4.5, 1.5, 1, 5.8, 2.7, 4.1, 1, 1, 6.2, 2.2, 4.5, 1.5, 1, 5.6, 2.5, 3.9, 1.1, 1,
        5.9, 3.2, 4.8, 1.8, 1, 6.1, 2.8, 4, 1.3, 1, 6.3, 2.5, 4.9, 1.5, 1, 6.1, 2.8, 4.7, 1.2, 1, 6.4, 2.9, 4.3, 1.3, 1,
        6.6, 3, 4.4, 1.4, 1, 6.8, 2.8, 4.8, 1.4, 1, 6.7, 3, 5, 1.7, 1, 6, 2.9, 4.5, 1.5, 1, 5.7, 2.6, 3.5, 1, 1,
        5.5, 2.4, 3.8, 1.1, 1, 5.5, 2.4, 3.7, 1, 1, 5.8, 2.7, 3.9, 1.2, 1, 6, 2.7, 5.1, 1.6, 1, 5.4, 3, 4.5, 1.5, 1,
        6, 3.4, 4.5, 1.6, 1, 6.7, 3.1, 4.7, 1.5, 1, 6.3, 2.3, 4.4, 1.3, 1, 5.6, 3, 4.1, 1.3, 1, 5.5, 2.5, 4, 1.3, 1,
        5.5, 2.6, 4.4, 1.2, 1, 6.1, 3, 4.6, 1.4, 1, 5.8, 2.6, 4, 1.2, 1, 5, 2.3, 3.3, 1, 1, 5.6, 2.7, 4.2, 1.3, 1,
        5.7, 3, 4.2, 1.2, 1, 5.7, 2.9, 4.2, 1.3, 1, 6.2, 2.9, 4.3, 1.3, 1, 5.1, 2.5, 3, 1.1, 1, 5.7, 2.8, 4.1, 1.3, 1,
        6.3, 3.3, 6, 2.5, 2, 5.8, 2.7, 5.1, 1.9, 2, 7.1, 3, 5.9, 2.1, 2, 6.3, 2.9, 5.6, 1.8, 2, 6.5, 3, 5.8, 2.2, 2,
        7.6, 3, 6.6, 2.1, 2, 4.9, 2.5, 4.5, 1.7, 2, 7.3, 2.9, 6.3, 1.8, 2, 6.7, 2.5, 5.8, 1.8, 2, 7.2, 3.6, 6.1, 2.5, 2,
        6.5, 3.2, 5.1, 2, 2, 6.4, 2.7, 5.3, 1.9, 2, 6.8, 3, 5.5, 2.1, 2, 5.7, 2.5, 5, 2, 2, 5.8, 2.8, 5.1, 2.4, 2,
        6.4, 3.2, 5.3, 2.3, 2, 6.5, 3, 5.5, 1.8, 2, 7.7, 3.8, 6.7, 2.2, 2, 7.7, 2.6, 6.9, 2.3, 2, 6, 2.2, 5, 1.5, 2,
        6.9, 3.2, 5.7, 2.3, 2, 5.6, 2.8, 4.9, 2, 2, 7.7, 2.8, 6.7, 2, 2, 6.3, 2.7, 4.9, 1.8, 2, 6.7, 3.3, 5.7, 2.1, 2,
        7.2, 3.2, 6, 1.8, 2, 6.2, 2.8, 4.8, 1.8, 2, 6.1, 3, 4.9, 1.8, 2, 6.4, 2.8, 5.6, 2.1, 2, 7.2, 3, 5.8, 1.6, 2,
        7.4, 2.8, 6.1, 1.9, 2, 7.9, 3.8, 6.4, 2, 2, 6.4, 2.8, 5.6, 2.2, 2, 6.3, 2.8, 5.1, 1.5, 2, 6.1, 2.6, 5.6, 1.4, 2,
        7.7, 3, 6.1, 2.3, 2, 6.3, 3.4, 5.6, 2.4, 2, 6.4, 3.1, 5.5, 1.8, 2, 6, 3, 4.8, 1.8, 2, 6.9, 3.1, 5.4, 2.1, 2,
        6.7, 3.1, 5.6, 2.4, 2, 6.9, 3.1, 5.1, 2.3, 2, 5.8, 2.7, 5.1, 1.9, 2, 6.8, 3.2, 5.9, 2.3, 2, 6.7, 3.3, 5.7, 2.5, 2,
        6.7, 3, 5.2, 2.3, 2, 6.3, 2.5, 5, 1.9, 2, 6.5, 3, 5.2, 2, 2, 6.2, 3.4, 5.4, 2.3, 2, 5.9, 3, 5.1, 1.8, 2,
    };
}
