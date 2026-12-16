using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>
/// Regression tests for issue #2909 items 1-2: PointNet trains with the logits form of cross-entropy, and
/// ClassifyPointCloud returns probabilities that sum to 1 for the logit-head models.
/// </summary>
public class PointCloudClassificationLossTests
{
    private static Tensor<double> Cloud()
    {
        var rng = new Random(11);
        var c = new Tensor<double>(new[] { 32, 3 });
        for (int i = 0; i < c.Length; i++) c[i] = rng.NextDouble() * 2 - 1;
        return c;
    }

    [Fact(Timeout = 120000)]
    public async Task PointNet_DefaultLoss_IsCrossEntropyWithLogits_AndTrains()
    {
        await Task.Yield();
        // Seeded: unseeded weights sometimes start with a confidently correct prediction (loss ~1e-11), after which
        // any step raises the loss, so the run-to-run outcome was random.
        var pn = new PointNet<double>(
            new PointNetOptions { NumClasses = 3 },
            lossFunction: null,
            modelOptions: new AiDotNet.PointCloud.Options.PointNetOptions { Seed = 42 });
        Assert.IsType<CrossEntropyWithLogitsLoss<double>>(pn.DefaultLossFunction);

        var cloud = Cloud();
        // The target is the class the untrained head scores lowest: an untrained max-pooled head can already put all of
        // its mass on one class, where the cross-entropy of that class is exactly 0 and has no gradient to follow.
        var logits = pn.Predict(cloud);
        int lowest = 0;
        for (int i = 1; i < logits.Length; i++)
            if (logits[i] < logits[lowest]) lowest = i;
        var target = new Tensor<double>(new[] { 1, 3 });
        target[lowest] = 1;

        pn.Train(cloud, target);
        double first = pn.GetLastLoss();
        pn.Train(cloud, target);
        pn.Train(cloud, target);
        double last = pn.GetLastLoss();

        // CrossEntropyWithLogits is non-negative and moves; the old probability-input loss sat at a constant 16.118.
        Assert.True(first > 0 && last >= 0, $"loss {first} -> {last}");
        Assert.True(Math.Abs(first - 16.118) > 1e-3, $"loss is the old constant: {first}");
        Assert.True(last < first, $"loss did not decrease: {first} -> {last}");
    }

    private static void AssertProbabilities(Vector<double> output)
    {
        double sum = 0;
        for (int i = 0; i < output.Length; i++)
        {
            Assert.InRange(output[i], 0.0, 1.0);
            sum += output[i];
        }

        Assert.Equal(1.0, sum, 10);
    }

    [Fact(Timeout = 120000)]
    public async Task ClassifyPointCloud_ReturnsProbabilities()
    {
        await Task.Yield();
        var cloud = Cloud();
        AssertProbabilities(new PointNet<double>(3).ClassifyPointCloud(cloud));
        AssertProbabilities(new DGCNN<double>(new DGCNNOptions { NumClasses = 3 }).ClassifyPointCloud(cloud));
    }
}
