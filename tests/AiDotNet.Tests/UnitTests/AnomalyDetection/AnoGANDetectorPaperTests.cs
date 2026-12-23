using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using System.Threading.Tasks;
using static AiDotNet.Tests.UnitTests.AnomalyDetection.NeuralDetectorReferenceTests;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Schlegl et al. 2017: training step by step against PyOD's networks in PyTorch, and the search for a row's code and its score
/// (equations 3 to 6) against PyTorch's gradients. The comparison of whole detectors is in
/// <see cref="NeuralDetectorReferenceTests"/>.
/// </summary>
public class AnoGANDetectorPaperTests
{
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task TrainingAndSearch_MatchPyTorch(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "adversarial"), index);
        var blocks = AdversarialNetwork<double>.Blocks(4, 2, new[] { 6, 5 }, new[] { 6, 3 }, ActivationFunction.Tanh,
            ActivationFunction.Identity, 0.0);
        var network = AdversarialNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")));
        double[] rows = Values(expected, "rows");
        double[] codes = Values(expected, "codes");
        double[] losses = Values(expected, "losses");
        for (int step = 0; step < losses.Length / 2; step++)
        {
            var batch = AnomalyTensorOps.FromDoubles<double>(rows.Skip(32 * (step % 2)).Take(32).ToArray(), 8, 4);
            var (discriminator, generator) = network.Train(batch,
                AnomalyTensorOps.FromDoubles<double>(codes.Skip(16 * step).Take(16).ToArray(), 8, 2), new Random(0),
                Child(expected, "realLabel").Value<double>(), 0.01, Child(expected, "firstDecay").Value<double>());
            Assert.Equal(losses[2 * step], discriminator, 1e-9);
            Assert.Equal(losses[2 * step + 1], generator, 1e-9);
        }

        AssertClose(Values(expected, "trainedWeights"), network.Parameters.ToArray(), 1e-8);
        AssertClose(Values(expected, "scores"), network.Search(AnomalyTensorOps.FromDoubles<double>(rows, 16, 4), Values(expected, "starts"),
            12, 0.05, Child(expected, "discriminationWeight").Value<double>(), Child(expected, "featureLayer").Value<int>()), 1e-7);
    }

    /// <summary>More starting codes can only lower a row's score, and the weight 1 leaves only the discriminator's features.</summary>
    [Fact(Timeout = 120000)]
    public async Task SearchOptions_ChangeTheScoreAsDescribed()
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "adversarial"), 0);
        var blocks = AdversarialNetwork<double>.Blocks(4, 2, new[] { 6, 5 }, new[] { 6, 3 }, ActivationFunction.Tanh,
            ActivationFunction.Identity, 0.0);
        var network = AdversarialNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")));
        var rows = AnomalyTensorOps.FromDoubles<double>(Values(expected, "rows"), 16, 4);
        double[] starts = Values(expected, "starts");
        double[] one = network.Search(rows, starts.Take(2).ToArray(), 5, 0.05, 0.1, 2);
        double[] three = network.Search(rows, starts, 5, 0.05, 0.1, 2);
        for (int i = 0; i < one.Length; i++) Assert.True(three[i] <= one[i] + 1e-12);
        // Three tanh units differ by at most 2 each
        Assert.All(network.Search(rows, starts, 5, 0.05, 1.0, 2), s => Assert.InRange(s, 0.0, 6.0));
    }

    [Fact(Timeout = 120000)]
    public async Task Detector_ChecksItsOptionsAndInput()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(generatorSizes: new[] { 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(discriminatorSizes: Array.Empty<int>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(epochs: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(inferenceSteps: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(discriminationWeight: 1.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(discriminationWeight: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(inferenceLearningRate: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(realLabel: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(firstMomentDecay: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(featureLayer: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(featureLayer: 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AnoGANDetector<double>(restarts: 0));
        Assert.Equal(3, new AnoGANDetector<double>().FeatureLayer);
        Assert.Equal(new[] { 20, 10, 3, 10, 20 }, new AnoGANDetector<double>().GeneratorSizes);

        var (train, query) = NeuralDetectorReferenceTests.Data();
        var detector = new AnoGANDetector<double>(epochs: 1, inferenceSteps: 2);
        Assert.Throws<InvalidOperationException>(() => detector.ScoreAnomalies(query));
        // One row, whose columns are all constant
        detector.Fit(new Matrix<double>(1, 3));
        Assert.All(detector.ScoreAnomalies(new Matrix<double>(2, 3)).ToArray(), s => Assert.True(s >= 0.0 && s < double.PositiveInfinity));
        detector.Fit(train);
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(new Matrix<double>(1, query.Columns + 1)));
        query[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(query));
    }

    /// <summary>Saved, loaded and copied detectors score and label like the original, in double and in float.</summary>
    [Fact(Timeout = 120000)]
    public async Task Detector_SurvivesSavingAndCopying()
    {
        await Task.Yield();
        var (train, query) = NeuralDetectorReferenceTests.Data();
        CheckCopies<double>(train, query);
        CheckCopies<float>(Single(train), Single(query));
    }

    private static void CheckCopies<T>(Matrix<T> train, Matrix<T> query)
    {
        AnoGANDetector<T> New() => new(3, new[] { 8, 6 }, new[] { 7, 5 }, 3, inferenceSteps: 5, featureLayer: 1, restarts: 2);
        var detector = New();
        detector.Fit(train);
        var loaded = New();
        loaded.Deserialize(detector.Serialize());
        foreach (var copy in new[] { loaded, (AnoGANDetector<T>)detector.DeepCopy() })
        {
            Assert.Equal(detector.ScoreAnomalies(query).ToArray(), copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }
}
