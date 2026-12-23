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
/// Akcay et al. 2018, equations 1 to 5: training step by step against the authors' losses and optimizer in PyTorch, with linear
/// layers in place of convolutions. The comparison of whole detectors is in <see cref="NeuralDetectorReferenceTests"/>.
/// </summary>
public class GANomalyDetectorPaperTests
{
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task TrainingAndCodes_MatchPyTorch(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "reencoding"), index);
        bool batchNormalization = Child(expected, "batchNormalization").Value<bool>();
        var blocks = ReencodingNetwork<double>.Blocks(4, new[] { 6, 5 }, 3, ActivationFunction.Identity, 0.2, batchNormalization);
        // Running means start at 0 and running variances at 1
        double[] start = blocks.SelectMany(p => p).Where(b => b.BatchNormalization)
            .SelectMany(b => new double[b.Outputs].Concat(Enumerable.Repeat(1.0, b.Outputs))).ToArray();
        var network = ReencodingNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")), new Vector<double>(start));
        double[] rows = Values(expected, "rows");
        double[] losses = Values(expected, "losses");
        double[] weights = Values(expected, "lossWeights");
        for (int step = 0; step < losses.Length / 2; step++)
        {
            var batch = AnomalyTensorOps.FromDoubles<double>(rows.Skip(32 * (step % 2)).Take(32).ToArray(), 8, 4);
            var (generator, discriminator) = network.Train(batch, new Random(0), weights[0], weights[1], weights[2],
                Child(expected, "learningRate").Value<double>(), Child(expected, "firstDecay").Value<double>(), false);
            AssertClose(new[] { losses[2 * step], losses[2 * step + 1] }, new[] { generator, discriminator }, 1e-9);
        }

        AssertClose(Values(expected, "trainedWeights"), network.Parameters.ToArray(), 1e-8);
        AssertClose(Values(expected, "statistics"), network.Statistics.ToArray(), 1e-8);
        AssertClose(Values(expected, "differences"),
            network.CodeDifferences(AnomalyTensorOps.FromDoubles<double>(rows, 16, 4)).ToArray(), 1e-8);
    }

    /// <summary>Both variants measure the same codes when they train alike, but with different distances.</summary>
    [Fact(Timeout = 120000)]
    public async Task Variants_DifferInRateAndDistance()
    {
        await Task.Yield();
        Assert.Equal(0.002, new GANomalyDetector<double>().LearningRate);
        Assert.Equal(0.0002, new GANomalyDetector<double>(variant: GANomalyVariant.AuthorsCode).LearningRate);
        Assert.Equal(0.01, new GANomalyDetector<double>(learningRate: 0.01).LearningRate);

        // With one number per code, the squared difference is the square of the absolute one
        var (train, query) = NeuralDetectorReferenceTests.Data();
        double[] Scores(GANomalyVariant variant)
        {
            var detector = new GANomalyDetector<double>(1, new[] { 8 }, 3, 0.001, variant: variant);
            detector.Fit(train);
            return detector.ScoreAnomalies(query).ToArray();
        }

        double[] paper = Scores(GANomalyVariant.Paper);
        AssertClose(paper.Select(s => s * s).ToArray(), Scores(GANomalyVariant.AuthorsCode), 1e-10);
    }

    [Fact(Timeout = 120000)]
    public async Task Detector_ChecksItsOptionsAndInput()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(hiddenSizes: new[] { 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(epochs: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(learningRate: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(adversarialWeight: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(contextualWeight: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(encoderWeight: double.PositiveInfinity));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(variant: (GANomalyVariant)2));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(leakySlope: 1.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GANomalyDetector<double>(firstMomentDecay: 1));
        Assert.Equal(new[] { 64 }, new GANomalyDetector<double>().HiddenSizes);

        var (train, query) = NeuralDetectorReferenceTests.Data();
        Assert.Throws<InvalidOperationException>(() => new GANomalyDetector<double>().ScoreAnomalies(query));
        Assert.Throws<ArgumentException>(() => new GANomalyDetector<double>().Fit(new Matrix<double>(1, 3)));
        // One row, whose columns are all constant
        new GANomalyDetector<double>(epochs: 1, batchNormalization: false).Fit(new Matrix<double>(1, 3));
        var detector = new GANomalyDetector<double>(epochs: 1);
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
        GANomalyDetector<T> New() => new(3, new[] { 8, 6 }, 3, variant: GANomalyVariant.AuthorsCode);
        var detector = New();
        detector.Fit(train);
        var loaded = New();
        loaded.Deserialize(detector.Serialize());
        foreach (var copy in new[] { loaded, (GANomalyDetector<T>)detector.DeepCopy() })
        {
            Assert.Equal(detector.ScoreAnomalies(query).ToArray(), copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }
}
