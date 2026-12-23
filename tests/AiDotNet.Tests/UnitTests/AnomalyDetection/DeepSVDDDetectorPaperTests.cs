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
/// Ruff et al. 2018: the one-class objective (equation 4) and the soft boundary (equation 3), step by step against PyOD's
/// network and loss. The comparison of whole detectors is in <see cref="NeuralDetectorReferenceTests"/>.
/// </summary>
public class DeepSVDDDetectorPaperTests
{
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Objective_TrainsLikePyOd(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "sphere"), index);
        double? nu = expected["nu"]?.ToObject<double?>();
        bool useAutoencoder = Child(expected, "useAutoencoder").Value<bool>();
        int[] sizes = useAutoencoder ? new[] { 4, 6, 5, 3, 5, 6, 4 } : new[] { 4, 6, 5, 3 };
        var blocks = Enumerable.Range(0, sizes.Length - 1).Select(i => new DenseBlock(sizes[i], sizes[i + 1],
            i == 5 ? ActivationFunction.Sigmoid : ActivationFunction.Tanh, bias: false)).ToArray();
        var network = DenseNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")), new Vector<double>(0));
        var center = new Vector<double>(Values(expected, "center"));
        double[] rows = Values(expected, "rows");
        double[] losses = Values(expected, "losses");
        double radius = 0.0;
        for (int step = 0; step < losses.Length; step++)
        {
            var batch = AnomalyTensorOps.FromDoubles<double>(rows.Skip(40 * (step % 2)).Take(40).ToArray(), 10, 4);
            var output = network.Forward(batch, new Random(0), out var pass);
            var (loss, gradient) = SphereObjective.Evaluate(output, center, nu is null ? null : radius, nu ?? 1.0,
                useAutoencoder ? batch : null);
            Assert.Equal(losses[step], loss, 1e-9);
            network.Backward(pass, gradient);
            network.Step(0.01, 1e-3, normPenalty: 1e-6);
            if (nu is double share && step >= 4)
            {
                radius = DeepSVDDDetector<double>.Quantile(
                    SphereObjective.SquaredDistances(output, center).ToArray().Select(Math.Sqrt).ToArray(), 1.0 - share);
            }
        }

        AssertClose(Values(expected, "trainedWeights"), network.Parameters.ToArray(), 1e-8);
        Assert.Equal(Child(expected, "radius").Value<double>(), radius, 1e-9);
    }

    /// <summary>The soft boundary leaves about the share nu of the training rows outside, whose scores are above 0.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0.1)]
    [InlineData(0.3)]
    public async Task SoftBoundary_LeavesAboutNuOutside(double nu)
    {
        await Task.Yield();
        var (train, _) = NeuralDetectorReferenceTests.Data();
        var detector = new DeepSVDDDetector<double>(epochs: 30, batchSize: 1000, dropoutRate: 0, nu: nu);
        detector.Fit(train);
        Assert.True(detector.Radius > 0.0);
        Assert.InRange(detector.ScoreAnomalies(train).ToArray().Count(s => s > 0.0) / (double)train.Rows, nu - 0.05, nu + 0.05);
    }

    /// <summary>The authors' variant: autoencoder pretraining, normalized LeakyReLU layers and a linear last layer.</summary>
    [Fact(Timeout = 120000)]
    public async Task Pretraining_ChangesTheStartOfTraining()
    {
        await Task.Yield();
        var (train, query) = NeuralDetectorReferenceTests.Data();
        double[] Scores(int pretrainEpochs)
        {
            var detector = new DeepSVDDDetector<double>(new[] { 16, 4 }, 3, 0.001, pretrainEpochs: pretrainEpochs, batchNormalization: true,
                activation: ActivationFunction.LeakyReLU, embeddingActivation: ActivationFunction.Identity);
            detector.Fit(train);
            return detector.ScoreAnomalies(query).ToArray();
        }

        double[] with = Scores(5);
        Assert.All(with, s => Assert.True(s >= 0.0 && s < double.PositiveInfinity));
        Assert.NotEqual(Scores(0), with);
        Assert.Equal(with, Scores(5));
    }

    [Fact(Timeout = 120000)]
    public async Task Detector_ChecksItsOptionsAndInput()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeepSVDDDetector<double>(Array.Empty<int>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeepSVDDDetector<double>(nu: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeepSVDDDetector<double>(nu: 1.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeepSVDDDetector<double>(warmUpEpochs: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DeepSVDDDetector<double>(pretrainEpochs: -1));
        Assert.Throws<ArgumentException>(() => new DeepSVDDDetector<double>(center: new double[32]));
        Assert.Throws<ArgumentException>(() => new DeepSVDDDetector<double>(center: new[] { double.NaN }));
        Assert.Equal(new[] { 64, 32 }, new DeepSVDDDetector<double>().HiddenSizes);

        var (train, query) = NeuralDetectorReferenceTests.Data();
        // The center has one value per output
        Assert.Throws<ArgumentException>(() => new DeepSVDDDetector<double>(center: new[] { 1.0 }).Fit(train));
        new DeepSVDDDetector<double>(new[] { 4, 1 }, 1, center: new[] { 1.0 }).Fit(train);
        // Without biases, equal rows all map to zero
        Assert.Throws<InvalidOperationException>(() => new DeepSVDDDetector<double>().Fit(new Matrix<double>(3, 4)));
        var detector = new DeepSVDDDetector<double>(epochs: 1);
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
        DeepSVDDDetector<T> New() => new(new[] { 8, 6, 4 }, 3, 0.001, 64, useAutoencoder: true, nu: 0.2, warmUpEpochs: 1, batchNormalization: true);
        var detector = New();
        detector.Fit(train);
        var loaded = New();
        loaded.Deserialize(detector.Serialize());
        foreach (var copy in new[] { loaded, (DeepSVDDDetector<T>)detector.DeepCopy() })
        {
            Assert.Equal(detector.Radius, copy.Radius);
            Assert.Equal(detector.ScoreAnomalies(query).ToArray(), copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }
}
