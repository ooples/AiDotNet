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
/// Kingma and Welling 2014: reconstruction error plus KL divergence, checked step by step against PyOD's model and loss.
/// The comparison of whole detectors is in <see cref="NeuralDetectorReferenceTests"/>.
/// </summary>
public class VAEDetectorPaperTests
{
    /// <summary>Ten steps of the variational autoencoder with given draws match PyOD's model and loss.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task VariationalNetwork_TrainsLikePyOd(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "variational"), index);
        var blocks = VariationalNetwork<double>.Blocks(4, new[] { 6, 5 }, 2, new[] { 5, 6 }, ActivationFunction.Tanh,
            ActivationFunction.Identity, batchNormalization: true, dropoutRate: 0.0);
        var start = blocks.SelectMany(part => part).Where(b => b.BatchNormalization)
            .SelectMany(b => Enumerable.Repeat(0.0, b.Outputs).Concat(Enumerable.Repeat(1.0, b.Outputs))).ToArray();
        var network = VariationalNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")), new Vector<double>(start));
        double[] rows = Values(expected, "rows");
        double[] draws = Values(expected, "draws");
        double[] losses = Values(expected, "losses");
        double capacity = expected["capacity"]?.ToObject<double?>() ?? double.PositiveInfinity;
        for (int step = 0; step < losses.Length; step++)
        {
            var batch = AnomalyTensorOps.FromDoubles<double>(rows.Skip(32 * (step % 2)).Take(32).ToArray(), 8, 4);
            var noise = AnomalyTensorOps.FromDoubles<double>(draws.Skip(16 * step).Take(16).ToArray(), 8, 2);
            double loss = network.Train(batch, noise, new Random(0), Child(expected, "beta").Value<double>(), capacity, 0.01, 1e-3);
            Assert.Equal(losses[step], loss, 1e-9 * Math.Max(1.0, losses[step]));
        }

        AssertClose(Values(expected, "trainedWeights"), network.Parameters.ToArray(), 1e-8);
        AssertClose(Values(expected, "statistics"), network.Statistics.ToArray(), 1e-8);
        AssertClose(Values(expected, "output"),
            network.Reconstruct(AnomalyTensorOps.FromDoubles<double>(rows, 16, 4), null).ToArray(), 1e-8);
    }

    /// <summary>The draws at scoring are standard normal, independent between rows and samples, and fixed by seed and row.</summary>
    [Fact(Timeout = 120000)]
    public async Task VariationalNetwork_DrawsPerRow()
    {
        await Task.Yield();
        double[] ids = Enumerable.Range(0, 20000).Select(i => (double)i).ToArray();
        var rows = AnomalyTensorOps.FromDoubles<double>(ids, 20000, 1);
        double[] first = VariationalNetwork<double>.RowNoise(rows, 7, 0, 2).ToArray();
        Assert.InRange(first.Average(), -0.02, 0.02);
        Assert.InRange(first.Average(v => v * v), 0.97, 1.03);
        Assert.InRange(first.Average(v => v * v * v * v), 2.8, 3.2);
        Assert.InRange(Enumerable.Range(0, 20000).Average(i => first[2 * i] * first[2 * i + 1]), -0.03, 0.03);
        Assert.InRange(Enumerable.Range(0, 19999).Average(i => first[2 * i] * first[2 * i + 2]), -0.03, 0.03);
        foreach (var (seed, sample) in new[] { (7, 1), (8, 0) })
        {
            double[] other = VariationalNetwork<double>.RowNoise(rows, seed, sample, 2).ToArray();
            Assert.InRange(first.Zip(other, (a, b) => a * b).Average(), -0.03, 0.03);
        }

        var last = AnomalyTensorOps.FromDoubles<double>(new[] { 19999.0 }, 1, 1);
        Assert.Equal(first.Skip(39998), VariationalNetwork<double>.RowNoise(last, 7, 0, 2).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Vae_ChecksItsOptionsAndInput()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(encoderSizes: Array.Empty<int>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(decoderSizes: new[] { 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(beta: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(beta: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(capacity: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(capacity: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VAEDetector<double>(scoreSamples: -1));
        Assert.Throws<ArgumentException>(() => new VAEDetector<double>(outputActivation: ActivationFunction.Softmax));

        var detector = new VAEDetector<double>(epochs: 2);
        Assert.Equal(new[] { 128, 64, 32 }, detector.EncoderSizes);
        Assert.Equal(new[] { 32, 64, 128 }, detector.DecoderSizes);
        Assert.Null(detector.Beta);
        Assert.Null(detector.Capacity);
        // One row and a constant column; batch normalization needs two rows
        detector.Fit(new Matrix<double>(1, 3));
        Assert.True(detector.ScoreAnomalies(new Matrix<double>(1, 3))[0] >= 0.0);
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(new Matrix<double>(1, 2)));
        Assert.Throws<ArgumentException>(() => new VAEDetector<double>(batchNormalization: true).Fit(new Matrix<double>(1, 3)));
        var missing = new Matrix<double>(2, 3);
        missing[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => detector.Fit(missing));
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(missing));
    }

    /// <summary>With random codes a row keeps its score whatever rows stand around it.</summary>
    [Fact(Timeout = 120000)]
    public async Task Vae_RandomScoresBelongToTheRow()
    {
        await Task.Yield();
        var (train, query) = NeuralDetectorReferenceTests.Data();
        var detector = new VAEDetector<double>(epochs: 2, scoreSamples: 2);
        detector.Fit(train);
        double[] all = detector.ScoreAnomalies(query).ToArray();
        Assert.Equal(all, detector.ScoreAnomalies(query).ToArray());
        for (int i = 0; i < query.Rows; i++)
        {
            var row = new Matrix<double>(1, query.Columns);
            for (int j = 0; j < query.Columns; j++) row[0, j] = query[i, j];
            Assert.Equal(all[i], detector.ScoreAnomalies(row)[0], 1e-9);
        }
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
        VAEDetector<T> New() => new(3, new[] { 8 }, new[] { 6 }, 3, batchNormalization: true, scoreSamples: 2);
        var detector = New();
        detector.Fit(train);
        var loaded = New();
        loaded.Deserialize(detector.Serialize());
        foreach (var copy in new[] { loaded, (VAEDetector<T>)detector.DeepCopy() })
        {
            Assert.Equal(detector.ScoreAnomalies(query).ToArray(), copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }
}
