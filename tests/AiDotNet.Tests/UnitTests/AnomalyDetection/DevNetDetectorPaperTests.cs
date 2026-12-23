using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Pang et al. 2019, checked against the paper's equations and settings (section 4, section 5.3 and appendix A.2.2). The
/// authors' code is not used: these checks are derived from the paper.
/// </summary>
public class DevNetDetectorPaperTests
{
    // Two normal clusters and anomalies in one direction, of which the first few are labeled
    private static (Matrix<double> X, Vector<double> Labels) Data(int normal, int anomalies, int labeled, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(normal + anomalies, 4);
        var labels = new Vector<double>(normal + anomalies);
        for (int i = 0; i < x.Rows; i++)
        {
            double center = i >= normal ? 6.0 : i % 2 == 0 ? -1.0 : 1.0;
            for (int j = 0; j < 4; j++) x[i, j] = (j < 2 ? center : 0.0) + random.NextDouble() * 2.0 - 1.0;
            if (i >= normal && i < normal + labeled) labels[i] = 1.0;
        }

        return (x, labels);
    }

    [Fact(Timeout = 60000)]
    public async Task Loss_IsEquationSeven()
    {
        await Task.Yield();
        // Deviations (score - 0.5) / 2: 1, -1, 0.75 and 6, with a margin of 5
        var (loss, gradient) = DeviationLoss.Evaluate(
            new[] { 2.5, -1.5, 2.0, 12.5 }, new[] { false, false, true, true }, 0.5, 2.0, 5.0);
        Assert.Equal((1.0 + 1.0 + 4.25 + 0.0) / 4, loss, 1e-14);
        Assert.Equal(new[] { 0.125, -0.125, -0.125, 0.0 }, gradient);
    }

    [Fact(Timeout = 60000)]
    public async Task ReferenceScores_AreStandardNormal()
    {
        await Task.Yield();
        var (mean, deviation) = DeviationLoss.Reference(200000, new Random(1));
        Assert.InRange(mean, -0.01, 0.01);
        Assert.InRange(deviation, 0.99, 1.01);
    }

    /// <summary>The first RMSprop steps against the loss of the paper, differentiated numerically.</summary>
    [Fact(Timeout = 60000)]
    public async Task TrainingStep_FollowsTheNumericalGradientOfThePenalizedLoss()
    {
        await Task.Yield();
        const double decay = 0.01;
        var blocks = new[] { new DenseBlock(3, 4, ActivationFunction.ReLU), new DenseBlock(4, 1) };
        var random = new Random(3);
        double[] rows = Enumerable.Range(0, 18).Select(_ => random.NextDouble() * 4.0 - 2.0).ToArray();
        var isAnomaly = new[] { true, true, true, false, false, false };
        var batch = AnomalyTensorOps.FromDoubles<double>(rows, 6, 3);
        double[] weights = DevNetDetector<double>.StartingWeights(blocks, random).ToArray();
        for (int i = 0; i < weights.Length; i++) weights[i] += 0.05;

        // Weights 0 to 11 are the hidden matrix, then come 4 biases, 4 output weights and the output bias
        double Loss(double[] w)
        {
            double total = 0.0;
            for (int r = 0; r < 6; r++)
            {
                double score = w[20];
                for (int h = 0; h < 4; h++)
                {
                    double sum = w[12 + h];
                    for (int j = 0; j < 3; j++) sum += rows[r * 3 + j] * w[j * 4 + h];
                    score += Math.Max(0.0, sum) * w[16 + h];
                }

                double deviation = (score - 0.1) / 0.9;
                total += isAnomaly[r] ? Math.Max(0.0, 5.0 - deviation) : Math.Abs(deviation);
            }

            return total / 6 + decay * w.Take(12).Sum(v => v * v);
        }

        var steps = new RootMeanSquareSteps<double>(0.01);
        var penalty = DevNetDetector<double>.Penalty(blocks, decay);
        var actual = new Vector<double>((double[])weights.Clone());
        var squares = new double[weights.Length];
        for (int step = 0; step < 3; step++)
        {
            var gradient = new double[weights.Length];
            for (int i = 0; i < weights.Length; i++)
            {
                var up = (double[])weights.Clone();
                var down = (double[])weights.Clone();
                up[i] += 1e-6;
                down[i] -= 1e-6;
                gradient[i] = (Loss(up) - Loss(down)) / 2e-6;
            }

            for (int i = 0; i < weights.Length; i++)
            {
                squares[i] = 0.9 * squares[i] + 0.1 * gradient[i] * gradient[i];
                weights[i] -= 0.01 * gradient[i] / (Math.Sqrt(squares[i]) + 1e-7);
            }

            actual = DevNetDetector<double>.TrainingStep(blocks, actual, penalty, steps, batch, isAnomaly, 0.1, 0.9, 5.0, random);
            for (int i = 0; i < weights.Length; i++) Assert.Equal(weights[i], actual[i], 1e-6);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task StartingWeights_AreGlorotUniform_WithZeroBiases()
    {
        await Task.Yield();
        var blocks = new[] { new DenseBlock(100, 50, ActivationFunction.ReLU), new DenseBlock(50, 1) };
        double[] weights = DevNetDetector<double>.StartingWeights(blocks, new Random(2)).ToArray();
        double bound = Math.Sqrt(6.0 / 150);
        Assert.All(weights.Take(5000), w => Assert.InRange(w, -bound, bound));
        Assert.InRange(weights.Take(5000).Sum(w => w * w) / 5000, 0.95 * bound * bound / 3, 1.05 * bound * bound / 3);
        Assert.All(weights.Skip(5000).Take(50), w => Assert.Equal(0.0, w));
        Assert.Equal(0.0, weights[weights.Length - 1]);
    }

    [Theory(Timeout = 120000)]
    [InlineData(null)]
    [InlineData(new int[0])]
    [InlineData(new[] { 30, 10 })]
    public async Task FewLabels_SeparateUnseenAnomalies(int[]? hiddenSizes)
    {
        await Task.Yield();
        var (x, labels) = Data(400, 20, 5, 7);
        var detector = new DevNetDetector<double>(hiddenSizes, epochs: 30, batchSize: 64);
        detector.Fit(x, labels);

        var (test, _) = Data(200, 20, 0, 8);
        double[] scores = detector.ScoreAnomalies(test).ToArray();
        Assert.True(scores.Skip(200).Min() > scores.Take(200).Max(), "Every anomaly should score above every normal row.");
        // Unlabeled rows are pulled to the reference mean 0, labeled anomalies far above it
        Assert.InRange(scores.Take(200).OrderBy(s => s).ElementAt(100), -1.0, 1.0);
        Assert.True(scores.Skip(200).Average() > 1.96);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedModel_ScoresTheSame_AndSeedsRepeat()
    {
        await Task.Yield();
        var (x, labels) = Data(100, 10, 5, 4);
        DevNetDetector<double> Fitted(int seed)
        {
            var detector = new DevNetDetector<double>(epochs: 3, batchSize: 32, randomSeed: seed);
            detector.Fit(x, labels);
            return detector;
        }

        var fitted = Fitted(1);
        double[] scores = fitted.ScoreAnomalies(x).ToArray();
        Assert.Equal(scores, Fitted(1).ScoreAnomalies(x).ToArray());
        Assert.NotEqual(scores, Fitted(2).ScoreAnomalies(x).ToArray());

        var loaded = new DevNetDetector<double>();
        loaded.Deserialize(fitted.Serialize());
        double[] restored = loaded.ScoreAnomalies(x).ToArray();
        for (int i = 0; i < scores.Length; i++) Assert.Equal(scores[i], restored[i], 1e-12);
    }

    [Fact(Timeout = 60000)]
    public async Task WrongOptionsAndLabels_AreRejected()
    {
        await Task.Yield();
        Assert.Equal(new[] { 20 }, new DevNetDetector<double>().HiddenSizes);
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(new[] { 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(epochs: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(learningRate: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(marginScale: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(batchSize: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(batchesPerEpoch: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(referenceSamples: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(weightDecay: -1));
        var (x, _) = Data(5, 0, 0, 1);
        Assert.Throws<ArgumentException>(() => new DevNetDetector<double>().Fit(x, new Vector<double>(new[] { 1.0, 1, 1, 1, 1 })));
        Assert.Throws<ArgumentException>(() => new DevNetDetector<double>().Fit(x, new Vector<double>(new[] { 0.0, 2, 0, 0, 0 })));
    }
}
