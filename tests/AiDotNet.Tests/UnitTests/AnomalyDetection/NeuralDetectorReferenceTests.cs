using System.IO;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Compares the neural detectors with PyTorch and PyOD. Expected values: scripts/reference-fixtures/anomaly_neural.py.
/// </summary>
public class NeuralDetectorReferenceTests
{
    private const int Seeds = 30;

    internal static readonly Lazy<JObject> Fixture = new(() => ReadFixture());

    internal static JObject ReadFixture(string name = "anomaly_neural_reference.json")
    {
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", name);
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            foreach (string path in new[] { Path.Combine(folder.FullName, relative), Path.Combine(folder.FullName, "tests", "AiDotNet.Tests", relative) })
            {
                if (File.Exists(path)) return JObject.Parse(File.ReadAllText(path));
            }
        }

        throw new FileNotFoundException("The reference file was not found.", relative);
    }

    /// <summary>Ten Adam steps on given batches from PyTorch's starting weights give PyTorch's weights and outputs.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task Network_TrainsLikePyTorch(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "network"), index);
        var activation = (string?)expected["activation"] switch
        {
            "relu" => ActivationFunction.ReLU,
            "tanh" => ActivationFunction.Tanh,
            "elu" => ActivationFunction.ELU,
            _ => ActivationFunction.LeakyReLU,
        };
        var blocks = new[] { new DenseBlock(4, 6, activation, true), new DenseBlock(6, 3, activation), new DenseBlock(3, 4) };
        var start = new double[12];
        for (int i = 6; i < 12; i++) start[i] = 1.0;
        var network = DenseNetwork<double>.Restore(blocks, new Vector<double>(Values(expected, "weights")), new Vector<double>(start));
        double[] rows = Values(expected, "rows");
        double[] losses = Values(expected, "losses");
        for (int step = 0; step < losses.Length; step++)
        {
            var batch = AnomalyTensorOps.FromDoubles<double>(rows.Skip(32 * (step % 2)).Take(32).ToArray(), 8, 4);
            var output = network.Forward(batch, new Random(0), out var pass).ToArray();
            double[] target = batch.ToArray();
            Assert.Equal(losses[step], output.Zip(target, (o, t) => (o - t) * (o - t)).Average(), 1e-10);
            var gradient = output.Zip(target, (o, t) => 2.0 * (o - t) / target.Length).ToArray();
            var inputGradient = network.Backward(pass, AnomalyTensorOps.FromDoubles<double>(gradient, 8, 4)).ToArray();
            if (step == 0) AssertClose(Values(expected, "inputGradient"), inputGradient, 1e-10);
            network.Step(0.01, Child(expected, "weightDecay").Value<double>());
        }

        AssertClose(Values(expected, "trainedWeights"), network.Parameters.ToArray(), 1e-8);
        AssertClose(Values(expected, "statistics"), network.Statistics.ToArray(), 1e-8);
        AssertClose(Values(expected, "output"), network.Forward(AnomalyTensorOps.FromDoubles<double>(rows, 16, 4)).ToArray(), 1e-8);
    }

    /// <summary>Dropout keeps the expected value: the share of zeros is the rate, and the rest is scaled up.</summary>
    [Fact(Timeout = 120000)]
    public async Task Network_DropsTheGivenShare()
    {
        await Task.Yield();
        var network = DenseNetwork<double>.Restore(new[] { new DenseBlock(1, 1, dropoutRate: 0.3) },
            new Vector<double>(new[] { 0.0, 1.0 }), new Vector<double>(0));
        var output = network.Forward(Tensor<double>.CreateZeros(new[] { 20000, 1 }), new Random(1), out _).ToArray();
        Assert.All(output, v => Assert.True(v == 0.0 || Math.Abs(v - 1.0 / 0.7) < 1e-12));
        Assert.InRange(output.Count(v => v == 0.0) / 20000.0, 0.285, 0.315);
    }

    /// <summary>
    /// Over random seeds, the mean score of every query row and the mean threshold agree with the reference's within four
    /// standard errors of their difference, and the scores spread alike.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(10)]
    [InlineData(11)]
    [InlineData(12)]
    [InlineData(13)]
    [InlineData(14)]
    public async Task Detector_ScoresLikePyOd(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Fixture.Value, "detectors"), index);
        var (train, query) = Data();
        var scores = new double[Seeds][];
        var thresholds = new double[Seeds];
        for (int seed = 0; seed < Seeds; seed++)
        {
            var detector = Create(Child(expected, "detector").ToString(), Child(expected, "option").ToString(), seed);
            detector.Fit(train);
            scores[seed] = detector.ScoreAnomalies(query).ToArray();
            thresholds[seed] = detector.Threshold;
        }

        // The rows, then the threshold
        AssertSameDistributions(
            Enumerable.Range(0, query.Rows).Select(i => scores.Select(s => s[i]).ToArray()).Concat(new[] { thresholds }).ToArray(),
            Enumerable.Range(0, query.Rows).Select(i => Values(Child(expected, "scores"), i)).Concat(new[] { Values(expected, "thresholds") }).ToArray(),
            $"{Child(expected, "detector")}, {Child(expected, "option")}");
    }

    /// <summary>Saved, loaded and copied detectors score and label like the original, in double and in float.</summary>
    [Fact(Timeout = 120000)]
    public async Task Detector_SurvivesSavingAndCopying()
    {
        await Task.Yield();
        var (train, query) = Data();
        CheckCopies<double>(train, query);
        CheckCopies<float>(Single(train), Single(query));
    }

    [Fact(Timeout = 120000)]
    public async Task Autoencoder_ChecksItsOptionsAndInput()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(Array.Empty<int>()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(new[] { 4, 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(epochs: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(learningRate: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(batchSize: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(dropoutRate: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AutoencoderDetector<double>(weightDecay: -1));
        Assert.Throws<ArgumentException>(() => new AutoencoderDetector<double>(activation: ActivationFunction.Softmax));

        // Fewer rows than a batch, a constant column and the default sizes
        var x = new Matrix<double>(10, 3);
        for (int i = 0; i < 10; i++)
        {
            x[i, 0] = i;
            x[i, 1] = i * i;
            x[i, 2] = 5.0;
        }

        var detector = new AutoencoderDetector<double>();
        Assert.Equal(new[] { 64, 32 }, detector.HiddenSizes);
        detector.Fit(x);
        Assert.All(detector.ScoreAnomalies(x).ToArray(), s => Assert.True(s >= 0.0 && s < double.PositiveInfinity));
        Assert.Equal(32, detector.Encode(x).Columns);
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(new Matrix<double>(1, 2)));
        x[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => detector.Fit(x));
        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(x));

        // Batch normalization needs two rows; without it, one row trains
        Assert.Throws<ArgumentException>(() => new AutoencoderDetector<double>().Fit(new Matrix<double>(1, 3)));
        new AutoencoderDetector<double>(batchNormalization: false).Fit(new Matrix<double>(1, 3));
    }

    internal static Matrix<float> Single(Matrix<double> x)
        => AnomalyTensorOps.FromDoubles<float>(x.ToArray(), x.Rows, x.Columns).ToMatrix();

    private static void CheckCopies<T>(Matrix<T> train, Matrix<T> query)
    {
        var detector = new AutoencoderDetector<T>(new[] { 8, 3 }, 3, activation: ActivationFunction.Tanh, dropoutRate: 0.1);
        detector.Fit(train);
        var expected = detector.ScoreAnomalies(query).ToArray();
        var loaded = new AutoencoderDetector<T>(new[] { 8, 3 }, 3, activation: ActivationFunction.Tanh, dropoutRate: 0.1);
        loaded.Deserialize(detector.Serialize());
        foreach (var copy in new[] { loaded, (AutoencoderDetector<T>)detector.DeepCopy() })
        {
            Assert.Equal(expected, copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
            Assert.Equal(detector.Encode(query).ToArray(), copy.Encode(query).ToArray());
        }
    }

    private static AnomalyDetectorBase<double> Create(string detector, string option, int seed) => (detector, option) switch
    {
        ("AutoencoderDetector", "default") => new AutoencoderDetector<double>(randomSeed: seed),
        ("AutoencoderDetector", "options") => new AutoencoderDetector<double>(new[] { 16, 2 }, 20, 0.005, 50, 0.05, seed,
            ActivationFunction.Tanh, batchNormalization: false, dropoutRate: 0.0, weightDecay: 1e-3),
        ("VAEDetector", "default") => new VAEDetector<double>(randomSeed: seed),
        ("VAEDetector", "pyod") => new VAEDetector<double>(randomSeed: seed, beta: 1, capacity: 0, scoreSamples: 1),
        ("VAEDetector", "draw") => new VAEDetector<double>(randomSeed: seed, scoreSamples: 1),
        ("VAEDetector", "options") => new VAEDetector<double>(3, new[] { 16, 8 }, new[] { 12 }, 20, 0.005, 50, 0.05, seed, 0.2, 1.5,
            ActivationFunction.Tanh, batchNormalization: true, dropoutRate: 0.1, weightDecay: 1e-3, scoreSamples: 3),
        ("DAGMMDetector", "default") => new DAGMMDetector<double>(randomSeed: seed),
        ("DAGMMDetector", "options") => new DAGMMDetector<double>(2, new[] { 16 }, new[] { 8, 6 }, 2, 60, 0.002, 64, 0.05, seed, 0.05,
            0.01, dropoutRate: 0.2, weightDecay: 1e-3, covarianceRegularization: 1e-4),
        ("AnoGANDetector", "short") => new AnoGANDetector<double>(epochs: 100, inferenceSteps: 100, randomSeed: seed),
        ("AnoGANDetector", "options") => new AnoGANDetector<double>(3, new[] { 12, 8 }, new[] { 10, 6 }, 60, 0.002, 40, 0.05, seed, 0.3,
            50, 0.05, 0.1, ActivationFunction.ReLU, realLabel: 1.0, firstMomentDecay: 0.5, featureLayer: 1, restarts: 4),
        ("GANomalyDetector", "default") => new GANomalyDetector<double>(randomSeed: seed),
        ("GANomalyDetector", "code") => new GANomalyDetector<double>(randomSeed: seed, variant: GANomalyVariant.AuthorsCode),
        ("GANomalyDetector", "options") => new GANomalyDetector<double>(3, new[] { 12, 8 }, 30, 0.005, 0.05, seed, 2, 20, 3, batchSize: 40,
            batchNormalization: false, firstMomentDecay: 0.9),
        ("DeepSVDDDetector", "default") => new DeepSVDDDetector<double>(randomSeed: seed),
        ("DeepSVDDDetector", "options") => new DeepSVDDDetector<double>(new[] { 8, 6, 4 }, 20, 0.005, 50, 0.05, seed,
            ActivationFunction.Tanh, ActivationFunction.Identity, useAutoencoder: true, dropoutRate: 0.1, weightDecay: 1e-3),
        _ => throw new ArgumentException($"No detector for {detector}, {option}."),
    };

    /// <summary>
    /// Compares the values of runs with different random seeds, one array of seeds for every value.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The means may differ by four standard errors. Shape and spread are compared by a permutation test over all values at once: its
    /// statistic is the largest Kolmogorov-Smirnov distance between the two programs, of a value itself or of its distance from the
    /// program's median. Which program a seed belongs to is then drawn at random 999 times. The test fails if none of these gives so
    /// large a statistic, which happens once in 1000 times when the programs are the same, whatever the distributions are.
    /// </para>
    /// <para>
    /// Values are rounded to 32 bits, in which the references are computed: what is 0 there can be 1E-90 here.
    /// </para>
    /// <para>
    /// Measured in Python on groups of 30 and 40 seeds drawn from the 40 of each neural reference, 6 trials for each of the 15 cases:
    /// none of 90 was rejected with both groups from one program, 62 with one group shifted by a standard deviation, 25 with its
    /// spread doubled and 62 with it tripled. So this comparison often misses a doubled spread; the step by step comparisons with
    /// PyTorch are the ones that find small faults. An earlier rule, a ratio of the middle halves between 0.4 and 2.5, rejected one and
    /// the same reference program in 3% to 36% of trials, and in 60% to 100% for the Anomaly Transformer's 50 rows.
    /// </para>
    /// </remarks>
    internal static void AssertSameDistributions(double[][] own, double[][] reference, string what)
    {
        const int permutations = 999;
        Assert.Equal(reference.Length, own.Length);
        for (int i = 0; i < own.Length; i++)
        {
            double error = Math.Sqrt(Variance(own[i]) / own[i].Length + Variance(reference[i]) / reference[i].Length);
            Assert.True(Math.Abs(own[i].Average() - reference[i].Average()) <= 4.0 * error,
                $"{what}, value {i}: mean {own[i].Average():G6}, reference {reference[i].Average():G6}, standard error {error:G3}");
        }

        var pooled = own.Select((values, i) => values.Concat(reference[i]).Select(v => (double)(float)v).ToArray()).ToArray();
        bool[] isOwn = Enumerable.Range(0, pooled[0].Length).Select(s => s < own[0].Length).ToArray();
        var (statistic, worst) = LargestDistance(pooled, isOwn);
        var random = new Random(1);
        for (int p = 0; p < permutations; p++)
        {
            for (int k = isOwn.Length - 1; k > 0; k--)
            {
                int other = random.Next(k + 1);
                (isOwn[k], isOwn[other]) = (isOwn[other], isOwn[k]);
            }

            if (LargestDistance(pooled, isOwn).Distance >= statistic - 1e-12) return;
        }

        Assert.Fail($"{what}: the seeds of the two programs are distributed differently, most of all for value {worst}: distance " +
            $"{statistic:G3}, own {string.Join(" ", own[worst].OrderBy(v => v).Select(v => v.ToString("G3")))}, reference " +
            string.Join(" ", reference[worst].OrderBy(v => v).Select(v => v.ToString("G3"))));
    }

    private static (double Distance, int Index) LargestDistance(double[][] pooled, bool[] isOwn)
    {
        double largest = -1.0;
        int index = 0;
        for (int i = 0; i < pooled.Length; i++)
        {
            double[] values = pooled[i];
            double ownMedian = Median(values.Where((_, s) => isOwn[s]));
            double referenceMedian = Median(values.Where((_, s) => !isOwn[s]));
            double[] spread = values.Select((v, s) => Math.Abs(v - (isOwn[s] ? ownMedian : referenceMedian))).ToArray();
            double distance = Math.Max(KolmogorovSmirnov(values, isOwn), KolmogorovSmirnov(spread, isOwn));
            if (distance > largest) (largest, index) = (distance, i);
        }

        return (largest, index);
    }

    private static double KolmogorovSmirnov(double[] values, bool[] isOwn)
    {
        var sorted = (double[])values.Clone();
        var labels = (bool[])isOwn.Clone();
        Array.Sort(sorted, labels);
        int own = labels.Count(l => l);
        double difference = 0.0, largest = 0.0;
        for (int k = 0; k < sorted.Length; k++)
        {
            difference += labels[k] ? 1.0 / own : -1.0 / (labels.Length - own);
            // Equal values belong together
            if (k == sorted.Length - 1 || sorted[k + 1] != sorted[k]) largest = Math.Max(largest, Math.Abs(difference));
        }

        return largest;
    }

    private static double Median(IEnumerable<double> values)
    {
        double[] sorted = values.OrderBy(v => v).ToArray();
        return 0.5 * (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]);
    }

    private static double Variance(double[] values)
    {
        double mean = values.Average();
        return values.Sum(v => (v - mean) * (v - mean)) / (values.Length - 1);
    }

    /// <summary>The comparison of seeds accepts two halves of one program's seeds and rejects a shifted and a wider one.</summary>
    [Fact(Timeout = 120000)]
    public async Task SeedComparison_TellsProgramsApart()
    {
        await Task.Yield();
        var random = new Random(4);
        double[][] Draw(int seeds, double shift, double scale) => Enumerable.Range(0, 5)
            .Select(_ => Enumerable.Range(0, seeds).Select(_ => shift + scale * Math.Tan(3.0 * (random.NextDouble() - 0.5))).ToArray()).ToArray();
        AssertSameDistributions(Draw(Seeds, 0.0, 1.0), Draw(40, 0.0, 1.0), "same");
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertSameDistributions(Draw(Seeds, 3.0, 1.0), Draw(40, 0.0, 1.0), "shifted"));
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertSameDistributions(Draw(Seeds, 0.0, 6.0), Draw(40, 0.0, 1.0), "wider"));
    }

    internal static (Matrix<double> Train, Matrix<double> Query) Data()
    {
        int columns = Child(Fixture.Value, "columns").Value<int>();
        Matrix<double> Read(string name)
        {
            double[] values = Values(Fixture.Value, name);
            return AnomalyTensorOps.FromDoubles<double>(values, values.Length / columns, columns).ToMatrix();
        }

        return (Read("train"), Read("query"));
    }

    internal static double[] Values(JToken source, object name) => Child(source, name).ToObject<double[]>() ?? Array.Empty<double>();

    internal static JToken Child(JToken source, object key)
        => source[key] ?? throw new InvalidDataException($"The reference file has no entry {key}.");

    /// <summary>Compares absolutely up to 1 and relatively beyond.</summary>
    internal static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], tolerance * Math.Max(1.0, Math.Abs(expected[i])));
    }
}
