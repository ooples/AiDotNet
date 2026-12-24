using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.Models.Options;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Clustering.Options;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// The tabular anomaly detectors against scikit-learn 1.10.0, PyOD 3.6.10, SciPy and numpy
/// (scripts/reference-fixtures/anomaly_detectors.py). Every case fits the detector and compares the threshold, the
/// number of training rows flagged, and the scores and labels of new rows.
/// </summary>
public class AnomalyDetectorLibraryReferenceTests
{
    private const double Contamination = 0.1;

    private static readonly Lazy<JsonElement> Fixture = new(Load);

    public static IEnumerable<object[]> Cases()
        => Fixture.Value.GetProperty("cases").EnumerateArray().Select((c, i) => new object[]
        {
            i, $"{Text(c, "detector")} {Text(c, "data")} k={c.GetProperty("k").GetInt32()} {Text(c, "option")} {Text(c, "metric")}",
        });

    /// <summary>
    /// The cases whose answer survives rounding the input to single precision. Two kinds do not: a 40 x 40 covariance
    /// from 30 rows, and a histogram of a constant column, whose value sits exactly on a bin edge.
    /// </summary>
    public static IEnumerable<object[]> FloatCases() => Cases().Where(row =>
    {
        var c = Fixture.Value.GetProperty("cases")[(int)row[0]];
        string detector = Text(c, "detector");
        string data = Text(c, "data");
        return !(detector == "GMMDetector" && data == "wide") && !(detector == "HBOSDetector" && data == "constant");
    });

    public static IEnumerable<object[]> Forests()
        => Enumerable.Range(0, Fixture.Value.GetProperty("forests").GetArrayLength()).Select(i => new object[] { i });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Double_MatchesTheLibrary(int index, string name)
    {
        await Task.Yield();
        var c = Fixture.Value.GetProperty("cases")[index];
        var detector = Fit<double>(c, name);

        // One full 40 x 40 covariance is estimated from 30 rows, so only regCovar = 1e-6 holds it up: its condition
        // number is about 1e8 and the scores carry that many units of rounding. The three-component mixtures stop
        // when the likelihood gains less than 1e-12, which leaves about its square root in the parameters.
        bool nearSingular = Text(c, "detector") == "GMMDetector" && Text(c, "data") == "wide"
            && Text(c, "option") is "full" or "tied";
        bool iterative = Text(c, "detector") == "GMMDetector" && c.GetProperty("k").GetInt32() > 1;
        double tolerance = nearSingular ? 1e-7 : iterative ? 1e-5 : 1e-9;

        // Angle variances can be far below 1, so they are compared relative to their size
        bool relative = Text(c, "detector").EndsWith("ABODDetector", StringComparison.Ordinal);
        void Compare(double wanted, double actual, string what)
        {
            if (relative && wanted != 0.0) AssertClose(1.0, actual / wanted, tolerance, what);
            else AssertClose(wanted, actual, tolerance, what);
        }

        var (_, query) = Data<double>(Text(c, "data"));
        Compare(c.GetProperty("threshold").GetDouble(), detector.Threshold, $"{name} threshold");
        var training = detector.TrainingLabels ?? throw new InvalidOperationException("No training labels.");
        // The wide PCA projection puts every training row on the same sphere. At the cutoff, even a
        // correctly rounded eigensolver can choose different rows. Keep every score comparison below.
        bool tiedPca = Text(c, "detector") == "PCADetector" && Text(c, "data") == "wide"
            && Text(c, "option") is "paper" or "paper-raw";
        if (tiedPca)
        {
            double cutoff = c.GetProperty("threshold").GetDouble();
            var reference = Numbers(c.GetProperty("trainScores"));
            var actual = detector.TrainingScores ?? throw new InvalidOperationException("No training scores.");
            Assert.Equal(reference.Length, training.Length);
            for (int i = 0; i < reference.Length; i++)
            {
                Assert.Equal(actual[i] > detector.Threshold ? -1.0 : 1.0, training[i]);
                if (Math.Abs(reference[i] - cutoff) > tolerance)
                    Assert.Equal(reference[i] > cutoff ? -1.0 : 1.0, training[i]);
            }
        }
        else
        {
            Assert.Equal(c.GetProperty("trainFlagged").GetInt32(), training.ToArray().Count(v => v == -1.0));
        }

        if (c.TryGetProperty("trainScores", out var stored))
        {
            var wanted = Numbers(stored);
            var trainingScores = detector.TrainingScores ?? throw new InvalidOperationException("No training scores.");
            for (int i = 0; i < wanted.Length; i++) Compare(wanted[i], trainingScores[i], $"{name} training score {i}");
        }

        var expected = Numbers(c.GetProperty("queryScores"));
        var scores = detector.ScoreAnomalies(query);
        for (int i = 0; i < expected.Length; i++)
        {
            Compare(expected[i], scores[i], $"{name} score {i}");
        }

        Assert.Equal(c.GetProperty("queryLabels").EnumerateArray().Select(v => v.GetDouble()),
            detector.Predict(query).ToArray().Take(expected.Length));
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(FloatCases))]
    public async Task Float_MatchesTheLibraryToSinglePrecision(int index, string name)
    {
        await Task.Yield();
        var c = Fixture.Value.GetProperty("cases")[index];
        var detector = Fit<float>(c, name);
        var (_, query) = Data<float>(Text(c, "data"));
        var expected = Numbers(c.GetProperty("queryScores"));
        var scores = detector.ScoreAnomalies(query);
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] > float.MaxValue)
            {
                Assert.Equal(float.MaxValue, scores[i]);
                continue;
            }

            if (expected[i] < -float.MaxValue)
            {
                Assert.Equal(-float.MaxValue, scores[i]);
                continue;
            }

            AssertClose(expected[i], scores[i], 2e-4, $"{name} score {i}");
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Forests))]
    public async Task IsolationForest_ScoresHaveScikitLearnsSeedDistribution(int index)
    {
        await Task.Yield();
        const int seeds = 20;
        var f = Fixture.Value.GetProperty("forests")[index];
        var (train, query) = Data<double>(Text(f, "data"));
        double[] mean = Numbers(f.GetProperty("mean"));
        double[] sd = Numbers(f.GetProperty("sd"));
        int referenceSeeds = f.GetProperty("seeds").GetInt32();
        var fraction = f.GetProperty("fraction");

        var runs = Enumerable.Range(0, seeds).Select(seed =>
        {
            var forest = new IsolationForest<double>(maxSamples: f.GetProperty("maxSamples").GetInt32(), randomSeed: seed,
                maxFeatures: f.GetProperty("maxFeatures").GetDouble(), bootstrap: f.GetProperty("bootstrap").GetBoolean(),
                maxSamplesFraction: fraction.ValueKind == JsonValueKind.Null ? null : fraction.GetDouble());
            forest.Fit(train);
            return forest.ScoreAnomalies(train).ToArray().Concat(forest.ScoreAnomalies(query).ToArray()).ToArray();
        }).ToArray();

        // Two-sample z statistic of every row's mean score. Five standard errors is exceeded by chance about once
        // in 1.7 million comparisons, and the thirteen forests make about 1,800.
        double ours = 0.0;
        double reference = 0.0;
        for (int row = 0; row < mean.Length; row++)
        {
            double average = runs.Average(r => r[row]);
            double variance = runs.Sum(r => (r[row] - average) * (r[row] - average)) / (seeds - 1);
            ours += variance;
            reference += sd[row] * sd[row];
            double error = Math.Sqrt(variance / seeds + sd[row] * sd[row] / referenceSeeds);
            Assert.True(Math.Abs(average - mean[row]) <= 5.0 * error + 1e-12,
                $"row {row}: mean score {average:R}, scikit-learn {mean[row]:R}, standard error {error:R}");
        }

        Assert.InRange(Math.Sqrt(ours / reference), 0.7, 1.4);
    }

    [Fact(Timeout = 120000)]
    public async Task IsolationForest_RefitGivesTheSameForest_AndRefusesUnusableInput()
    {
        await Task.Yield();
        var (train, query) = Data<double>("plain");
        var forest = new IsolationForest<double>(numTrees: 25);
        forest.Fit(train);
        var first = forest.ScoreAnomalies(query).ToArray();
        forest.Fit(train);
        Assert.Equal(first, forest.ScoreAnomalies(query).ToArray());
        Assert.Equal(0.5, forest.Threshold);

        Assert.Throws<ArgumentException>(() => forest.Fit(new Matrix<double>(new double[1, 3])));
        Assert.Throws<ArgumentException>(() => forest.Fit(Rows(new double[] { 1, 2 }, new[] { double.PositiveInfinity, 3 })));

        // Identical rows cannot be isolated: every score is exactly 0.5 and nothing is flagged
        var same = new Matrix<double>(new double[40, 3]);
        var constant = new IsolationForest<double>();
        constant.Fit(same);
        Assert.All(constant.ScoreAnomalies(same).ToArray(), s => Assert.Equal(0.5, s));
        Assert.All(constant.Predict(same).ToArray(), label => Assert.Equal(1.0, label));
    }

    /// <summary>
    /// Rounding the coordinates makes many equal distances, where the tree and a scan could disagree on the k-th
    /// neighbour. The expected neighbours are the k smallest (distance, row) pairs.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(3, false)]
    [InlineData(3, true)]
    [InlineData(20, false)]
    public async Task NeighborSearch_ReturnsTheExactNeighboursIncludingTies(int d, bool manhattan)
    {
        await Task.Yield();
        const int n = 700;
        const int k = 9;
        var rng = new Random(5);
        var x = Enumerable.Range(0, n * d).Select(_ => (double)rng.Next(0, 6)).ToArray();
        var distances = NeighborSearch.Find(x, n, x, n, d, k, true, out var rows,
            manhattan ? DistanceMetricType.Manhattan : DistanceMetricType.Euclidean);
        for (int i = 0; i < n; i++)
        {
            var expected = Enumerable.Range(0, n).Where(j => j != i)
                .Select(j => (Distance: Enumerable.Range(0, d).Sum(c =>
                {
                    double difference = Math.Abs(x[i * d + c] - x[j * d + c]);
                    return manhattan ? difference : difference * difference;
                }), Row: j))
                .OrderBy(p => p.Distance).ThenBy(p => p.Row).Take(k).ToArray();
            for (int j = 0; j < k; j++)
            {
                Assert.Equal(expected[j].Row, rows[i * k + j]);
                Assert.Equal(expected[j].Distance, distances[i * k + j]);
            }
        }
    }

    /// <summary>
    /// Published two-sided critical values of r10 (Rorabacher 1991) at 90, 95 and 99% confidence.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(3, 0.941, 0.970, 0.994)]
    [InlineData(5, 0.642, 0.710, 0.821)]
    [InlineData(10, 0.412, 0.466, 0.568)]
    [InlineData(20, 0.300, 0.342, 0.425)]
    [InlineData(30, 0.260, 0.298, 0.372)]
    public async Task Dixon_CriticalValuesMatchPublishedTables(int n, double at90, double at95, double at99)
    {
        await Task.Yield();
        // The tables come from interpolation or simulation and are good to about 0.003
        Assert.Equal(at90, new DixonQTestDetector<double>(alpha: 0.10).GetQCritical(n), 0.003);
        Assert.Equal(at95, new DixonQTestDetector<double>(alpha: 0.05).GetQCritical(n), 0.003);
        Assert.Equal(at99, new DixonQTestDetector<double>(alpha: 0.01).GetQCritical(n), 0.003);
    }

    [Fact(Timeout = 120000)]
    public async Task StatisticalDetectors_LabelByTheirOwnThreshold()
    {
        await Task.Yield();
        // 0 to 19 holds no outlier; replacing the last value by 60 makes exactly one
        var clean = Rows(Enumerable.Range(0, 20).Select(i => (double)i).ToArray());
        var spiked = Rows(Enumerable.Range(0, 20).Select(i => i == 19 ? 60.0 : i).ToArray());
        AnomalyDetectorBase<double>[] detectors =
        {
            new ZScoreDetector<double>(), new MADDetector<double>(), new IQRDetector<double>(),
            new GrubbsTestDetector<double>(), new DixonQTestDetector<double>(), new ChiSquareDetector<double>(),
            new GESDDetector<double>(maxOutliers: 5),
        };
        foreach (var detector in detectors)
        {
            detector.Fit(clean);
            Assert.All(detector.Predict(clean).ToArray(), label => Assert.Equal(1.0, label));
            detector.Fit(spiked);
            var labels = detector.Predict(spiked).ToArray();
            Assert.Equal(-1.0, labels[19]);
            Assert.All(labels.Take(19), label => Assert.Equal(1.0, label));
        }

        // The option moves the label, and an explicit contamination still flags that share of the rows
        var strict = new ZScoreDetector<double>(zThreshold: 4.3);
        strict.Fit(spiked);
        Assert.All(strict.Predict(spiked).ToArray(), label => Assert.Equal(1.0, label));
        var strictGrubbs = new GrubbsTestDetector<double>(alpha: 1e-9);
        strictGrubbs.Fit(spiked);
        Assert.All(strictGrubbs.Predict(spiked).ToArray(), label => Assert.Equal(1.0, label));
        var share = new ZScoreDetector<double>(contamination: 0.2);
        share.Fit(clean);
        Assert.Equal(4, share.Predict(clean).ToArray().Count(label => label == -1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HampelDetector<double>(windowSize: 8));
    }

    [Fact(Timeout = 120000)]
    public async Task ConstantTrainingColumn_FlagsAQueryOffTheConstant()
    {
        await Task.Yield();
        var train = Rows(Enumerable.Range(0, 30).Select(i => (double)(i % 7)).ToArray(), Enumerable.Repeat(0.1, 30).ToArray());
        var query = Rows(new[] { 3.0, 3.0 }, new[] { 0.1, 5.0 });
        foreach (AnomalyDetectorBase<double> detector in new AnomalyDetectorBase<double>[]
        {
            new ZScoreDetector<double>(), new MADDetector<double>(), new GrubbsTestDetector<double>(),
            new GESDDetector<double>(), new IQRDetector<double>(), new PercentileDetector<double>(),
        })
        {
            detector.Fit(train);
            Assert.Equal(new[] { 1.0, -1.0 }, detector.Predict(query).ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MissingValues_AreRefusedByDetectorsThatCannotUseThem()
    {
        await Task.Yield();
        var (missing, _) = Data<double>("missing");
        Assert.Throws<ArgumentException>(() => new LocalOutlierFactor<double>().Fit(missing));
        Assert.Throws<ArgumentException>(() => new KNNDetector<double>().Fit(missing));
        Assert.Throws<ArgumentException>(() => new GMMDetector<double>().Fit(missing));
        Assert.Throws<ArgumentException>(() => new HBOSDetector<double>().Fit(missing));
        Assert.Throws<ArgumentException>(() => new GESDDetector<double>().Fit(missing));
    }

    [Fact(Timeout = 120000)]
    public async Task MadAndGesd_ReportWhatTheyFitted()
    {
        await Task.Yield();
        var data = Rows(new[] { 1.0, 2, 3, 4, 10 }, new[] { 5.0, 5, 6, 9, 5 });
        var mad = new MADDetector<double>();
        mad.Fit(data);
        Assert.Equal(new[] { 3.0, 5.0 }, (mad.Medians ?? throw new InvalidOperationException()).ToArray());
        // |x - 3| = 2, 1, 0, 1, 7 and |x - 5| = 0, 0, 1, 4, 0: the MADs carry no scale factor
        Assert.Equal(new[] { 1.0, 0.0 }, (mad.MADs ?? throw new InvalidOperationException()).ToArray());

        // An automatic maximum is a tenth of the rows, at least 1
        foreach (var (rows, limit) in new[] { (30, 3), (20, 2), (5, 1) })
        {
            var x = Rows(Enumerable.Range(0, rows).Select(i => i < 3 ? 1000.0 * (i + 1) : i % 4).ToArray());
            var automatic = new GESDDetector<double>(maxOutliers: null);
            Assert.Null(automatic.MaxOutliersCount);
            Assert.Equal(0.0, automatic.CriticalValue);
            automatic.Fit(x);
            var given = new GESDDetector<double>(maxOutliers: limit);
            given.Fit(x);
            Assert.Equal(given.ScoreAnomalies(x).ToArray(), automatic.ScoreAnomalies(x).ToArray());
            Assert.Equal(given.CriticalValue, automatic.CriticalValue);
        }

        // Grubbs' published two-sided 5% critical value for 10 observations
        var ten = new GESDDetector<double>(maxOutliers: null);
        ten.Fit(Rows(Enumerable.Range(0, 10).Select(i => (double)i).ToArray()));
        Assert.Equal(2.290, ten.CriticalValue, 0.001);
        Assert.Throws<ArgumentOutOfRangeException>(() => new GESDDetector<double>(maxOutliers: 0));
    }

    /// <summary>
    /// Three equal rows at 0 and k = 2 or 3, computed from the definitions of Jin et al. (2006) and Kriegel et al.
    /// (2009) with every row left out of its own neighbourhood and its duplicates kept. INFLO's density of a row
    /// with k duplicates is 1 / 1e-10; it used to overflow to infinity and leave no usable threshold.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task InfloAndLoop_ScoreDuplicatedRowsByTheirDefinition()
    {
        await Task.Yield();
        var data = Rows(new[] { 0.0, 0, 0, 1, 2, 4, 10 });
        var cases = new (AnomalyDetectorBase<double> Detector, double[] Expected)[]
        {
            (new INFLODetector<double>(k: 2), new[] { 0.5000000000375, 0.5000000000375, 0.5000000000375,
                6000000000.166666, 10000000000.48611, 1.625, 3.333333333333333 }),
            (new INFLODetector<double>(k: 3), new[] { 0.75, 0.75, 0.75, 0.6435185185185185, 1.4537037037037035,
                3.074074074074074, 5.25 }),
            (new LoOPDetector<double>(k: 3), new[] { 0, 0, 0, 0.13288878725290998, 0.253035326370607,
                0.32233618646489415, 0.5055745330749846 }),
        };
        foreach (var (detector, expected) in cases)
        {
            detector.Fit(data);
            var scores = detector.ScoreAnomalies(data);
            for (int i = 0; i < expected.Length; i++)
            {
                AssertClose(expected[i], scores[i], 1e-9, $"{detector.GetType().Name} row {i}");
            }

            Assert.False(double.IsNaN(detector.Threshold) || double.IsInfinity(detector.Threshold));
        }
    }

    /// <summary>
    /// A point whose neighbours are all duplicates has an infinite PLOF, so its outlier probability is 1. PyNomaly
    /// 0.4.0 replaces the zero by 1e-8 and gives it 0.80, but that also pushes the outlier at 30 to 0.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Loop_FlagsAPointNextToDuplicatesAndKeepsTheOtherScores()
    {
        await Task.Yield();
        var spread = new[] { 10.0, 11, 12, 13, 14, 15, 16, 17, 30 };
        var data = Rows(new[] { 0.0, 0, 0, 0, 0, 0 }.Concat(spread).Concat(new[] { 0.5 }).ToArray());
        var detector = new LoOPDetector<double>(k: 3);
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data).ToArray();
        Assert.Equal(1.0, scores[15]);
        Assert.All(scores.Take(6), score => Assert.Equal(0.0, score));

        // The duplicates have PLOF 0 and count in the expectation; the infinite one does not
        var without = new LoOPDetector<double>(k: 3);
        without.Fit(Rows(new[] { 0.0, 0, 0, 0, 0, 0 }.Concat(spread).ToArray()));
        Assert.Equal(without.ScoreAnomalies(data).ToArray().Skip(6).Take(9), scores.Skip(6).Take(9));
        Assert.True(scores[14] > 0.3, $"The outlier at 30 scores {scores[14]}.");
    }

    /// <summary>
    /// An exactly redundant column leaves the fitted envelope unchanged. A constant column is redundant
    /// when estimating the center, but at a fixed origin only the zero constant is redundant.
    /// On the contaminated sample below scikit-learn 1.10.0 uses a random subset and flags 10 of
    /// the 30 planted rows with the nonzero constant column and all 30 without it.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task EllipticEnvelope_RedundantColumnsChangeNothing(bool assumeCentered)
    {
        await Task.Yield();
        var rng = new Random(3);
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - rng.NextDouble())) * Math.Cos(2.0 * Math.PI * rng.NextDouble());
        var a = Enumerable.Range(0, 100).Select(i => i < 70 ? Normal() : 8 + 0.3 * Normal()).ToArray();
        var b = Enumerable.Range(0, 100).Select(i => i < 70 ? Normal() : 8 + 0.3 * Normal()).ToArray();
        var sum = a.Select((v, i) => 2 * v - b[i]).ToArray();
        var constant = Enumerable.Repeat(assumeCentered ? 0.0 : 0.1, 100).ToArray();
        var plain = new EllipticEnvelopeDetector<double>(contamination: 0.3, assumeCentered: assumeCentered);
        plain.Fit(Rows(a, b));
        var expected = plain.ScoreAnomalies(Rows(a, b)).ToArray();
        foreach (var data in new[] { Rows(a, b, constant), Rows(a, constant, b, constant), Rows(a, sum, b) })
        {
            var detector = new EllipticEnvelopeDetector<double>(contamination: 0.3, assumeCentered: assumeCentered);
            detector.Fit(data);
            var scores = detector.ScoreAnomalies(data).ToArray();
            for (int i = 0; i < 100; i++) AssertClose(expected[i], scores[i], 1e-8, $"row {i}");
            AssertClose(plain.Threshold, detector.Threshold, 1e-8, "threshold");
            Assert.Equal(30, detector.Predict(data).ToArray().Skip(70).Count(label => label == -1.0));
        }

        if (assumeCentered)
        {
            // A nonzero constant adds a moment about zero. Support selection must still
            // isolate the uncontaminated cluster in the two varying coordinates.
            var offset = Rows(a, b, Enumerable.Repeat(0.1, 100).ToArray());
            var detector = new EllipticEnvelopeDetector<double>(contamination: 0.3, assumeCentered: true);
            detector.Fit(offset);
            Assert.Equal(30, detector.Predict(offset).ToArray().Skip(70).Count(label => label == -1.0));
        }

        Assert.Throws<ArgumentException>(() => plain.Fit(Rows(constant, constant)));
    }

    public static IEnumerable<object[]> NeighbourDetectors()
        => Configured().Where(d => d.Value() is COFDetector<double> or INFLODetector<double> or LoOPDetector<double>
            or SOSDetector<double> or LOCIDetector<double> or ABODDetector<double> or FastABODDetector<double>
            or KMeansDetector<double> or CBLOFDetector<double> or LDCOFDetector<double> or DBSCANDetector<double>
            or HDBSCANDetector<double>)
            .Select(d => new object[] { d.Key });

    /// <summary>
    /// A row's score depends on its values alone: not on the other rows it is scored with, and not on what the caller
    /// does to the training matrix afterwards.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(NeighbourDetectors))]
    public async Task NeighbourDetectors_ScoreEachRowOnItsOwn_AndRefuseUnusableInput(string name)
    {
        await Task.Yield();
        var (train, query) = Data<double>("plain");
        var detector = Configured()[name]();
        detector.Fit(train);
        var together = detector.ScoreAnomalies(query).ToArray();
        for (int i = 0; i < train.Rows; i++) train[i, 0] = 1000.0;
        for (int i = 0; i < query.Rows; i++)
        {
            var row = Rows(Enumerable.Range(0, query.Columns).Select(j => new[] { query[i, j] }).ToArray());
            Assert.Equal(together[i], detector.ScoreAnomalies(row)[0]);
        }

        Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(new Matrix<double>(new double[2, 5])));
        Assert.Throws<ArgumentException>(() => detector.Fit(Data<double>("missing").Train));
        var single = new Matrix<double>(new double[1, 3]);
        if (detector is LDCOFDetector<double> or DBSCANDetector<double> or HDBSCANDetector<double>)
        {
            // One row is a cluster or noise, so these accept it
            detector.Fit(single);
            Assert.InRange(detector.ScoreAnomalies(single)[0], 0.0, 2.0);
        }
        else
        {
            Assert.Throws<ArgumentException>(() => detector.Fit(single));
        }
    }

    /// <summary>
    /// The densest place there is must not look like the emptiest: a row on a pile of duplicates forms no angle, and
    /// its variance used to count as 0, the most anomalous value. A row away from the pile is the outlier.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DuplicatedRows_AreNotOutliers()
    {
        await Task.Yield();
        var data = Rows(Enumerable.Range(0, 30).Select(i => i < 20 ? 0.0 : i == 29 ? 40.0 : i * 0.1).ToArray(),
            Enumerable.Range(0, 30).Select(i => i < 20 ? 0.0 : i == 29 ? 40.0 : (i * 7 % 5) * 0.2).ToArray());
        foreach (AnomalyDetectorBase<double> detector in new AnomalyDetectorBase<double>[]
        {
            new FastABODDetector<double>(), new COFDetector<double>(5), new SOSDetector<double>(), new LOCIDetector<double>(),
        })
        {
            detector.Fit(data);
            var scores = detector.ScoreAnomalies(data).ToArray();
            Assert.All(scores, score => Assert.False(double.IsNaN(score) || double.IsInfinity(score)));
            Assert.True(scores[29] > scores[0], $"{detector.GetType().Name}: {scores[29]} and {scores[0]}");
            Assert.Equal(1.0, detector.Predict(data)[0]);
        }

        // Five neighbours that are all duplicates: no chain among them, so a row beside them is infinitely less connected
        var beside = new COFDetector<double>(5);
        beside.Fit(data);
        Assert.Equal(double.MaxValue, beside.ScoreAnomalies(Rows(new[] { 0.01 }, new[] { 0.0 }))[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task NeighbourDetectors_RefuseOptionsOutOfRange()
    {
        await Task.Yield();
        var unknown = (DistanceMetricType)99;
        Assert.Throws<ArgumentOutOfRangeException>(() => new COFDetector<double>(metric: unknown));
        Assert.Throws<ArgumentOutOfRangeException>(() => new INFLODetector<double>(metric: unknown));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LoOPDetector<double>(metric: unknown));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SOSDetector<double>(metric: unknown));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SOSDetector<double>(tolerance: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SOSDetector<double>(perplexity: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LOCIDetector<double>(deviations: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LOCIDetector<double>(minNeighbors: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FastABODDetector<double>(k: 1));
    }

    [Fact(Timeout = 120000)]
    public async Task DecompositionDetectors_RefuseWhatTheyCannotUse()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new PCADetector<double>(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new PCADetector<double>(2, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new KernelPCADetector<double>(kernel: KernelType.Laplacian));
        Assert.Throws<ArgumentOutOfRangeException>(() => new KernelPCADetector<double>(kernel: KernelType.Precomputed));
        Assert.Throws<ArgumentOutOfRangeException>(() => new KernelPCADetector<double>(gamma: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new KernelPCADetector<double>(degree: 0));
        foreach (double share in new[] { 0.0, 1.1, double.NaN })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new KernelPCADetector<double>(explainedVariance: share));
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => new RobustPCADetector<double>(lambda: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new RobustPCADetector<double>(tolerance: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BayesianDetector<double>(priorStrength: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BayesianDetector<double>(alpha: 1));

        var (x, _) = Data<double>("plain");
        var missing = x.Clone();
        missing[3, 1] = double.NaN;
        Assert.Throws<ArgumentException>(() => new PCADetector<double>(4).Fit(x));
        Assert.Throws<ArgumentException>(() => new BayesianDetector<double>(priorDegreesOfFreedom: 4).Fit(x));
        Assert.Throws<ArgumentException>(() => new BayesianDetector<double>(priorMean: new Vector<double>(new[] { 1.0, 2.0 })).Fit(x));
        foreach (var values in new[] { new double[,] { { 1, 2, 0 }, { 2, 1, 0 }, { 0, 0, 1 } }, new double[,] { { 1, 0.5, 0 }, { 0, 1, 0 }, { 0, 0, 1 } } })
        {
            Assert.Throws<ArgumentException>(() => new BayesianDetector<double>(priorCovariance: new Matrix<double>(values)).Fit(x));
        }

        foreach (var detector in new AnomalyDetectorBase<double>[]
        {
            new PCADetector<double>(), new KernelPCADetector<double>(), new RobustPCADetector<double>(), new BayesianDetector<double>(),
        })
        {
            Assert.Throws<ArgumentException>(() => detector.Fit(missing));
            detector.Fit(x);
            Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(missing));
            Assert.Throws<ArgumentException>(() => detector.ScoreAnomalies(Rows(new double[] { 1, 2 })));
        }
    }

    /// <summary>One row, or rows that are all equal: a score where the method defines one, else an error that says why.</summary>
    [Fact(Timeout = 120000)]
    public async Task DecompositionDetectors_OneRowAndEqualRows()
    {
        await Task.Yield();
        var one = Rows(new[] { 1.0 }, new[] { 2.0 });
        var equal = Rows(new[] { 1.0, 1, 1 }, new[] { 2.0, 2, 2 });
        foreach (var x in new[] { one, equal })
        {
            Assert.Throws<ArgumentException>(() => new PCADetector<double>().Fit(x));
            Assert.Contains("priorCovariance", Assert.Throws<InvalidOperationException>(() => new BayesianDetector<double>().Fit(x)).Message);
            foreach (var detector in new AnomalyDetectorBase<double>[]
            {
                new KernelPCADetector<double>(), new RobustPCADetector<double>(),
                new BayesianDetector<double>(priorCovariance: new Matrix<double>(new double[,] { { 1, 0 }, { 0, 1 } })),
            })
            {
                detector.Fit(x);
                var scores = detector.ScoreAnomalies(Rows(new[] { 1.0, 9 }, new[] { 2.0, -9 }));
                Assert.True(scores[1] > scores[0], $"{detector.GetType().Name}: {scores[0]} and {scores[1]}");
            }
        }
    }

    /// <summary>A strong prior decides which row is the anomaly, which the data alone would answer the other way round.</summary>
    [Fact(Timeout = 120000)]
    public async Task Bayesian_PriorChangesRankingAndLabels()
    {
        await Task.Yield();
        var (x, _) = Data<double>("plain");
        var rows = Rows(new[] { 0.0, 6 }, new[] { 0.0, 6 }, new[] { 0.0, 6 });
        var data = new BayesianDetector<double>();
        var prior = new BayesianDetector<double>(1e4, 1e4, new Vector<double>(new[] { 6.0, 6, 6 }),
            new Matrix<double>(new double[,] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }));
        data.Fit(x);
        prior.Fit(x);
        Assert.Equal(new[] { 1.0, -1.0 }, data.Predict(rows).ToArray());
        Assert.Equal(new[] { -1.0, 1.0 }, prior.Predict(rows).ToArray());
    }

    /// <summary>More of the variance needs more axes, and all of it leaves the training rows nothing but rounding.</summary>
    [Fact(Timeout = 120000)]
    public async Task KernelPca_ExplainedVarianceSetsTheNumberOfAxes()
    {
        await Task.Yield();
        var (x, query) = Data<double>("plain");
        double[] Scores(KernelPCADetector<double> detector, Matrix<double> rows)
        {
            detector.Fit(x);
            return detector.ScoreAnomalies(rows).ToArray();
        }

        double[] sums = new[] { 0.5, 0.8, 0.95, 1.0 }.Select(v => Scores(new KernelPCADetector<double>(explainedVariance: v), x).Sum()).ToArray();
        Assert.True(sums[0] > sums[1] && sums[1] > sums[2] && sums[2] > sums[3], string.Join(", ", sums));
        Assert.All(Scores(new KernelPCADetector<double>(explainedVariance: 1), x), v => Assert.InRange(v, -1e-8, 1e-8));
        Assert.Equal(Scores(new KernelPCADetector<double>(x.Rows), query), Scores(new KernelPCADetector<double>(explainedVariance: 1), query));

        // The share in effect: the one asked for, or what the given number of axes turned out to explain
        Assert.Equal(0.95, new KernelPCADetector<double>().ExplainedVariance);
        Assert.Equal(0.8, new KernelPCADetector<double>(explainedVariance: 0.8).ExplainedVariance);
        var two = new KernelPCADetector<double>(2);
        Assert.True(double.IsNaN(two.ExplainedVariance));
        Scores(two, query);
        var (values, _) = AnomalyTensorOps.SymmetricEigenDescending(CenteredKernel(x));
        double[] variances = values.ToArray();
        Assert.Equal((variances[0] + variances[1]) / variances.Sum(), two.ExplainedVariance, 1e-12);

        // The default takes the fewest axes that reach 95%
        double running = 0;
        int needed = variances.TakeWhile(v => (running += v) < 0.95 * variances.Sum()).Count() + 1;
        Assert.Equal(Scores(new KernelPCADetector<double>(needed), query), Scores(new KernelPCADetector<double>(), query));

        string message = Assert.Throws<ArgumentException>(() => new KernelPCADetector<double>(2, explainedVariance: 0.95)).Message;
        Assert.Contains("nComponents", message);
        Assert.Contains("explainedVariance", message);
    }

    // The RBF kernel with gamma = 1 / columns, centred in its feature space
    private static Tensor<double> CenteredKernel(Matrix<double> x)
    {
        int n = x.Rows;
        var kernel = new double[n * n];
        for (int i = 0; i < n * n; i++)
        {
            double squared = Enumerable.Range(0, x.Columns).Sum(j => Math.Pow(x[i / n, j] - x[i % n, j], 2));
            kernel[i] = Math.Exp(-squared / x.Columns);
        }

        var means = Enumerable.Range(0, n).Select(i => kernel.Skip(i * n).Take(n).Average()).ToArray();
        var centered = kernel.Select((k, i) => k - means[i / n] - means[i % n] + means.Average()).ToArray();
        return Tensor<double>.FromVector(Vector<double>.Wrap(centered), new[] { n, n });
    }

    [Fact(Timeout = 120000)]
    public async Task ClusterDetectors_RefuseOptionsOutOfRange()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new KMeansDetector<double>(nInit: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CBLOFDetector<double>(nInit: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CBLOFDetector<double>(beta: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CBLOFDetector<double>(alpha: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LDCOFDetector<double>(new LDCOFDetectorOptions { NInit = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DBSCANDetector<double>(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HDBSCANDetector<double>(alpha: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HDBSCANDetector<double>(metric: (DistanceMetricType)99));
    }

    /// <summary>
    /// More clusters than distinct rows leaves clusters empty; more starts never end in a worse clustering.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task KMeans_HandlesFewDistinctRows_AndKeepsTheBestStart()
    {
        await Task.Yield();
        var few = Rows(Enumerable.Range(0, 20).Select(i => (double)(i % 3)).ToArray());
        foreach (AnomalyDetectorBase<double> detector in new AnomalyDetectorBase<double>[]
        {
            new KMeansDetector<double>(8), new CBLOFDetector<double>(8), new LDCOFDetector<double>(),
        })
        {
            detector.Fit(few);
            Assert.All(detector.ScoreAnomalies(few).ToArray(), score => Assert.Equal(0.0, score, 12));
        }

        var (train, _) = Data<double>("plain");
        double Inertia(int seed, int starts)
        {
            var detector = new KMeansDetector<double>(3, randomSeed: seed, nInit: starts);
            detector.Fit(train);
            return detector.ScoreAnomalies(train).ToArray().Sum(d => d * d);
        }

        for (int seed = 0; seed < 5; seed++) Assert.True(Inertia(seed, 20) <= Inertia(seed, 1) + 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task Dbscan_EstimatesEpsilon_AndAShareOfTheRowsReplacesItsNoiseRule()
    {
        await Task.Yield();
        var (train, _) = Data<double>("plain");
        var detector = new DBSCANDetector<double>();
        detector.Fit(train);
        Assert.Equal(6, detector.MinPts);
        var sixth = Enumerable.Range(0, train.Rows).Select(i => Enumerable.Range(0, train.Rows)
            .Select(j => Math.Sqrt(Enumerable.Range(0, 3).Sum(c => Math.Pow(train[i, c] - train[j, c], 2))))
            .OrderBy(d => d).ElementAt(6)).OrderBy(d => d).ToArray();
        Assert.Equal(sixth[108], detector.Epsilon, 12);
        Assert.Equal(1.0, detector.Threshold);

        var share = new DBSCANDetector<double>(contamination: 0.05);
        share.Fit(train);
        Assert.Equal(6, (share.TrainingLabels ?? throw new InvalidOperationException()).ToArray().Count(l => l == -1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DBSCANDetector<double>().Fit(Rows(new double[] { 1, 2 })));
    }

    [Fact(Timeout = 120000)]
    public async Task Lscp_FitsFewerRowsThanItsLargestNeighbourhood()
    {
        await Task.Yield();
        var data = Rows(Enumerable.Range(0, 15).Select(i => i == 14 ? 50.0 : i % 5 + 0.1 * i).ToArray(),
            Enumerable.Range(0, 15).Select(i => (double)(i % 4)).ToArray());
        var detector = new LSCPDetector<double>();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data).ToArray();
        Assert.All(scores, score => Assert.False(double.IsNaN(score) || double.IsInfinity(score)));
        Assert.Equal(14, Array.IndexOf(scores, scores.Max()));
    }

    public static IEnumerable<object[]> ConfiguredDetectors() => Configured().Keys.Select(name => new object[] { name });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(ConfiguredDetectors))]
    public async Task SaveLoadAndClone_ScoreAndLabelIdentically(string name)
    {
        await Task.Yield();
        var (train, query) = Data<double>("plain");
        var create = Configured()[name];
        var detector = create();
        detector.Fit(train);
        var scores = detector.ScoreAnomalies(query).ToArray();
        var labels = detector.Predict(query).ToArray();
        var trainingScores = (detector.TrainingScores ?? throw new InvalidOperationException()).ToArray();

        var restored = create();
        restored.Deserialize(detector.Serialize());
        foreach (var copy in new[] { restored, (AnomalyDetectorBase<double>)detector.DeepCopy() })
        {
            Assert.Equal(scores, copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(labels, copy.Predict(query).ToArray());
            Assert.Equal(detector.Threshold, copy.Threshold);
        }

        Assert.Equal(trainingScores, (((AnomalyDetectorBase<double>)detector.DeepCopy()).TrainingScores
            ?? throw new InvalidOperationException()).ToArray());
        // A saved file may leave out the scores of the training rows; the loaded detector then says so
        var error = Record.Exception(() => restored.TrainingScores);
        if (error is null)
        {
            Assert.Equal(trainingScores, (restored.TrainingScores ?? throw new InvalidOperationException()).ToArray());
        }
        else
        {
            Assert.Contains("IncludeTrainingData", Assert.IsType<InvalidOperationException>(error).Message);
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(ConfiguredDetectors))]
    public async Task Facade_BuildPredictSaveLoad_IsIdentical(string name)
    {
        var (train, query) = Data<double>("plain");
        var create = Configured()[name];
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(create())
            .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(train, new Vector<double>(train.Rows)))
            .BuildAsync();
        var labels = result.Predict(query).ToArray();
        Assert.All(labels, label => Assert.True(label == 1.0 || label == -1.0));

        string path = Path.Combine(Path.GetTempPath(), "aidotnet-anomaly-" + Guid.NewGuid().ToString("N") + ".model");
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => create());
                Assert.Equal(labels, loaded.Predict(query).ToArray());
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static Dictionary<string, Func<AnomalyDetectorBase<double>>> Configured() => new()
    {
        ["IsolationForest"] = () => new IsolationForest<double>(numTrees: 30, maxFeatures: 0.7, bootstrap: true, maxSamplesFraction: 0.5),
        ["LocalOutlierFactor"] = () => new LocalOutlierFactor<double>(7, metric: DistanceMetricType.Manhattan),
        ["KNNDetector"] = () => new KNNDetector<double>(4, method: KNNScoreMethod.Median, metric: DistanceMetricType.Mahalanobis),
        ["EllipticEnvelopeDetector"] = () => new EllipticEnvelopeDetector<double>(assumeCentered: true),
        ["GMMDetector"] = () => new GMMDetector<double>(2, covarianceType: CovarianceType.Tied, nInit: 2),
        ["HBOSDetector"] = () => new HBOSDetector<double>(nBins: null, alpha: 0.2, tolerance: 0.3),
        ["COFDetector"] = () => new COFDetector<double>(7, metric: DistanceMetricType.Mahalanobis, greedyPath: false),
        ["INFLODetector"] = () => new INFLODetector<double>(7, metric: DistanceMetricType.Manhattan),
        ["LoOPDetector"] = () => new LoOPDetector<double>(7, 2, metric: DistanceMetricType.Cosine),
        ["SOSDetector"] = () => new SOSDetector<double>(6, metric: DistanceMetricType.Manhattan, tolerance: 1e-3, squaredDistances: false),
        ["LOCIDetector"] = () => new LOCIDetector<double>(0.4, 15, deviations: 2.5, allRadii: false),
        ["ABODDetector"] = () => new ABODDetector<double>(distanceWeighted: true),
        ["FastABODDetector"] = () => new FastABODDetector<double>(8, distanceWeighted: true),
        ["KMeansDetector"] = () => new KMeansDetector<double>(3, 50, nInit: 2),
        ["CBLOFDetector"] = () => new CBLOFDetector<double>(4, 0.8, 3, useWeights: false, nInit: 2, firstBoundary: false),
        ["LDCOFDetector"] = () => new LDCOFDetector<double>(new LDCOFDetectorOptions { NumClusters = 4, Alpha = 0.8, Beta = 3, NInit = 2 }),
        ["DBSCANDetector"] = () => new DBSCANDetector<double>(1.5, 4),
        ["HDBSCANDetector"] = () => new HDBSCANDetector<double>(6, 3, metric: DistanceMetricType.Manhattan, alpha: 1.5),
        ["PCADetector"] = () => new PCADetector<double>(3, 2, standardize: false, projectionDistance: false),
        ["KernelPCADetector"] = () => new KernelPCADetector<double>(null, KernelType.Polynomial, 0.2, degree: 2, coef0: 0.5, explainedVariance: 0.8),
        ["RobustPCADetector"] = () => new RobustPCADetector<double>(0.2, 200, 1e-6, center: true),
        ["BayesianDetector"] = () => PriorDetector<double>(3),
        ["COPODDetector"] = () => new COPODDetector<double>(),
        ["ECODDetector"] = () => new ECODDetector<double>(),
        ["ZScoreDetector"] = () => new ZScoreDetector<double>(2.5),
        ["MADDetector"] = () => new MADDetector<double>(3.0),
        ["IQRDetector"] = () => new IQRDetector<double>(2.0),
        ["GrubbsTestDetector"] = () => new GrubbsTestDetector<double>(0.1),
        ["DixonQTestDetector"] = () => new DixonQTestDetector<double>(0.1),
        ["GESDDetector"] = () => new GESDDetector<double>(5, 0.1),
        ["ChiSquareDetector"] = () => new ChiSquareDetector<double>(0.01),
        ["PercentileDetector"] = () => new PercentileDetector<double>(2, 97),
        ["HampelDetector"] = () => new HampelDetector<double>(9, 2.5),
    };

    private static AnomalyDetectorBase<T> Fit<T>(JsonElement c, string name)
    {
        int k = c.GetProperty("k").GetInt32();
        string option = Text(c, "option");
        var metric = (DistanceMetricType)Enum.Parse(typeof(DistanceMetricType), Text(c, "metric"));
        var (train, _) = Data<T>(Text(c, "data"));
        string kind = Text(c, "detector");
        if (kind == "EllipticEnvelopeDetector")
        {
            // FastMCD's random starts can end in more than one optimum, in scikit-learn too. The reference is its most
            // frequent one, so most of our seeds must reach it; one that does is then compared exactly.
            var fits = Enumerable.Range(0, 9).Select(seed =>
            {
                var envelope = new EllipticEnvelopeDetector<T>(option == "support" ? 0.75 : null, Contamination, seed,
                    option == "centered");
                envelope.Fit(train);
                return envelope;
            }).ToArray();
            double reference = c.GetProperty("threshold").GetDouble();
            int agreeing = fits.Count(e => Math.Abs(Convert.ToDouble(e.Threshold) - reference) <= 1e-3 * reference);
            Assert.True(agreeing >= 5, $"{name}: {agreeing} of 9 seeds reach scikit-learn's estimate.");
            return fits.First(e => Math.Abs(Convert.ToDouble(e.Threshold) - reference) <= 1e-3 * reference);
        }

        AnomalyDetectorBase<T> detector = kind switch
        {
            "LocalOutlierFactor" => new LocalOutlierFactor<T>(k, option == "auto" ? null : Contamination, metric: metric),
            "KNNDetector" => new KNNDetector<T>(k, Contamination,
                method: (KNNScoreMethod)Enum.Parse(typeof(KNNScoreMethod), option, ignoreCase: true), metric: metric),
            "COFDetector" => new COFDetector<T>(k, metric: metric, greedyPath: option == "greedy"),
            "INFLODetector" => new INFLODetector<T>(k, metric: metric),
            "LoOPDetector" => new LoOPDetector<T>(k, double.Parse(option, CultureInfo.InvariantCulture), metric: metric),
            // k holds the perplexity, 0 the defaults
            "SOSDetector" => k == 0
                ? new SOSDetector<T>(metric: metric, squaredDistances: option == "squared")
                : new SOSDetector<T>(k, metric: metric, tolerance: 1e-9, squaredDistances: option == "squared"),
            "LOCIDetector" => option switch
            {
                "default" => new LOCIDetector<T>(),
                "share" => new LOCIDetector<T>(contamination: 0.1),
                "quarter" => new LOCIDetector<T>(0.25, k, deviations: 2),
                "pyod" => new LOCIDetector<T>(contamination: 0.1, allRadii: false),
                "pyod-quarter" => new LOCIDetector<T>(0.25, contamination: 0.1, deviations: 1.5, allRadii: false),
                _ => throw new ArgumentOutOfRangeException(nameof(c), option, "Unknown LOCI case."),
            },
            "ABODDetector" => new ABODDetector<T>(distanceWeighted: option == "weighted"),
            "FastABODDetector" => new FastABODDetector<T>(k, distanceWeighted: option == "weighted"),
            // As many starts as it takes to end in the best clustering
            "KMeansDetector" => new KMeansDetector<T>(k, nInit: 50),
            "CBLOFDetector" => new CBLOFDetector<T>(k, nInit: 50, useWeights: option is "paper" or "pyod-weighted",
                firstBoundary: !option.StartsWith("pyod", StringComparison.Ordinal)),
            "LDCOFDetector" => new LDCOFDetector<T>(new LDCOFDetectorOptions { NumClusters = k, NInit = 50 }),
            "DBSCANDetector" => new DBSCANDetector<T>(double.Parse(option, CultureInfo.InvariantCulture), k),
            // min_samples / alpha, 0 for the default
            "HDBSCANDetector" => new HDBSCANDetector<T>(k, option.StartsWith("0/", StringComparison.Ordinal) ? null : option[0] - '0',
                metric: metric, alpha: double.Parse(option.Substring(2), CultureInfo.InvariantCulture)),
            "PCADetector" => new PCADetector<T>(nSelectedComponents: k > 0 ? k : null, weighted: !option.EndsWith("unweighted", StringComparison.Ordinal),
                standardize: !option.EndsWith("raw", StringComparison.Ordinal),
                projectionDistance: option.StartsWith("paper", StringComparison.Ordinal)),
            "KernelPCADetector" => option == "options"
                ? new KernelPCADetector<T>(k, KernelType.Polynomial, 0.2, degree: 2, coef0: 0.5)
                : new KernelPCADetector<T>(k > 0 ? k : null, (KernelType)Enum.Parse(typeof(KernelType), option)),
            "RobustPCADetector" => new RobustPCADetector<T>(
                option is "default" or "center" ? null : double.Parse(option, CultureInfo.InvariantCulture), 20000, 1e-12,
                center: option == "center"),
            "BayesianDetector" => option switch
            {
                "default" => new BayesianDetector<T>(),
                "share" => new BayesianDetector<T>(contamination: 0.1),
                _ => PriorDetector<T>(train.Columns),
            },
            "COPODDetector" => new COPODDetector<T>(),
            "ECODDetector" => new ECODDetector<T>(),
            "HBOSDetector" => new HBOSDetector<T>(option == "auto" ? null : int.Parse(option)),
            "GMMDetector" => new GMMDetector<T>(k, k > 1 ? 1000 : 100, tolerance: k > 1 ? 1e-12 : 1e-3, nInit: k > 1 ? 10 : 1,
                covarianceType: option switch
                {
                    "full" => CovarianceType.Full,
                    "tied" => CovarianceType.Tied,
                    "diag" => CovarianceType.Diagonal,
                    _ => CovarianceType.Spherical,
                }),
            // PyOD's 0.6745 instead of the 1.4826 it approximates
            "MADDetector" => new MADDetector<T>(scaleFactor: 1.0 / 0.6745),
            "ZScoreDetector" => new ZScoreDetector<T>(),
            "ChiSquareDetector" => new ChiSquareDetector<T>(),
            "GrubbsTestDetector" => new GrubbsTestDetector<T>(),
            _ => throw new InvalidOperationException($"No detector for case {name}."),
        };
        detector.Fit(train);
        return detector;
    }

    // The prior of the fixture's "prior" cases: mean 0.5, covariance I + 0.5, columns + 10.5 degrees of freedom
    private static BayesianDetector<T> PriorDetector<T>(int columns)
    {
        var mean = ToMatrix<T>(Enumerable.Repeat(0.5, columns).ToArray(), columns).GetRow(0);
        var covariance = ToMatrix<T>(Enumerable.Range(0, columns * columns)
            .Select(i => i / columns == i % columns ? 1.5 : 0.5).ToArray(), columns);
        return new BayesianDetector<T>(5, columns + 10.5, mean, covariance, 0.01);
    }

    private static (Matrix<T> Train, Matrix<T> Query) Data<T>(string name)
    {
        var d = Fixture.Value.GetProperty("datasets").GetProperty(name);
        int columns = d.GetProperty("columns").GetInt32();
        return (ToMatrix<T>(Numbers(d.GetProperty("train")), columns), ToMatrix<T>(Numbers(d.GetProperty("query")), columns));
    }

    private static Matrix<T> ToMatrix<T>(double[] values, int columns)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var m = new Matrix<T>(values.Length / columns, columns);
        for (int i = 0; i < values.Length; i++)
        {
            m[i / columns, i % columns] = numOps.FromDouble(values[i]);
        }

        return m;
    }

    private static Matrix<double> Rows(params double[][] columns)
    {
        var m = new Matrix<double>(columns[0].Length, columns.Length);
        for (int i = 0; i < m.Rows; i++)
        {
            for (int j = 0; j < m.Columns; j++) m[i, j] = columns[j][i];
        }

        return m;
    }

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: expected {expected:R}, got {actual:R}");

    private static string Text(JsonElement e, string property)
        => e.GetProperty(property).GetString() ?? throw new InvalidDataException($"{property} is null.");

    private static double[] Numbers(JsonElement e)
        => e.EnumerateArray().Select(v => v.ValueKind == JsonValueKind.Null ? double.NaN : v.GetDouble()).ToArray();

    private static JsonElement Load()
    {
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", "anomaly_detector_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            foreach (string path in new[] { Path.Combine(dir.FullName, relative), Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative) })
            {
                if (File.Exists(path)) return JsonDocument.Parse(File.ReadAllText(path)).RootElement.Clone();
            }

            dir = dir.Parent;
        }

        throw new FileNotFoundException(relative);
    }
}
