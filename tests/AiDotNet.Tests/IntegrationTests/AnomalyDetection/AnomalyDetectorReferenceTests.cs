using System;
using System.Linq;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Data.Loaders;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.AnomalyDetection;

/// <summary>
/// Regression tests for issue #2973: each detector is checked against the reference definition the issue cites
/// (Candes et al. 2011 Robust PCA, a scale-equivariant k-means score, Amer and Goldstein's LDCOF, and the random
/// cut of Guha et al.'s Robust Random Cut Forest).
/// </summary>
public class AnomalyDetectorReferenceTests
{
    // Points on the line mean + t u (u = (1, 2, -1) / sqrt 6, t = -3..3 in 39 steps) plus one row (index 39) that is
    // off the line by a sparse corruption of its first feature. Robust PCA puts the line in L (rank 1) and the
    // corruption in S.
    private static Matrix<double> LineWithOffLineRow()
    {
        double norm = Math.Sqrt(6.0);
        double[] u = { 1.0 / norm, 2.0 / norm, -1.0 / norm };
        var data = new double[40, 3];
        for (int i = 0; i < 39; i++)
        {
            double t = -3.0 + 6.0 * i / 38.0;
            for (int j = 0; j < 3; j++)
            {
                data[i, j] = 1.0 + t * u[j];
            }
        }

        data[39, 0] = 1.5;
        data[39, 1] = 1.0;
        data[39, 2] = 1.0;
        return new Matrix<double>(data);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task RobustPCA_ScoresTheLengthOfTheSparsePart()
    {
        await System.Threading.Tasks.Task.Yield();
        // Reference: the optimum of Principal Component Pursuit (Candes et al. 2011) on the data as given, solved in numpy
        // to 1e-14 and checked against its optimality conditions (pursuit in anomaly_detectors.py). The score is the
        // length of the row's sparse part. With three columns that part is not sparse, so the off-line row does not stand
        // out here unless the columns are centred: the method is made for many columns.
        var x = LineWithOffLineRow();
        var detector = new RobustPCADetector<double>(maxIterations: 10000, tolerance: 1e-12);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);

        Assert.Equal(1.9217452567545905, scores[0], 1e-8);
        Assert.Equal(0.4310811611111074, scores[20], 1e-8);
        Assert.Equal(0.4157661182895199, scores[39], 1e-8);

        // Fit's threshold is calibrated on the same scores ScoreAnomalies returns.
        var labels = detector.Predict(x);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(scores[i] > detector.Threshold ? -1.0 : 1.0, labels[i]);
        }

        // Centred, the off-line row stands out, wherever the data lie
        var centered = new RobustPCADetector<double>(maxIterations: 10000, tolerance: 1e-12, center: true);
        Assert.True(centered.Center);
        Assert.False(detector.Center);
        centered.Fit(x);
        var centeredScores = centered.ScoreAnomalies(x);
        for (int i = 0; i < x.Rows - 1; i++) Assert.True(centeredScores[i] < 0.5 * centeredScores[x.Rows - 1]);

        var moved = x.Clone();
        for (int i = 0; i < x.Rows; i++) moved[i, 1] += 100.0;
        var shifted = new RobustPCADetector<double>(maxIterations: 10000, tolerance: 1e-12, center: true);
        shifted.Fit(moved);
        var shiftedScores = shifted.ScoreAnomalies(moved);
        for (int i = 0; i < x.Rows; i++) Assert.Equal(centeredScores[i], shiftedScores[i], 1e-8);
    }

    /// <summary>The notice appears without centring when the smaller side is below ln(larger side)^2.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(40, 3, false, true)]
    [InlineData(40, 3, true, false)]
    [InlineData(40, 13, false, true)] // ln(40)^2 = 13.6
    [InlineData(40, 14, false, false)]
    [InlineData(13, 40, false, true)]
    [InlineData(100, 40, false, false)]
    public async System.Threading.Tasks.Task RobustPCA_NoticesDataTooSmallForThePaper(int rows, int columns, bool center, bool expected)
    {
        await System.Threading.Tasks.Task.Yield();
        var random = new ReferenceLcg(5);
        var x = new Matrix<double>(rows, columns);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) x[i, j] = random.Normal();
        }

        var detector = new RobustPCADetector<double>(center: center);
        AiDotNet.Interfaces.ITrainingNoticeSource source = detector;
        Assert.Empty(source.TrainingNotices);
        detector.Fit(x);
        Assert.Equal(expected, source.TrainingNotices.Count == 1);
        if (expected) Assert.Contains("center: true", source.TrainingNotices[0]);

        var loaded = new RobustPCADetector<double>(center: center);
        loaded.Deserialize(detector.Serialize());
        Assert.Equal(source.TrainingNotices, ((AiDotNet.Interfaces.ITrainingNoticeSource)loaded).TrainingNotices);
        Assert.Equal(source.TrainingNotices, ((AiDotNet.Interfaces.ITrainingNoticeSource)detector.DeepCopy()).TrainingNotices);

        // Training again replaces it
        var large = new Matrix<double>(30, 20);
        for (int i = 0; i < 30; i++)
        {
            for (int j = 0; j < 20; j++) large[i, j] = random.Normal();
        }

        detector.Fit(large);
        Assert.Empty(source.TrainingNotices);
    }

    /// <summary>The notice reaches the caller of the builder and stays with the saved result.</summary>
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task RobustPCA_NoticeIsInTheBuildResult()
    {
        var random = new ReferenceLcg(5);
        var x = new Matrix<double>(40, 3);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = random.Normal();
        }

        foreach (bool center in new[] { false, true })
        {
            var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new RobustPCADetector<double>(center: center))
                .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, new Vector<double>(x.Rows)))
                .BuildAsync();
            Assert.Equal(center ? 0 : 1, result.TrainingNotices.Count(n => n.StartsWith("Robust PCA", StringComparison.Ordinal)));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async System.Threading.Tasks.Task RobustPCA_StaysInsideThePlaneOfItsRows(bool center)
    {
        await System.Threading.Tasks.Task.Yield();
        // Every row satisfies z = x + y, the last far out in the first column. The means of whole rows lie in that plane too,
        // so its rows need no sparse part, and a row one unit off it in z needs one of length 1 (pursuit and split in
        // anomaly_detectors.py).
        var plane = new Matrix<double>(new double[,]
        {
            { -2, 2, 0 }, { -1, 1, 0 }, { 0, 0, 0 }, { 1, -1, 0 }, { 2, -2, 0 }, { 10, 0, 10 },
        });
        var detector = new RobustPCADetector<double>(lambda: 1, tolerance: 1e-12, center: center);
        detector.Fit(plane);
        foreach (double score in detector.ScoreAnomalies(plane).ToArray()) Assert.Equal(0.0, score, 1e-8);
        var query = detector.ScoreAnomalies(new Matrix<double>(new double[,] { { 0, 0, 1 }, { 3, -2, 1 } }));
        Assert.Equal(1.0, query[0], 1e-8);
        Assert.Equal(0.0, query[1], 1e-8);
    }

    /// <summary>The paper's own setting: a low-rank matrix with a few corrupted entries, which the sparse part recovers.</summary>
    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task RobustPCA_FindsCorruptedRowsOfLowRankData()
    {
        await System.Threading.Tasks.Task.Yield();
        var random = new ReferenceLcg(11);
        var left = Enumerable.Range(0, 200).Select(_ => random.Normal()).ToArray();
        var right = Enumerable.Range(0, 80).Select(_ => random.Normal()).ToArray();
        var data = new double[100, 40];
        for (int i = 0; i < 100; i++)
        {
            for (int j = 0; j < 40; j++) data[i, j] = left[2 * i] * right[2 * j] + left[2 * i + 1] * right[2 * j + 1];
        }

        for (int i = 0; i < 100; i += 10) data[i, i / 10 * 3] += 5.0;
        var x = new Matrix<double>(data);
        var detector = new RobustPCADetector<double>();
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < 100; i++) Assert.Equal(i % 10 == 0 ? 5.0 : 0.0, scores[i], 1e-4);
        Assert.Equal(10, detector.Predict(x).ToArray().Count(label => label == -1.0));

        // A new row on the same two axes scores 0, and its corrupted copy the size of the corruption
        var rows = new double[2, 40];
        for (int j = 0; j < 40; j++) rows[0, j] = rows[1, j] = 0.7 * right[2 * j] - 0.3 * right[2 * j + 1];
        rows[1, 4] -= 3.0;
        var query = detector.ScoreAnomalies(new Matrix<double>(rows));
        Assert.Equal(0.0, query[0], 1e-4);
        Assert.Equal(3.0, query[1], 1e-4);
    }

    private static Matrix<double> GaussianBlobs(int seed, double scale)
    {
        var random = new Random(seed);
        double[,] centers = { { 0, 0, 0 }, { 6, 6, 0 }, { 0, 7, 5 } };
        int perBlob = 40;
        var data = new double[3 * perBlob, 3];
        for (int b = 0; b < 3; b++)
        {
            for (int i = 0; i < perBlob; i++)
            {
                for (int j = 0; j < 3; j++)
                {
                    data[b * perBlob + i, j] = scale * (centers[b, j] + StandardNormal(random));
                }
            }
        }

        return new Matrix<double>(data);
    }

    private static double StandardNormal(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task KMeans_ScoreIsScaleEquivariant()
    {
        await System.Threading.Tasks.Task.Yield();
        // Changing units (x 10, cm to mm) must multiply every score by exactly 10 and flip no label. The old score
        // distance + (1 - size / n) mixed data units with a unitless fraction: ratios 2.99 to 7.47 on UCI Seeds.
        var x = GaussianBlobs(11, 1.0);
        var x10 = GaussianBlobs(11, 10.0);
        var detector = new KMeansDetector<double>(k: 3, randomSeed: 5);
        var detector10 = new KMeansDetector<double>(k: 3, randomSeed: 5);
        detector.Fit(x);
        detector10.Fit(x10);

        var scores = detector.ScoreAnomalies(x);
        var scores10 = detector10.ScoreAnomalies(x10);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(10.0 * scores[i], scores10[i], 1e-9 * Math.Max(1.0, scores10[i]));
        }

        Assert.Equal(10.0 * detector.Threshold, detector10.Threshold, 1e-9 * Math.Max(1.0, detector10.Threshold));
        var labels = detector.Predict(x);
        var labels10 = detector10.Predict(x10);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(labels[i], labels10[i]);
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task LDCOF_MatchesAmerGoldsteinDefinition()
    {
        await System.Threading.Tasks.Task.Yield();
        // A 4 x 5 grid (20 points) and one far point. k-means with 2 clusters always ends with the grid as one
        // cluster and the far point alone (a center pulled toward the far point loses every grid point). With
        // alpha = 0.9 the grid holds 20 >= 0.9 * 21 points, so it is the only large cluster. LDCOF (Amer and
        // Goldstein 2012): grid points score d(p, c) / avg_{q in grid} d(q, c), and the far point, in a small
        // cluster, scores d(p, c) / avg_{q in grid} d(q, c) to the nearest large cluster, the grid.
        var data = new double[21, 2];
        for (int i = 0; i < 20; i++)
        {
            data[i, 0] = i % 4;
            data[i, 1] = i / 4;
        }

        data[20, 0] = 1000.0;
        data[20, 1] = 1000.0;
        var x = new Matrix<double>(data);

        double cx = Enumerable.Range(0, 20).Average(i => data[i, 0]);
        double cy = Enumerable.Range(0, 20).Average(i => data[i, 1]);
        double Distance(int i) => Math.Sqrt((data[i, 0] - cx) * (data[i, 0] - cx) + (data[i, 1] - cy) * (data[i, 1] - cy));
        double average = Enumerable.Range(0, 20).Average(Distance);

        var detector = new LDCOFDetector<double>(new AiDotNet.Models.Options.LDCOFDetectorOptions { NumClusters = 2 });
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < 21; i++)
        {
            double expected = Distance(i) / average;
            Assert.Equal(expected, scores[i], 1e-9 * Math.Max(1.0, expected));
        }
    }

    // anomaly scores (-score_samples) of scikit-learn 1.10.0's IsolationForest(n_estimators=3000, max_samples=256,
    // random_state=0) on FairCutData(); its ROC AUC for the planted rows is 0.99958.
    private static readonly double[] SklearnIsolationForestScores =
    {
        0.357317, 0.371720, 0.400478, 0.420482, 0.384915, 0.402347, 0.368134, 0.369865, 0.366056, 0.358425,
        0.400958, 0.382438, 0.465000, 0.386080, 0.469950, 0.381074, 0.397066, 0.468131, 0.353883, 0.389894,
        0.367196, 0.415314, 0.409314, 0.457553, 0.372329, 0.359633, 0.371365, 0.415200, 0.445314, 0.355344,
        0.360794, 0.394586, 0.370065, 0.349770, 0.381746, 0.383438, 0.413620, 0.375058, 0.395130, 0.392056,
        0.425735, 0.360438, 0.390309, 0.408357, 0.460494, 0.371669, 0.391756, 0.392345, 0.386911, 0.421478,
        0.382764, 0.423002, 0.424527, 0.400431, 0.384746, 0.405883, 0.369131, 0.355787, 0.362031, 0.364432,
        0.365049, 0.355110, 0.417107, 0.467779, 0.451109, 0.434533, 0.402651, 0.408297, 0.364913, 0.379665,
        0.390404, 0.415454, 0.371372, 0.380999, 0.369782, 0.374294, 0.441393, 0.349270, 0.399603, 0.391606,
        0.430491, 0.389671, 0.377874, 0.418156, 0.430027, 0.436386, 0.387523, 0.390122, 0.376514, 0.498955,
        0.353436, 0.424849, 0.410429, 0.394745, 0.366037, 0.365663, 0.395430, 0.416047, 0.354645, 0.360955,
        0.361381, 0.421672, 0.365284, 0.406268, 0.378219, 0.382478, 0.405402, 0.462903, 0.367872, 0.415343,
        0.394432, 0.402004, 0.392984, 0.359943, 0.419077, 0.364041, 0.369631, 0.388351, 0.425625, 0.362520,
        0.378080, 0.400799, 0.412917, 0.427489, 0.367868, 0.409531, 0.360988, 0.444871, 0.355755, 0.414847,
        0.389074, 0.363728, 0.394546, 0.375972, 0.392688, 0.398344, 0.361575, 0.384425, 0.418461, 0.394979,
        0.384891, 0.399273, 0.418802, 0.364226, 0.424409, 0.401160, 0.379763, 0.427229, 0.405852, 0.368362,
        0.379705, 0.358952, 0.424934, 0.469915, 0.525807, 0.404764, 0.355658, 0.422661, 0.422171, 0.351681,
        0.380847, 0.418751, 0.465008, 0.378732, 0.362054, 0.370004, 0.451526, 0.359534, 0.442173, 0.403917,
        0.414947, 0.368909, 0.361878, 0.354653, 0.384705, 0.403591, 0.364292, 0.437178, 0.390578, 0.386692,
        0.367753, 0.433798, 0.385818, 0.400196, 0.369115, 0.380325, 0.418639, 0.428539, 0.367115, 0.425634,
        0.378177, 0.368500, 0.393277, 0.380323, 0.370892, 0.387748, 0.379851, 0.426155, 0.475775, 0.431562,
        0.559994, 0.594683, 0.558203, 0.691853, 0.548181, 0.585660, 0.594438, 0.602198, 0.595406, 0.627190,
        0.624959, 0.519186
    };

    // 200 standard normal rows in 7 dimensions, then 12 rows with two features moved 4 to 6 standard deviations
    // (the issue's planted-outlier design), drawn with ReferenceLcg(2973) exactly as the Python reference does.
    private static Matrix<double> FairCutData(int normal, int planted)
    {
        var random = new ReferenceLcg(2973);
        var data = new double[normal + planted, 7];
        for (int i = 0; i < normal + planted; i++)
        {
            for (int j = 0; j < 7; j++)
            {
                data[i, j] = random.Normal();
            }
        }

        for (int p = 0; p < planted; p++)
        {
            data[normal + p, p % 7] += 4.0 + 2.0 * random.Uniform();
            data[normal + p, (p + 3) % 7] += 4.0 + 2.0 * random.Uniform();
        }

        return new Matrix<double>(data);
    }

    private static double[] Ranks(double[] values)
    {
        var order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
        var ranks = new double[values.Length];
        for (int start = 0; start < order.Length;)
        {
            int end = start;
            while (end + 1 < order.Length && values[order[end + 1]] == values[order[start]]) end++;
            double rank = (start + end) / 2.0;
            for (int t = start; t <= end; t++) ranks[order[t]] = rank;
            start = end + 1;
        }

        return ranks;
    }

    private static double Spearman(double[] a, double[] b)
    {
        var ra = Ranks(a);
        var rb = Ranks(b);
        double ma = ra.Average();
        double mb = rb.Average();
        double cov = 0, va = 0, vb = 0;
        for (int i = 0; i < ra.Length; i++)
        {
            cov += (ra[i] - ma) * (rb[i] - mb);
            va += (ra[i] - ma) * (ra[i] - ma);
            vb += (rb[i] - mb) * (rb[i] - mb);
        }

        return cov / Math.Sqrt(va * vb);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task FairCutForest_RandomCutsAgreeWithSklearnIsolationForest()
    {
        await System.Threading.Tasks.Task.Yield();
        // With median splits every point reached depth ~log2(n): all scores fell in 0.54-0.60, the ROC AUC was 0.70
        // on UCI Seeds plus planted outliers, and the Spearman correlation with scikit-learn's IsolationForest was
        // 0.44. The Robust Random Cut Forest cut (feature in proportion to its range, cut uniform in the range) ranks
        // points like scikit-learn's IsolationForest: 0.973-0.979 in a numpy run of the same cut rule on this data.
        int normal = 200;
        int planted = 12;
        var x = FairCutData(normal, planted);
        Assert.Equal(normal + planted, SklearnIsolationForestScores.Length);

        var detector = new FairCutForest<double>(numTrees: 100, randomSeed: 7);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x).ToArray();

        double rho = Spearman(scores, SklearnIsolationForestScores);
        Assert.True(rho >= 0.9, $"Spearman with scikit-learn IsolationForest was {rho}.");

        double wins = 0;
        for (int p = normal; p < normal + planted; p++)
        {
            for (int q = 0; q < normal; q++)
            {
                wins += scores[p] > scores[q] ? 1.0 : scores[p] == scores[q] ? 0.5 : 0.0;
            }
        }

        double auc = wins / (normal * planted);
        Assert.True(auc >= 0.98, $"ROC AUC of planted outliers was {auc} (scikit-learn IsolationForest: 0.99958).");
        Assert.True(scores.Max() - scores.Min() > 0.2,
            $"Scores span only [{scores.Min()}, {scores.Max()}]: path lengths do not depend on isolation.");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ChiSquare_StaysFiniteForManyDegreesOfFreedom()
    {
        // EllipticEnvelope / MCD reweighting needs the chi-square(d) 97.5% quantile. From d = 344 on, x^(k/2 - 1),
        // 2^(k/2) and Gamma(k/2) each overflowed in the density, so the quantile became NaN and every row was rejected.
        // Reference: scipy 1.18.1 chi2.ppf(0.975, 400) and chi2.pdf(400, 400).
        await System.Threading.Tasks.Task.Yield();
        double quantile = AiDotNet.Helpers.StatisticsHelper<double>.CalculateInverseChiSquareCDF(400, 0.975);
        Assert.Equal(457.305481966065, quantile, 1e-6);
        double density = AiDotNet.Helpers.StatisticsHelper<double>.CalculateChiSquarePDF(400, 400.0);
        Assert.Equal(0.01409886384296011, density, 1e-12);
        Assert.Equal(343.33356350816166,
            AiDotNet.Helpers.StatisticsHelper<double>.CalculateInverseChiSquareCDF(344, 0.5), 1e-6);
    }

    public static TheoryData<string> RescoredDetectors => new TheoryData<string>
    {
        "RobustPCA", "KMeans", "LDCOF", "FairCutForest", "HDBSCAN", "EllipticEnvelope"
    };

    private static AiDotNet.AnomalyDetection.AnomalyDetectorBase<double> CreateDetector(string name) => name switch
    {
        "RobustPCA" => new RobustPCADetector<double>(),
        "KMeans" => new KMeansDetector<double>(k: 3),
        "LDCOF" => new LDCOFDetector<double>(new AiDotNet.Models.Options.LDCOFDetectorOptions { NumClusters = 3 }),
        "FairCutForest" => new FairCutForest<double>(numTrees: 10),
        "HDBSCAN" => new HDBSCANDetector<double>(),
        "EllipticEnvelope" => new EllipticEnvelopeDetector<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    // The checkpoint with its scoring-version state entry removed: what a detector saved before its scoring was
    // versioned looks like (magic, type name, parameter count, parameters, then name-framed state entries).
    private static byte[] WithoutScoringVersion(byte[] payload)
    {
        using var input = new System.IO.MemoryStream(payload, writable: false);
        using var reader = new System.IO.BinaryReader(input, System.Text.Encoding.UTF8);
        using var output = new System.IO.MemoryStream();
        using var writer = new System.IO.BinaryWriter(output, System.Text.Encoding.UTF8);
        writer.Write(reader.ReadInt32());
        writer.Write(reader.ReadString());
        int parameterCount = reader.ReadInt32();
        writer.Write(parameterCount);
        writer.Write(reader.ReadBytes(8 * parameterCount));
        int entries = reader.ReadInt32();
        var kept = new System.Collections.Generic.List<(string Name, byte[] Bytes)>();
        for (int e = 0; e < entries; e++)
        {
            string name = reader.ReadString();
            byte[] bytes = reader.ReadBytes(reader.ReadInt32());
            if (!name.EndsWith("$scoringVersion", StringComparison.Ordinal))
            {
                kept.Add((name, bytes));
            }
        }

        Assert.Equal(entries - 1, kept.Count);
        writer.Write(kept.Count);
        foreach (var (name, bytes) in kept)
        {
            writer.Write(name);
            writer.Write(bytes.Length);
            writer.Write(bytes);
        }

        writer.Write(reader.ReadBytes((int)(input.Length - input.Position)));
        writer.Flush();
        return output.ToArray();
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(RescoredDetectors))]
    public async System.Threading.Tasks.Task DetectorWithNewScoring_RefusesUnversionedCheckpointNamingTheVersions(string name)
    {
        await System.Threading.Tasks.Task.Yield();
        // A checkpoint saved before the scoring changed carries a threshold calibrated on the old scores. Loading it
        // must fail with a message that names both versions, never silently mislabel points.
        var detector = CreateDetector(name);
        detector.Fit(GaussianBlobs(3, 1.0));
        var legacy = WithoutScoringVersion(detector.Serialize());

        var fresh = CreateDetector(name);
        var error = Assert.Throws<System.IO.InvalidDataException>(() => fresh.Deserialize(legacy));
        Assert.Contains("scoring version 0", error.Message);
        Assert.Contains(name == "RobustPCA" ? "version 2" : "version 1", error.Message);
        Assert.Contains("Refit", error.Message);
    }
}

/// <summary>
/// The 64-bit linear congruential generator (Knuth's MMIX constants) with Box-Muller normals that the Python
/// reference scripts use too, so the reference libraries see exactly the data the test builds.
/// </summary>
internal sealed class ReferenceLcg
{
    private ulong _state;

    public ReferenceLcg(ulong seed) => _state = seed;

    public double Uniform()
    {
        unchecked
        {
            _state = _state * 6364136223846793005UL + 1442695040888963407UL;
        }

        return ((_state >> 11) + 0.5) / 9007199254740992.0;
    }

    public double Normal()
    {
        double u1 = Uniform();
        double u2 = Uniform();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
