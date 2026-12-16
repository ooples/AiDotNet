using System;
using System.Linq;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.TreeBased;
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
    public void RobustPCA_ScoresTheResidualOffTheLowRankSubspace()
    {
        // Reference: inexact-ALM Principal Component Pursuit (Candes et al. 2011) with lambda = 1/sqrt(max(n, m)),
        // mu = n m / (4 ||M||_1) and the same stopping rule, run in numpy; the score is
        // ||(x - mean) - P_L (x - mean)|| with P_L the projector onto the row space of L. The old score
        // ||x - mean - mean_rows(L)|| was ~ the distance to the mean: 3.005 for row 0, 0.0125 for row 20 and
        // 0.4875 for the off-line row 39, which ranked only 21st.
        var x = LineWithOffLineRow();
        var detector = new RobustPCADetector<double>();
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);

        Assert.Equal(0.00214111388879306, scores[0], 1e-4);
        Assert.Equal(0.012099803287681562, scores[20], 1e-4);
        Assert.Equal(0.44412254286586894, scores[39], 1e-4);
        for (int i = 0; i < 39; i++)
        {
            Assert.True(scores[39] > 10 * scores[i],
                $"Off-line row scored {scores[39]}, on-line row {i} scored {scores[i]}.");
        }

        // Fit's threshold is calibrated on the same scores ScoreAnomalies returns.
        var labels = detector.Predict(x);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(scores[i] > detector.Threshold ? -1.0 : 1.0, labels[i]);
        }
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
    public void KMeans_ScoreIsScaleEquivariant()
    {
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
    public void LDCOF_MatchesAmerGoldsteinDefinition()
    {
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

        var detector = new LDCOFDetector<double>(numClusters: 2);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < 21; i++)
        {
            double expected = Distance(i) / average;
            Assert.Equal(expected, scores[i], 1e-9 * Math.Max(1.0, expected));
        }
    }

    [Fact(Timeout = 120000)]
    public void FairCutForest_RandomCutsSeparatePlantedOutliers()
    {
        // 200 standard normal rows in 7 dimensions plus 12 rows with two features moved 4 to 6 standard deviations
        // (the issue's planted-outlier design). With median splits every point reached depth ~log2(n), all scores fell
        // in 0.54-0.60 and the ROC AUC was 0.70 on UCI Seeds; the Robust Random Cut Forest cut (feature in
        // proportion to its range, cut uniform in the range) gives an AUC of 0.9996-1.0 in a numpy replica.
        var random = new Random(2973);
        int normal = 200;
        int planted = 12;
        var data = new double[normal + planted, 7];
        for (int i = 0; i < normal + planted; i++)
        {
            for (int j = 0; j < 7; j++)
            {
                data[i, j] = StandardNormal(random);
            }
        }

        for (int p = 0; p < planted; p++)
        {
            data[normal + p, p % 7] += 4.0 + 2.0 * random.NextDouble();
            data[normal + p, (p + 3) % 7] += 4.0 + 2.0 * random.NextDouble();
        }

        var x = new Matrix<double>(data);
        var detector = new FairCutForest<double>(numTrees: 100, randomSeed: 7);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);

        double wins = 0;
        for (int p = normal; p < normal + planted; p++)
        {
            for (int q = 0; q < normal; q++)
            {
                wins += scores[p] > scores[q] ? 1.0 : scores[p] == scores[q] ? 0.5 : 0.0;
            }
        }

        double auc = wins / (normal * planted);
        Assert.True(auc >= 0.98, $"ROC AUC of planted outliers was {auc}.");

        double min = double.MaxValue;
        double max = double.MinValue;
        for (int i = 0; i < scores.Length; i++)
        {
            min = Math.Min(min, scores[i]);
            max = Math.Max(max, scores[i]);
        }

        Assert.True(max - min > 0.2, $"Scores span only [{min}, {max}]: path lengths do not depend on isolation.");
    }

    public static TheoryData<string> RescoredDetectors => new TheoryData<string>
    {
        "RobustPCA", "KMeans", "LDCOF", "FairCutForest", "HDBSCAN", "EllipticEnvelope"
    };

    private static AiDotNet.AnomalyDetection.AnomalyDetectorBase<double> CreateDetector(string name) => name switch
    {
        "RobustPCA" => new RobustPCADetector<double>(),
        "KMeans" => new KMeansDetector<double>(k: 3),
        "LDCOF" => new LDCOFDetector<double>(numClusters: 3),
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
    public void DetectorWithNewScoring_RefusesUnversionedCheckpointNamingTheVersions(string name)
    {
        // A checkpoint saved before the scoring changed carries a threshold calibrated on the old scores. Loading it
        // must fail with a message that names both versions, never silently mislabel points.
        var detector = CreateDetector(name);
        detector.Fit(GaussianBlobs(3, 1.0));
        var legacy = WithoutScoringVersion(detector.Serialize());

        var fresh = CreateDetector(name);
        var error = Assert.Throws<System.IO.InvalidDataException>(() => fresh.Deserialize(legacy));
        Assert.Contains("scoring version 0", error.Message);
        Assert.Contains("version 1", error.Message);
        Assert.Contains("Refit", error.Message);
    }
}
