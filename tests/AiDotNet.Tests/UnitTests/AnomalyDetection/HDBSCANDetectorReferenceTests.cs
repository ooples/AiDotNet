using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2973 (5): HDBSCANDetector cut the largest contamination fraction of MST edges (so contamination changed the
/// clustering), built no condensed tree, did no stability-based selection and computed no GLOSH; ScoreAnomalies on
/// the training rows returned only 0 or 1, on a different scale from the threshold.
/// </summary>
/// <remarks>
/// Expected values from the Python <c>hdbscan</c> package (0.8.x, numpy 2.5) with its defaults
/// (min_cluster_size = 5, min_samples = 5, euclidean, EOM, allow_single_cluster = False):
/// <code>
/// r = np.random.default_rng(13)
/// X = np.vstack([r.normal([0, 0], 0.6, (14, 2)), r.normal([4, 1], 1.0, (14, 2)),
///                r.normal([1, 5], 0.4, (9, 2)), r.uniform(-4, 8, (5, 2))]).round(3)
/// cl = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=5, prediction_data=True).fit(X)
/// cl.outlier_scores_                                   # Expected below
/// hdbscan.prediction.approximate_predict_scores(cl, Q) # ExpectedQueries below
/// </code>
/// Mutual reachability distances tie whenever several edges weigh the same core distance, and the order hdbscan
/// merges tied edges in comes from numpy's unstable argsort. This data set was chosen so that every order of the
/// tied MST edges gives the same condensed tree (checked over 60 random tie orders), so the values do not depend on
/// tie-breaking. New points are scored with their own mutual reachability distance, as approximate_predict_scores
/// does. The 3rd query lies in a region denser than the cluster of its nearest mutual-reachability neighbour:
/// hdbscan returns -0.11292511597140566 there, which the detector clamps to [0, 1], giving 0.
/// </remarks>
public class HDBSCANDetectorReferenceTests
{
    private static readonly double[,] TrainingData =
    {
        { 1.096, -1.847 }, { 0.575, 0.042 }, { 0.791, 0.231 }, { 1.096, 0.019 }, { -0.31, 0.348 }, { 0.259, -0.214 },
        { -0.148, 0.432 }, { 0.423, -0.296 }, { -0.221, -1.084 }, { 1.008, -0.135 }, { 0.802, 0.25 }, { 1.166, 0.922 },
        { 0.191, 0.888 }, { -0.57, 0.755 }, { 2.52, 1.343 }, { 5.065, 1.224 }, { 3.633, 0.194 }, { 3.657, 2.051 },
        { 4.891, 0.738 }, { 2.754, 1.674 }, { 2.55, 0.469 }, { 3.265, 1.743 }, { 4.236, 1.462 }, { 4.272, 0.322 },
        { 4.535, 2.412 }, { 3.963, 1.634 }, { 3.874, 2.029 }, { 4.667, 1.876 }, { 1.139, 5.656 }, { 0.856, 4.866 },
        { 0.763, 5.244 }, { 0.751, 4.742 }, { 1.291, 5.465 }, { 1.23, 3.927 }, { 0.619, 4.571 }, { 0.517, 4.837 },
        { 1.727, 4.877 }, { 7.855, 5.711 }, { 2.084, 2.09 }, { 7.004, 0.502 }, { 5.383, 4.755 }, { 4.848, 1.468 },
    };

    private static readonly double[] Expected =
    {
        0.6438113466483266, 0.0, 0.0, 0.10553858953780784, 0.29021577522237935, 0.11751459772696472,
        0.1909136930792447, 0.0, 0.5620852242545044, 0.0, 0.0, 0.372996159144215,
        0.25299177060021655, 0.5072480621465346, 0.3686860300487525, 0.28083686810018643, 0.5501014496435566,
        0.10926438575937815, 0.2709388512369059, 0.28029552118426654, 0.5450497729997279, 0.0,
        0.0, 0.34072665359013293, 0.1497641465655301, 0.0, 0.0, 0.0,
        0.09118663033781972, 0.0, 0.0, 0.0, 0.0, 0.2194144529395901,
        0.0, 0.094632797643402, 0.12515281658624114, 0.8740733434224337, 0.5775945087780228, 0.7572437376141369,
        0.7928096948672756, 0.060906505685048566,
    };

    private static readonly double[,] Queries =
    {
        { 0.25, -0.4 }, { 3.1, 2.2 }, { 1.2, 4.4 }, { 9.5, -6.0 }, { 2.0, 2.5 },
    };

    private static readonly double[] ExpectedQueries =
    {
        0.2003455588380485, 0.18066723199904688, 0.0, 0.9244582194737423, 0.6128464625424862,
    };

    private static void AssertClose(double expected, double actual, string what)
    {
        Assert.True(Math.Abs(actual - expected) <= 1e-9, $"{what}: expected {expected:R}, got {actual:R}");
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_TrainingScores_MatchHdbscanGlosh()
    {
        await Task.Yield();
        var x = new Matrix<double>(TrainingData);
        var detector = new HDBSCANDetector<double>();
        detector.Fit(x);

        var scores = detector.ScoreAnomalies(x);
        Assert.Equal(Expected.Length, scores.Length);
        int strictlyBetween = 0;
        for (int i = 0; i < Expected.Length; i++)
        {
            AssertClose(Expected[i], scores[i], $"GLOSH of training row {i}");
            if (scores[i] > 0.0 && scores[i] < 1.0)
            {
                strictlyBetween++;
            }
        }

        // The old detector scored training rows 0 or 1 only
        Assert.True(strictlyBetween > 20, $"only {strictlyBetween} training scores lie strictly between 0 and 1");

        // Predict flags exactly the rows scoring above Threshold, which is calibrated on these same scores
        var labels = detector.Predict(x);
        int flagged = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.Equal(scores[i] > detector.Threshold ? -1.0 : 1.0, labels[i]);
            if (labels[i] < 0)
            {
                flagged++;
            }
        }

        // contamination 0.1 of 42 rows: the threshold is np.percentile(scores, 90), 0.9 of the way from the 6th- to the
        // 5th-largest score (position 0.9 * 41 = 36.9), so the 5 rows above it (37, 40, 39, 0 and the 5th-largest,
        // 0.5776) are flagged, as pyod's labels_
        Assert.Equal(5, flagged);
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_NewPoints_MatchHdbscanApproximatePredictScores_AndAreBatchIndependent()
    {
        await Task.Yield();
        var detector = new HDBSCANDetector<double>();
        detector.Fit(new Matrix<double>(TrainingData));

        var batch = detector.ScoreAnomalies(new Matrix<double>(Queries));
        for (int i = 0; i < ExpectedQueries.Length; i++)
        {
            AssertClose(ExpectedQueries[i], batch[i], $"query {i}");
            var alone = detector.ScoreAnomalies(new Matrix<double>(new[,] { { Queries[i, 0], Queries[i, 1] } }));
            Assert.Equal(batch[i], alone[0]);
        }

        // A copy of a training row scored on its own gets that row's fit-time GLOSH score
        var copyOfRow37 = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 7.855, 5.711 } }));
        AssertClose(Expected[37], copyOfRow37[0], "copy of training row 37");
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_Contamination_OnlyMovesThreshold()
    {
        await Task.Yield();
        var x = new Matrix<double>(TrainingData);
        var low = new HDBSCANDetector<double>(contamination: 0.05);
        var high = new HDBSCANDetector<double>(contamination: 0.2);
        low.Fit(x);
        high.Fit(x);

        Assert.Equal(low.ScoreAnomalies(x).ToArray(), high.ScoreAnomalies(x).ToArray());
        Assert.Equal(low.ScoreAnomalies(new Matrix<double>(Queries)).ToArray(),
            high.ScoreAnomalies(new Matrix<double>(Queries)).ToArray());
        Assert.True(high.Threshold < low.Threshold,
            $"threshold at contamination 0.2 ({high.Threshold:R}) should be below that at 0.05 ({low.Threshold:R})");
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_SerializationRoundTrip_ReproducesScores()
    {
        await Task.Yield();
        var x = new Matrix<double>(TrainingData);
        var detector = new HDBSCANDetector<double>();
        detector.Fit(x);

        var restored = new HDBSCANDetector<double>();
        restored.Deserialize(detector.Serialize());

        Assert.Equal(detector.Threshold, restored.Threshold);
        Assert.Equal(detector.ScoreAnomalies(x).ToArray(), restored.ScoreAnomalies(x).ToArray());
        var queries = new Matrix<double>(Queries);
        Assert.Equal(detector.ScoreAnomalies(queries).ToArray(), restored.ScoreAnomalies(queries).ToArray());
    }

    // Expected from the hdbscan package:
    //   cl = hdbscan.HDBSCAN(min_cluster_size=3, min_samples=1, prediction_data=True).fit(X.reshape(-1, 1))
    //   hdbscan.prediction.approximate_predict_scores(cl, [[12.5]])  # [0.6]
    // 12.5 joins neighbour 11 at mutual reachability 2.5 (its own core distance); that cluster's lambda_max is 1, so
    // (1 - 1/2.5) / 1 = 0.6. Capping at 11's own exit distance 8 would give 0.875.
    private static readonly double[] GappedRows = { 0, 1, 2, 10, 11, 100, 101, 102 };

    private static Matrix<double> Column(params double[] values)
    {
        var data = new double[values.Length, 1];
        for (int i = 0; i < values.Length; i++)
        {
            data[i, 0] = values[i];
        }

        return new Matrix<double>(data);
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_NewPoint_UsesItsOwnReachability_LikeApproximatePredictScores()
    {
        await Task.Yield();
        var detector = new HDBSCANDetector<double>(minClusterSize: 3, minSamples: 1);
        detector.Fit(Column(GappedRows));

        AssertClose(0.6, detector.ScoreAnomalies(Column(12.5))[0], "query 12.5");
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_NoClusterBelowRoot_NewPointsScoreOne()
    {
        await Task.Yield();
        // hdbscan: min_cluster_size=6, min_samples=1 on rows 0..9 has an empty cluster tree, and
        // approximate_predict_scores returns 1 for every new point; its outlier_scores_ are all 0.
        var detector = new HDBSCANDetector<double>(minClusterSize: 6, minSamples: 1);
        var x = Column(0, 1, 2, 3, 4, 5, 6, 7, 8, 9);
        detector.Fit(x);

        Assert.Equal(1.0, detector.ScoreAnomalies(Column(0.5))[0]);
        Assert.All(detector.ScoreAnomalies(x).ToArray(), s => Assert.Equal(0.0, s));
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_IdenticalRows_ShareOneScore_AtFitAndPrediction()
    {
        await Task.Yield();
        // Rows 0 and 3 are identical; the condensed tree scores them 0 and 1 depending only on tie order. Both get
        // the larger score, before the threshold is set, and an exact-match query gets it too.
        var x = Column(0, 1, 2, 0, 2, 2);
        var detector = new HDBSCANDetector<double>(minClusterSize: 2, minSamples: 2, contamination: 0.2);
        detector.Fit(x);

        var scores = detector.ScoreAnomalies(x);
        Assert.Equal(1.0, scores[0]);
        Assert.Equal(1.0, scores[3]);
        Assert.Equal(scores[2], scores[4]);
        Assert.Equal(scores[2], scores[5]);
        Assert.Equal(1.0, detector.ScoreAnomalies(Column(0))[0]);

        var labels = detector.Predict(x);
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.Equal(scores[i] > detector.Threshold ? -1.0 : 1.0, labels[i]);
        }

        Assert.Equal(labels[0], labels[3]);
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_RoundTrip_IntoInstanceWithOtherSettings_ScoresTheSame()
    {
        await Task.Yield();
        var detector = new HDBSCANDetector<double>(minClusterSize: 3, minSamples: 1);
        var x = Column(GappedRows);
        detector.Fit(x);

        // Constructed with minSamples 5: scoring with the live setting would give 0.98857 for 12.5
        var restored = new HDBSCANDetector<double>(minClusterSize: 5, minSamples: 5);
        restored.Deserialize(detector.Serialize());

        var queries = Column(12.5, 1.5, 50, 101);
        Assert.Equal(detector.ScoreAnomalies(queries).ToArray(), restored.ScoreAnomalies(queries).ToArray());
        Assert.Equal(detector.ScoreAnomalies(x).ToArray(), restored.ScoreAnomalies(x).ToArray());
        AssertClose(0.6, restored.ScoreAnomalies(Column(12.5))[0], "restored query 12.5");
    }

    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_NonfiniteDistances_AreRejected_AndPreviousFitIsKept()
    {
        await Task.Yield();
        var x = new Matrix<double>(TrainingData);
        var detector = new HDBSCANDetector<double>();
        detector.Fit(x);
        double threshold = detector.Threshold;
        var before = detector.ScoreAnomalies(x).ToArray();

        // The squared difference of 0 and 1e200 overflows, so the distance is not finite
        var overflow = new Matrix<double>(new[,] { { 0.0 }, { 1e200 } });
        Assert.Throws<ArgumentException>(() => detector.Fit(overflow));

        Assert.Equal(threshold, detector.Threshold);
        Assert.Equal(before, detector.ScoreAnomalies(x).ToArray());
    }
}
