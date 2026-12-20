using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// ABOD and FastABOD against the angle-based outlier factor of Kriegel, Schubert and Zimek (2008) as PyOD's
/// pyod/models/abod.py computes it (issue #2827), on UCI Seeds (210 x 7, ReferenceData/seeds.csv).
/// </summary>
/// <remarks>
/// PyOD is not installed in the reference environment, so the expected values come from its formula transcribed
/// into NumPy 2 (with scikit-learn 1.10's NearestNeighbors / KDTree for the fast variant):
/// <code>
/// def wcos(c, a, b):   # pyod.models.abod._wcos
///     ac, bc = a - c, b - c
///     return np.dot(ac, bc) / np.linalg.norm(ac, 2) ** 2 / np.linalg.norm(bc, 2) ** 2
/// def wocs(c, X, ind): # pyod.models.abod._calculate_wocs
///     return np.var([wcos(c, X[a], X[b]) for a, b in itertools.combinations(ind, 2)
///                    if not (np.array_equal(X[a], c) or np.array_equal(X[b], c))])
/// # method='default': decision_scores_[i] = -wocs(X[i], X, all rows but i); decision_function(q) = -wocs(q, X, all rows)
/// # method='fast', n_neighbors=10: decision_scores_[i] = -wocs(X[i], X, NearestNeighbors(10).fit(X).kneighbors()[i]);
/// #   decision_function(q) = -wocs(q, X, KDTree(X).query(q, k=10)[1])
/// </code>
/// The threshold is AiDotNet's contamination rule on the training scores, pyod's
/// <c>threshold_ = np.percentile(decision_scores_, 90)</c>: 0.1 of the way from the 22nd- to the 21st-largest of the 210
/// values (position 0.9 * 209 = 188.1), so the 21 rows above it are PyOD's <c>labels_</c>. The old code took the variance of the plain cosine weighted by 1 / (|PA|^2 |PB|^2) and
/// returned 1 / ABOF; its scores had Spearman 0.007 (ABOD) and 0.08 (FastABOD) with the paper's factor.
/// </remarks>
public class AngleBasedReferenceTests
{
    private static readonly int[] Rows = { 0, 7, 50, 100, 150, 203, 209 };

    // Query that is not a training row
    private static readonly double[] Query = { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 };

    [Fact(Timeout = 120000)]
    public async Task ABOD_Seeds_MatchesPyODDefault()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new ABODDetector<double>();
        detector.Fit(x);

        // decision_scores_ (leave-one-out) equals decision_function on the training rows: the row itself is
        // skipped by the np.array_equal check
        double[] expected =
        {
            -0.03797253022772464, -0.07913433426188857, -0.02406027736323721, -0.017452776374568227,
            -0.05990154480679644, -0.0006927515685049707, -0.05540351313775067,
        };
        var scores = detector.ScoreAnomalies(x);
        AssertRelative(expected, Rows, scores, 1e-9, "ABOD score");
        AssertRelative(new[] { -0.004027463739887429 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "ABOD threshold");

        // PyOD's top 21 by decision_scores_ (Predict flags score > Threshold)
        int[] flagged = { 30, 39, 51, 77, 81, 82, 83, 88, 89, 90, 93, 94, 113, 114, 120, 128, 141, 151, 188, 203, 207 };
        Assert.Equal(flagged, Flagged(detector.Predict(x)));

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { Query[0], Query[1], Query[2], Query[3], Query[4], Query[5], Query[6] } }));
        AssertRelative(new[] { -0.00023727514583127607 }, new[] { 0 }, query, 1e-9, "ABOD query score");
    }

    [Fact(Timeout = 120000)]
    public async Task FastABOD_Seeds_MatchesPyODFast()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new FastABODDetector<double>(k: 10);
        detector.Fit(x);

        // Threshold from decision_scores_ (each row's 10 nearest other rows); the 21 rows above it are PyOD's top 21
        AssertRelative(new[] { -0.20574392286083928 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "FastABOD threshold");

        // decision_function on the training rows: KDTree.query(k=10) returns the row itself, which forms no angle
        double[] expected =
        {
            -4.05190090541711, -17.10620383513631, -1.677516827041684, -2.1259499758182128,
            -4.903217538559974, -0.048147865388284986, -4.4274438857713205,
        };
        AssertRelative(expected, Rows, detector.ScoreAnomalies(x), 1e-9, "FastABOD score");

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { Query[0], Query[1], Query[2], Query[3], Query[4], Query[5], Query[6] } }));
        AssertRelative(new[] { -0.0019527985671720172 }, new[] { 0 }, query, 1e-9, "FastABOD query score");
    }

    [Fact(Timeout = 120000)]
    public async Task FastABOD_AllOtherRowsAsNeighbors_FitsABODThreshold()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;

        // With k = n - 1 every other row is a neighbor, so Fit's leave-one-out scores are ABOD's
        var detector = new FastABODDetector<double>(k: 209);
        detector.Fit(x);
        var abod = new ABODDetector<double>();
        abod.Fit(x);
        AssertRelative(new[] { abod.Threshold }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "FastABOD(k = n - 1) threshold");
    }

    private static int[] Flagged(Vector<double> predictions)
    {
        var flagged = new System.Collections.Generic.List<int>();
        for (int i = 0; i < predictions.Length; i++)
        {
            if (predictions[i] == -1.0)
            {
                flagged.Add(i);
            }
        }

        return flagged.ToArray();
    }

    private static void AssertRelative(double[] expected, int[] rows, Vector<double> actual, double tolerance, string what)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            double got = actual[rows[i]];
            double rel = Math.Abs(got - expected[i]) / Math.Abs(expected[i]);
            Assert.True(rel <= tolerance, $"{what} row {rows[i]}: expected {expected[i]:R}, got {got:R} (relative error {rel:E2})");
        }
    }
}
