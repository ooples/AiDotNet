using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2836: LOCIDetector counted at r and sampled at alpha * r (the paper does the reverse), scored |MDEF|
/// (so points denser than their neighbourhood scored high), left the point out of its own sampling neighbourhood,
/// ignored n_min (KMax) and took its radius range from 100 random pairs. On UCI Seeds it had Spearman 0.40 with
/// the paper's LOCI (Papadimitriou et al. 2003).
/// </summary>
/// <remarks>
/// Expected values from NumPy / SciPy on ReferenceData/seeds.csv, alpha = 0.5, n_min = 20, by the function loci in
/// scripts/reference-fixtures/anomaly_detectors.py, which evaluates the definition at every critical radius of a point:
/// <code>
/// for r in np.union1d(d[p], d[d &gt; 0] / alpha):
///     a = alpha * r
///     within = d[p] &lt;= r                                 # sampling neighbourhood N(p, r), p included
///     if within.sum() &lt; 20: continue
///     c = (d[within] &lt;= a).sum(1)                        # n(q, alpha r), q itself included
///     best = max(best, (c.mean() - (d[p] &lt;= a).sum()) / c.std() if c.std() else 0.0)
/// </code>
/// A query that is not a training row joins the training rows as one more point.
/// </remarks>
public class LOCIReferenceTests
{
    [Fact]
    public void CountingRadiusChangesBetweenNeighbors_AreNotSkipped()
    {
        // At r=6 the pair (2, 5) enters the count, giving [2, 3, 2] around the point at zero.
        // No sampling distance from zero, or twice such a distance, equals six.
        var detector = new LOCIDetector<double>(alpha: 0.5, minNeighbors: 3);
        detector.Fit(new Matrix<double>(new double[,] { { 0 }, { 2 }, { 5 } }));
        Assert.Equal(1 / Math.Sqrt(2), detector.TrainingScores![0], 12);

        // A fourth point adds another critical radius at 196. Counts [3, 4, 4, 3] give a larger score of 1.
        detector.Fit(new Matrix<double>(new double[,] { { 0 }, { 2 }, { 5 }, { 100 } }));
        Assert.Equal(1.0, detector.TrainingScores![0]);
        detector.Fit(new Matrix<double>(new double[,] { { 2 }, { 5 }, { 100 } }));
        Assert.Equal(1.0, detector.ScoreAnomalies(new Matrix<double>(new double[,] { { 0 } }))[0]);
    }

    /// <summary>
    /// The sweep updates sums from radius to radius. The slow way counts everything again at every radius d(a, b) and
    /// d(a, b) / alpha; both must agree in every bit, however the pairs are divided into batches. Whole-number data has many
    /// equal radii and equal rows. Half of the scored rows are new points.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(0.5, 5, true)]
    [InlineData(0.5, 5, false)]
    [InlineData(0.3, 1, true)]
    [InlineData(0.3, 20, false)]
    [InlineData(1.0, 3, true)]
    [InlineData(1.0, 3, false)]
    public async Task Sweep_EqualsCountingAgainAtEveryRadius(double alpha, int minimum, bool whole)
    {
        await Task.Yield();
        var random = new Random(3);
        var x = new Matrix<double>(37, 2);
        var added = new Matrix<double>(20, 2);
        double Next() => whole ? random.Next(6) : random.NextDouble();
        for (int i = 0; i < x.Rows; i++) for (int j = 0; j < 2; j++) x[i, j] = Next();
        for (int i = 0; i < added.Rows; i++) for (int j = 0; j < 2; j++) added[i, j] = i < 10 ? 1.5 * Next() + 0.1 : x[i, j];

        var rows = RowDistances.Create(x);
        var query = rows.Prepare(added);
        var newPoints = Enumerable.Range(0, added.Rows).Select(q => rows.FirstEqual(query, q)).ToArray();
        var expectedTraining = Enumerable.Range(0, x.Rows).Select(p => Slow(x, null, p, alpha, minimum)).ToArray();
        var expected = Enumerable.Range(0, added.Rows).Select(q => newPoints[q] >= 0
            ? expectedTraining[newPoints[q]] : Slow(x, new[] { added[q, 0], added[q, 1] }, x.Rows, alpha, minimum)).ToArray();
        foreach (int batch in new[] { 1, 7, 1 << 20 })
        {
            Assert.Equal(expectedTraining,
                LociSweep.Scores(rows, rows.Fitted, Enumerable.Range(0, x.Rows).ToArray(), alpha, minimum, batch));
            Assert.Equal(expected, LociSweep.Scores(rows, query, newPoints, alpha, minimum, batch));
            Assert.Equal(expected, LociSweep.Scores(rows, query, newPoints, alpha, minimum, batch, new LociSweep.PairOrder(rows)));
        }
    }

    /// <summary>
    /// From about 9,700 rows on, N sum c^2 is above 2^53 and no longer exact in double. The difference of the products must be,
    /// and the quick check must not pass over a ratio that is higher than the best one.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(9000)]
    [InlineData(9741)]
    [InlineData(9743)]
    [InlineData(9999)]
    [InlineData(10001)]
    [InlineData(65537)]
    [InlineData(200000)]
    public async Task Spread_IsExactOnBothSidesOfTheLimitOfDouble(int n)
    {
        await Task.Yield();
        var random = new Random(n);
        for (int round = 0; round < 200; round++)
        {
            // All counts n except a few that are lower by 1 to 3; the last one is the scored point's own
            int few = 1 + random.Next(4);
            var lower = Enumerable.Range(0, few).Select(_ => 1 + random.Next(3)).ToArray();
            System.Numerics.BigInteger size = n, sum = size * n, squares = size * n * n;
            foreach (int by in lower)
            {
                sum -= by;
                squares += (System.Numerics.BigInteger)(n - by) * (n - by) - (System.Numerics.BigInteger)n * n;
            }

            double own = n - lower[few - 1];
            double expected = (double)(size * squares - sum * sum);
            double spread = LociSweep.Spread(n, (double)sum, (double)squares);
            Assert.Equal(expected, spread);

            double above = (double)sum - n * own;
            Assert.True(above > 0);
            double ratio = above / Math.Sqrt(expected);
            double best = ratio * (1.0 - 1e-9);
            var beats = LociSweep.MayBeat(new(n), new((double)sum), new((double)squares), new(own), new(best * best));
            Assert.True(System.Numerics.Vector.EqualsAll(beats, new System.Numerics.Vector<long>(-1)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MoreRowsThanTheSumsHold_AreRefused()
    {
        await Task.Yield();
        var error = Assert.Throws<ArgumentException>(() => new LOCIDetector<double>().Fit(new Matrix<double>(LociSweep.MaxRows + 1, 1)));
        Assert.Contains("sample", error.Message);
    }

    /// <summary>
    /// What scoring needs of the training rows is kept between calls. It must not outlive them, enter the file, or make a row's
    /// score depend on the other rows of the call.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task KeptTrainingPairs_FollowTheTrainingRows(bool allRadii)
    {
        await Task.Yield();
        var random = new Random(5);
        Matrix<double> Random(int count)
        {
            var values = new Matrix<double>(count, 2);
            for (int i = 0; i < count; i++) for (int j = 0; j < 2; j++) values[i, j] = random.NextDouble();
            return values;
        }

        var x = Random(37);
        var other = Random(37);
        var queries = Random(9);
        LOCIDetector<double> New() => new LOCIDetector<double>(minNeighbors: 5, allRadii: allRadii);

        var fitted = New();
        fitted.Fit(x);
        byte[] file = fitted.Serialize();
        var scores = fitted.ScoreAnomalies(queries).ToArray();
        if (allRadii)
        {
            Assert.Equal(Enumerable.Range(0, 9).Select(q => Slow(x, new[] { queries[q, 0], queries[q, 1] }, 37, 0.5, 5)), scores);
        }

        for (int q = 0; q < 9; q++)
        {
            Assert.Equal(scores[q], fitted.ScoreAnomalies(new Matrix<double>(new[,] { { queries[q, 0], queries[q, 1] } }))[0]);
        }

        Assert.Equal(file.Length, fitted.Serialize().Length);

        // A file opened by a detector that was fitted on, and has scored with, other rows
        var opened = New();
        opened.Fit(other);
        Assert.NotEqual(scores, opened.ScoreAnomalies(queries).ToArray());
        opened.Deserialize(file);
        Assert.Equal(scores, opened.ScoreAnomalies(queries).ToArray());

        opened.Fit(other);
        var refitted = New();
        refitted.Fit(other);
        Assert.Equal(refitted.ScoreAnomalies(queries).ToArray(), opened.ScoreAnomalies(queries).ToArray());
    }

    private static double Slow(Matrix<double> x, double[]? joined, int p, double alpha, int minimum)
    {
        var points = Enumerable.Range(0, x.Rows).Select(i => new[] { x[i, 0], x[i, 1] }).ToList();
        if (joined is not null) points.Add(joined);
        double Distance(double[] a, double[] b) => Math.Sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]));
        var d = points.Select(a => points.Select(b => Distance(a, b)).ToArray()).ToArray();
        double best = 0.0;
        foreach (double radius in d.SelectMany(row => row).SelectMany(v => new[] { v, v / alpha }).Distinct())
        {
            // The count includes the points with d / alpha at most r
            var counts = d.Select(row => (double)row.Count(v => v / alpha <= radius)).ToArray();
            var within = Enumerable.Range(0, points.Count).Where(q => d[p][q] <= radius).ToArray();
            double sum = within.Sum(q => counts[q]);
            double spread = within.Length * within.Sum(q => counts[q] * counts[q]) - sum * sum;
            if (within.Length >= minimum && spread > 0.0)
                best = Math.Max(best, (sum - within.Length * counts[p]) / Math.Sqrt(spread));
        }

        return best;
    }

    [Fact(Timeout = 120000)]
    public async Task LOCI_Seeds_MatchesPapadimitriou2003()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new LOCIDetector<double>(alpha: 0.5, minNeighbors: 20, contamination: 0.1);
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 100, 113, 150, 203, 209 };
        double[] expected =
        {
            0.33343397745800996, 0.0, 1.0345566214572854, 0.8979815030753385,
            2.676658363133921, 0.5368348114776563, 3.606106540298309, 1.2052712181409575,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-12 * Math.Max(1.0, Math.Abs(expected[i])),
                $"LOCI row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        // The paper's rule MDEF > 3 sigma_MDEF flags these fifteen rows
        var flagged = new System.Collections.Generic.List<int>();
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > 3.0)
            {
                flagged.Add(i);
            }
        }

        Assert.Equal(new[] { 23, 39, 61, 77, 88, 89, 90, 114, 120, 128, 177, 188, 189, 203, 207 }, flagged.ToArray());
        Assert.True(Math.Abs(detector.Threshold - 2.6423031497092553) <= 1e-12 * 2.33, $"threshold {detector.Threshold:R}");

        var own = new LOCIDetector<double>();
        own.Fit(x);
        Assert.Equal(3.0, own.Threshold);
        Assert.Equal(15, own.Predict(x).ToArray().Count(label => label == -1.0));

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 3.075886946841771) <= 1e-12 * 3.07, $"query {query[0]:R}");

        // A query far beyond the training rows
        var far = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 30.0, 25.0, 0.9, 8.0, 5.0, 12.0, 8.0 } }));
        Assert.True(Math.Abs(far[0] - 14.491376746189438) <= 1e-12 * 14.5, $"far query {far[0]:R}");
    }
}
