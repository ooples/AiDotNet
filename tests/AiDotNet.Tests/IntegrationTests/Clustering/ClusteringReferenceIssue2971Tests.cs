using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SemiSupervised;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Clustering.Subspace;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// Regression tests for issue #2971: SUBCLU prediction on the training matrix, COP-KMeans as Wagstaff et al.
/// (2001) state it, OnlineKMeans with Sculley's per-center rate, and DENCLUE's assignment rule in Predict.
/// </summary>
public class ClusteringReferenceIssue2971Tests
{
    /// <summary>Deterministic uniform value in [0, 1) for index i.</summary>
    private static double Uniform(int i)
    {
        double v = Math.Sin(i * 12.9898 + 78.233) * 43758.5453;
        return v - Math.Floor(v);
    }

    /// <summary>Deterministic standard normal draw (Box-Muller on two uniforms).</summary>
    private static double Gaussian(int i)
    {
        double a = Math.Max(Uniform(2 * i + 1), 1e-12);
        double b = Uniform(2 * i + 2);
        return Math.Sqrt(-2.0 * Math.Log(a)) * Math.Cos(2.0 * Math.PI * b);
    }

    /// <summary>n rows; row i belongs to blob i % centers.Length.</summary>
    private static Matrix<double> Blobs(double[,] centers, double std, int n)
    {
        int k = centers.GetLength(0);
        var x = new Matrix<double>(n, 2);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = centers[i % k, 0] + std * Gaussian(2 * i);
            x[i, 1] = centers[i % k, 1] + std * Gaussian(2 * i + 1);
        }

        return x;
    }

    private static int[] ToInts(Vector<double> labels) => labels.ToArray().Select(v => (int)Math.Round(v)).ToArray();

    [Fact(Timeout = 120000)]
    public async Task SUBCLU_PredictOnTrainingMatrix_EqualsLabels()
    {
        await Task.Yield();

        // Standardized by hand, because the values below are for z-scores and SUBCLU uses the rows as they are.
        var raw = Blobs(new double[,] { { 10, 10 }, { 16, 10 }, { 13, 15 } }, 0.8, 150);
        var x = ClusteringTensorOps.StandardizeColumns(raw, out _, out _);
        var model = new SUBCLU<double>(new SUBCLUOptions<double> { Seed = 1 });
        model.Train(x);

        var labels = ToInts(model.Labels ?? throw new InvalidOperationException("no labels"));
        var onSame = ToInts(model.Predict(x));
        var onCopy = ToInts(model.Predict(x.Clone()));

        // The same values must get the same labels whether or not they are the very matrix Train saw.
        Assert.Equal(onCopy, onSame);

        // ELKI 0.8.0 SUBCLU (epsilon 0.5, minpts 5) on the z-scored matrix finds exactly three clusters in the full
        // subspace [1, 2], one per blob (rows i % 3), with no noise and nothing left in the 1-D subspaces. (ELKI's
        // SUBCLU shares one mutable distance object across its DBSCAN calls and returned a different, fragmented
        // result on each run; with a fresh SubspaceEuclideanDistance per subspace it gives this result every time,
        // and plain ELKI DBSCAN on [1, 2] gives the same three clusters.)
        Assert.Equal(3, model.NumClusters);
        Assert.DoesNotContain(-1, labels);
        for (int blob = 0; blob < 3; blob++)
        {
            var blobLabels = Enumerable.Range(0, 150).Where(i => i % 3 == blob).Select(i => labels[i]).Distinct().ToArray();
            Assert.Single(blobLabels);
        }

        Assert.Equal(3, labels.Distinct().Count());

        // Before the fix 141 of 150 rows differed from Labels; the blobs are more than epsilon apart, so every
        // training row is within epsilon of a core point of its own cluster only.
        Assert.Equal(labels, onSame);
    }

    // Overlapping blobs with disjoint must-link pairs inside a blob and cannot-link pairs across blobs. The pairs
    // share no point, so their transitive closure is the pairs themselves.
    private static Matrix<double> ConstrainedData(out List<(int, int)> mustLink, out List<(int, int)> cannotLink)
    {
        var x = Blobs(new double[,] { { 0, 0 }, { 4, 0 }, { 2, 3.5 } }, 1.5, 150);
        mustLink = new List<(int, int)>();
        for (int i = 0; i < 60; i += 6) mustLink.Add((i, i + 3));
        for (int i = 1; i < 60; i += 9) mustLink.Add((i, i + 6));
        cannotLink = new List<(int, int)>();
        for (int i = 90; i < 120; i += 4) cannotLink.Add((i, i + 1));
        return x;
    }

    private static double SquaredDistance(Matrix<double> x, int row, Matrix<double> centers, int c)
    {
        double dx = x[row, 0] - centers[c, 0];
        double dy = x[row, 1] - centers[c, 1];
        return dx * dx + dy * dy;
    }

    [Fact(Timeout = 120000)]
    public async Task COPKMeans_Result_IsAFixedPointOfWagstaffsFreshAssignmentPass()
    {
        await Task.Yield();
        var x = ConstrainedData(out var mustLink, out var cannotLink);
        int n = x.Rows;

        // Wagstaff et al. (2001): each pass starts with every point unassigned and checks a point only against the
        // points already assigned in that pass. (The pip package active-semi-supervised-clustering 0.0.1 is not an
        // oracle here: its must-link check reads `labels[j] > 0`, so a must-link to cluster 0 is never enforced, and
        // 179 of 200 seeded runs on this data end with a violated must-link.) A converged run must reproduce its own
        // labels under that pass.
        // Keeping the previous pass's labels (the old loop) freezes must-linked groups, and its result is such a
        // fixed point in under 10% of starts, so five seeds all passing rules it out.
        foreach (int seed in new[] { 1, 2, 3, 4, 5 })
        {
            var model = new COPKMeans<double>(new COPKMeansOptions<double>
            {
                NumClusters = 3, Seed = seed, NumInitializations = 1, MaxIterations = 300,
                MustLink = mustLink, CannotLink = cannotLink
            });
            model.Train(x);
            var labels = ToInts(model.Labels ?? throw new InvalidOperationException("no labels"));
            var centers = model.ClusterCenters ?? throw new InvalidOperationException("no centers");

            var fresh = Enumerable.Repeat(-1, n).ToArray();
            for (int i = 0; i < n; i++)
            {
                int best = -1;
                double bestDistance = double.PositiveInfinity;
                for (int c = 0; c < 3; c++)
                {
                    bool violates = mustLink.Any(p => (p.Item1 == i && fresh[p.Item2] >= 0 && fresh[p.Item2] != c)
                                                      || (p.Item2 == i && fresh[p.Item1] >= 0 && fresh[p.Item1] != c))
                                    || cannotLink.Any(p => (p.Item1 == i && fresh[p.Item2] == c)
                                                           || (p.Item2 == i && fresh[p.Item1] == c));
                    double distance = SquaredDistance(x, i, centers, c);
                    if (!violates && distance < bestDistance)
                    {
                        best = c;
                        bestDistance = distance;
                    }
                }

                fresh[i] = best;
            }

            Assert.Equal(fresh, labels);
            Assert.Equal(0, model.ConstraintViolations);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task COPKMeans_NumInitializations_KeepsTheLowestInertiaRun()
    {
        await Task.Yield();
        var x = ConstrainedData(out var mustLink, out var cannotLink);

        double Inertia(COPKMeans<double> model)
        {
            var labels = ToInts(model.Labels ?? throw new InvalidOperationException("no labels"));
            var centers = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
            return labels.Select((c, i) => SquaredDistance(x, i, centers, c)).Sum();
        }

        // The first of the ten starts is the single start (same seed, same random stream), so the best of ten can
        // never be worse; on these overlapping blobs most single starts end in a worse local minimum.
        int strictlyBetter = 0;
        for (int seed = 1; seed <= 10; seed++)
        {
            var single = new COPKMeans<double>(new COPKMeansOptions<double>
            {
                NumClusters = 3, Seed = seed, NumInitializations = 1, MustLink = mustLink, CannotLink = cannotLink
            });
            var multi = new COPKMeans<double>(new COPKMeansOptions<double>
            {
                NumClusters = 3, Seed = seed, NumInitializations = 10, MustLink = mustLink, CannotLink = cannotLink
            });
            single.Train(x);
            multi.Train(x);
            double one = Inertia(single);
            double best = Inertia(multi);
            Assert.True(best <= one + 1e-9, $"seed {seed}: best of 10 starts {best} is worse than one start {one}.");
            if (best < one - 1e-6) strictlyBetter++;
        }

        Assert.True(strictlyBetter > 0, "NumInitializations had no effect on any seed.");
    }

    [Fact(Timeout = 120000)]
    public async Task OnlineKMeans_OnePass_CentersAreTheRunningMeans_AsInSculley()
    {
        await Task.Yield();

        // Far-apart blobs: every point of a blob joins that blob's center during the single pass, so with Sculley's
        // per-center rate 1/v[c] (scikit-learn MiniBatchKMeans with batch_size=1) each center ends exactly at the
        // mean of its blob. The old shared rate of 0.01 left the centers a fraction of the way there.
        var blobCenters = new double[,] { { 0, 0 }, { 20, 0 }, { 10, 17 } };
        var x = Blobs(blobCenters, 0.8, 150);
        var options = new OnlineKMeansOptions<double> { NumClusters = 3, Seed = 7 };
        var model = new OnlineKMeans<double>(options);
        model.Train(x);
        var centers = model.ClusterCenters ?? throw new InvalidOperationException("no centers");

        // scikit-learn 1.10.0: sklearn.cluster._kmeans._mini_batch_step (MiniBatchKMeans' update) applied to each row
        // in order as a batch of one, with zero initial counts and no reassignment. The result is the same from any
        // start that separates the blobs (each center's first point resets it), and equals each blob's mean.
        double[,] sklearnCenters =
        {
            { -0.03710808340347427, -0.07502201609377815 },
            { 20.039141261369277, 0.11126487428896184 },
            { 10.0624643328419, 16.934608008438566 },
        };
        for (int blob = 0; blob < 3; blob++)
        {
            int nearest = Enumerable.Range(0, 3)
                .OrderBy(c => Math.Pow(centers[c, 0] - sklearnCenters[blob, 0], 2) + Math.Pow(centers[c, 1] - sklearnCenters[blob, 1], 2))
                .First();
            Assert.Equal(sklearnCenters[blob, 0], centers[nearest, 0], 9);
            Assert.Equal(sklearnCenters[blob, 1], centers[nearest, 1], 9);
        }

        // Train fits from scratch: a second Train on the same instance gives the same centers as a fresh model.
        model.Train(x);
        var again = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
        Assert.Equal(150, model.TotalPointsSeen);
        for (int c = 0; c < 3; c++)
        {
            Assert.Equal(centers[c, 0], again[c, 0], 12);
            Assert.Equal(centers[c, 1], again[c, 1], 12);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Denclue_Predict_OnTrainingRows_EqualsLabels_IncludingNoise()
    {
        await Task.Yield();

        // Three tight blobs plus ten isolated points on a wide ring. A hand-written DENCLUE (mean-shift hill
        // climbing, attractor density below MinDensity = noise, attractors within 0.1 merged) gives 3 clusters and
        // marks exactly the ten ring points as noise; nearest-attractor assignment instead gave every ring point a
        // cluster.
        var blobs = Blobs(new double[,] { { 10, 10 }, { 16, 10 }, { 13, 15 } }, 0.8, 150);
        var x = new Matrix<double>(160, 2);
        for (int i = 0; i < 150; i++)
        {
            x[i, 0] = blobs[i, 0];
            x[i, 1] = blobs[i, 1];
        }

        for (int j = 0; j < 10; j++)
        {
            double angle = 2 * Math.PI * j / 10;
            x[150 + j, 0] = 13 + 12 * Math.Cos(angle);
            x[150 + j, 1] = 11.7 + 12 * Math.Sin(angle);
        }

        var model = new Denclue<double>(new DenclueOptions<double> { Bandwidth = 1, Seed = 1 });
        model.Train(x);
        var labels = ToInts(model.Labels ?? throw new InvalidOperationException("no labels"));

        Assert.Equal(3, model.NumClusters);
        Assert.Equal(Enumerable.Range(150, 10).ToArray(), labels.Select((l, i) => (l, i)).Where(p => p.l < 0).Select(p => p.i).ToArray());

        var predicted = ToInts(model.Predict(x.Clone()));
        Assert.Equal(labels, predicted);

        // The centers are in the data's units: each one sits near a blob center, not near its z-score.
        var centers = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
        foreach (var (cx, cy) in new[] { (10.0, 10.0), (16.0, 10.0), (13.0, 15.0) })
        {
            double nearest = Enumerable.Range(0, centers.Rows)
                .Min(c => Math.Sqrt(Math.Pow(centers[c, 0] - cx, 2) + Math.Pow(centers[c, 1] - cy, 2)));
            Assert.True(nearest < 0.6, $"no cluster center near ({cx}, {cy}); closest is {nearest} away.");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Denclue_LabelsFollowTheFinalAttractors_SoPredictReproducesThem()
    {
        await Task.Yield();

        // One hill-climbing step leaves the three rows at attractors of about 0.4, 1.6 and 1. Row 1
        // opens a second cluster; row 2's denser attractor then replaced cluster 0's representative, which lies
        // within the merge threshold of row 1's attractor. Labels kept row 1 in cluster 1 while Predict, using the
        // final attractors, put it in cluster 0.
        var x = new Matrix<double>(new double[,] { { 0 }, { 2 }, { 1 } });
        var model = new Denclue<double>(new DenclueOptions<double>
        {
            Bandwidth = 0.8, AttractorMergeThreshold = 0.8, MinDensity = 0.01, MaxIterations = 1
        });
        model.Train(x);
        var labels = ToInts(model.Labels ?? throw new InvalidOperationException("no labels"));
        Assert.Equal(labels, ToInts(model.Predict(x.Clone())));
    }

    [Fact(Timeout = 60000)]
    public async Task COPKMeans_NonPositiveMaxIterations_IsRejected()
    {
        await Task.Yield();

        // With no assignment pass the labels used to come back all 0 and the model marked trained.
        var x = new Matrix<double>(new double[,] { { 0 }, { 10 } });
        var model = new COPKMeans<double>(new COPKMeansOptions<double> { NumClusters = 2, MaxIterations = 0, Seed = 1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Train(x));
    }
}
