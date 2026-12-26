using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// The anomaly detectors and clustering models as a caller gets them who changes no setting but the seed, against PyOD 3.6.10,
/// scikit-learn 1.10.0, isotree, kmedoids and scikit-fuzzy at the same settings (scripts/reference-fixtures/offered_models.py). The
/// detectors score breast cancer data, 367 rows to fit on and 40 new ones; the clusterings group the iris and wine data.
/// </summary>
public class OfferedModelReferenceTests
{
    private const int Seeds = 20;

    private static readonly Lazy<JsonElement> Fixture = new(Load);

    private static readonly Dictionary<string, Func<AnomalyDetectorBase<double>>> Exact = new()
    {
        ["LocalOutlierFactor"] = () => new LocalOutlierFactor<double>(),
        ["KNNDetector"] = () => new KNNDetector<double>(),
        ["COPODDetector"] = () => new COPODDetector<double>(),
        ["ECODDetector"] = () => new ECODDetector<double>(),
        ["HBOSDetector"] = () => new HBOSDetector<double>(),
        ["GMMDetector"] = () => new GMMDetector<double>(),
        ["FastABODDetector"] = () => new FastABODDetector<double>(),
        ["COFDetector"] = () => new COFDetector<double>(),
        ["INFLODetector"] = () => new INFLODetector<double>(),
        ["LoOPDetector"] = () => new LoOPDetector<double>(),
        ["ZScoreDetector"] = () => new ZScoreDetector<double>(),
        ["IQRDetector"] = () => new IQRDetector<double>(),
        ["PercentileDetector"] = () => new PercentileDetector<double>(),
        ["DixonQTestDetector"] = () => new DixonQTestDetector<double>(),
        ["HampelDetector"] = () => new HampelDetector<double>(),
        ["HampelDetector window 21"] = () => new HampelDetector<double>(21),
    };

    private static readonly Dictionary<string, Func<int, AnomalyDetectorBase<double>>> Random = new()
    {
        ["IsolationForest"] = seed => new IsolationForest<double>(contamination: 0.1, randomSeed: seed),
        ["AveragingDetector"] = seed => new AveragingDetector<double>(randomSeed: seed),
        ["MaximumDetector"] = seed => new MaximumDetector<double>(randomSeed: seed),
        ["SUODDetector"] = seed => new SUODDetector<double>(randomSeed: seed),
        ["FeatureBaggingDetector"] = seed => new FeatureBaggingDetector<double>(randomSeed: seed),
        ["LSCPDetector"] = seed => new LSCPDetector<double>(randomSeed: seed),
        ["ExtendedIsolationForest"] = seed => new ExtendedIsolationForest<double>(randomSeed: seed),
        ["FairCutForest"] = seed => new FairCutForest<double>(randomSeed: seed),
    };

    public static IEnumerable<object[]> ExactDetectors() => Exact.Keys.Select(name => new object[] { name });

    public static IEnumerable<object[]> RandomDetectors() => Random.Keys.Select(name => new object[] { name });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(ExactDetectors))]
    public async Task Detector_AtItsDefaults_MatchesTheLibrary(string name)
    {
        await Task.Yield();
        var expected = Fixture.Value.GetProperty("detectors").GetProperty(name);
        var (train, query) = Rows();
        var detector = Exact[name]();
        detector.Fit(train);

        double[] training = Numbers(expected.GetProperty("train")), scores = Numbers(expected.GetProperty("query"));
        AssertClose(training, (detector.TrainingScores ?? throw new InvalidOperationException()).ToArray(), name + " training row");
        AssertClose(scores, detector.ScoreAnomalies(query).ToArray(), name + " new row");
        var threshold = expected.GetProperty("threshold");
        if (threshold.ValueKind == JsonValueKind.Null) return;
        double limit = threshold.GetDouble();
        AssertClose(new[] { limit }, new[] { detector.Threshold }, name + " threshold");
        Assert.Equal(scores.Select(score => score > limit ? -1.0 : 1.0), detector.Predict(query).ToArray());
    }

    /// <summary>
    /// Twenty seeds against those of the library: the mean score of every row and the mean threshold within five standard errors,
    /// and as much variation between seeds.
    /// </summary>
    [Theory(Timeout = 600000)]
    [MemberData(nameof(RandomDetectors))]
    public async Task RandomizedDetector_AtItsDefaults_ScoresLikeTheLibrary(string name)
    {
        await Task.Yield();
        var expected = Fixture.Value.GetProperty("forests").GetProperty(name);
        double[] mean = Numbers(expected.GetProperty("mean")), sd = Numbers(expected.GetProperty("sd"));
        int referenceSeeds = expected.GetProperty("seeds").GetInt32();
        var (train, query) = Rows();
        var runs = Enumerable.Range(0, Seeds).Select(seed =>
        {
            // Seeds far apart: an ensemble derives those of its members by counting on from its own
            var detector = Random[name](1000 * seed);
            detector.Fit(train);
            return (detector.TrainingScores ?? throw new InvalidOperationException()).ToArray()
                .Concat(detector.ScoreAnomalies(query).ToArray()).Append(detector.Threshold).ToArray();
        }).ToArray();

        var wrong = new List<string>();
        double ours = 0, reference = 0;
        for (int i = 0; i < mean.Length; i++)
        {
            double average = runs.Average(run => run[i]);
            double variance = runs.Sum(run => (run[i] - average) * (run[i] - average)) / (Seeds - 1);
            ours += variance;
            reference += sd[i] * sd[i];
            double error = Math.Sqrt(variance / Seeds + sd[i] * sd[i] / referenceSeeds);
            if (Math.Abs(average - mean[i]) > 5 * error + 1e-9)
                wrong.Add($"{(i == mean.Length - 1 ? "threshold" : "row " + i)}: {average:G6}, library {mean[i]:G6}, standard error {error:G3}");
        }

        Assert.True(wrong.Count == 0, $"{name}: {wrong.Count} of {mean.Length} differ. {string.Join("; ", wrong.Take(8))}");
        Assert.InRange(Math.Sqrt(ours / reference), 0.7, 1.4);
    }

    /// <summary>Rosner's test for each column, with scipy's t quantiles: exactly the rows it declares outliers are labelled.</summary>
    [Fact(Timeout = 120000)]
    public async Task GeneralizedEsd_AtItsDefaults_FlagsTheRowsOfRosnersTest()
    {
        await Task.Yield();
        var (train, _) = Rows();
        var detector = new GESDDetector<double>();
        detector.Fit(train);
        double[] labels = (detector.TrainingLabels ?? throw new InvalidOperationException()).ToArray();
        Assert.Equal(Fixture.Value.GetProperty("esdFlagged").EnumerateArray().Select(row => row.GetInt32()),
            Enumerable.Range(0, labels.Length).Where(i => labels[i] == -1.0));
    }

    /// <summary>
    /// The objective a clustering reaches at its defaults, over ten seeds: the median is no worse than all but the worst twentieth of
    /// the library's runs with the same settings.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData("KMeans")]
    [InlineData("MiniBatchKMeans")]
    [InlineData("BisectingKMeans")]
    [InlineData("KMedoids")]
    [InlineData("CLARANS")]
    [InlineData("FuzzyCMeans")]
    [InlineData("GaussianMixtureModel")]
    public async Task Clustering_AtItsDefaults_ReachesTheLibrarysObjective(string name)
    {
        await Task.Yield();
        foreach (string data in new[] { "iris", "wine" })
        {
            var x = Table(data);
            var expected = Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("objectives").GetProperty(name);
            double[] reached = Enumerable.Range(0, 10).Select(seed => Objective(name, x, seed)).OrderBy(v => v).ToArray();
            double median = (reached[4] + reached[5]) / 2, worst = expected.GetProperty("p95").GetDouble();
            Assert.True(median <= worst + 1e-3 * Math.Abs(worst),
                $"{name} on {data}: median {median:R} of {string.Join(", ", reached.Select(v => v.ToString("G6")))}; {expected}");
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("AffinityPropagation")]
    [InlineData("DBSCAN")]
    [InlineData("HDBSCAN")]
    [InlineData("OPTICS")]
    public async Task Clustering_AtItsDefaults_GivesScikitLearnsLabels(string name)
    {
        await Task.Yield();
        foreach (string data in new[] { "iris", "wine" })
        {
            var x = Table(data);
            double[] expected = Numbers(Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("labels").GetProperty(name));
            ClusteringBase<double> model = name switch
            {
                "AffinityPropagation" => new AffinityPropagation<double>(new AffinityPropagationOptions<double> { Seed = 401 }),
                "DBSCAN" => new DBSCAN<double>(new DBSCANOptions<double> { Seed = 401 }),
                "HDBSCAN" => new HDBSCAN<double>(new HDBSCANOptions<double> { Seed = 401 }),
                _ => new OPTICS<double>(new OPTICSOptions<double> { Seed = 401 }),
            };
            double[] labels = model.FitPredict(x).ToArray();
            int wrong = Mismatches(expected, labels);
            Assert.True(wrong == 0, $"{name} on {data}: {wrong} rows in another cluster than in scikit-learn");
        }
    }

    /// <summary>Row groups: k-means for 2 to 8 groups, and the number with the highest mean silhouette, as with scikit-learn.</summary>
    [Fact(Timeout = 300000)]
    public async Task KMeans_NumberOfGroupsBySilhouette_IsScikitLearns()
    {
        await Task.Yield();
        foreach (string data in new[] { "iris", "wine" })
        {
            var x = Table(data);
            var expected = Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("groups");
            double[] inertia = Numbers(expected.GetProperty("inertia")), silhouette = Numbers(expected.GetProperty("silhouette"));
            int best = 0;
            double highest = double.NegativeInfinity;
            double[] labels = Array.Empty<double>();
            for (int k = 2; k <= 8; k++)
            {
                var model = new KMeans<double>(new KMeansOptions<double> { NumClusters = k, Seed = 401 });
                var found = model.FitPredict(x);
                double score = new SilhouetteScore<double>().Compute(x, found);

                // The library's value is its best of 200 starts. Ten starts may end next to it, and then have another silhouette.
                double reached = Convert.ToDouble(model.Inertia);
                Assert.InRange(reached, inertia[k - 2] * (1 - 1e-6), inertia[k - 2] * 1.02);
                if (reached <= inertia[k - 2] * (1 + 1e-6)) Assert.Equal(silhouette[k - 2], score, 1e-6);
                if (score <= highest) continue;
                (best, highest, labels) = (k, score, found.ToArray());
            }

            Assert.Equal(expected.GetProperty("best").GetInt32(), best);
            Assert.Equal(0, Mismatches(Numbers(expected.GetProperty("labels")), labels));
        }
    }

    /// <summary>
    /// A model keeps its options in a field of its own and in the base class. In a copy those were two objects, so a seed set through
    /// GetOptions did not reach the training and two copies trained with it differed.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("FuzzyCMeans")]
    [InlineData("XMeans")]
    [InlineData("GMeans")]
    [InlineData("KMedoids")]
    [InlineData("KMeans")]
    [InlineData("MiniBatchKMeans")]
    [InlineData("BisectingKMeans")]
    [InlineData("CLARANS")]
    [InlineData("GaussianMixtureModel")]
    public async Task SeedSetOnACopyOrLoadedModel_ReachesItsTraining(string name)
    {
        await Task.Yield();
        var x = Table("wine");
        ClusteringBase<double> Seeded(ClusteringBase<double> model)
        {
            model.GetOptions().Seed = 20;
            model.Train(x);
            return model;
        }

        var trained = Create(name, null);
        trained.Train(x);
        var loaded = Create(name, null);
        loaded.Deserialize(trained.Serialize());
        double[] expected = Seeded(Create(name, null)).Predict(x).ToArray();
        Assert.Equal(expected, Seeded((ClusteringBase<double>)trained.DeepCopy()).Predict(x).ToArray());
        Assert.Equal(expected, Seeded(loaded).Predict(x).ToArray());
    }

    private static ClusteringBase<double> Create(string name, int? seed) => name switch
    {
        "KMeans" => new KMeans<double>(new KMeansOptions<double> { Seed = seed }),
        "MiniBatchKMeans" => new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double> { Seed = seed }),
        "BisectingKMeans" => new BisectingKMeans<double>(new BisectingKMeansOptions<double> { Seed = seed }),
        "KMedoids" => new KMedoids<double>(new KMedoidsOptions<double> { Seed = seed }),
        "CLARANS" => new CLARANS<double>(new CLARANSOptions<double> { Seed = seed }),
        "FuzzyCMeans" => new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { Seed = seed }),
        "GaussianMixtureModel" => new GaussianMixtureModel<double>(new GMMOptions<double> { Seed = seed }),
        "XMeans" => new XMeans<double>(new XMeansOptions<double> { Seed = seed }),
        "GMeans" => new GMeans<double>(new GMeansOptions<double> { Seed = seed }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
    };

    // Lower is better: what the method itself minimizes, computed from its answer
    private static double Objective(string name, Matrix<double> x, int seed)
    {
        var model = Create(name, seed);
        double[] labels = model.FitPredict(x).ToArray();
        switch (name)
        {
            case "GaussianMixtureModel":
                return -((GaussianMixtureModel<double>)model).LowerBound / x.Rows;
            case "FuzzyCMeans":
            {
                var memberships = ((FuzzyCMeans<double>)model).MembershipMatrix;
                var centers = model.ClusterCenters ?? throw new InvalidOperationException();
                double sum = 0;
                for (int i = 0; i < x.Rows; i++)
                    for (int c = 0; c < centers.Rows; c++) sum += memberships[i, c] * memberships[i, c] * Squared(x, i, centers, c);
                return sum;
            }

            case "KMedoids" or "CLARANS":
            {
                var medoids = model.ClusterCenters ?? throw new InvalidOperationException();
                return Enumerable.Range(0, x.Rows)
                    .Sum(i => Math.Sqrt(Enumerable.Range(0, medoids.Rows).Min(c => Squared(x, i, medoids, c))));
            }

            default:
            {
                double sum = 0;
                foreach (var members in Enumerable.Range(0, x.Rows).GroupBy(i => labels[i]))
                {
                    int[] rows = members.ToArray();
                    for (int j = 0; j < x.Columns; j++)
                    {
                        double mean = rows.Average(i => x[i, j]);
                        sum += rows.Sum(i => (x[i, j] - mean) * (x[i, j] - mean));
                    }
                }

                return sum;
            }
        }
    }

    private static double Squared(Matrix<double> x, int row, Matrix<double> centers, int center)
        => Enumerable.Range(0, x.Columns).Sum(j => (x[row, j] - centers[center, j]) * (x[row, j] - centers[center, j]));

    // Rows whose cluster is not the one paired with theirs. Every cluster has one partner; noise (-1) pairs with noise.
    private static int Mismatches(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var forward = new Dictionary<double, double> { [-1] = -1 };
        var back = new Dictionary<double, double> { [-1] = -1 };
        int wrong = 0;
        foreach (var pair in expected.Zip(actual, (e, a) => (e, a)).GroupBy(p => p).OrderByDescending(g => g.Count()))
        {
            var (e, a) = pair.Key;
            if (!forward.ContainsKey(e) && !back.ContainsKey(a)) (forward[e], back[a]) = (a, e);
            if (!forward.TryGetValue(e, out double partner) || partner != a) wrong += pair.Count();
        }

        return wrong;
    }

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(expected[i])),
                $"{what} {i}: expected {expected[i]:R}, got {actual[i]:R}");
        }
    }

    private static (Matrix<double> Train, Matrix<double> Query) Rows()
    {
        int columns = Fixture.Value.GetProperty("columns").GetInt32();
        return (ToMatrix(Fixture.Value.GetProperty("train"), columns), ToMatrix(Fixture.Value.GetProperty("query"), columns));
    }

    private static Matrix<double> Table(string name)
    {
        var data = Fixture.Value.GetProperty("clusterings").GetProperty(name);
        return ToMatrix(data.GetProperty("rows"), data.GetProperty("columns").GetInt32());
    }

    private static Matrix<double> ToMatrix(JsonElement rows, int columns)
    {
        double[] values = Numbers(rows);
        var matrix = new Matrix<double>(values.Length / columns, columns);
        for (int i = 0; i < values.Length; i++) matrix[i / columns, i % columns] = values[i];
        return matrix;
    }

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static JsonElement Load()
    {
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", "offered_models_reference.json");
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            foreach (string path in new[] { Path.Combine(dir.FullName, relative), Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative) })
            {
                if (File.Exists(path)) return JsonDocument.Parse(File.ReadAllText(path)).RootElement.Clone();
            }
        }

        throw new FileNotFoundException(relative);
    }
}
