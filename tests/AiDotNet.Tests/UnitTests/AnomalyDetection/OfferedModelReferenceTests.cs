using System.IO.Compression;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Clustering.SemiSupervised;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// The anomaly detectors and clustering models as a caller gets them who changes no setting but the seed, against PyOD 3.6.10,
/// scikit-learn 1.10.0, statsmodels, kmedoids and scikit-fuzzy at the same settings (scripts/reference-fixtures/offered_models.py). The
/// detectors score breast cancer data, 367 rows to fit on and 40 new ones; the clusterings group the iris and wine data.
/// </summary>
public class OfferedModelReferenceTests
{
    private const int Seeds = 20;
    private const int GroupSeeds = 60;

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
        ["DBSCANDetector"] = () => new DBSCANDetector<double>(),
        ["DixonQTestDetector"] = () => new DixonQTestDetector<double>(),
        ["HampelDetector"] = () => new HampelDetector<double>(),
        ["HampelDetector window 21"] = () => new HampelDetector<double>(21),
    };

    private static readonly Dictionary<string, Func<int, AnomalyDetectorBase<double>>> Randomized = new()
    {
        ["IsolationForest"] = seed => new IsolationForest<double>(contamination: 0.1, randomSeed: seed),
        ["AveragingDetector"] = seed => new AveragingDetector<double>(randomSeed: seed),
        ["MaximumDetector"] = seed => new MaximumDetector<double>(randomSeed: seed),
        ["SUODDetector"] = seed => new SUODDetector<double>(randomSeed: seed),
        ["FeatureBaggingDetector"] = seed => new FeatureBaggingDetector<double>(randomSeed: seed),
        ["LSCPDetector"] = seed => new LSCPDetector<double>(randomSeed: seed),
        ["ExtendedIsolationForest"] = seed => new ExtendedIsolationForest<double>(randomSeed: seed),
        ["FairCutForest"] = seed => new FairCutForest<double>(randomSeed: seed),
        ["KMeansDetector"] = seed => new KMeansDetector<double>(randomSeed: seed),
        ["CBLOFDetector as PyOD"] = seed => new CBLOFDetector<double>(randomSeed: seed, useWeights: false, firstBoundary: false),
        ["CBLOFDetector"] = seed => new CBLOFDetector<double>(randomSeed: seed),
        ["LDCOFDetector"] = seed => new LDCOFDetector<double>(new LDCOFDetectorOptions { Seed = seed }),
    };

    public static IEnumerable<object[]> ExactDetectors() => Exact.Keys.Select(name => new object[] { name });

    public static IEnumerable<object[]> RandomDetectors() => Randomized.Keys.Select(name => new object[] { name });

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
            var detector = Randomized[name](1000 * seed);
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

    /// <summary>
    /// Deep SVDD and DAGMM with their papers' settings, against the same networks in PyTorch (neural_detectors.py): the mean area under
    /// the ROC curve on the training rows within four standard errors. Weights differ between frameworks, so rows are not compared.
    /// </summary>
    [Theory(Timeout = 1800000)]
    [InlineData("DeepSVDDDetector", 10)]
    public async Task NeuralDetector_AtItsDefaults_FindsWhatThePytorchVersionFinds(string name, int seeds)
    {
        await Task.Yield();
        double[] expected = Numbers(Fixture.Value.GetProperty("neural").GetProperty(name));
        double[] truth = Numbers(Fixture.Value.GetProperty("truth"));
        var (train, _) = Rows();
        double[] areas = Enumerable.Range(1, seeds).Select(seed =>
        {
            AnomalyDetectorBase<double> detector = name == "DAGMMDetector"
                ? new DAGMMDetector<double>(randomSeed: seed)
                : new DeepSVDDDetector<double>(randomSeed: seed);
            detector.Fit(train);
            double[] scores = (detector.TrainingScores ?? detector.ScoreAnomalies(train)).ToArray();
            double[] anomalies = scores.Where((_, i) => truth[i] == 1).ToArray(), normal = scores.Where((_, i) => truth[i] == 0).ToArray();
            return anomalies.Average(a => normal.Average(b => a > b ? 1.0 : a == b ? 0.5 : 0.0));
        }).ToArray();
        static double Variance(double[] v) => v.Sum(a => (a - v.Average()) * (a - v.Average())) / (v.Length - 1);
        double error = Math.Sqrt(Variance(areas) / areas.Length + Variance(expected) / expected.Length);
        Assert.True(Math.Abs(areas.Average() - expected.Average()) <= 4 * error,
            $"{name}: {areas.Average():F4}, PyTorch {expected.Average():F4}, standard error {error:F4}; {string.Join(", ", areas.Select(a => a.ToString("F3")))}");
    }

    /// <summary>
    /// The Nile flow, scored by pandas' rolling window, statsmodels' STL, and the lowest conditional sum of squares of an ARIMA
    /// (least squares on the lags without moving average terms, the best of many starts with them).
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("MovingAverageDetector 20", 1e-9)]
    [InlineData("STLDetector 2 25", 1e-9)]
    [InlineData("ARIMADetector 2 1 0", 1e-6)]
    [InlineData("ARIMADetector 5 1 0", 1e-6)]
    [InlineData("STLDetector 7 15", 1e-9)]
    [InlineData("MatrixProfileDetector 12", 1e-9)]
    [InlineData("MatrixProfileDetector 50", 1e-9)]
    [InlineData("ARIMADetector 2 1 2", 1e-6)]
    public async Task SeriesDetector_ScoresLikeTheLibrary(string name, double tolerance)
    {
        await Task.Yield();
        var series = Fixture.Value.GetProperty("series");
        var rows = ToMatrix(series.GetProperty("values"), 1);
        double[] expected = Numbers(series.GetProperty("scores").GetProperty(name));
        AnomalyDetectorBase<double> detector = name switch
        {
            "MovingAverageDetector 20" => new MovingAverageDetector<double>(windowSize: 20),
            "STLDetector 2 25" => new STLDetector<double>(2, 25),
            "ARIMADetector 2 1 0" => new ARIMADetector<double>(2, 1, 0),
            "ARIMADetector 5 1 0" => new ARIMADetector<double>(5, 1, 0),
            // The rest are the detectors' defaults, and a shorter length
            "STLDetector 7 15" => new STLDetector<double>(),
            "MatrixProfileDetector 12" => new MatrixProfileDetector<double>(12),
            "MatrixProfileDetector 50" => new MatrixProfileDetector<double>(),
            _ => new ARIMADetector<double>(),
        };
        detector.Fit(rows);
        double[] scores = detector.ScoreAnomalies(rows).ToArray();
        Assert.Equal(expected.Length, scores.Length);
        for (int i = 0; i < scores.Length; i++) Assert.Equal(expected[i], scores[i], tolerance * Math.Max(1.0, expected[i]));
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
    /// The objective a clustering reaches at its defaults, over thirty seeds against fifty or more of the library: the mean is no worse
    /// by more than four standard errors.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData("KMeans")]
    [InlineData("MiniBatchKMeans")]
    [InlineData("BisectingKMeans")]
    [InlineData("KMedoids")]
    [InlineData("CLARANS")]
    [InlineData("FuzzyCMeans")]
    [InlineData("GaussianMixtureModel")]
    [InlineData("SelfOrganizingMap")]
    [InlineData("OnlineKMeans")]
    [InlineData("COPKMeans")]
    [InlineData("SeededKMeans")]
    public async Task Clustering_AtItsDefaults_ReachesTheLibrarysObjective(string name)
    {
        await Task.Yield();
        foreach (string data in new[] { "iris", "wine" })
        {
            var x = Table(data);
            var expected = Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("objectives").GetProperty(name);
            double[] reached = Enumerable.Range(0, 30).Select(seed => Objective(name, x, seed)).ToArray();
            double average = reached.Average(), spread = reached.Sum(v => (v - average) * (v - average)) / (reached.Length - 1);
            double mean = expected.GetProperty("mean").GetDouble(), sd = expected.GetProperty("sd").GetDouble();
            double error = Math.Sqrt(spread / reached.Length + sd * sd / expected.GetProperty("seeds").GetInt32());
            Assert.True(average <= mean + 4 * error + 1e-4 * Math.Abs(mean),
                $"{name} on {data}: mean {average:R}, standard error {error:G3}, of {string.Join(", ", reached.Select(v => v.ToString("G6")))}; {expected}");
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
            var reference = Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("labels");
            ClusteringBase<double> model = name switch
            {
                "AffinityPropagation" => new AffinityPropagation<double>(new AffinityPropagationOptions<double> { Seed = 401 }),
                "DBSCAN" => new DBSCAN<double>(new DBSCANOptions<double> { Seed = 401 }),
                "HDBSCAN" => new HDBSCAN<double>(new HDBSCANOptions<double> { Seed = 401 }),
                _ => new OPTICS<double>(new OPTICSOptions<double> { Seed = 401 }),
            };
            double[] labels = model.FitPredict(x).ToArray();
            int wrong = Mismatches(Numbers(reference.GetProperty(name)), labels);

            // Where distances tie, scikit-learn's HDBSCAN gives one of two answers, depending on the order of the rows
            if (reference.TryGetProperty(name + " other row order", out var other)) wrong = Math.Min(wrong, Mismatches(Numbers(other), labels));
            Assert.True(wrong == 0, $"{name} on {data}: {wrong} rows in another cluster than in scikit-learn");
        }
    }

    /// <summary>
    /// G-means against the paper's algorithm (Hamerly and Elkan 2003) with scikit-learn's k-means: the same centers and groups, also
    /// with a cluster of two rows, which is too small to be tested.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task GMeans_AtItsDefaults_IsThePapersAlgorithm()
    {
        await Task.Yield();
        foreach (string data in new[] { "iris", "wine" })
        {
            var x = Table(data);
            var far = new Matrix<double>(x.Rows + 2, x.Columns);
            for (int i = 0; i < far.Rows; i++)
                for (int j = 0; j < x.Columns; j++) far[i, j] = i < x.Rows ? x[i, j] : 100.0 + i - x.Rows;
            foreach (var (key, rows) in new[] { ("rows", x), ("withFarPair", far) })
            {
                var expected = Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("gMeans").GetProperty(key);
                double[][] theirs = expected.GetProperty("centers").EnumerateArray().Select(Numbers).ToArray();
                var model = new GMeans<double>();
                double[] labels = model.FitPredict(rows).ToArray();
                var centers = model.ClusterCenters ?? throw new InvalidOperationException();
                Assert.Equal(theirs.Length, centers.Rows);
                Assert.Equal(0, Mismatches(Numbers(expected.GetProperty("labels")), labels));
                foreach (double[] center in theirs)
                    Assert.True(Enumerable.Range(0, centers.Rows).Min(c =>
                        Enumerable.Range(0, x.Columns).Max(j => Math.Abs(centers[c, j] - center[j]))) < 1e-9, $"{data}, {key}: a center differs");
            }
        }
    }

    /// <summary>Without seeds the centers start at different rows: three rows far apart always make three groups.</summary>
    [Fact(Timeout = 60000)]
    public async Task SeededKMeans_WithoutSeeds_StartsAtDifferentRows()
    {
        await Task.Yield();
        var x = new Matrix<double>(new double[,] { { 0, 0 }, { 10, 0 }, { 0, 10 } });
        for (int seed = 0; seed < 50; seed++)
            Assert.Equal(3, new SeededKMeans<double>(new SeededKMeansOptions<double> { Seed = seed }).FitPredict(x).ToArray().Distinct().Count());
    }

    /// <summary>Row groups: k-means with ten starts for 2 to 8 groups, and the number with the highest mean silhouette, as with scikit-learn.</summary>
    [Fact(Timeout = 300000)]
    public async Task KMeans_NumberOfGroupsBySilhouette_IsScikitLearns()
    {
        await Task.Yield();
        foreach (string data in new[] { "iris", "wine" })
        {
            var x = Table(data);
            var expected = Fixture.Value.GetProperty("clusterings").GetProperty(data).GetProperty("groups");
            double[] inertia = Numbers(expected.GetProperty("inertia")), silhouette = Numbers(expected.GetProperty("silhouette"));
            double[] mean = Numbers(expected.GetProperty("mean")), sd = Numbers(expected.GetProperty("sd"));
            int best = 0;
            double highest = double.NegativeInfinity;
            double[] labels = Array.Empty<double>();
            for (int k = 2; k <= 8; k++)
            {
                var model = new KMeans<double>(new KMeansOptions<double> { NumClusters = k, NumInitializations = 10, Seed = 401 });
                var found = model.FitPredict(x);
                double score = new SilhouetteScore<double>().Compute(x, found);

                // Only the library's best grouping has the reference silhouette, and ten starts do not always reach it. Over the seeds
                // the inertia averages what the library's 1000 seeds average.
                if (Math.Abs(Convert.ToDouble(model.Inertia) - inertia[k - 2]) <= 1e-6 * inertia[k - 2])
                    Assert.Equal(silhouette[k - 2], score, 1e-6);
                var reached = Enumerable.Range(0, GroupSeeds).Select(seed =>
                {
                    var other = new KMeans<double>(new KMeansOptions<double> { NumClusters = k, NumInitializations = 10, Seed = seed });
                    other.Train(x);
                    return Convert.ToDouble(other.Inertia);
                }).ToArray();
                double ours = reached.Average(), spread = reached.Sum(v => (v - ours) * (v - ours)) / (GroupSeeds - 1);
                double error = Math.Sqrt(spread / GroupSeeds + sd[k - 2] * sd[k - 2] / 1000);
                Assert.True(Math.Abs(ours - mean[k - 2]) <= 5 * error + 1e-6 * mean[k - 2],
                    $"{data}, {k} groups: mean inertia {ours}, {mean[k - 2]} in scikit-learn, standard error {error}");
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

    /// <summary>
    /// A copy and a loaded detector train on as the original does. The LSTM's weights came from the shared generator instead of the
    /// detector's own, so every training gave another network, and its learning rate was not used.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("LSTMDetector")]
    [InlineData("NBEATSDetector")]
    [InlineData("AnomalyTransformerDetector")]
    public async Task NeuralSeriesDetector_TrainsTheSameAfterLoadingAndCopying(string name)
    {
        await Task.Yield();
        var rows = ToMatrix(Fixture.Value.GetProperty("series").GetProperty("values"), 1);
        AnomalyDetectorBase<double> New(double learningRate = 0.01) => name switch
        {
            "LSTMDetector" => new LSTMDetector<double>(hiddenDim: 8, epochs: 5, learningRate: learningRate, randomSeed: 401),
            "NBEATSDetector" => new NBEATSDetector<double>(hiddenDim: 8, epochs: 5, learningRate: learningRate, randomSeed: 401),
            _ => new AnomalyTransformerDetector<double>(modelDim: 16, seqLength: 24, epochs: 2, learningRate: learningRate, randomSeed: 401),
        };
        double[] Train(AnomalyDetectorBase<double> detector)
        {
            detector.Fit(rows);
            return detector.ScoreAnomalies(rows).ToArray();
        }

        var original = New();
        double[] first = Train(original);
        Assert.Equal(first, Train(New()));
        Assert.NotEqual(first, Train(New(0.001)));

        var loaded = New();
        loaded.Deserialize(original.Serialize());
        var copy = (AnomalyDetectorBase<double>)original.DeepCopy();
        double[] again = Train(original);
        Assert.Equal(again, Train(copy));
        Assert.Equal(again, Train(loaded));
    }

    /// <summary>
    /// A saved and loaded model and a copy give the scores, threshold and labels of the original, for the training rows and for new ones,
    /// at the default settings. Only DAGMM trains shorter here, and the Anomaly Transformer and the matrix profile use shorter windows.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("ARIMADetector", 1)]
    [InlineData("AnomalyTransformerDetector", 1)]
    [InlineData("AveragingDetector", 2)]
    [InlineData("BayesianDetector", 2)]
    [InlineData("CBLOFDetector", 2)]
    [InlineData("COFDetector", 2)]
    [InlineData("COPODDetector", 2)]
    [InlineData("ChiSquareDetector", 2)]
    [InlineData("DAGMMDetector", 2)]
    [InlineData("DBSCANDetector", 2)]
    [InlineData("DeepSVDDDetector", 2)]
    [InlineData("DixonQTestDetector", 2)]
    [InlineData("ECODDetector", 2)]
    [InlineData("EllipticEnvelopeDetector", 2)]
    [InlineData("ExtendedIsolationForest", 2)]
    [InlineData("FairCutForest", 2)]
    [InlineData("FastABODDetector", 2)]
    [InlineData("FeatureBaggingDetector", 2)]
    [InlineData("GESDDetector", 2)]
    [InlineData("GMMDetector", 2)]
    [InlineData("GrubbsTestDetector", 2)]
    [InlineData("HDBSCANDetector", 2)]
    [InlineData("HampelDetector", 2)]
    [InlineData("INFLODetector", 2)]
    [InlineData("IQRDetector", 2)]
    [InlineData("IsolationForest", 2)]
    [InlineData("KMeansDetector", 2)]
    [InlineData("KNNDetector", 2)]
    [InlineData("KernelPCADetector", 2)]
    [InlineData("LDCOFDetector", 2)]
    [InlineData("LSCPDetector", 2)]
    [InlineData("LSTMDetector", 1)]
    [InlineData("LoOPDetector", 2)]
    [InlineData("LocalOutlierFactor", 2)]
    [InlineData("MADDetector", 2)]
    [InlineData("MatrixProfileDetector", 1)]
    [InlineData("MaximumDetector", 2)]
    [InlineData("MovingAverageDetector", 1)]
    [InlineData("NBEATSDetector", 1)]
    [InlineData("PCADetector", 2)]
    [InlineData("PercentileDetector", 2)]
    [InlineData("RobustPCADetector", 2)]
    [InlineData("STLDetector", 1)]
    [InlineData("SUODDetector", 2)]
    [InlineData("SeasonalHybridESDDetector", 1)]
    [InlineData("SpectralResidualDetector", 1)]
    [InlineData("ZScoreDetector", 2)]
    [InlineData("AffinityPropagation", 2)]
    [InlineData("BisectingKMeans", 2)]
    [InlineData("CLARANS", 2)]
    [InlineData("COPKMeans", 2)]
    [InlineData("DBSCAN", 2)]
    [InlineData("FuzzyCMeans", 2)]
    [InlineData("GMeans", 2)]
    [InlineData("GaussianMixtureModel", 2)]
    [InlineData("HDBSCAN", 2)]
    [InlineData("KMeans", 2)]
    [InlineData("KMedoids", 2)]
    [InlineData("MiniBatchKMeans", 2)]
    [InlineData("OPTICS", 2)]
    [InlineData("OnlineKMeans", 2)]
    [InlineData("SeededKMeans", 2)]
    [InlineData("SelfOrganizingMap", 2)]
    [InlineData("XMeans", 2)]
    public async Task SavedLoadedAndCopied_GivesTheSameAnswers(string name, int columns)
    {
        await Task.Yield();
        Matrix<double> Data(double shift)
        {
            var rows = new Matrix<double>(60, columns);
            for (int i = 0; i < rows.Rows; i++)
                for (int j = 0; j < columns; j++)
                    rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i + 3 * (i % 3) + (i % 16 == 7 ? 6 : 0) + shift * (j + 1);
            return rows;
        }

        var train = Data(0);
        var query = Data(0.15);
        if (NewDefault(name) is AnomalyDetectorBase<double> detector)
        {
            detector.Fit(train);
            var read = (AnomalyDetectorBase<double>)NewDefault(name);
            read.Deserialize(detector.Serialize());
            foreach (var other in new[] { read, (AnomalyDetectorBase<double>)detector.DeepCopy() })
            {
                Assert.Equal(detector.Threshold, other.Threshold);
                foreach (var rows in new[] { train, query })
                {
                    Assert.Equal(detector.ScoreAnomalies(rows).ToArray(), other.ScoreAnomalies(rows).ToArray());
                    Assert.Equal(detector.Predict(rows).ToArray(), other.Predict(rows).ToArray());
                }
            }

            return;
        }

        var clustering = (ClusteringBase<double>)NewDefault(name);
        clustering.GetOptions().Seed = 401;
        clustering.Train(train);
        var loaded = (ClusteringBase<double>)NewDefault(name);
        loaded.Deserialize(clustering.Serialize());
        foreach (var other in new[] { loaded, (ClusteringBase<double>)clustering.DeepCopy() })
            foreach (var rows in new[] { train, query })
                Assert.Equal(clustering.Predict(rows).ToArray(), other.Predict(rows).ToArray());
    }

    private static object NewDefault(string name)
    {
        if (name == "DAGMMDetector") return new DAGMMDetector<double>(epochs: 20);
        if (name == "AnomalyTransformerDetector") return new AnomalyTransformerDetector<double>(seqLength: 24);
        if (name == "MatrixProfileDetector") return new MatrixProfileDetector<double>(12);
        var type = typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
            .Single(candidate => candidate.IsPublic && candidate.IsGenericTypeDefinition && candidate.Name == name + "`1"
                && candidate.Namespace?.StartsWith("AiDotNet.NeuralNetworks", StringComparison.Ordinal) != true)
            .MakeGenericType(typeof(double));
        var constructor = type.GetConstructors().First(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional));
        return constructor.Invoke(System.Reflection.BindingFlags.OptionalParamBinding, null,
            constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);
    }

    /// <summary>
    /// The settings a caller gets, one by one, where a value is a decision: the paper's, or the reference implementation's if the paper
    /// gives none.
    /// </summary>
    [Fact]
    public void Defaults_AreThoseOfThePaperOrTheReferenceImplementation()
    {
        // scikit-learn's n_init='auto': one start with k-means++, more with random centers
        Assert.Equal(1, new KMeansOptions<double>().NumInitializations);
        Assert.Equal(10, new KMeansOptions<double> { InitMethod = KMeansInitMethod.Random }.NumInitializations);
        Assert.Equal(4, new KMeansOptions<double> { InitMethod = KMeansInitMethod.Random, NumInitializations = 4 }.NumInitializations);
        var miniBatch = new MiniBatchKMeansOptions<double>();
        Assert.Equal((1, 100, 0.0, 1024, 10), (miniBatch.NumInitializations, miniBatch.MaxIterations, miniBatch.Tolerance,
            miniBatch.BatchSize, miniBatch.MaxNoImprovement));
        Assert.Equal(3, new MiniBatchKMeansOptions<double> { InitMethod = KMeansInitMethod.Random }.NumInitializations);
        var mixture = new GMMOptions<double>();
        Assert.Equal((1, 100, 1e-3), (mixture.NumInitializations, mixture.MaxIterations, mixture.Tolerance));
        Assert.Equal(KMedoidsInit.Build, new KMedoidsOptions<double>().Init); // Kaufman and Rousseeuw (1990)
        Assert.Equal(2, new CLARANSOptions<double>().NumLocal); // Ng and Han (1994)
    }

    /// <summary>
    /// The gradients DAGMM trains its networks with (Zong et al. 2018, Eq. 7: energy and covariance penalty, through the mixture), against
    /// central differences.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task DagmmMixtureGradients_AreTheDerivativesOfTheObjective()
    {
        await Task.Yield();
        const int rows = 12, width = 3, components = 2;
        var random = new Random(7);
        double[] z = Enumerable.Range(0, rows * width).Select(_ => 2 * random.NextDouble() - 1).ToArray();
        double[] first = Enumerable.Range(0, rows).Select(_ => 0.1 + 0.8 * random.NextDouble()).ToArray();
        double[] gamma = first.SelectMany(v => new[] { v, 1 - v }).ToArray();
        var (byZ, byGamma) = DAGMMDetector<double>.MixtureGradients(
            new Tensor<double>(new[] { rows, width }, new Vector<double>(z)), new Tensor<double>(new[] { rows, components }, new Vector<double>(gamma)));
        AssertDerivative(z, byZ.ToArray(), values => MixtureObjective(values, gamma, rows, width, components));
        AssertDerivative(gamma, byGamma.ToArray(), values => MixtureObjective(z, values, rows, width, components));

        static void AssertDerivative(double[] at, double[] gradient, Func<double[], double> objective)
        {
            for (int i = 0; i < at.Length; i++)
            {
                double[] up = (double[])at.Clone(), down = (double[])at.Clone();
                up[i] += 1e-5;
                down[i] -= 1e-5;
                Assert.Equal((objective(up) - objective(down)) / 2e-5, gradient[i], 1e-5);
            }
        }
    }

    // 0.1 mean E(z) + 0.005 sum 1 / sigma_kjj, written out from the paper's Eq. 5 to 7, with 1e-6 on the covariance diagonals
    private static double MixtureObjective(double[] z, double[] gamma, int rows, int width, int components)
    {
        var densities = new double[rows];
        double penalty = 0;
        for (int k = 0; k < components; k++)
        {
            double size = Enumerable.Range(0, rows).Sum(i => gamma[i * components + k]);
            double[] mean = Enumerable.Range(0, width)
                .Select(j => Enumerable.Range(0, rows).Sum(i => gamma[i * components + k] * z[i * width + j]) / size).ToArray();
            var sigma = new Matrix<double>(width, width);
            for (int a = 0; a < width; a++)
            {
                for (int b = 0; b < width; b++)
                {
                    sigma[a, b] = Enumerable.Range(0, rows).Sum(i => gamma[i * components + k] * (z[i * width + a] - mean[a])
                        * (z[i * width + b] - mean[b])) / size + (a == b ? 1e-6 : 0);
                }

                penalty += 1 / sigma[a, a];
            }

            // Gaussian elimination gives the determinant and sigma^-1 d
            for (int i = 0; i < rows; i++)
            {
                var m = new double[width, width + 1];
                for (int a = 0; a < width; a++)
                {
                    for (int b = 0; b < width; b++) m[a, b] = sigma[a, b];
                    m[a, width] = z[i * width + a] - mean[a];
                }

                double determinant = 1, distance = 0;
                for (int p = 0; p < width; p++)
                {
                    determinant *= m[p, p];
                    distance += m[p, width] * m[p, width] / m[p, p];
                    for (int a = p + 1; a < width; a++)
                    {
                        double factor = m[a, p] / m[p, p];
                        for (int b = p; b <= width; b++) m[a, b] -= factor * m[p, b];
                    }
                }

                densities[i] += size / rows * Math.Exp(-0.5 * distance) / Math.Sqrt(Math.Pow(2 * Math.PI, width) * determinant);
            }
        }

        return 0.1 * densities.Average(density => -Math.Log(density)) + 0.005 * penalty;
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
        "SelfOrganizingMap" => new SelfOrganizingMap<double>(new SOMOptions<double> { Seed = seed }),
        "OnlineKMeans" => new OnlineKMeans<double>(new OnlineKMeansOptions<double> { Seed = seed }),
        "COPKMeans" => new COPKMeans<double>(new COPKMeansOptions<double> { Seed = seed }),
        "SeededKMeans" => new SeededKMeans<double>(new SeededKMeansOptions<double> { Seed = seed }),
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

    /// <summary>
    /// Files that package 0.238.0-beta.20261223.4 (commit a7fa169184c) wrote, one per detector and clustering at its default settings,
    /// with the threshold, scores and labels they gave there. They give the same now, also saved again and copied. None is refused.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(PackageFiles))]
    public async Task PackageFile_AnswersAsBefore(string name)
    {
        await Task.Yield();
        var saved = Package.Files.GetProperty(name);
        int columns = saved.GetProperty("Columns").GetInt32();
        var rows = Package.Rows(columns, 0);
        var query = Package.Rows(columns, 0.15);
        byte[] file = Package.Unzip(saved.GetProperty("Gzip").GetBytesFromBase64());

        if (Package.Create(name) is AnomalyDetectorBase<double> detector)
        {
            detector.Deserialize(file);
            var again = (AnomalyDetectorBase<double>)Package.Create(name);
            again.Deserialize(detector.Serialize());
            foreach (var model in new[] { detector, again, (AnomalyDetectorBase<double>)detector.DeepCopy() })
            {
                Package.AssertClose(Package.Number(saved.GetProperty("Threshold")), model.Threshold, "threshold");
                Package.AssertClose(Package.Numbers(saved, "Scores"), model.ScoreAnomalies(rows).ToArray(), "scores");
                Package.AssertClose(Package.Numbers(saved, "QueryScores"), model.ScoreAnomalies(query).ToArray(), "scores of new rows");
                Assert.Equal(Package.Numbers(saved, "Labels"), model.Predict(rows).ToArray());
                Assert.Equal(Package.Numbers(saved, "QueryLabels"), model.Predict(query).ToArray());
            }

            return;
        }

        var clustering = (ClusteringBase<double>)Package.Create(name);
        clustering.Deserialize(file);
        var restored = (ClusteringBase<double>)Package.Create(name);
        restored.Deserialize(clustering.Serialize());
        foreach (var model in new[] { clustering, restored, (ClusteringBase<double>)clustering.DeepCopy() })
        {
            Assert.Equal(Package.Numbers(saved, "Labels"), model.Predict(rows).ToArray());
            Assert.Equal(Package.Numbers(saved, "QueryLabels"), model.Predict(query).ToArray());
        }
    }

    /// <summary>
    /// The LSTM of that version drew its weights from the shared generator and ignored its learning rate. Its file scores as it did there
    /// (above), and training it on gives the loaded detector, its copy and a second load the same scores.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task OldLstmFile_TrainsOnTheSameAsItsCopy()
    {
        await Task.Yield();
        byte[] file = Package.Unzip(Package.Files.GetProperty("LSTMDetector").GetProperty("Gzip").GetBytesFromBase64());
        var rows = Package.Rows(1, 0);
        var loaded = (AnomalyDetectorBase<double>)Package.Create("LSTMDetector");
        loaded.Deserialize(file);
        var second = (AnomalyDetectorBase<double>)Package.Create("LSTMDetector");
        second.Deserialize(file);
        var copy = (AnomalyDetectorBase<double>)loaded.DeepCopy();
        double[][] scores = new[] { loaded, second, copy }.Select(detector =>
        {
            detector.Fit(rows);
            return detector.ScoreAnomalies(rows).ToArray();
        }).ToArray();
        Assert.All(scores[0], score => Assert.True(score >= 0 && score < double.PositiveInfinity));
        Assert.Equal(scores[0], scores[1]);
        Assert.Equal(scores[0], scores[2]);
    }

    /// <summary>Trained again, a detector from such a file follows the present rule, and is saved, loaded and copied like a new one.</summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(PackageDetectorsWithoutNetwork))]
    public async Task PackageFile_TrainedAgain_IsSavedAndCopied(string name)
    {
        await Task.Yield();
        var saved = Package.Files.GetProperty(name);
        var rows = Package.Rows(saved.GetProperty("Columns").GetInt32(), 0);
        var detector = (AnomalyDetectorBase<double>)Package.Create(name);
        detector.Deserialize(Package.Unzip(saved.GetProperty("Gzip").GetBytesFromBase64()));
        detector.Fit(rows);
        double[] scores = detector.ScoreAnomalies(rows).ToArray();
        var read = (AnomalyDetectorBase<double>)Package.Create(name);
        read.Deserialize(detector.Serialize());
        foreach (var other in new[] { read, (AnomalyDetectorBase<double>)detector.DeepCopy() })
        {
            Assert.Equal(detector.Threshold, other.Threshold);
            Assert.Equal(scores, other.ScoreAnomalies(rows).ToArray());
        }
    }

    /// <summary>
    /// On rows with one decimal many distances are equal, and their last bit decides which row is the k-th neighbour. A FastABOD file of
    /// the package keeps the order of that version: the root of the squares added column by column, in the type of the file, and the
    /// first row on ties. That rule is written out here, for the training scores (threshold) as well as for new rows.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task PackageFastAbod_KeepsItsNeighboursAmongEqualDistances(bool single)
    {
        await Task.Yield();
        const int Neighbours = 10;
        var random = new Random(71);
        double[][] Table(int count) => Enumerable.Range(0, count)
            .Select(_ => Enumerable.Range(0, 4).Select(_ => Math.Round(4.0 * random.NextDouble(), 1)).ToArray()).ToArray();
        double Value(double value) => single ? (float)value : value;
        double[][] train = Table(150).Select(row => row.Select(Value).ToArray()).ToArray();
        double[][] query = Table(60).Select(row => row.Select(Value).ToArray()).ToArray();

        double Distance(double[] p, double[] q)
        {
            if (!single) return Math.Sqrt(p.Zip(q, (u, v) => (u - v) * (u - v)).Aggregate(0.0, (sum, square) => sum + square));
            float total = 0;
            for (int j = 0; j < p.Length; j++)
            {
                float difference = (float)((float)p[j] - (float)q[j]);
                total = (float)(total + (float)(difference * difference));
            }

            return (float)Math.Sqrt(total);
        }

        double Dot(double[] p, double[] a, double[] b) => Enumerable.Range(0, p.Length).Sum(j => (a[j] - p[j]) * (b[j] - p[j]));
        double Expected(double[] point, int self)
        {
            double[][] near = Enumerable.Range(0, train.Length).Where(i => i != self).OrderBy(i => Distance(train[i], point)).Take(Neighbours)
                .Select(i => train[i]).Where(row => Dot(point, row, row) > 0).ToArray();
            var values = new List<double>();
            for (int a = 0; a < near.Length; a++)
                for (int b = a + 1; b < near.Length; b++)
                    values.Add(Dot(point, near[a], near[b]) / (Dot(point, near[a], near[a]) * Dot(point, near[b], near[b])));
            double mean = values.Average();
            return -values.Average(value => (value - mean) * (value - mean));
        }

        double[] sorted = train.Select((row, i) => Expected(row, i)).OrderBy(score => score).ToArray();
        double position = 0.9 * (sorted.Length - 1);
        int lower = (int)position;
        double threshold = sorted[lower] + (position - lower) * (sorted[lower + 1] - sorted[lower]);
        double[] expected = query.Select(row => Expected(row, -1)).ToArray();
        if (single) Compare<float>(1e-3);
        else Compare<double>(1e-9);

        void Compare<T>(double tolerance)
        {
            Matrix<T> Rows(double[][] table)
            {
                var rows = new Matrix<T>(table.Length, 4);
                for (int i = 0; i < table.Length; i++)
                    for (int j = 0; j < 4; j++)
                        rows[i, j] = (T)Convert.ChangeType(table[i][j], typeof(T), System.Globalization.CultureInfo.InvariantCulture);
                return rows;
            }

            // What such a file holds, and what is done with it when it is read
            const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;
            var old = new FastABODDetector<T>();
            old.Fit(Rows(train));
            typeof(FastABODDetector<T>).GetField("_scoresPilesHighest", Hidden)!.SetValue(old, true);
            typeof(AnomalyDetectorBase<T>).GetField("_threshold", Hidden)!.SetValue(old, Convert.ChangeType(threshold, typeof(T)));
            typeof(FastABODDetector<T>).GetMethod("FindNeighborCount", Hidden)!.Invoke(old, null);
            Assert.Equal(Neighbours, old.K);

            var again = new FastABODDetector<T>();
            again.Deserialize(old.Serialize());
            foreach (var detector in new[] { old, again, (FastABODDetector<T>)old.DeepCopy() })
            {
                double[] actual = detector.ScoreAnomalies(Rows(query)).ToArray().Select(score => Convert.ToDouble(score)).ToArray();
                for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i] / expected[i], 1.0 - tolerance, 1.0 + tolerance);
            }

            var present = new FastABODDetector<T>(Neighbours);
            present.Fit(Rows(train));
            double[] other = present.ScoreAnomalies(Rows(query)).ToArray().Select(score => Convert.ToDouble(score)).ToArray();
            Assert.Contains(other.Zip(expected, (u, v) => Math.Abs(u / v - 1.0)), difference => difference > tolerance);
        }
    }

    public static IEnumerable<object[]> PackageFiles() => Package.Files.EnumerateObject()
        .Where(entry => entry.Value.TryGetProperty("Gzip", out _)).Select(entry => new object[] { entry.Name });

    public static IEnumerable<object[]> PackageDetectorsWithoutNetwork()
    {
        string[] networks = { "AnomalyTransformerDetector", "DAGMMDetector", "DeepSVDDDetector", "LSTMDetector", "NBEATSDetector" };
        return PackageFiles().Where(row => !networks.Contains((string)row[0]) && Package.Create((string)row[0]) is AnomalyDetectorBase<double>);
    }

    private static class Package
    {
        internal static JsonElement Files => Fixture.Value.GetProperty("savedByPackage");

        internal static void AssertClose(double[] expected, double[] actual, string what)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) AssertClose(expected[i], actual[i], $"{what}, row {i}");
        }

        internal static void AssertClose(double expected, double actual, string what)
            => Assert.True(expected.Equals(actual) || Math.Abs(expected - actual) <= 1e-9 * Math.Max(1.0, Math.Abs(expected)),
                $"{what}: {expected:R} in the old version, now {actual:R}");

        internal static double[] Numbers(JsonElement saved, string property) => saved.GetProperty(property).EnumerateArray().Select(Number).ToArray();

        // JSON has no infinity: those are strings
        internal static double Number(JsonElement value) => value.ValueKind == JsonValueKind.String
            ? double.Parse(value.GetString() ?? "", System.Globalization.CultureInfo.InvariantCulture)
            : value.GetDouble();

        internal static object Create(string name)
        {
            var definition = typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
                .Single(type => type.IsGenericTypeDefinition && type.IsPublic && type.Name == name + "`1");
            var constructor = definition.MakeGenericType(typeof(double)).GetConstructors()
                .First(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional));
            return constructor.Invoke(BindingFlags.OptionalParamBinding, null,
                constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);
        }

        internal static Matrix<double> Rows(int columns, double shift)
        {
            var rows = new Matrix<double>(48, columns);
            for (int i = 0; i < rows.Rows; i++)
                for (int j = 0; j < columns; j++)
                    rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i + (3 * (i % 3) + (i % 16 == 7 ? 6 : 0)) + shift * (j + 1);
            return rows;
        }

        internal static byte[] Unzip(byte[] data)
        {
            using var stream = new GZipStream(new MemoryStream(data, writable: false), CompressionMode.Decompress);
            using var bytes = new MemoryStream();
            stream.CopyTo(bytes);
            return bytes.ToArray();
        }
    }
}
