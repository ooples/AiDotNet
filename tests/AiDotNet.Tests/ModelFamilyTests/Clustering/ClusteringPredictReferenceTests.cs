using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tests.ModelFamilyTests.Base.Reference;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

/// <summary>
/// The cases of issues #2822-#2825 against the answers of the reference libraries, from
/// ReferenceData/clustering_predict_reference.json (scripts/reference-fixtures/clustering_predict.py): fitted labels
/// with the options the issues used, and the assignment of new points by each algorithm's own rule. Cluster ids are
/// matched to the reference's through the training rows, which must agree exactly first.
/// </summary>
public class ClusteringPredictReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Clustering", "ReferenceData", "clustering_predict_reference.json"))));

    /// <summary>#2822: DBSCAN's default Epsilon (0.5) and MinPoints (5) are used as set, not replaced by an estimate.</summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_DefaultOptions_UseTheConfiguredEpsilon()
    {
        await Task.Yield();
        var (data, reference, _, _) = Load("DBSCAN.Defaults");
        var model = new DBSCAN<double>();
        var labels = Fit(model, data);

        Assert.Equal(205, reference.Count(l => l < 0));
        AssertSameLabels("DBSCAN.Defaults", reference, labels);
    }

    /// <summary>#2822, #2825: a new point joins the cluster of the nearest core point within Epsilon, otherwise noise.</summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_Predict_AssignsByCorePointWithinEpsilon()
    {
        await Task.Yield();
        var model = new DBSCAN<double>(new DBSCANOptions<double> { Epsilon = 0.8, MinPoints = 5 });
        AssertPredictMatchesReference("DBSCAN.Predict", model);
    }

    /// <summary>#2825: a new point joins the cluster of the nearest clustered point whose core distance reaches it.</summary>
    [Fact(Timeout = 120000)]
    public async Task OPTICS_Predict_AssignsByCoreDistanceReach()
    {
        await Task.Yield();
        var model = new OPTICS<double>(new OPTICSOptions<double>
        {
            MinSamples = 10, ExtractionMethod = OPTICSExtractionMethod.Xi, Xi = 0.01,
            MinClusterSizeFraction = 0.1, PredecessorCorrection = true
        });
        AssertPredictMatchesReference("OPTICS.Predict", model);
    }

    /// <summary>
    /// #2823: with default options on the raw Seeds rows, affinity propagation keeps all 11 exemplars scikit-learn
    /// finds (it once merged some, and once standardized the rows); #2825: new points go to the nearest exemplar.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task AffinityPropagation_DefaultOptions_KeepEveryExemplar()
    {
        await Task.Yield();
        var model = new AffinityPropagation<double>();
        AssertPredictMatchesReference("AffinityPropagation.Defaults", model);
        Assert.Equal(11, model.NumClusters);
        var exemplars = ((JArray)Case("AffinityPropagation.Defaults")["exemplars"]!).Select(v => (int)v).ToArray();
        Assert.Equal(exemplars.OrderBy(i => i), model.ExemplarIndices!.OrderBy(i => i));
    }

    /// <summary>
    /// #2823: XMeans with default options on the raw Seeds rows reports the clusters its BIC splits produce: the
    /// median over seeds 0..9 of the cluster count, and of the rows differing from the reference's seed-0 labels, lies
    /// within the 5th..95th percentile of pyclustering's seeds 1..50.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task XMeans_DefaultOptions_KeepTheClustersItsSplitsProduce()
    {
        await Task.Yield();
        var (data, reference, _, _) = Load("XMeans.Defaults");
        var json = Case("XMeans.Defaults");
        var clusters = new double[SeedDistribution.AiDotNetSeedCount];
        var mismatches = SeedDistribution.Measure(seed =>
        {
            var model = new XMeans<double>(new XMeansOptions<double> { Seed = seed });
            var labels = Fit(model, data);
            clusters[seed] = labels.Distinct().Count();
            Assert.Equal(model.NumClusters, labels.Distinct().Count());
            return ClusteringReference.MismatchedRows(reference, labels);
        });

        SeedDistribution.AssertMedianWithinReferenceInterval("XMeans.Defaults, clusters", clusters,
            ((JArray)json["perSeedClusters"]!).Select(v => (double)v).ToArray());
        SeedDistribution.AssertMedianWithinReferenceInterval("XMeans.Defaults, rows differing from the anchor",
            mismatches, ((JArray)json["perSeed"]!).Select(v => (double)v).ToArray());
    }

    /// <summary>
    /// #2824: on three separated Gaussian blobs HDBSCAN finds the three clusters and no noise, as scikit-learn does;
    /// #2825: new points are labelled as hdbscan's approximate_predict labels them.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task HDBSCAN_ThreeBlobs_NoNoiseAndApproximatePredict()
    {
        await Task.Yield();
        var model = new HDBSCAN<double>();
        var labels = AssertPredictMatchesReference("HDBSCAN.Blobs", model);
        Assert.Equal(0, labels.Count(l => l < 0));
        Assert.Equal(3, labels.Distinct().Count());
    }

    /// <summary>#2825: a new point walks the bisection tree, as scikit-learn's BisectingKMeans.predict does.</summary>
    [Fact(Timeout = 120000)]
    public async Task BisectingKMeans_Predict_WalksTheBisectionTree()
    {
        await Task.Yield();
        var model = new BisectingKMeans<double>(new BisectingKMeansOptions<double>
        {
            NumClusters = 3, NumBisectionTrials = 5, ClusterSelection = BisectionClusterSelection.Largest, Seed = 0
        });
        AssertPredictMatchesReference("BisectingKMeans.Tree", model);
    }

    /// <summary>#2825: a new point joins the cluster of its nearest representative point (Guha et al. 1998).</summary>
    [Fact(Timeout = 120000)]
    public async Task CURE_Predict_AssignsByNearestRepresentative()
    {
        await Task.Yield();
        var model = new CURE<double>(new CUREOptions<double> { NumClusters = 3, NumRepresentatives = 5, ShrinkFactor = 0.3 });
        AssertPredictMatchesReference("CURE.Predict", model);
    }

    public static IEnumerable<object[]> DefaultClusterers() => new[]
    {
        new object[] { "HDBSCAN" }, new object[] { "CURE" }, new object[] { "CLIQUE" },
        new object[] { "AffinityPropagation" }, new object[] { "ConsensusClustering" }, new object[] { "XMeans" },
        new object[] { "BisectingKMeans" }, new object[] { "OPTICS" }, new object[] { "DBSCAN" },
    };

    /// <summary>
    /// #2825: trained through IFullModel.Train(x, y), Predict on a copy of the training rows returns the model's own
    /// Labels (scikit-learn's predict(X) equals labels_), for the nine models the issue lists, with default options on
    /// the raw Seeds rows.
    /// </summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(DefaultClusterers))]
    public async Task Predict_OnTrainingRows_ReturnsTheFittedLabels(string name)
    {
        await Task.Yield();
        var model = Default(name);
        var data = Dataset("seeds_raw");
        var labels = Fit(model, data);
        AssertKeepsLabels(name, model, data, labels);
    }

    /// <summary>A file without the training rows gives the same answers for them, together and one at a time.</summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(DefaultClusterers))]
    [InlineData("AgglomerativeClustering")]
    [InlineData("SpectralClustering")]
    public async Task Predict_OnTrainingRows_ReturnsTheFittedLabelsAfterReopening(string name)
    {
        await Task.Yield();
        var model = Default(name);
        var data = Dataset("seeds_raw");
        var labels = Fit(model, data);
        var reopened = Default(name);
        reopened.Deserialize(model.Serialize());
        var again = Default(name);
        again.Deserialize(reopened.Serialize());
        foreach (var opened in new[] { reopened, again })
        {
            AssertKeepsLabels(name, opened, data, labels);
            Assert.Equal(labels, Enumerable.Range(0, data.Rows)
                .Select(i => ToInts(opened.Predict(data.GetSubMatrix(i, 0, 1, data.Columns)))[0]).ToArray());
        }
    }

    /// <summary>
    /// The nearest representative is of another cluster for 14 of these training rows. They keep the reference's labels in a
    /// reopened model, and new rows still get the reference's nearest representative.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task CURE_Reopened_MatchesTheReferenceForOldAndNewRows()
    {
        await Task.Yield();
        var (data, reference, queries, _) = Load("CURE.Predict");
        CURE<double> New() => new(new CUREOptions<double> { NumClusters = 3, NumRepresentatives = 5, ShrinkFactor = 0.3 });
        var model = New();
        AssertPredictMatchesReference("CURE.Predict", model);
        var reopened = New();
        reopened.Deserialize(model.Serialize());

        AssertSameLabels("CURE.Predict", reference, ToInts(reopened.Predict(data)));
        if (queries is null) throw new InvalidOperationException("The case has no new rows.");
        Assert.Equal(model.Predict(queries).ToArray(), reopened.Predict(queries).ToArray());
    }

    /// <summary>
    /// 1.0 is within reach of the core point 0 and belongs to the cluster expanded first. The row beside it is not, so it
    /// belongs to the other one: rows that differ in the eleventh digit are different rows, in memory and in a file.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_RowsThatDifferInTheEleventhDigit_KeepTheirOwnClusters()
    {
        await Task.Yield();
        var data = new Matrix<double>(new[,]
        {
            { -0.8 }, { -0.8 }, { -0.8 }, { -0.8 }, { 0 }, { 1.8 }, { 2.6 }, { 2.6 }, { 2.6 }, { 2.6 }, { 1.0 }, { 1.0000000001 },
        });
        DBSCAN<double> New() => new(new DBSCANOptions<double> { Epsilon = 1, MinPoints = 5, AutoEpsilon = false });
        var model = New();
        var fitted = Fit(model, data);
        Assert.NotEqual(fitted[10], fitted[11]);
        var reopened = New();
        reopened.Deserialize(model.Serialize());
        Assert.Equal(fitted, ToInts(model.Predict(data)));
        Assert.Equal(fitted, ToInts(reopened.Predict(data)));
    }

    [Fact(Timeout = 120000)]
    public async Task BisectingKMeans_WithMoreClustersThanRows_GivesTheSameAnswersAfterReopening()
    {
        await Task.Yield();
        var data = new Matrix<double>(new[,] { { 0.0, 1.0 }, { 4.0, 5.0 }, { 9.0, 2.0 } });
        BisectingKMeans<double> New() => new(new BisectingKMeansOptions<double> { NumClusters = 5 });
        var model = New();
        Assert.Equal(new[] { 0, 1, 2 }, Fit(model, data));
        Assert.Equal(3, model.NumClusters);
        var reopened = New();
        reopened.Deserialize(model.Serialize());
        Assert.Equal(new[] { 0, 1, 2 }, ToInts(reopened.Predict(data)));
        Assert.Equal(new[] { 1 }, ToInts(reopened.Predict(new Matrix<double>(new[,] { { 4.5, 5.5 } }))));
    }

    /// <summary>Damaged records of rows with labels of their own are refused, and the model keeps its fit.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(new[] { 1, 2, 0, 3 })]
    [InlineData(new[] { 1, 2, 0, 1, 2, 1 })]
    public async Task DamagedMovedRows_AreRefused(int[] records)
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 0.1 }, { 0.2 }, { 5 }, { 5.1 }, { 5.2 } });
        DBSCAN<double> New() => new(new DBSCANOptions<double> { Epsilon = 1, MinPoints = 2 });
        var damaged = New();
        Fit(damaged, data);
        var field = typeof(AiDotNet.Clustering.Base.ClusteringBase<double>)
            .GetField("_movedRows", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(field);
        field.SetValue(damaged, records);
        byte[] file = damaged.Serialize();

        var model = New();
        var expected = Fit(model, data);
        Assert.Throws<System.IO.InvalidDataException>(() => model.Deserialize(file));
        Assert.Equal(expected, ToInts(model.Predict(data)));

        field.SetValue(damaged, Array.Empty<int>());
        model.Deserialize(damaged.Serialize());
        Assert.Equal(expected, ToInts(model.Predict(data)));
    }

    /// <summary>
    /// With Epsilon 1 and MinPoints 4 only 0.8 and 2.6 are core points. The row between them is within reach of both and
    /// nearer to 2.6, but the cluster of 0.8 is expanded first, so that it belongs to that one, as in scikit-learn.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_BorderPointOfTwoClusters_KeepsItsClusterAfterReopening()
    {
        await Task.Yield();
        const double border = 1.7531;
        var data = new Matrix<double>(new[,] { { 0 }, { 0.4 }, { 0.8 }, { border }, { 2.6 }, { 3.0 }, { 3.4 } });
        var expected = new[] { 0, 0, 0, 0, 1, 1, 1 };
        DBSCAN<double> New(bool rows = false)
            => new(new DBSCANOptions<double> { Epsilon = 1, MinPoints = 4, SaveTrainingRows = rows });
        var single = new Matrix<double>(new[,] { { border } });
        var near = new Matrix<double>(new[,] { { border + 0.01 } });

        var model = New();
        Assert.Equal(expected, Fit(model, data));
        byte[] file = model.Serialize();
        var reopened = New();
        reopened.Deserialize(file);

        // A file from when the training rows were always in it, and that model saved again without them.
        var bytes = System.Text.Encoding.GetEncoding("iso-8859-1");
        const string entry = "ClusteringBase.MovedRows";
        var withRows = New(rows: true);
        Fit(withRows, data);
        string text = bytes.GetString(withRows.Serialize());
        Assert.Contains(entry, text);
        var earlier = New();
        earlier.Deserialize(bytes.GetBytes(text.Replace(entry, "ClusteringBase.OtherRows")));
        Assert.IsType<DBSCANOptions<double>>(earlier.GetOptions()).SaveTrainingRows = false;
        var resaved = New();
        resaved.Deserialize(earlier.Serialize());

        foreach (var opened in new[] { model, reopened, earlier, resaved })
        {
            Assert.Equal(expected, ToInts(opened.Predict(data)));
            Assert.Equal(new[] { 0 }, ToInts(opened.Predict(single)));
            Assert.Equal(new[] { 1 }, ToInts(opened.Predict(near)));
        }

        string saved = bytes.GetString(file);
        Assert.DoesNotContain("1.7531", saved);
        Assert.DoesNotContain(bytes.GetString(BitConverter.GetBytes(border)), saved);
    }

    private static IFullModel<double, Matrix<double>, Vector<double>> Default(string name) => name switch
    {
        "HDBSCAN" => new HDBSCAN<double>(),
        "CURE" => new CURE<double>(),
        "CLIQUE" => new CLIQUE<double>(),
        "AffinityPropagation" => new AffinityPropagation<double>(),
        "ConsensusClustering" => new ConsensusClustering<double>(),
        "XMeans" => new XMeans<double>(),
        "BisectingKMeans" => new BisectingKMeans<double>(),
        "OPTICS" => new OPTICS<double>(),
        "DBSCAN" => new DBSCAN<double>(),
        "AgglomerativeClustering" => new AgglomerativeClustering<double>(),
        "SpectralClustering" => new SpectralClustering<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static void AssertKeepsLabels(
        string name, IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> data, int[] labels)
    {
        var predicted = ToInts(model.Predict(data.Clone()));

        var moved = Enumerable.Range(0, labels.Length).Where(i => predicted[i] != labels[i]).ToArray();
        Assert.True(moved.Length == 0,
            $"{name}: Predict on the training rows moves {moved.Length} of {labels.Length} rows to another cluster " +
            $"(rows {string.Join(",", moved.Take(20))}).");
    }

    private static int[] AssertPredictMatchesReference(string key, IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        var (data, reference, queries, expected) = Load(key);
        var labels = Fit(model, data);
        AssertSameLabels(key, reference, labels);

        // The reference id of each fitted id, read off the training rows (equal up to renaming, checked above)
        var toReference = new Dictionary<int, int>();
        for (int i = 0; i < labels.Length; i++) toReference[labels[i]] = reference[i];

        var predicted = ToInts(model.Predict(queries!));
        var wrong = new List<string>();
        for (int i = 0; i < predicted.Length; i++)
        {
            int mapped = predicted[i] < 0 ? -1 : toReference.TryGetValue(predicted[i], out int r) ? r : int.MinValue;
            if (mapped != expected![i]) wrong.Add($"query {i}: {mapped} (reference {expected[i]})");
        }

        Assert.True(wrong.Count == 0,
            $"{key}: {wrong.Count} of {predicted.Length} new points are assigned differently from the reference. " +
            string.Join("; ", wrong.Take(20)));
        return labels;
    }

    private static void AssertSameLabels(string key, int[] reference, int[] labels)
    {
        int mismatched = ClusteringReference.MismatchedRows(reference, labels);
        Assert.True(mismatched == 0,
            $"{key}: {mismatched} of {labels.Length} fitted rows differ from the reference. AiDotNet has " +
            $"{labels.Where(l => l >= 0).Distinct().Count()} clusters and {labels.Count(l => l < 0)} noise rows, the " +
            $"reference {reference.Where(l => l >= 0).Distinct().Count()} and {reference.Count(l => l < 0)}.");
    }

    private static int[] Fit(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> data)
    {
        model.Train(data, new Vector<double>(data.Rows));
        var labels = ((IClustering<double>)model).Labels ?? throw new InvalidOperationException("No labels.");
        return ToInts(labels);
    }

    private static int[] ToInts(Vector<double> values)
        => Enumerable.Range(0, values.Length).Select(i => (int)Math.Round(values[i])).ToArray();

    private static JObject Case(string key)
        => (JObject?)Fixture.Value["cases"]?[key] ?? throw new KeyNotFoundException($"No case '{key}'.");

    private static (Matrix<double> Data, int[] Labels, Matrix<double>? Queries, int[]? Predicted) Load(string key)
    {
        var json = Case(key);
        var queries = json["queries"] is JArray q ? ToMatrix(q) : null;
        var predicted = (json["predicted"] as JArray)?.Select(v => (int)v).ToArray();
        return (Dataset((string)json["data"]!), ((JArray)json["labels"]!).Select(v => (int)v).ToArray(), queries, predicted);
    }

    private static Matrix<double> Dataset(string name)
        => ToMatrix((JArray?)Fixture.Value["datasets"]?[name] ?? throw new KeyNotFoundException($"No dataset '{name}'."));

    private static Matrix<double> ToMatrix(JArray rows)
    {
        int columns = ((JArray)rows[0]).Count;
        var matrix = new Matrix<double>(rows.Count, columns);
        for (int i = 0; i < rows.Count; i++)
        {
            for (int j = 0; j < columns; j++) matrix[i, j] = (double)rows[i][j]!;
        }

        return matrix;
    }
}
