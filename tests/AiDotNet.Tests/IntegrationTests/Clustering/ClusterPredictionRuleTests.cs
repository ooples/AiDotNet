using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// The rules that assign rows to the clusters of agglomerative, spectral, consensus and CURE clustering. The reference
/// comparison comes from scripts/reference-fixtures/cluster_prediction_rule.py.
/// </summary>
public class ClusterPredictionRuleTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "Clustering", "ReferenceData", "cluster_prediction_rule.json"))));

    public static IEnumerable<object[]> Models() => new[] { "Agglomerative", "Spectral", "Consensus", "CURE" }.Select(name => new object[] { name });

    private static ClusteringBase<T> Model<T>(string name, ClusterPredictionRule? rule = null, int points = 10, bool save = false) => name switch
    {
        "Agglomerative" => new AgglomerativeClustering<T>(new HierarchicalOptions<T>
            { NumClusters = 2, Linkage = LinkageMethod.Single, PredictionRule = rule, NumPredictionPoints = points, SaveTrainingRows = save }),
        "Spectral" => new SpectralClustering<T>(new SpectralOptions<T>
            { NumClusters = 2, Gamma = 20, Seed = 1, PredictionRule = rule, NumPredictionPoints = points, SaveTrainingRows = save }),
        "Consensus" => new ConsensusClustering<T>(new ConsensusClusteringOptions<T>
            { NumClusters = 2, Seed = 1, PredictionRule = rule, NumPredictionPoints = points, SaveTrainingRows = save }),
        "CURE" => new CURE<T>(new CUREOptions<T>
            { NumClusters = 2, PredictionRule = rule, NumPredictionPoints = points, SaveTrainingRows = save }),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    [Theory(Timeout = 600000)]
    [InlineData("moons")]
    [InlineData("rings")]
    [InlineData("blobs")]
    [InlineData("iris")]
    [InlineData("wine")]
    public async Task The_rules_agree_with_the_reference_comparison(string name)
    {
        await Task.Yield();
        foreach (string kind in new[] { "agglomerative", "spectral" })
        {
            var changed = new List<double>();
            var agreement = new Dictionary<ClusterPredictionRule, List<double>>();
            foreach (var set in Entries("datasets").Where(set => (string?)set["name"] == name))
            {
                var rows = Rows(set);
                var full = Ints(set["full"]?[kind]);
                foreach (var split in set["splits"] ?? new JArray())
                {
                    var order = Ints(split);
                    int cut = order.Length * 3 / 4;
                    var training = Select(rows, order.Take(cut));
                    var fresh = Select(rows, order.Skip(cut));
                    var expected = order.Skip(cut).Select(row => full[row]).ToArray();
                    foreach (var rule in new[]
                        { ClusterPredictionRule.RepresentativePoints, ClusterPredictionRule.NearestCenter, ClusterPredictionRule.NearestTrainingRow })
                    {
                        var model = ReferenceModel(kind, set, rule);
                        model.Train(training);
                        var loaded = ReferenceModel(kind, set, null);
                        loaded.Deserialize(model.Serialize());
                        int moved = Moved(model.Labels, loaded.Predict(training));
                        if (rule == ClusterPredictionRule.NearestCenter) changed.Add((double)moved / cut);
                        else Assert.True(moved == 0, $"{name}, {kind}, {rule}: {moved} training rows change their label.");
                        if (!agreement.TryGetValue(rule, out var values)) agreement[rule] = values = new List<double>();
                        values.Add(AdjustedRand(expected, Ints(loaded.Predict(fresh))));
                    }
                }
            }

            var reference = Fixture.Value["summary"]?[$"{name}.{kind}"] ?? throw new InvalidOperationException("No such case.");
            // Spectral clustering has several solutions for some splits, also in scikit-learn: its lowest and highest number over 20 seeds.
            Between("changedByCenter", changed.Average(), 0.005);
            Between("center", agreement[ClusterPredictionRule.NearestCenter].Average(), 0.01);
            Between("row", agreement[ClusterPredictionRule.NearestTrainingRow].Average(), 0.01);
            // The first points come from k-means with other random starts than the reference's.
            double points = agreement[ClusterPredictionRule.RepresentativePoints].Average();
            double mean = Number(reference["points"]), tolerance = 4 * Number(reference["pointsDeviation"]) + 0.01;
            Assert.True(Math.Abs(points - mean) <= tolerance, $"{name}, {kind}, points: {points:F4}, reference {mean:F4} +- {tolerance:F4}.");

            double Number(JToken? value) => (double?)value ?? throw new InvalidOperationException("No such number.");
            void Between(string key, double actual, double rounding)
            {
                double low = Number(reference[key]?[0]), high = Number(reference[key]?[1]);
                Assert.True(actual >= low - rounding && actual <= high + rounding, $"{name}, {kind}, {key}: {actual:F4}, reference {low:F4} to {high:F4}.");
            }
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task Training_rows_keep_their_label_after_loading_and_one_at_a_time(string name)
    {
        await Task.Yield();
        Check<double>(name);
        Check<float>(name);
    }

    private static void Check<T>(string name)
    {
        var data = Moons<T>(160, 3);
        foreach (int points in new[] { 1, 10, 50 })
        {
            var model = Model<T>(name, points: points);
            model.Train(data);
            var loaded = Model<T>(name);
            loaded.Deserialize(model.Serialize());
            var labels = Ints(model.Labels);
            Assert.Equal(labels, Ints(model.Predict(data)));
            Assert.Equal(labels, Ints(loaded.Predict(data)));
            Assert.Equal(labels, Ints(model.DeepCopy().Predict(data)));
            Assert.Equal(labels, Enumerable.Range(0, data.Rows).Select(row => Ints(loaded.Predict(Select(data, new[] { row })))[0]));

            var fresh = Moons<T>(80, 4);
            Assert.Equal(Ints(model.Predict(fresh)), Ints(loaded.Predict(fresh)));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("Manhattan")]
    [InlineData("Cosine")]
    public async Task Training_rows_keep_their_label_with_other_metrics(string metric)
    {
        await Task.Yield();
        var data = Moons<double>(160, 5);
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double>
        {
            NumClusters = 4, Linkage = LinkageMethod.Average,
            DistanceMetric = metric == "Cosine" ? new CosineDistance<double>() : new ManhattanDistance<double>()
        });
        model.Train(data);
        var loaded = new AgglomerativeClustering<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(Ints(model.Labels), Ints(loaded.Predict(data)));
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Models))]
    public async Task The_nearest_training_row_needs_consent_to_save_the_rows(string name)
    {
        await Task.Yield();
        var data = Moons<double>(80, 3);
        var refused = Assert.Throws<InvalidOperationException>(() => Model<double>(name, ClusterPredictionRule.NearestTrainingRow).Train(data));
        Assert.Contains("SaveTrainingRows", refused.Message);

        var model = Model<double>(name, ClusterPredictionRule.NearestTrainingRow, save: true);
        model.Train(data);
        var loaded = Model<double>(name);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(Ints(model.Labels), Ints(loaded.Predict(data)));
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Models))]
    public async Task The_nearest_center_is_used_when_asked_for(string name)
    {
        await Task.Yield();
        var data = Moons<double>(120, 3);
        var model = Model<double>(name, ClusterPredictionRule.NearestCenter);
        model.Train(data);
        var centers = model.ClusterCenters ?? throw new InvalidOperationException("No centers.");
        var loaded = Model<double>(name);
        loaded.Deserialize(model.Serialize());
        var expected = Enumerable.Range(0, data.Rows).Select(row => Enumerable.Range(0, centers.Rows)
            .OrderBy(center => Math.Pow(data[row, 0] - centers[center, 0], 2) + Math.Pow(data[row, 1] - centers[center, 1], 2)).First()).ToArray();
        Assert.Equal(expected, Ints(model.Predict(data)));
        Assert.Equal(expected, Ints(loaded.Predict(data)));
    }

    [Fact(Timeout = 120000)]
    public async Task Taking_the_consent_back_after_training_refuses_to_save()
    {
        await Task.Yield();
        var options = new HierarchicalOptions<double> { NumClusters = 2, PredictionRule = ClusterPredictionRule.NearestTrainingRow, SaveTrainingRows = true };
        var model = new AgglomerativeClustering<double>(options);
        model.Train(Moons<double>(80, 3));
        ((ClusteringOptions<double>)model.GetOptions()).SaveTrainingRows = false;
        Assert.Contains("SaveTrainingRows", Assert.ThrowsAny<Exception>(() => model.Serialize()).ToString());
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Models))]
    public async Task Fewer_than_one_point_and_unknown_rules_are_refused(string name)
    {
        await Task.Yield();
        var data = Moons<double>(40, 3);
        Assert.Contains("NumPredictionPoints", Assert.Throws<ArgumentException>(() => Model<double>(name, points: 0).Train(data)).Message);
        Assert.Contains("PredictionRule", Assert.Throws<ArgumentException>(() => Model<double>(name, (ClusterPredictionRule)9).Train(data)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Model_points_are_the_same_after_loading_and_only_cure_has_them()
    {
        await Task.Yield();
        var data = Moons<double>(120, 3);
        var fresh = Moons<double>(200, 4);
        var model = Model<double>("CURE", ClusterPredictionRule.ModelPoints);
        model.Train(data);
        var loaded = Model<double>("CURE");
        loaded.Deserialize(model.Serialize());
        Assert.Equal(Ints(model.Predict(fresh)), Ints(loaded.Predict(fresh)));
        Assert.Equal(Ints(model.Predict(data)), Ints(loaded.Predict(data)));
        foreach (string name in new[] { "Agglomerative", "Spectral", "Consensus" })
        {
            var refused = Assert.Throws<ArgumentException>(() => Model<double>(name, ClusterPredictionRule.ModelPoints).Train(data));
            Assert.Contains("ModelPoints", refused.Message);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Models_with_a_rule_of_their_own_refuse_another_one()
    {
        await Task.Yield();
        var data = Moons<double>(40, 3);
        foreach (var model in new ClusteringBase<double>[]
        {
            new KMeans<double>(new KMeansOptions<double> { NumClusters = 2, PredictionRule = ClusterPredictionRule.NearestCenter }),
            new DBSCAN<double>(new DBSCANOptions<double> { PredictionRule = ClusterPredictionRule.RepresentativePoints }),
        })
        {
            Assert.Contains("PredictionRule", Assert.Throws<ArgumentException>(() => model.Train(data)).Message);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Equal_rows_and_clusters_of_one_row_work()
    {
        await Task.Yield();
        var data = new Matrix<double>(new[,] { { 1.0, 1 }, { 1, 1 }, { 1, 1 }, { 4, 4 }, { 4, 4 }, { 9, 9 } });
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3 });
        model.Train(data);
        var loaded = new AgglomerativeClustering<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(Ints(model.Labels), Ints(loaded.Predict(data)));
    }

    [Fact]
    public void Equal_rows_with_two_labels_are_counted()
    {
        var rows = new Matrix<double>(new[,] { { 0.0 }, { 0.0 }, { 5.0 } });
        var points = new Matrix<double>(new[,] { { 0.0 }, { 2.5 } });
        PredictionPoints.MatchLabels(rows, new[] { 0, 1, 1 }, points, new[] { 0, 1 }, new EuclideanDistance<double>(), out int unmatched);
        Assert.Equal(1, unmatched);
    }

    [Theory(Timeout = 120000)]
    [InlineData("Agglomerative")]
    [InlineData("Spectral")]
    [InlineData("Consensus")]
    public async Task Files_of_older_versions_keep_the_nearest_center(string name)
    {
        await Task.Yield();
        var data = Moons<double>(120, 3);
        var model = Model<double>(name);
        model.Train(data);
        // Such files have no rule. A name of the same length keeps the rest of the file as it is.
        var latin = System.Text.Encoding.GetEncoding("iso-8859-1");
        string file = latin.GetString(model.Serialize());
        Assert.Contains("ClusteringBase.PredictionRule", file);
        var old = Model<double>(name);
        old.Deserialize(latin.GetBytes(file.Replace("ClusteringBase.PredictionRule", "ClusteringBase.PredictionNone")));

        var byCenter = Model<double>(name, ClusterPredictionRule.NearestCenter);
        byCenter.Train(data);
        Assert.NotEqual(Ints(model.Predict(data)), Ints(byCenter.Predict(data)));
        Assert.Equal(Ints(byCenter.Predict(data)), Ints(old.Predict(data)));
    }

    [Fact(Timeout = 120000)]
    public async Task Other_centers_replace_the_fitted_rule()
    {
        await Task.Yield();
        var data = Moons<double>(80, 3);
        var model = Model<double>("Agglomerative");
        model.Train(data);
        var same = model.GetParameters();
        model.SetParameters(same);
        Assert.Equal(Ints(model.Labels), Ints(model.Predict(data)));

        // Far from the data except the second center, which then takes every new row.
        var moved = new Vector<double>(new[] { 1000.0, 1000, 0, 0 });
        model.SetParameters(moved);
        Assert.All(Ints(model.Predict(Moons<double>(40, 9))), label => Assert.Equal(1, label));
    }

    private static ClusteringBase<double> ReferenceModel(string kind, JToken set, ClusterPredictionRule? rule)
    {
        int clusters = (int?)set["clusters"] ?? 0;
        bool save = rule == ClusterPredictionRule.NearestTrainingRow;
        if (kind == "spectral")
        {
            return new SpectralClustering<double>(new SpectralOptions<double>
                { NumClusters = clusters, Gamma = (double?)set["gamma"], Seed = 0, PredictionRule = rule, SaveTrainingRows = save });
        }

        return new AgglomerativeClustering<double>(new HierarchicalOptions<double>
        {
            NumClusters = clusters, Linkage = (string?)set["linkage"] == "ward" ? LinkageMethod.Ward : LinkageMethod.Single,
            PredictionRule = rule, SaveTrainingRows = save
        });
    }

    private static IEnumerable<JToken> Entries(string key) => Fixture.Value[key] ?? throw new InvalidOperationException($"No {key}.");

    private static int[] Ints(JToken? values) => (values ?? throw new InvalidOperationException("Missing values.")).Select(value => (int)value).ToArray();

    private static int[] Ints<T>(Vector<T>? labels)
        => (labels ?? throw new InvalidOperationException("No labels.")).ToArray().Select(label => Convert.ToInt32(label)).ToArray();

    private static int Moved(Vector<double>? labels, Vector<double> predicted)
        => Ints(labels).Zip(Ints(predicted), (label, other) => label == other ? 0 : 1).Sum();

    private static Matrix<double> Rows(JToken set)
    {
        var rows = (set["rows"] ?? throw new InvalidOperationException("No rows.")).Select(row => row.Select(value => (double)value).ToArray()).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++) for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    private static Matrix<T> Select<T>(Matrix<T> data, IEnumerable<int> rows)
    {
        var chosen = rows.ToArray();
        var matrix = new Matrix<T>(chosen.Length, data.Columns);
        for (int i = 0; i < chosen.Length; i++) for (int j = 0; j < data.Columns; j++) matrix[i, j] = data[chosen[i], j];
        return matrix;
    }

    private static Matrix<T> Moons<T>(int rows, int seed)
    {
        var random = new Random(seed);
        var matrix = new Matrix<T>(rows, 2);
        for (int i = 0; i < rows; i++)
        {
            double angle = Math.PI * random.NextDouble();
            bool upper = i % 2 == 0;
            double x = upper ? Math.Cos(angle) : 1 - Math.Cos(angle), y = upper ? Math.Sin(angle) : 0.5 - Math.Sin(angle);
            matrix[i, 0] = (T)Convert.ChangeType(x + 0.1 * (random.NextDouble() - 0.5), typeof(T));
            matrix[i, 1] = (T)Convert.ChangeType(y + 0.1 * (random.NextDouble() - 0.5), typeof(T));
        }

        return matrix;
    }

    private static double AdjustedRand(int[] a, int[] b)
    {
        double Pairs(IEnumerable<int> counts) => counts.Sum(count => count * (count - 1) / 2.0);
        double both = Pairs(a.Zip(b, (x, y) => (x, y)).GroupBy(pair => pair).Select(group => group.Count()));
        double first = Pairs(a.GroupBy(x => x).Select(group => group.Count())), second = Pairs(b.GroupBy(x => x).Select(group => group.Count()));
        double expected = first * second / Pairs(new[] { a.Length }), largest = (first + second) / 2;
        return largest == expected ? 1 : (both - expected) / (largest - expected);
    }
}
