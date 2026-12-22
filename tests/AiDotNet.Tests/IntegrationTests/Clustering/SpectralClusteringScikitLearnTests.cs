using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// SpectralClustering against scikit-learn 1.10.0: affinities, eigenvectors and clusters for every option.
/// </summary>
public class SpectralClusteringScikitLearnTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("spectral");

    public static IEnumerable<object[]> NamesAndSolvers => Cases.SelectMany(name =>
        new[] { EigenSolver.Arpack, EigenSolver.Lobpcg, EigenSolver.Amg, EigenSolver.Full }.Select(solver => new[] { name[0], solver }));

    [Theory(Timeout = 120000)]
    [MemberData(nameof(NamesAndSolvers))]
    public async Task EveryOptionAndSolver_MatchesScikitLearn_Double(string name, EigenSolver solver)
    {
        await Task.Yield();
        AssertMatches<double>(name, solver, 1e-7);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, EigenSolver.Arpack, 1e-3);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new SpectralOptions<double>();
        Assert.Equal(8, options.NumClusters);
        Assert.Equal(AffinityType.RBF, options.Affinity);
        Assert.Equal(1.0, options.Gamma);
        Assert.Equal(3, options.Degree);
        Assert.Equal(1, options.Coef0);
        Assert.Equal(10, options.NumNeighbors);
        Assert.Equal(EigenSolver.Arpack, options.EigenSolver);
        Assert.Equal(LaplacianNormalization.RandomWalk, options.Normalization);
        Assert.Equal(SpectralAssignment.KMeans, options.AssignLabels);
        Assert.Null(options.NumComponents);
        Assert.Null(options.EigenTolerance);
    }

    [Theory(Timeout = 120000)]
    [InlineData("rbf")]
    [InlineData("neighbors")]
    [InlineData("discretize")]
    public async Task SavedLoadedAndCloned_IsTheSameModel(string name)
    {
        await Task.Yield();
        var model = Fit<double>(name, EigenSolver.Arpack, options => options.SaveTrainingRows = true);
        var fresh = Matrix<double>(Case("spectral", name), "data").GetSubMatrix(0, 0, 12, 2);
        for (int i = 0; i < fresh.Rows; i++) fresh[i, 0] += 0.37;

        var loaded = new SpectralClustering<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<SpectralClustering<double>>(model.DeepCopy());

        foreach (var other in new[] { loaded, clone })
        {
            Assert.Equal(model.Labels?.ToArray(), other.Labels?.ToArray());
            Assert.Equal(model.UsedSeed, other.UsedSeed);
            Assert.Equal(model.Predict(fresh).ToArray(), other.Predict(fresh).ToArray());
            Assert.Equal(model.GetSpectralEmbedding().ToArray(), other.GetSpectralEmbedding().ToArray());
            Assert.Equal(model.AffinityMatrix?.ToArray(), other.AffinityMatrix?.ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ASeedRepeatsAFit_AndEachFitWithoutOneDrawsItsOwn()
    {
        await Task.Yield();
        var first = Fit<double>("defaults", EigenSolver.Arpack, options => options.Seed = null);
        var second = Fit<double>("defaults", EigenSolver.Arpack, options => options.Seed = null);
        var repeated = Fit<double>("defaults", EigenSolver.Arpack, options => options.Seed = first.UsedSeed);

        Assert.NotNull(first.UsedSeed);
        Assert.NotEqual(first.UsedSeed, second.UsedSeed);
        Assert.Equal(first.Labels?.ToArray(), repeated.Labels?.ToArray());
        Assert.Equal(first.GetSpectralEmbedding().ToArray(), repeated.GetSpectralEmbedding().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("spectral", "cluster_qr");
        var data = Matrix<double>(reference, "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new SpectralClustering<double>(Options<double>(reference))).Build(data);
        var fresh = data.GetSubMatrix(0, 0, 12, 2);
        for (int i = 0; i < fresh.Rows; i++) fresh[i, 0] += 0.37;

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());

        Assert.Equal(result.Predict(fresh).ToArray(), loaded.Predict(fresh).ToArray());
        AssertSamePartition(Integers(reference, "labels"), result.Predict(data).ToArray().Select(label => (int)label).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("spectral", "rbf"), "data");
        void Rejects(SpectralOptions<double> options, Matrix<double>? x = null)
            => Assert.Throws<ArgumentException>(() => new SpectralClustering<double>(options).Train(x ?? data));

        Rejects(new() { NumClusters = 0 });
        Rejects(new() { NumClusters = data.Rows + 1 });
        Rejects(new() { NumComponents = 0 });
        Rejects(new() { NumComponents = 3, AssignLabels = SpectralAssignment.ClusterQR });
        Rejects(new() { NumNeighbors = 0, Affinity = AffinityType.NearestNeighbors });
        Rejects(new() { NumNeighbors = data.Rows + 1, Affinity = AffinityType.NearestNeighbors });
        Rejects(new() { Gamma = -1 });
        Rejects(new() { EigenTolerance = double.NaN });
        Rejects(new() { Affinity = AffinityType.Precomputed });
        // tanh is negative for these, so the degrees are too.
        Rejects(new() { Affinity = AffinityType.Sigmoid, Gamma = 0, Coef0 = -1 });
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);
    }

    [Fact(Timeout = 120000)]
    public async Task DuplicatesAndRowsWithoutLinks_GiveFiniteEmbeddings()
    {
        await Task.Yield();
        // Two groups of equal rows, and one row whose affinities all round to zero.
        var x = new Matrix<double>(21, 2);
        for (int i = 0; i < 20; i++) x[i, 0] = i % 2 == 0 ? 0 : 3;
        x[20, 0] = 1000;
        foreach (var assignment in new[] { SpectralAssignment.KMeans, SpectralAssignment.Discretize, SpectralAssignment.ClusterQR })
        {
            var model = new SpectralClustering<double>(new SpectralOptions<double>
            {
                NumClusters = 2, AssignLabels = assignment, Seed = 4
            });
            model.Train(x);

            Assert.All(model.GetSpectralEmbedding().ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
            var labels = (model.Labels ?? new Vector<double>(0)).ToArray();
            for (int i = 2; i < 20; i++) Assert.Equal(labels[i % 2], labels[i]);
            Assert.NotEqual(labels[0], labels[1]);
        }
    }

    private static void AssertMatches<T>(string name, EigenSolver solver, double tolerance)
    {
        var reference = Case("spectral", name);
        var ops = MathHelper.GetNumericOperations<T>();
        var model = Fit<T>(name, solver, _ => { });
        int clusters = Integer(reference, "clusters");

        if (Has(reference, "affinity"))
        {
            var affinity = model.AffinityMatrix ?? throw new InvalidOperationException("No affinity matrix.");
            AssertClose(Matrix<double>(reference, "affinity").ToArray(), affinity.ToArray().Select(ops.ToDouble).ToArray(),
                Math.Max(tolerance * 1e-3, 1e-12), "affinity");
        }

        var expected = Matrix<double>(reference, "embedding");
        var actual = model.GetSpectralEmbedding();
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        var embedding = new Matrix<double>(actual.Rows, actual.Columns);
        for (int i = 0; i < actual.Rows; i++)
        {
            for (int j = 0; j < actual.Columns; j++) embedding[i, j] = ops.ToDouble(actual[i, j]);
        }

        // Vectors of one eigenvalue can be any basis of their space, whose products between rows are fixed.
        bool distinct = Number(reference, "gap") > 1e-8;
        AssertClose((distinct ? expected : Products(expected)).ToArray(), (distinct ? embedding : Products(embedding)).ToArray(),
            tolerance, "embedding");

        var labels = (model.Labels ?? throw new InvalidOperationException("No labels.")).ToArray().Select(ops.ToInt32).ToArray();
        Assert.Equal(clusters, model.NumClusters);
        if (Has(reference, "inertias"))
        {
            var range = Numbers(reference, "inertias");
            double inertia = Inertia(embedding, labels, clusters);
            Assert.InRange(inertia, range[0] * (1 - 10 * tolerance), range[1] * (1 + 10 * tolerance));
        }
        else if (Has(reference, "partitions"))
        {
            // One string per result that scikit-learn can reach from any first row, with clusters numbered as they appear.
            var order = labels.Distinct().ToList();
            Assert.Contains(string.Concat(labels.Select(label => order.IndexOf(label))),
                Field(reference, "partitions").Select(partition => partition.Value<string>()));
        }
        else
        {
            AssertSamePartition(Integers(reference, "labels"), labels);
        }
    }

    private static SpectralClustering<T> Fit<T>(string name, EigenSolver solver, Action<SpectralOptions<T>> change)
    {
        var reference = Case("spectral", name);
        var options = Options<T>(reference);
        options.EigenSolver = solver;
        change(options);
        var model = new SpectralClustering<T>(options);
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }

    private static SpectralOptions<T> Options<T>(JToken reference)
    {
        var options = new SpectralOptions<T>
        {
            NumClusters = Integer(reference, "clusters"),
            Seed = 11,
            Normalization = !Field(reference, "normalized").Value<bool>() ? LaplacianNormalization.Unnormalized
                : Field(reference, "unitRows").Value<bool>() ? LaplacianNormalization.Normalized : LaplacianNormalization.RandomWalk
        };
        foreach (var option in ((JObject)Field(reference, "options")).Properties())
        {
            string text = option.Value.ToString();
            switch (option.Name)
            {
                case "gamma": options.Gamma = option.Value.Value<double>(); break;
                case "degree": options.Degree = option.Value.Value<double>(); break;
                case "coef0": options.Coef0 = option.Value.Value<double>(); break;
                case "n_components": options.NumComponents = option.Value.Value<int>(); break;
                case "n_neighbors": options.NumNeighbors = option.Value.Value<int>(); break;
                case "affinity":
                    options.Affinity = text switch
                    {
                        "poly" => AffinityType.Polynomial,
                        "sigmoid" => AffinityType.Sigmoid,
                        "nearest_neighbors" => AffinityType.NearestNeighbors,
                        "precomputed" => AffinityType.Precomputed,
                        "precomputed_nearest_neighbors" => AffinityType.PrecomputedNearestNeighbors,
                        _ => throw new ArgumentOutOfRangeException(nameof(reference), text, "Unknown affinity.")
                    };
                    break;
                case "eigen_solver": break; // every solver runs on every case
                case "assign_labels":
                    options.AssignLabels = text == "cluster_qr" ? SpectralAssignment.ClusterQR : SpectralAssignment.Discretize;
                    break;
                default: throw new ArgumentOutOfRangeException(nameof(reference), option.Name, "Unknown option.");
            }
        }

        return options;
    }

    private static void AssertSamePartition(int[] expected, int[] actual)
    {
        int groups = expected.Distinct().Count();
        Assert.Equal(groups, actual.Distinct().Count());
        Assert.Equal(groups, expected.Zip(actual, (a, b) => (a, b)).Distinct().Count());
    }

    private static Matrix<double> Products(Matrix<double> rows)
    {
        var result = new Matrix<double>(rows.Rows, rows.Rows);
        for (int i = 0; i < rows.Rows; i++)
        {
            for (int j = 0; j < rows.Rows; j++)
            {
                for (int c = 0; c < rows.Columns; c++) result[i, j] += rows[i, c] * rows[j, c];
            }
        }

        return result;
    }

    private static double Inertia(Matrix<double> rows, int[] labels, int clusters)
    {
        double total = 0;
        for (int cluster = 0; cluster < clusters; cluster++)
        {
            int[] members = Enumerable.Range(0, rows.Rows).Where(i => labels[i] == cluster).ToArray();
            for (int c = 0; c < rows.Columns && members.Length > 0; c++)
            {
                double mean = members.Average(i => rows[i, c]);
                total += members.Sum(i => (rows[i, c] - mean) * (rows[i, c] - mean));
            }
        }

        return total;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(expected.Max(Math.Abs), double.Epsilon);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale,
                $"{what}[{i}]: scikit-learn {expected[i]:R}, got {actual[i]:R}.");
        }
    }
}
