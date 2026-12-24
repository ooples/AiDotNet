using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// CLIQUE against pyclustering 0.10.1.2, and SUBCLU against scikit-learn's DBSCAN run in every subspace.
/// </summary>
public class SubspaceClusteringReferenceTests
{
    public static IEnumerable<object[]> CliqueCases => ClassicalUnsupervisedReference.Names("clique");

    public static IEnumerable<object[]> SubcluCases => ClassicalUnsupervisedReference.Names("subclu");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(CliqueCases))]
    public async Task Clique_MatchesPyclustering(string name)
    {
        await Task.Yield();
        AssertClique<double>(name);
        AssertClique<float>(name);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(SubcluCases))]
    public async Task Subclu_MatchesDbscanInEverySubspace(string name)
    {
        await Task.Yield();
        AssertSubclu<double>(name);
        AssertSubclu<float>(name);
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_FindsAClusterThatExistsOnlyInSomeColumns()
    {
        await Task.Yield();
        // 60 of 100 rows are together in columns 0 and 2, and spread out in column 1.
        var random = new Random(5);
        var data = new Matrix<double>(100, 3);
        for (int i = 0; i < 100; i++)
        {
            for (int c = 0; c < 3; c++) data[i, c] = 10 * random.NextDouble();
            if (i < 60) (data[i, 0], data[i, 2]) = (3.1 + 0.8 * random.NextDouble(), 7.1 + 0.8 * random.NextDouble());
        }

        (data[98, 0], data[98, 2], data[99, 0], data[99, 2]) = (0, 0, 10, 10); // the grid covers 0 to 10
        var model = new CLIQUE<double>(new CLIQUEOptions<double> { DensityThreshold = 0.3 });
        model.Train(data);
        var clusters = model.SubspaceClusters ?? throw new InvalidOperationException("no clusters");
        var largest = Assert.Single(clusters, cluster => cluster.Dimensionality == 2);
        Assert.Equal(new[] { 0, 2 }, largest.Dimensions);
        Assert.True(Enumerable.Range(0, 60).All(largest.Points.Contains));
        Assert.DoesNotContain(clusters, cluster => cluster.Dimensions.Contains(1));

        // The two columns hold at least half of the rows in their cluster, so they give the labels.
        Assert.Equal(1, model.NumClusters);
        Assert.Equal(Enumerable.Range(0, 100).Select(row => largest.Points.Contains(row) ? 0 : -1), Labels(model.Labels));
        Assert.Equal(Labels(model.Labels), Labels(model.Predict(data)));

        // With a higher share, one column does, with more rows in its clusters.
        double share = (largest.Points.Count + 1) / 100.0;
        var single = new CLIQUE<double>(new CLIQUEOptions<double> { DensityThreshold = 0.3, MinLabelCoverage = share });
        single.Train(data);
        int most = clusters.Where(cluster => cluster.Dimensionality == 1).GroupBy(cluster => cluster.Dimensions[0])
            .Max(column => column.Sum(cluster => cluster.Points.Count));
        Assert.True(most > largest.Points.Count);
        Assert.Equal(most, Labels(single.Labels).Count(label => label >= 0));
        Assert.Equal(Labels(single.Labels), Labels(single.Predict(data)));
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_Labels_HaveNoGaps_WhenClustersOfSmallerSubspacesOverlap()
    {
        await Task.Yield();
        for (int seed = 0; seed < 20; seed++)
        {
            var random = new Random(seed);
            var data = new Matrix<double>(60, 3);
            for (int i = 0; i < 60; i++)
            {
                for (int c = 0; c < 3; c++) data[i, c] = random.NextDouble();
            }

            var model = new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 5, MinPoints = 4, MaxSubspaceDimensions = 2 });
            model.Train(data);
            var used = Labels(model.Labels).Where(label => label >= 0).Distinct().OrderBy(label => label).ToArray();
            Assert.Equal(Enumerable.Range(0, model.NumClusters), used);
            Assert.Equal(Labels(model.Labels), Labels(model.Predict(data)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_PruningKeepsTheSubspacesOfThePapersRule()
    {
        await Task.Yield();
        // The data and both results are those of scripts/reference-fixtures/clique_pruning.py.
        var data = new Matrix<double>(90, 7);
        var centers = new[] { 0, 4, 9 };
        for (int i = 0; i < 90; i++)
        {
            for (int j = 0; j < 7; j++)
            {
                data[i, j] = j < 4 && i % (3 * j + 4) != 0
                    ? centers[i % 3] + i * (j + 3) % 7 * 0.13
                    : i * (6 * j + 5) % 62 * 0.151;
            }
        }

        string[] Subspaces(CLIQUEOptions<double> options, int minPoints = 8)
        {
            options.MinPoints = minPoints;
            var model = new CLIQUE<double>(options);
            model.Train(data);
            var clusters = model.SubspaceClusters ?? throw new InvalidOperationException("No subspace clusters.");
            return clusters.Select(cluster => string.Join(",", cluster.Dimensions)).Distinct()
                .OrderBy(name => name.Length).ThenBy(name => name, StringComparer.Ordinal).ToArray();
        }

        Assert.Equal(new[] { "1", "2", "3", "4", "5", "2,3" }, Subspaces(new CLIQUEOptions<double> { PruneSubspaces = true }));
        Assert.Equal(new[] { 7, 6, 4, 1 }, Subspaces(new CLIQUEOptions<double>())
            .GroupBy(name => name.Length).OrderBy(group => group.Key).Select(group => group.Count()));

        // 18 subspaces have dense units.
        Assert.Equal(18, Subspaces(new CLIQUEOptions<double> { MaxSubspaces = 18 }).Length);
        var error = Assert.Throws<InvalidOperationException>(() => Subspaces(new CLIQUEOptions<double> { MaxSubspaces = 17 }));
        Assert.Contains("MaxSubspaceDimensions", error.Message);
        Assert.Contains("PruneSubspaces", error.Message);

        // Training works with each value that the error names.
        string Advice(string message, string setting)
        {
            var match = System.Text.RegularExpressions.Regex.Match(message, setting + @"(?: to| =) ([0-9.]*[0-9])");
            Assert.True(match.Success, message);
            return match.Groups[1].Value;
        }

        int rows = int.Parse(Advice(error.Message, "MinPoints"), System.Globalization.CultureInfo.InvariantCulture);
        Assert.InRange(Subspaces(new CLIQUEOptions<double> { MaxSubspaces = 17 }, rows).Length, 1, 17);
        int dimensions = int.Parse(Advice(error.Message, "MaxSubspaceDimensions"), System.Globalization.CultureInfo.InvariantCulture);
        Assert.InRange(Subspaces(new CLIQUEOptions<double> { MaxSubspaces = 17, MaxSubspaceDimensions = dimensions }).Length, 1, 17);

        error = Assert.Throws<InvalidOperationException>(() => Subspaces(new CLIQUEOptions<double> { MaxSubspaces = 17 }, 0));
        double share = double.Parse(Advice(error.Message, "DensityThreshold"), System.Globalization.CultureInfo.InvariantCulture);
        Assert.InRange(Subspaces(new CLIQUEOptions<double> { MaxSubspaces = 17, DensityThreshold = share }, 0).Length, 1, 17);
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_WithManyRows_StopsATooLargeSearchOnASample_AndKeepsOtherResults()
    {
        await Task.Yield();
        // Every column splits the rows into the same three groups, so all 1023 subspaces of the 10 columns are dense.
        var data = new Matrix<double>(10000, 10);
        for (int i = 0; i < 10000; i++)
            for (int j = 0; j < 10; j++) data[i, j] = i % 3 * 4 + i * (j + 3) % 7 * 0.05;

        CLIQUE<double> Fit(CLIQUEOptions<double> options)
        {
            var model = new CLIQUE<double>(options);
            model.Train(data);
            return model;
        }

        var error = Assert.Throws<InvalidOperationException>(() => Fit(new CLIQUEOptions<double> { MaxSubspaces = 100 }));
        Assert.Contains("MaxSubspaceDimensions = 2", error.Message); // 10 columns and 45 pairs; the 120 triples would be too many
        var match = System.Text.RegularExpressions.Regex.Match(error.Message, "DensityThreshold to ([0-9.]*[0-9])");
        Assert.True(match.Success, error.Message);
        double share = double.Parse(match.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
        Fit(new CLIQUEOptions<double> { MaxSubspaces = 100, DensityThreshold = share });

        var limited = Fit(new CLIQUEOptions<double> { MaxSubspaces = 100, MaxSubspaceDimensions = 2 });
        var unlimited = Fit(new CLIQUEOptions<double> { MaxSubspaces = 0, MaxSubspaceDimensions = 2 });
        Assert.Equal(3, limited.NumClusters);
        Assert.Equal(Labels(unlimited.Labels), Labels(limited.Labels));
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_ManyCandidatesWithoutDenseUnits_DoNotStopTheSearch()
    {
        await Task.Yield();
        // 40 columns of noise: nearly all 780 pairs have a dense unit, and practically none of their 9880 triples.
        var random = new Random(1);
        var data = new Matrix<double>(500, 40);
        for (int i = 0; i < 500; i++)
            for (int j = 0; j < 40; j++) data[i, j] = random.NextDouble();
        var model = new CLIQUE<double>(new CLIQUEOptions<double> { MinPoints = 9, MaxSubspaces = 2000 });
        model.Train(data);
        var clusters = model.SubspaceClusters ?? throw new InvalidOperationException("No subspace clusters.");
        Assert.InRange(clusters.Select(cluster => string.Join(",", cluster.Dimensions)).Distinct().Count(), 700, 2000);
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_OneRowNeverMakesADenseCell_UnlessMinPointsIsOne()
    {
        await Task.Yield();
        var data = new Matrix<double>(10, 1);
        for (int i = 0; i < 10; i++) data[i, 0] = i;
        var model = new CLIQUE<double>(new CLIQUEOptions<double>());
        model.Train(data);
        Assert.Equal(0, model.NumClusters);
        var single = new CLIQUE<double>(new CLIQUEOptions<double> { MinPoints = 1 });
        single.Train(data);
        Assert.Equal(1, single.NumClusters);
    }

    [Fact(Timeout = 120000)]
    public async Task Clique_ThresholdIsAFractionOfTheRows_AndRowsOutsideTheGridAreNoise()
    {
        await Task.Yield();
        // 95 rows: 9 of them are 9.5 percent, which is not above 10 percent.
        var data = new Matrix<double>(95, 1);
        for (int i = 0; i < 95; i++) data[i, 0] = i < 9 ? 0 : i < 20 ? 5 : 10 + i;
        var model = new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 100, DensityThreshold = 0.1 });
        model.Train(data);
        Assert.Equal(1, model.NumClusters);
        Assert.Equal(new[] { -1, 0, -1, -1 }, Labels(model.Predict(new Matrix<double>(new[,] { { 0.0 }, { 5 }, { -3 }, { 1e9 } }))));
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        void Keeps(ClusteringBase<double> model, ClusteringBase<double> loaded, JToken reference)
        {
            var data = Matrix<double>(reference, "data");
            model.Train(data, new Vector<double>(data.Rows));
            loaded.Deserialize(model.Serialize());
            Assert.Equal(Integers(reference, "labels").Count(label => label >= 0), Labels(model.Labels).Count(label => label >= 0));
            Assert.Equal(Labels(model.Labels), Labels(model.Predict(data)));
            Assert.Equal(model.Predict(data).ToArray(), loaded.Predict(data).ToArray());
            Assert.Equal(model.Predict(data).ToArray(), model.DeepCopy().Predict(data).ToArray());
        }

        Keeps(new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 10, MinPoints = 4, MinLabelCoverage = 0 }), new CLIQUE<double>(), Case("clique", "defaults"));
        Keeps(new SUBCLU<double>(), new SUBCLU<double>(), Case("subclu", "defaults"));
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("subclu", "defaults");
        var data = Matrix<double>(reference, "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(new SUBCLU<double>()).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(Integers(reference, "labels"), Labels(result.Predict(data)));
        Assert.Equal(result.Predict(data).ToArray(), loaded.Predict(data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Subclu_StopsBeforeASearchAboveTheLimit()
    {
        await Task.Yield();
        // One dense group: all 2^6 - 1 = 63 subspaces have it.
        var data = new Matrix<double>(20, 6);
        for (int i = 0; i < 20; i++)
        {
            for (int j = 0; j < 6; j++) data[i, j] = 0.01 * ((i * (j + 3)) % 20);
        }

        SUBCLU<double> Fit(int limit)
        {
            var model = new SUBCLU<double>(new SUBCLUOptions<double> { MaxSubspaces = limit });
            model.Train(data, new Vector<double>(20));
            return model;
        }

        Assert.Equal(1, Fit(63).NumClusters);
        Assert.Equal(1, Fit(0).NumClusters);
        string message = Assert.Throws<ArgumentException>(() => Fit(62)).Message;
        Assert.Contains("MaxSubspaces (62)", message);
        Assert.Throws<ArgumentException>(() => Fit(-1));
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("subclu", "defaults"), "data");
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        void Rejects(ClusteringBase<double> model, Matrix<double>? x = null)
            => Assert.ThrowsAny<ArgumentException>(() => model.Train(x ?? data, new Vector<double>((x ?? data).Rows)));

        Rejects(new CLIQUE<double>(new() { NumIntervals = 0 }));
        Rejects(new CLIQUE<double>(new() { DensityThreshold = 1 }));
        Rejects(new CLIQUE<double>(new() { DensityThreshold = double.NaN }));
        Rejects(new CLIQUE<double>(new() { MinPoints = -1 }));
        Rejects(new CLIQUE<double>(new() { MaxSubspaceDimensions = -1 }));
        Rejects(new CLIQUE<double>(new() { MaxSubspaces = -1 }));
        Rejects(new CLIQUE<double>(new() { MinLabelCoverage = -0.1 }));
        Rejects(new CLIQUE<double>(new() { MinLabelCoverage = 1.1 }));
        Rejects(new CLIQUE<double>(new() { MinLabelCoverage = double.NaN }));
        Rejects(new CLIQUE<double>(new() { DistanceMetric = new ManhattanDistance<double>() })); // it would have no effect
        Rejects(new CLIQUE<double>(), withNaN);
        Rejects(new SUBCLU<double>(new() { Epsilon = 0 }));
        Rejects(new SUBCLU<double>(new() { MinPoints = 0 }));
        Rejects(new SUBCLU<double>(new() { MinClusterSize = 0 }));
        Rejects(new SUBCLU<double>(new() { MaxSubspaceDimensions = -1 }));
        Rejects(new SUBCLU<double>(new() { DistanceMetric = new CosineDistance<double>() })); // it can shrink with more columns
        Rejects(new SUBCLU<double>(), withNaN);
    }

    private static void AssertClique<T>(string name)
    {
        var reference = Case("clique", name);
        var data = Matrix<T>(reference, "data");
        // pyclustering labels rows in the space of all columns.
        var model = new CLIQUE<T>(new CLIQUEOptions<T>
        {
            NumIntervals = Integer(reference, "intervals"), MinPoints = Integer(reference, "sparse") + 1, MinLabelCoverage = 0
        });
        model.Train(data, new Vector<T>(data.Rows));

        // pyclustering numbers its clusters in another order.
        var expected = Integers(reference, "labels");
        var actual = Labels(model.Labels);
        Assert.Equal(ByFirstAppearance(expected), ByFirstAppearance(actual));
        Assert.Equal(actual, Labels(model.Predict(data)));
    }

    private static int[] ByFirstAppearance(int[] labels)
    {
        var order = labels.Where(label => label >= 0).Distinct().ToList();
        return labels.Select(label => label < 0 ? -1 : order.IndexOf(label)).ToArray();
    }

    private static void AssertSubclu<T>(string name)
    {
        var reference = Case("subclu", name);
        var data = Matrix<T>(reference, "data");
        IDistanceMetric<T>? metric = Field(reference, "metric").Value<string>() switch
        {
            "manhattan" => new ManhattanDistance<T>(),
            "chebyshev" => new ChebyshevDistance<T>(),
            _ => null
        };
        var model = new SUBCLU<T>(new SUBCLUOptions<T>
        {
            Epsilon = Number(reference, "epsilon"), MinPoints = Integer(reference, "minPoints"),
            MaxSubspaceDimensions = Integer(reference, "most"), DistanceMetric = metric
        });
        model.Train(data, new Vector<T>(data.Rows));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Predict(data)));
        Assert.Equal(
            ((JArray)Field(reference, "clusters")).Select(cluster => string.Join(",", Integers(cluster, "columns")) + ":" + string.Join(",", Integers(cluster, "rows"))),
            (model.SubspaceClusters ?? throw new InvalidOperationException("no clusters")).Select(cluster =>
                string.Join(",", cluster.Dimensions) + ":" + string.Join(",", cluster.Points.OrderBy(row => row))));
    }
}
