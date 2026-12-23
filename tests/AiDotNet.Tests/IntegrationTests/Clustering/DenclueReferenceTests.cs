using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// DENCLUE against the definitions of its paper: densities from scikit-learn's KernelDensity, attractors climbed to 1e-13,
/// and connected clusters from the dense regions of a fine grid (SciPy).
/// </summary>
public class DenclueReferenceTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("denclue");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Clusters_MatchTheDefinition_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-7);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Clusters_MatchTheDefinition_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-3);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        foreach (string name in new[] { "noise", "ring-connected" })
        {
            var reference = Case("denclue", name);
            var model = Fit<double>(reference);
            var loaded = new Denclue<double>();
            loaded.Deserialize(model.Serialize());
            var clone = Assert.IsType<Denclue<double>>(model.DeepCopy());
            var other = Matrix<double>(reference, "other");
            Assert.Equal(model.Predict(other).ToArray(), clone.Predict(other).ToArray());
            Assert.Equal(model.GetDensity(other.GetRow(0)), loaded.GetDensity(other.GetRow(0)));
            Assert.Equal(Labels(model.Labels), Labels(loaded.Predict(Matrix<double>(reference, "data"))));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("denclue", "three-groups");
        var data = Matrix<double>(reference, "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(new Denclue<double>()).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(Integers(reference, "labels"), Labels(result.Predict(data)));
        Assert.Equal(result.Predict(data).ToArray(), loaded.Predict(data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("denclue", "three-groups"), "data");
        void Rejects(DenclueOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new Denclue<double>(options).Train(x));

        Rejects(new() { Bandwidth = 0 }, data);
        Rejects(new() { Bandwidth = double.NaN }, data);
        Rejects(new() { MinDensity = -1 }, data);
        Rejects(new() { AttractorMergeThreshold = -1 }, data);
        Rejects(new() { ConvergenceThreshold = double.NaN }, data);
        Rejects(new() { MaxIterations = 0 }, data);
        Rejects(new() { DistanceMetric = new ManhattanDistance<double>() }, data); // it would have no effect
        Rejects(new(), new Matrix<double>(0, 2));
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);

        // The Euclidean distance is the one it uses.
        new Denclue<double>(new DenclueOptions<double> { DistanceMetric = new EuclideanDistance<double>() }).Train(data);
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("denclue", name);
        var model = Fit<T>(reference);
        var ops = MathHelper.GetNumericOperations<T>();
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));

        var attractors = model.Attractors ?? throw new InvalidOperationException("no attractors");
        var densities = model.AttractorDensities ?? throw new InvalidOperationException("no densities");
        var expected = Matrix<double>(reference, "attractors");
        var expectedDensities = Numbers(reference, "densities");
        Assert.Equal(expected.Rows, attractors.Length);
        for (int a = 0; a < attractors.Length; a++)
        {
            for (int c = 0; c < expected.Columns; c++) Assert.InRange(ops.ToDouble(attractors[a][c]) - expected[a, c], -tolerance, tolerance);
            Assert.InRange(ops.ToDouble(densities[a]) - expectedDensities[a], -tolerance, tolerance);
        }

        // Each cluster's center is its densest attractor.
        var clusters = Integers(reference, "attractorClusters");
        for (int cluster = 0; cluster < model.NumClusters; cluster++)
        {
            int best = Enumerable.Range(0, clusters.Length).Where(a => clusters[a] == cluster).OrderByDescending(a => expectedDensities[a]).First();
            Assert.InRange(ops.ToDouble((model.ClusterCenters ?? throw new InvalidOperationException("no centers"))[cluster, 0]) - expected[best, 0], -tolerance, tolerance);
        }

        var other = Matrix<T>(reference, "other");
        var otherDensities = Numbers(reference, "otherDensities");
        for (int i = 0; i < other.Rows; i++) Assert.InRange(ops.ToDouble(model.GetDensity(other.GetRow(i))) - otherDensities[i], -tolerance, tolerance);
        Assert.Equal(Labels(model.Labels), Labels(model.Predict(Matrix<T>(reference, "data"))));
    }

    private static Denclue<T> Fit<T>(JToken reference)
    {
        var model = new Denclue<T>(new DenclueOptions<T>
        {
            Bandwidth = Number(reference, "bandwidth"),
            MinDensity = Number(reference, "minDensity"),
            ConnectAttractors = Field(reference, "connect").Value<bool>(),
            ConvergenceThreshold = typeof(T) == typeof(double) ? 1e-11 : 1e-6,
            AttractorMergeThreshold = 0.05,
            MaxIterations = 5000
        });
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }

    /// <summary>
    /// A file saved by 0.236.1, which standardized the rows: its attractors mean something else now, so it is refused with
    /// what to do, and the model that was asked to load it stays as it was.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task AFileOfAnOlderRelease_IsRefusedAndLeavesTheModelAsItWas()
    {
        await Task.Yield();
        var document = JObject.Parse(File.ReadAllText(Path.Combine(
            AppContext.BaseDirectory, "IntegrationTests", "Clustering", "ReferenceData", "denclue_0.236.1.json")));
        byte[] file = Convert.FromBase64String(document.Value<string>("file") ?? throw new InvalidDataException("No file."));
        var data = new Matrix<double>(60, 3);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < data.Columns; j++) data[i, j] = Math.Sin(0.37 * i + 1.3 * j) + 0.05 * i;
        }

        var model = new Denclue<double>();
        model.Train(data);
        var before = model.Predict(data).ToArray();

        var refused = Assert.Throws<InvalidDataException>(() => model.Deserialize(file));

        Assert.Contains("Refit the model and save it again", refused.Message);
        Assert.Equal(before, model.Predict(data).ToArray());
    }
}
