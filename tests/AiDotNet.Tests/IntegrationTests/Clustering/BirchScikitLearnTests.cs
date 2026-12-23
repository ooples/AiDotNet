using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// BIRCH against scikit-learn 1.10.0: subclusters, labels, and fitting in parts.
/// </summary>
public class BirchScikitLearnTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("birch");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-10);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-5);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new BIRCHOptions<double>();
        Assert.Equal(0.5, options.Threshold);
        Assert.Equal(50, options.BranchingFactor);
        Assert.Equal(3, options.NumClusters);
        Assert.True(options.ComputeLabels);
    }

    [Fact(Timeout = 120000)]
    public async Task PartialFit_ContinuesAfterTrainAndAfterLoading()
    {
        await Task.Yield();
        var reference = Case("birch", "in-parts");
        var data = Matrix<double>(reference, "data");
        var whole = new BIRCH<double>(Options<double>(reference));
        whole.Train(data);

        var started = new BIRCH<double>(Options<double>(reference));
        started.Train(data.GetSubMatrix(0, 0, 90, data.Columns));
        var loaded = new BIRCH<double>();
        loaded.Deserialize(started.Serialize());
        var clone = Assert.IsType<BIRCH<double>>(started.DeepCopy());

        foreach (var model in new[] { started, loaded, clone })
        {
            model.PartialFit(data.GetSubMatrix(90, 0, data.Rows - 90, data.Columns));
            Assert.Equal(Centers(whole), Centers(model));
            Assert.Equal(whole.Predict(data).ToArray(), model.Predict(data).ToArray());
            Assert.Equal(whole.ClusterCenters?.ToArray(), model.ClusterCenters?.ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task PartialFit_WithOtherFeaturesThanBefore_StartsAgain()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("birch", "defaults"), "data");
        var model = new BIRCH<double>();
        model.PartialFit(data);
        model.SetActiveFeatureIndices(new[] { 0, 2 });
        model.PartialFit(data);

        var expected = new BIRCH<double>();
        expected.Train(Columns(data, 0, 2));
        Assert.Equal(Centers(expected), Centers(model));
    }

    private static Matrix<double> Columns(Matrix<double> data, params int[] columns)
    {
        var selected = new Matrix<double>(data.Rows, columns.Length);
        for (int c = 0; c < columns.Length; c++) selected.SetColumn(c, data.GetColumn(columns[c]));
        return selected;
    }

    [Fact(Timeout = 120000)]
    public async Task ComputeLabels_False_LeavesThemOut_AndFitPredictStillReturnsThem()
    {
        await Task.Yield();
        var reference = Case("birch", "defaults");
        var data = Matrix<double>(reference, "data");
        var model = new BIRCH<double>(new BIRCHOptions<double> { ComputeLabels = false });
        var labels = model.FitPredict(data);

        Assert.Null(model.Labels);
        Assert.Equal(Integers(reference, "labels"), labels.ToArray().Select(label => (int)label).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("birch", "threshold");
        var data = Matrix<double>(reference, "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new BIRCH<double>(Options<double>(reference))).Build(data);

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());

        Assert.Equal(Integers(reference, "labels"), result.Predict(data).ToArray().Select(label => (int)label).ToArray());
        Assert.Equal(result.Predict(data).ToArray(), loaded.Predict(data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("birch", "defaults"), "data");
        void Rejects(BIRCHOptions<double> options, Matrix<double> x)
            => Assert.Throws<ArgumentException>(() => new BIRCH<double>(options).Train(x));

        Rejects(new() { Threshold = 0 }, data);
        Rejects(new() { Threshold = double.NaN }, data);
        Rejects(new() { BranchingFactor = 1 }, data);
        Rejects(new() { NumClusters = 0 }, data);
        Rejects(new(), new Matrix<double>(0, 3));
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);

        var model = new BIRCH<double>();
        model.PartialFit(data);
        Assert.Throws<ArgumentException>(() => model.PartialFit(new Matrix<double>(5, 2)));
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("birch", name);
        var ops = MathHelper.GetNumericOperations<T>();
        var data = Matrix<T>(reference, "data");
        var model = new BIRCH<T>(Options<T>(reference));
        int parts = Integer(reference, "parts");
        if (parts == 1)
        {
            model.Train(data);
        }
        else
        {
            int size = data.Rows / parts;
            Assert.Equal(0, data.Rows % parts);
            for (int part = 0; part < parts; part++) model.PartialFit(data.GetSubMatrix(part * size, 0, size, data.Columns));
        }

        var expected = Matrix<double>(reference, "centers").ToArray();
        var actual = Centers(model).Select(ops.ToDouble).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1, expected.Max(Math.Abs));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale,
                $"subcluster center [{i}]: scikit-learn {expected[i]:R}, got {actual[i]:R}.");
        }

        Assert.Equal(Integers(reference, "subclusterLabels").Distinct().Count(), model.NumClusters);
        Assert.Equal(Integers(reference, "labels"), model.Predict(data).ToArray().Select(ops.ToInt32).ToArray());
        var labels = model.Labels ?? throw new InvalidOperationException("No labels.");
        Assert.Equal(Integers(reference, "lastLabels"), labels.ToArray().Select(ops.ToInt32).ToArray());
    }

    private static T[] Centers<T>(BIRCH<T> model)
        => (model.LeafEntries ?? throw new InvalidOperationException("No subclusters.")).SelectMany(entry => entry.Centroid).ToArray();

    private static BIRCHOptions<T> Options<T>(JToken reference)
    {
        var options = new BIRCHOptions<T>();
        foreach (var option in ((JObject)Field(reference, "options")).Properties())
        {
            switch (option.Name)
            {
                case "threshold": options.Threshold = option.Value.Value<double>(); break;
                case "branching_factor": options.BranchingFactor = option.Value.Value<int>(); break;
                case "n_clusters": options.NumClusters = option.Value.Value<int?>(); break;
                default: throw new ArgumentOutOfRangeException(nameof(reference), option.Name, "Unknown option.");
            }
        }

        return options;
    }
}
