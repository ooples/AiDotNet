using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>Feature selection and measured feature importance, for every clustering model in the library.</summary>
public class ClusteringFeatureSelectionTests
{
    // Every concrete model, found by reflection, so that a new one cannot miss the shared behaviour unnoticed.
    public static IEnumerable<object[]> Models => typeof(ClusteringBase<>).Assembly.GetTypes()
        .Where(type => !type.IsAbstract && type.IsGenericTypeDefinition && IsClusteringModel(type))
        .Select(type => new object[] { type.Name.Split('`')[0] });

    [Fact]
    public void EveryModel_IsCovered() => Assert.True(Models.Count() >= 26, $"Only {Models.Count()} models were found.");

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task SelectedFeatures_AreTheOnlyOnesUsed(string name)
    {
        await Task.Yield();
        var data = Blobs();

        // The ignored columns hold values that every model rejects or that would dominate the distances.
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = double.NaN;
            data[i, 2] = 1e6 * (i % 7);
        }

        var narrow = Columns(data, 3, 1);
        var expected = Create(name);
        expected.Train(narrow, new Vector<double>(data.Rows));
        var model = Create(name);
        model.SetActiveFeatureIndices(new[] { 3, 1 });
        model.Train(data, new Vector<double>(data.Rows));

        var loaded = Create(name);
        loaded.Deserialize(model.Serialize());
        foreach (var candidate in new[] { model, loaded, Assert.IsAssignableFrom<ClusteringBase<double>>(model.DeepCopy()) })
        {
            Assert.Equal(new[] { 3, 1 }, candidate.GetActiveFeatureIndices());
            Assert.True(candidate.IsFeatureUsed(3));
            Assert.False(candidate.IsFeatureUsed(2));
            Assert.Equal(new[] { 4 }, candidate.GetInputShape());
            Assert.Equal(Labels(expected.Labels), Labels(candidate.Labels));
            Assert.Equal(Labels(expected.Predict(narrow)), Labels(candidate.Predict(data)));
            Assert.Equal(Labels(expected.Predict(narrow)), Labels(candidate.Predict(narrow)));
            if (expected.ClusterCenters is { } centers) Assert.Equal(centers.ToArray(), candidate.ClusterCenters?.ToArray());
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task ChangedSelection_DiscardsTheFit(string name)
    {
        await Task.Yield();
        var data = Blobs();
        var model = Create(name);
        model.Train(data, new Vector<double>(data.Rows));
        var labels = Labels(model.Labels);

        model.SetActiveFeatureIndices(new[] { 0, 1, 2, 3 });
        Assert.True(model.IsTrained);
        Assert.Equal(labels, Labels(model.Labels));

        model.SetActiveFeatureIndices(new[] { 0, 1 });
        Assert.False(model.IsTrained);
        Assert.Throws<InvalidOperationException>(() => model.Predict(data));

        model.Train(data, new Vector<double>(data.Rows));
        Assert.Equal(data.Rows, model.Predict(data).Length);
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Models))]
    public async Task Importance_IsMeasuredAndRepeats(string name)
    {
        await Task.Yield();
        var data = Blobs();
        for (int i = 0; i < data.Rows; i++) data[i, 2] = 4.0;
        var model = Create(name);
        model.SetActiveFeatureIndices(new[] { 1, 2, 3 });
        model.Train(data, new Vector<double>(data.Rows));

        var importances = model.GetFeatureImportances();
        Assert.Equal(4, importances.Length);
        Assert.Equal(0.0, importances[0]);  // not selected
        Assert.Equal(0.0, importances[2]);  // constant, so shuffling it changes nothing
        Assert.Equal(importances.ToArray(), model.GetFeatureImportances().ToArray());

        model.FeatureNames = new[] { "a", "b", "c", "d" };
        var named = model.GetFeatureImportance();
        Assert.Equal(new[] { "a", "b", "c", "d" }, named.Keys);
        Assert.Equal(importances.ToArray(), named.Values);

        var copy = Assert.IsAssignableFrom<ClusteringBase<double>>(model.DeepCopy());
        Assert.Equal(importances.ToArray(), copy.GetFeatureImportances().ToArray());

        var loaded = Create(name);
        loaded.Deserialize(model.Serialize());
        Assert.Throws<InvalidOperationException>(() => loaded.GetFeatureImportances());
    }

    [Fact(Timeout = 120000)]
    public async Task Importance_FollowsTheSeparatingFeature()
    {
        await Task.Yield();

        // More rows than the model samples. Only column 1 separates the two groups; column 0 is noise.
        var random = new Random(5);
        var data = new Matrix<double>(3000, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = random.NextDouble();
            data[i, 1] = 100 * (i % 2) + random.NextDouble();
        }

        var model = new KMeans<double>(new KMeansOptions<double> { NumClusters = 2, Seed = 1 });
        model.Train(data, new Vector<double>(data.Rows));
        var importances = model.GetFeatureImportances();
        Assert.Equal(0.0, importances[0]);
        Assert.InRange(importances[1], 0.9, 1.1);
    }

    [Theory(Timeout = 120000)]
    [InlineData(10)]
    [InlineData(100000)]
    public async Task SavedFile_DoesNotGrowWithTheImportanceSample(int sampleSize)
    {
        await Task.Yield();
        var model = new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1, FeatureImportanceSampleSize = sampleSize });
        var small = new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1, FeatureImportanceSampleSize = 1 });
        var data = Blobs();
        model.Train(data, new Vector<double>(data.Rows));
        small.Train(data, new Vector<double>(data.Rows));
        Assert.InRange(model.Serialize().Length - small.Serialize().Length, -100, 100);

        // Training on after loading starts a new sample.
        var streamed = new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double> { NumClusters = 3, Seed = 1, FeatureImportanceSampleSize = sampleSize });
        streamed.PartialFit(data);
        var loaded = new MiniBatchKMeans<double>();
        loaded.Deserialize(streamed.Serialize());
        loaded.PartialFit(data);
        Assert.Equal(4, loaded.GetFeatureImportances().Length);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0, 1000)]
    [InlineData(5, 0)]
    public async Task InvalidImportanceOptions_AreRejected(int shuffles, int sampleSize)
    {
        await Task.Yield();
        var data = Blobs();
        var model = new KMeans<double>(new KMeansOptions<double>
        {
            NumClusters = 3, Seed = 1, FeatureImportanceShuffles = shuffles, FeatureImportanceSampleSize = sampleSize,
        });
        Assert.Throws<ArgumentException>(() =>
        {
            model.Train(data, new Vector<double>(data.Rows));
            model.GetFeatureImportances();
        });
    }

    [Fact(Timeout = 120000)]
    public async Task Importance_WithoutTrainingRowsOrFeatures_IsRefused()
    {
        await Task.Yield();
        Assert.Throws<InvalidOperationException>(() => new KMeans<double>().GetFeatureImportances());

        var similarity = new Matrix<double>(new double[,] { { 1, .9, .1, 0 }, { .9, 1, 0, .1 }, { .1, 0, 1, .9 }, { 0, .1, .9, 1 } });
        SpectralClustering<double> Precomputed() => new(new SpectralOptions<double>
        {
            NumClusters = 2, Affinity = AffinityType.Precomputed, Seed = 1,
        });
        var model = Precomputed();
        model.Train(similarity, new Vector<double>(4));
        Assert.Throws<NotSupportedException>(() => model.GetFeatureImportances());

        var restricted = Precomputed();
        restricted.SetActiveFeatureIndices(new[] { 0, 1 });
        Assert.Throws<InvalidOperationException>(() => restricted.Train(similarity, new Vector<double>(4)));
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSelections_AreRejected()
    {
        await Task.Yield();
        var data = Blobs();
        var model = new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1 });
        Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(Array.Empty<int>()));
        Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(new[] { 1, 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { -1 }));

        // The number of features is known only from training, so this one is found there.
        model.SetActiveFeatureIndices(new[] { 0, 9 });
        Assert.Throws<ArgumentException>(() => model.Train(data, new Vector<double>(data.Rows)));

        model.SetActiveFeatureIndices(new[] { 0, 3 });
        model.Train(data, new Vector<double>(data.Rows));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { 4 }));
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, 5)));
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, 3)));
    }

    [Fact(Timeout = 120000)]
    public async Task WeightsStartingCentersAndStreams_UseTheSelection()
    {
        await Task.Yield();
        var data = Blobs();
        var narrow = Columns(data, 3, 0);
        var weights = Vector<double>.FromEnumerable(Enumerable.Range(0, data.Rows).Select(i => 1.0 + i % 3));
        var starts = new Matrix<double>(3, 4);
        for (int c = 0; c < 3; c++) for (int j = 0; j < 4; j++) starts[c, j] = data[c * 30, j];

        var full = new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, InitialCenters = starts, Seed = 1 });
        full.SetActiveFeatureIndices(new[] { 3, 0 });
        full.Train(data, new Vector<double>(data.Rows), weights);
        var reduced = new KMeans<double>(new KMeansOptions<double>
        {
            NumClusters = 3, InitialCenters = Columns(starts, 3, 0), Seed = 1,
        });
        reduced.Train(narrow, new Vector<double>(data.Rows), weights);
        Assert.Equal(reduced.ClusterCenters?.ToArray(), full.ClusterCenters?.ToArray());
        Assert.Equal(reduced.Transform(narrow).ToArray(), full.Transform(data).ToArray());
        Assert.Equal(reduced.Score(narrow), full.Score(data));

        var batches = new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double> { NumClusters = 3, InitialCenters = starts, Seed = 1 });
        batches.SetActiveFeatureIndices(new[] { 3, 0 });
        var plain = new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double>
        {
            NumClusters = 3, InitialCenters = Columns(starts, 3, 0), Seed = 1,
        });
        for (int i = 0; i < 3; i++)
        {
            batches.PartialFit(data);
            plain.PartialFit(narrow);
        }

        Assert.Equal(plain.ClusterCenters?.ToArray(), batches.ClusterCenters?.ToArray());

        var online = new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = 3, Seed = 1 });
        online.SetActiveFeatureIndices(new[] { 3, 0 });
        online.Train(data, new Vector<double>(data.Rows));
        var onlinePlain = new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = 3, Seed = 1 });
        onlinePlain.Train(narrow, new Vector<double>(data.Rows));
        for (int i = 0; i < 10; i++) Assert.Equal(onlinePlain.PartialFit(narrow.GetRow(i)), online.PartialFit(data.GetRow(i)));
        Assert.Equal(Labels(onlinePlain.Predict(narrow)), Labels(online.Predict(data)));
    }

    [Fact(Timeout = 120000)]
    public async Task SubspaceClusters_NameTheOriginalFeatures()
    {
        await Task.Yield();
        var data = Blobs();
        var model = new CLIQUE<double>(new CLIQUEOptions<double>());
        model.SetActiveFeatureIndices(new[] { 1, 3 });
        model.Train(data, new Vector<double>(data.Rows));
        var clusters = model.SubspaceClusters ?? throw new InvalidOperationException("No subspace clusters.");
        Assert.NotEmpty(clusters);
        Assert.All(clusters, cluster => Assert.All(cluster.Dimensions, dimension => Assert.Contains(dimension, new[] { 1, 3 })));
        Assert.Contains(clusters, cluster => cluster.Dimensions.Contains(3));
    }

    [Fact]
    public void AdjustedRandIndex_OfTheSameSingleCluster_IsOne()
    {
        // scikit-learn 1.10.0: adjusted_rand_score([0, 0, 0], [5, 5, 5]) == 1.0 and ([0, 1, 2], [2, 0, 1]) == 1.0.
        var index = new AdjustedRandIndex<double>();
        Assert.Equal(1.0, index.Compute(new Vector<double>(3), new Vector<double>(new double[] { 5, 5, 5 })));
        Assert.Equal(1.0, index.Compute(new Vector<double>(new double[] { 0, 1, 2 }), new Vector<double>(new double[] { 2, 0, 1 })));
        Assert.Equal(0.0, index.Compute(new Vector<double>(3), new Vector<double>(new double[] { 0, 1, 2 })));
    }

    private static bool IsClusteringModel(Type type)
    {
        for (var walk = type.BaseType; walk is not null; walk = walk.BaseType)
        {
            if (walk.IsGenericType && walk.GetGenericTypeDefinition() == typeof(ClusteringBase<>)) return true;
        }

        return false;
    }

    /// <summary>The model with its default options, a fixed seed, and three clusters where it takes a number.</summary>
    private static ClusteringBase<double> Create(string name)
    {
        var type = typeof(ClusteringBase<>).Assembly.GetTypes()
            .Single(t => t.Name == name + "`1" && IsClusteringModel(t)).MakeGenericType(typeof(double));
        var constructor = type.GetConstructors()
            .First(c => c.GetParameters().Length > 0 && typeof(ClusteringOptions<double>).IsAssignableFrom(c.GetParameters()[0].ParameterType));
        var options = Activator.CreateInstance(constructor.GetParameters()[0].ParameterType) as ClusteringOptions<double>
            ?? throw new InvalidOperationException($"{name} has no clustering options.");
        options.Seed = 42;
        foreach (var count in new[] { "NumClusters", "NumComponents" })
        {
            options.GetType().GetProperty(count, BindingFlags.Public | BindingFlags.Instance)?.SetValue(options, 3);
        }

        var arguments = constructor.GetParameters().Select((parameter, i) => i == 0 ? options : Type.Missing).ToArray();
        return constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, null) as ClusteringBase<double>
            ?? throw new InvalidOperationException($"{name} could not be created.");
    }

    /// <summary>Three groups of 30 rows that every one of the four columns separates.</summary>
    private static Matrix<double> Blobs()
    {
        var random = new Random(11);
        var data = new Matrix<double>(90, 4);
        for (int i = 0; i < 90; i++)
        {
            for (int j = 0; j < 4; j++) data[i, j] = 5 * ((i / 30 + j) % 3) + random.NextDouble();
        }

        return data;
    }

    private static Matrix<double> Columns(Matrix<double> data, params int[] columns)
    {
        var selected = new Matrix<double>(data.Rows, columns.Length);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < columns.Length; j++) selected[i, j] = data[i, columns[j]];
        }

        return selected;
    }
}
