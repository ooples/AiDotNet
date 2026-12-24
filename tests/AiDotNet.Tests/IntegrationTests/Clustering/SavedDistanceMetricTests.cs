using AiDotNet.Clustering.Base;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>A clusterer loaded into an instance with default options still measures by the metric it was trained with.</summary>
public class SavedDistanceMetricTests
{
    [Theory(Timeout = 120000)]
    [InlineData("BIRCH")]
    [InlineData("CURE")]
    [InlineData("BisectingKMeans")]
    [InlineData("KMeans")]
    [InlineData("KMedoids")]
    public async Task LoadedModel_KeepsItsMetric(string name)
    {
        await Task.Yield();
        var data = Matrix<double>(Case("cure", "four"), "data");
        var other = Matrix<double>(Case("cure", "defaults"), "data");
        for (int i = 0; i < other.Rows; i++) other[i, 0] = 5 - other[i, 0];
        var model = Create(name, trained: true);
        model.Train(data, new Vector<double>(data.Rows));
        var loaded = Create(name, trained: false);
        loaded.Deserialize(model.Serialize());

        Assert.IsType<ChebyshevDistance<double>>(((ClusteringOptions<double>)((IConfigurableModel<double>)loaded).GetOptions()).DistanceMetric);
        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact]
    public void LoadedModel_HasTheOptionsItWasTrainedWith()
    {
        var data = Matrix<double>(Case("cure", "four"), "data");
        var model = new AiDotNet.Clustering.Density.OPTICS<double>(new OPTICSOptions<double>
        {
            MinSamples = 4, MaxEpsilon = 3, MinClusterSize = 6, ExtractionMethod = OPTICSExtractionMethod.DbscanStyle, Seed = 12
        });
        model.Train(data, new Vector<double>(data.Rows));
        var options = new OPTICSOptions<double>();
        new AiDotNet.Clustering.Density.OPTICS<double>(options).Deserialize(model.Serialize());
        Assert.Equal((4, 3.0, 6, OPTICSExtractionMethod.DbscanStyle, 12),
            (options.MinSamples, options.MaxEpsilon, options.MinClusterSize, options.ExtractionMethod, options.Seed));
    }

    /// <summary>The bytes as an older version wrote them: without the entries for the options.</summary>
    private static byte[] WithoutOptions(byte[] file)
    {
        var latin = System.Text.Encoding.GetEncoding("ISO-8859-1");
        string text = latin.GetString(file);
        Assert.Contains(UnsavedOptions.Options, text);
        return latin.GetBytes(text.Replace(UnsavedOptions.Options, "ClusteringBase.Option_").Replace(UnsavedOptions.Names, "ClusteringBase.UnsavedOption_").Replace("._options", "._option_"));
    }

    [Theory]
    [InlineData("HDBSCAN", "MinSamples")]
    [InlineData("CLIQUE", "NumIntervals")]
    [InlineData("SOM", "GridWidth")]
    [InlineData("FuzzyCMeans", "Fuzziness")]
    public void FileWithoutOptions_OnlyLoadsIntoAnInstanceWithOptions_WhenPredictingNeedsThem(string name, string option)
    {
        ClusteringBase<double> New(bool given) => name switch
        {
            "HDBSCAN" => new AiDotNet.Clustering.Density.HDBSCAN<double>(
                given ? new HDBSCANOptions<double> { MinClusterSize = 6, MinSamples = 3, SaveTrainingRows = true } : null),
            "CLIQUE" => new AiDotNet.Clustering.Subspace.CLIQUE<double>(given ? new CLIQUEOptions<double> { NumIntervals = 7 } : null),
            "SOM" => new AiDotNet.Clustering.Neural.SelfOrganizingMap<double>(
                given ? new SOMOptions<double> { GridWidth = 4, GridHeight = 3, Seed = 1 } : null),
            _ => new FuzzyCMeans<double>(given ? new FuzzyCMeansOptions<double> { Fuzziness = 1.5, NumClusters = 3, Seed = 1 } : null)
        };

        var data = Matrix<double>(Case("cure", "four"), "data");
        var model = New(given: true);
        model.Train(data, new Vector<double>(data.Rows));
        var old = WithoutOptions(model.Serialize());

        var error = Assert.ThrowsAny<Exception>(() => New(given: false).Deserialize(old));
        Assert.Contains("did not save the options", error.ToString());
        Assert.Contains(option, error.ToString());

        var loaded = New(given: true);
        loaded.Deserialize(old);
        Assert.Equal(model.Predict(data).ToArray(), loaded.Predict(data).ToArray());
    }

    [Fact]
    public void DbscanFileWithoutOptions_PredictsWithTheRadiusOfTheFit()
    {
        var data = Matrix<double>(Case("cure", "four"), "data");
        var other = Matrix<double>(Case("cure", "defaults"), "data");
        var model = new AiDotNet.Clustering.Density.DBSCAN<double>(new DBSCANOptions<double> { Epsilon = 1.7, MinPoints = 4 });
        model.Train(data, new Vector<double>(data.Rows));
        var expected = model.Predict(other).ToArray();
        var loaded = new AiDotNet.Clustering.Density.DBSCAN<double>();
        loaded.Deserialize(WithoutOptions(model.Serialize()));
        Assert.Equal(expected, loaded.Predict(other).ToArray());

        // The default radius would answer differently, so the check above can fail.
        var byDefault = new AiDotNet.Clustering.Density.DBSCAN<double>(new DBSCANOptions<double> { Epsilon = 0.5, MinPoints = 4 });
        byDefault.Train(data, new Vector<double>(data.Rows));
        Assert.NotEqual(expected, byDefault.Predict(other).ToArray());
    }

    [Fact]
    public void FileWithoutOptions_Warns_UnlessTheInstanceHasOptions()
    {
        string[] Load(BIRCHOptions<double> options, bool given)
        {
            var warnings = new List<string>();
            var state = new ModelStateRegistry<double>();
            state.DeclareOptions(UnsavedOptions.Options, () => options);
            bool known = true;
            UnsavedOptions.Declare(state, () => options, () => given, () => null, value => known = value, warnings.Add);
            state.RestoreAbsent(restoreAfterParameters: null);
            Assert.False(known);
            return warnings.ToArray();
        }

        Assert.Contains("did not save the options", Assert.Single(Load(new BIRCHOptions<double>(), given: false)));
        Assert.Empty(Load(new BIRCHOptions<double>(), given: true));
        Assert.Empty(Load(new BIRCHOptions<double> { Threshold = 2 }, given: false));
    }

    [Fact]
    public void InitialMedoids_AreSaved()
    {
        var data = Matrix<double>(Case("cure", "four"), "data");
        var model = new KMedoids<double>(new KMedoidsOptions<double> { NumClusters = 3, InitialMedoids = new[] { 1, 5, 9 } });
        model.Train(data, new Vector<double>(data.Rows));
        var loaded = new KMedoids<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(new[] { 1, 5, 9 }, ((KMedoidsOptions<double>)loaded.GetOptions()).InitialMedoids);
        Assert.Empty(UnsavedOptions.Set(model.GetOptions()));
    }

    [Fact]
    public void OptionsThatAreNotSaved_AreNamed_UnlessTheInstanceHasThem()
    {
        KMeansOptions<double> With(double value) => new() { InitialCenters = new Matrix<double>(new[,] { { value }, { 5 } }) };
        string names = string.Join(",", UnsavedOptions.Set(With(1)));
        Assert.Equal("InitialCenters", names);
        Assert.Equal(new[] { "InitialCenters" }, UnsavedOptions.Missing(names, new KMeansOptions<double>()));
        Assert.Empty(UnsavedOptions.Missing(names, With(2)));
        Assert.Empty(UnsavedOptions.Set(new KMedoidsOptions<double> { DistanceMetric = new ManhattanDistance<double>() }));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DbscanBorderRowBetweenTwoClusters_IsReported_OnlyWithoutTrainingRows(bool saveRows)
    {
        // 0..3 and 5.5..8.5 are dense. 4.4 is not, reaches 3 and 5.5, and is nearer to the second cluster, which came later.
        double[] values = { 0, 0.5, 1, 1.5, 2, 2.5, 3, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 4.4 };
        var data = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) data[i, 0] = values[i];
        var model = new AiDotNet.Clustering.Density.DBSCAN<double>(
            new DBSCANOptions<double> { Epsilon = 1.45, MinPoints = 4, SaveTrainingRows = saveRows });
        model.Train(data, new Vector<double>(data.Rows));
        Assert.Equal((0.0, 1.0), (model.Predict(data)[14], model.Predict(data)[13]));

        var loaded = new AiDotNet.Clustering.Density.DBSCAN<double>();
        byte[] file = model.Serialize();
        var output = Console.Out;
        using var written = new System.IO.StringWriter();
        Console.SetOut(written);
        try { loaded.Deserialize(file); }
        finally { Console.SetOut(output); }

        Assert.Equal(saveRows ? 0.0 : 1.0, loaded.Predict(data)[14]);
        Assert.Equal(!saveRows, written.ToString().Contains("DBSCAN: Training rows on the border of several clusters: 1."));
    }

    [Fact]
    public void CustomMetric_IsNamed_WhenTheInstanceDoesNotHaveIt()
    {
        string? saved = DistanceMetricState.Describe<double>(new HalvedManhattan());
        var error = Assert.Throws<InvalidOperationException>(() => DistanceMetricState.Restore<double>(saved, null));
        Assert.Contains(nameof(HalvedManhattan), error.Message);
        Assert.IsType<HalvedManhattan>(DistanceMetricState.Restore<double>(saved, new HalvedManhattan()));
    }

    [Fact]
    public void FileWithoutAMetric_Warns_UnlessTheInstanceHasOne()
    {
        string[] Load(ClusteringOptions<double> options)
        {
            var warnings = new List<string>();
            var state = new ModelStateRegistry<double>();
            DistanceMetricState.Declare(state, () => options, warnings.Add);
            state.RestoreAbsent(restoreAfterParameters: null);
            return warnings.ToArray();
        }

        Assert.Contains("does not say which distance metric", Assert.Single(Load(new BIRCHOptions<double>())));
        var given = new BIRCHOptions<double> { DistanceMetric = new ManhattanDistance<double>() };
        Assert.Empty(Load(given));
        Assert.IsType<ManhattanDistance<double>>(given.DistanceMetric);
    }

    /// <summary>A caller's own metric, which a file can only name.</summary>
    private sealed class HalvedManhattan : ManhattanDistance<double>
    {
        public override double Compute(Vector<double> a, Vector<double> b) => base.Compute(a, b) / 2;
    }

    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name, bool trained)
    {
        var metric = trained ? new ChebyshevDistance<double>() : null;
        return name switch
        {
            "BIRCH" => new BIRCH<double>(new BIRCHOptions<double> { DistanceMetric = metric }),
            "CURE" => new CURE<double>(new CUREOptions<double> { DistanceMetric = metric }),
            "BisectingKMeans" => new BisectingKMeans<double>(new BisectingKMeansOptions<double> { DistanceMetric = metric }),
            "KMeans" => new KMeans<double>(new KMeansOptions<double> { DistanceMetric = metric }),
            "KMedoids" => new KMedoids<double>(new KMedoidsOptions<double> { DistanceMetric = metric }),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model.")
        };
    }
}
