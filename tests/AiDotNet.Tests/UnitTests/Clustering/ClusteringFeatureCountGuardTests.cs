using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Clustering.Streaming;
using AiDotNet.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Clustering;

public class ClusteringFeatureCountGuardTests
{
    private static (Matrix<double> X, Matrix<double> WrongCols) CreateClusteringData()
    {
        var x = new Matrix<double>(12, 3);
        for (int i = 0; i < 6; i++)
        {
            x[i, 0] = 0.0 + i * 0.1;
            x[i, 1] = 0.0 + i * 0.1;
            x[i, 2] = 0.0 + i * 0.1;
        }
        for (int i = 6; i < 12; i++)
        {
            x[i, 0] = 10.0 + (i - 6) * 0.1;
            x[i, 1] = 10.0 + (i - 6) * 0.1;
            x[i, 2] = 10.0 + (i - 6) * 0.1;
        }

        var wrongCols = new Matrix<double>(2, 2);
        wrongCols[0, 0] = 0.1;
        wrongCols[0, 1] = 0.2;
        wrongCols[1, 0] = 10.1;
        wrongCols[1, 1] = 10.2;

        return (x, wrongCols);
    }

    [Fact]
    public void XMeans_PredictAndTransform_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new XMeans<double>(new XMeansOptions<double> { MinClusters = 2, MaxClusters = 3, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
        Assert.Throws<ArgumentException>(() => model.Transform(wrongCols));
    }

    [Fact]
    public void MeanShift_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 2.0 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void MeanShift_FailedRetrain_PreservesPreviousNumFeatures()
    {
        var (x, _) = CreateClusteringData();
        var model = new MeanShift<double>(new MeanShiftOptions<double>());
        model.Train(x);
        Assert.Equal(3, model.NumFeatures);

        var fittedBandwidth = model.Bandwidth;
        var identicalTwoCols = new Matrix<double>(6, 2);
        for (int i = 0; i < 6; i++)
        {
            identicalTwoCols[i, 0] = 1.0;
            identicalTwoCols[i, 1] = 2.0;
        }

        Assert.Throws<InvalidOperationException>(() => model.Train(identicalTwoCols));
        Assert.Equal(fittedBandwidth, model.Bandwidth);
        Assert.Equal(3, model.NumFeatures);
        Assert.Equal(x.Rows, model.Predict(x).Length);
    }

    [Fact]
    public void BIRCH_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new BIRCH<double>(new BIRCHOptions<double> { Threshold = 1.0, NumClusters = 2 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void SelfOrganizingMap_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new SelfOrganizingMap<double>(new SOMOptions<double> { GridWidth = 2, GridHeight = 2, MaxIterations = 10, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void AffinityPropagation_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new AffinityPropagation<double>(new AffinityPropagationOptions<double> { MaxIterations = 50 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void CLARANS_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new CLARANS<double>(new CLARANSOptions<double> { NumClusters = 2, NumLocal = 2, MaxNeighbor = 5, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void FuzzyCMeans_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { NumClusters = 2, MaxIterations = 20, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void KMedoids_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new KMedoids<double>(new KMedoidsOptions<double> { NumClusters = 2, MaxIterations = 20, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }

    [Fact]
    public void GaussianMixtureModel_PredictProbaAndScore_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new GaussianMixtureModel<double>(new GMMOptions<double> { NumComponents = 2, MaxIterations = 20, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
        Assert.Throws<ArgumentException>(() => model.PredictProba(wrongCols));
        Assert.Throws<ArgumentException>(() => model.Score(wrongCols));
    }

    [Fact]
    public void OnlineKMeans_Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        var (x, wrongCols) = CreateClusteringData();
        var model = new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = 2, Seed = 42 });
        model.Train(x);

        Assert.Equal(x.Rows, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(wrongCols));
    }
}
