using AiDotNet.Interfaces;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class SpectralClusteringTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SpectralClustering<double>(new AiDotNet.Clustering.Options.SpectralOptions<double>
        {
            NumClusters = NumClusters,
            Seed = 42 // Deterministic KMeans in eigenvector space
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new SpectralClustering<double>(new AiDotNet.Clustering.Options.SpectralOptions<double>
        {
            NumClusters = 1,
            Seed = 42
        });

    // gamma is in inverse squared data units (default 1.0, as in scikit-learn): on data scaled by s the same
    // affinity graph needs gamma / s^2, since exp(-(gamma / s^2) (s d)^2) = exp(-gamma d^2).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModelForScaledData(double scale)
        => new SpectralClustering<double>(new AiDotNet.Clustering.Options.SpectralOptions<double>
        {
            NumClusters = NumClusters,
            Gamma = 1.0 / (scale * scale),
            Seed = 42
        });

    [Fact]
    public void DeterministicSignFlip_GivesTheSameColumnForEitherSolverSign_WhenMagnitudesTie()
    {
        // [-1, 1] and its negation have opposite-signed largest magnitudes that tie; both must map to the
        // same canonical column (the first largest-magnitude entry made positive).
        var model = new SpectralClustering<double>(new AiDotNet.Clustering.Options.SpectralOptions<double> { NumClusters = 1 });
        var flipped = model.DeterministicSignFlip(new Matrix<double>(new double[,] { { -1.0 }, { 1.0 } }));
        var negatedFlipped = model.DeterministicSignFlip(new Matrix<double>(new double[,] { { 1.0 }, { -1.0 } }));

        Assert.Equal(1.0, flipped[0, 0]);
        Assert.Equal(-1.0, flipped[1, 0]);
        Assert.Equal(flipped[0, 0], negatedFlipped[0, 0]);
        Assert.Equal(flipped[1, 0], negatedFlipped[1, 0]);
    }

    [Fact]
    public void DeterministicSignFlip_MakesAUniqueLargestMagnitudePositive()
    {
        var model = new SpectralClustering<double>(new AiDotNet.Clustering.Options.SpectralOptions<double> { NumClusters = 1 });
        var flipped = model.DeterministicSignFlip(new Matrix<double>(new double[,] { { 0.5, 2.0 }, { -3.0, -1.0 } }));

        Assert.Equal(-0.5, flipped[0, 0]);
        Assert.Equal(3.0, flipped[1, 0]);
        Assert.Equal(2.0, flipped[0, 1]);
        Assert.Equal(-1.0, flipped[1, 1]);
    }

    protected override string Reference => "sklearn.cluster.SpectralClustering(n_clusters=3, affinity='rbf', gamma=0.2)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new SpectralClustering<double>(new SpectralOptions<double>
        {
            NumClusters = 3, Affinity = AffinityType.RBF, Gamma = 0.2, AssignLabels = SpectralAssignment.KMeans, Seed = seed
        });
}
