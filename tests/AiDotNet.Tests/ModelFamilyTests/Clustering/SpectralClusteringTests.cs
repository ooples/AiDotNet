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
    public void FlipSigns_GivesTheSameColumnForEitherSolverSign_WhenMagnitudesTie()
    {
        // The largest magnitudes of [-1, 1] tie, so the first of them must become positive.
        var column = new[] { -1.0, 1.0 };
        var negated = new[] { 1.0, -1.0 };
        SpectralClustering<double>.FlipSigns(column, 2, 1);
        SpectralClustering<double>.FlipSigns(negated, 2, 1);

        Assert.Equal(new[] { 1.0, -1.0 }, column);
        Assert.Equal(column, negated);
    }

    [Fact]
    public void FlipSigns_MakesAUniqueLargestMagnitudePositive()
    {
        var embedding = new[] { 0.5, 2.0, -3.0, -1.0 };
        SpectralClustering<double>.FlipSigns(embedding, 2, 2);
        Assert.Equal(new[] { -0.5, 2.0, 3.0, -1.0 }, embedding);
    }

    protected override string Reference => "sklearn.cluster.SpectralClustering(n_clusters=3, affinity='rbf', gamma=0.2)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new SpectralClustering<double>(new SpectralOptions<double>
        {
            NumClusters = 3, Affinity = AffinityType.RBF, Gamma = 0.2, AssignLabels = SpectralAssignment.KMeans, Seed = seed
        });
}
