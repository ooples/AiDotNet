using AiDotNet.Interfaces;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class SUBCLUTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SUBCLU<double>(new AiDotNet.Clustering.Options.SUBCLUOptions<double>
        {
            Epsilon = 0.5, // After normalization, data has std=1, clusters well-separated
            MinPoints = 3
        });

    // For single-cluster data: after SUBCLU's internal normalization to unit variance,
    // the 90 points span [-3,+3] in each dimension. Epsilon=0.5 is too small for 3D
    // nearest-neighbor distances (~1.7 expected). Use a larger epsilon so all points
    // are density-connected.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new SUBCLU<double>(new AiDotNet.Clustering.Options.SUBCLUOptions<double>
        {
            Epsilon = 2.0,
            MinPoints = 3
        });

    // SUBCLU uses fixed epsilon — not scale-invariant by design
    protected override bool HasFlatParameters => false;

    // No reference library implements SUBCLU (see ClusteringReferenceCoverage.Exemptions), so this is checked
    // against a hand-computed case. A is four points within 0.1 of (0, 0), B four within 0.1 of (10, 10), and P is
    // (0.05, 10.05): next to A in feature 0 and next to B in feature 1. After standardization (std about 5 per
    // feature) points of one group are under 0.03 apart and different groups at least 1.9 apart, in every subspace
    // where they differ, so with Epsilon 0.5 and MinPoints 3 DBSCAN finds exactly: in feature 0 A+P and B; in
    // feature 1 A and B+P; in both features A and B, with P noise. A point takes its deepest cluster, so A and B
    // are labelled by their 2-D clusters and P by its 1-D cluster in feature 0.
    [Fact]
    public void HandComputed_SubspaceClustersAndLabels()
    {
        var x = new Matrix<double>(new double[,]
        {
            { 0, 0 }, { 0.1, 0 }, { 0, 0.1 }, { 0.1, 0.1 },
            { 10, 10 }, { 10.1, 10 }, { 10, 10.1 }, { 10.1, 10.1 },
            { 0.05, 10.05 }
        });
        var model = new SUBCLU<double>(new AiDotNet.Clustering.Options.SUBCLUOptions<double>
        {
            Epsilon = 0.5, MinPoints = 3, MinClusterSize = 2
        });
        model.Train(x);

        Assert.Equal(new[] { 0.0, 0, 0, 0, 1, 1, 1, 1, 2 }, model.Labels!.ToArray());
        Assert.Equal(3, model.NumClusters);
        var found = model.SubspaceClusters!
            .Select(c => string.Join(",", c.Dimensions) + ":" + string.Join(",", c.Points.OrderBy(p => p)))
            .OrderBy(s => s, StringComparer.Ordinal)
            .ToArray();
        var expected = new[]
        {
            "0,1:0,1,2,3", "0,1:4,5,6,7",
            "0:0,1,2,3,8", "0:4,5,6,7",
            "1:0,1,2,3", "1:4,5,6,7,8"
        }.OrderBy(s => s, StringComparer.Ordinal).ToArray();
        Assert.Equal(expected, found);
    }
}
