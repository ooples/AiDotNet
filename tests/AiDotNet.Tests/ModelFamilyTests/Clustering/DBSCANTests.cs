using AiDotNet.Interfaces;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class DBSCANTests : ClusteringModelTestBase
{
    // The invariants below include uniform scaling, which only the AutoEpsilon mode has: a fixed Epsilon is a distance
    // in the caller's units, so scaling the data changes the neighborhoods. The fixed-Epsilon mode is checked against
    // scikit-learn by Labels_MatchReferenceLibrary.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DBSCAN<double>(new DBSCANOptions<double>
        {
            AutoEpsilon = true,
            MinPoints = 3
        });

    // DBSCAN is density-based — doesn't have centroid parameters
    protected override bool HasFlatParameters => false;

    protected override string Reference => "sklearn.cluster.DBSCAN(eps=0.8, min_samples=5)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new DBSCAN<double>(new DBSCANOptions<double> { Epsilon = 0.8, MinPoints = 5 });
}
