using AiDotNet.Interfaces;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class OPTICSTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => WithCut(1.5);

    // The cut is a distance in the units of the rows, as scikit-learn's cluster_optics_dbscan takes it
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModelForScaledData(double scale)
        => WithCut(1.5 * scale);

    private static OPTICS<double> WithCut(double epsilon) => new(new OPTICSOptions<double>
    {
        MinSamples = 3, ClusterEpsilon = epsilon, ExtractionMethod = OPTICSExtractionMethod.DbscanStyle
    });

    // OPTICS is density-based — doesn't have centroid parameters
    protected override bool HasFlatParameters => false;

    protected override string Reference => "sklearn.cluster.OPTICS(min_samples=10, xi=0.01, min_cluster_size=21)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new OPTICS<double>(new OPTICSOptions<double>
        {
            MinSamples = 10, ExtractionMethod = OPTICSExtractionMethod.Xi, Xi = 0.01,
            MinClusterSizeFraction = 0.1, PredecessorCorrection = true
        });
}
