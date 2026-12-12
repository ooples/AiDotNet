using AiDotNet.Interfaces;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class MeanShiftTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MeanShift<double>();

    protected override string Reference => "sklearn.cluster.MeanShift(bandwidth=estimate_bandwidth(X, quantile=0.3), bin_seeding=True)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new MeanShift<double>(new MeanShiftOptions<double>
        {
            BandwidthQuantile = 0.3, BinSeeding = true, MinBinFrequency = 1, ClusterAll = true
        });
}
