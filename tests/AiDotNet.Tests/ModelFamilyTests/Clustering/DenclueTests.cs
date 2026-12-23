using AiDotNet.Interfaces;
using AiDotNet.Clustering.Density;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class DenclueTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => CreateModelForScaledData(1);

    // The centers are 10 apart in every column, with rows within about 1 of them. Densities depend on the unit, so none is
    // too low here.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModelForScaledData(double scale)
        => new Denclue<double>(new AiDotNet.Clustering.Options.DenclueOptions<double>
        {
            Bandwidth = 2 * scale,
            MinDensity = 0,
            ConvergenceThreshold = 1e-4 * scale,
            AttractorMergeThreshold = scale
        });

    // DENCLUE is density-based — doesn't have centroid parameters
    protected override bool HasFlatParameters => false;

    // No reference library implements DENCLUE (see ClusteringReferenceCoverage.Exemptions), so this is checked
    // against a hand-computed case. Three copies of -1, three of +1 and one 0, at least 1 apart. With bandwidth 0.1 every
    // kernel weight between different values is at most exp(-50), which vanishes next to 1 in double precision. So each
    // group is its own density attractor, with Gaussian kernel density (copies) / (n sqrt(2 pi h^2)): 3 / (7 sqrt(2 pi
    // 0.01)) = 1.7097 for the two triples and 0.5699 for the lone 0, which MinDensity = 1 makes noise.
    [Fact]
    public void HandComputed_AttractorsDensitiesAndNoise()
    {
        var x = new Matrix<double>(new double[,] { { -1 }, { -1 }, { -1 }, { 1 }, { 1 }, { 1 }, { 0 } });
        var model = new Denclue<double>(new AiDotNet.Clustering.Options.DenclueOptions<double>
        {
            Bandwidth = 0.1, MinDensity = 1.0, AttractorMergeThreshold = 0.1, ConvergenceThreshold = 1e-6
        });
        model.Train(x);

        Assert.Equal(new[] { 0.0, 0, 0, 1, 1, 1, -1 }, model.Labels!.ToArray());
        double density = 3.0 / (7.0 * Math.Sqrt(2 * Math.PI * 0.01));
        Assert.Equal(2, model.Attractors!.Length);
        Assert.Equal(-1.0, model.Attractors[0][0], 12);
        Assert.Equal(1.0, model.Attractors[1][0], 12);
        Assert.Equal(density, model.AttractorDensities![0], 12);
        Assert.Equal(density, model.AttractorDensities[1], 12);
    }
}
