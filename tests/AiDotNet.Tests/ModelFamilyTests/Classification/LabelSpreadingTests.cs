using AiDotNet.Kernels;
using AiDotNet.Interfaces;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class LabelSpreadingTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.semi_supervised.LabelSpreading(kernel='rbf', gamma=0.1, alpha=0.2, max_iter=1000, tol=0.001)";

    // gamma = 0.1 is exp(-0.1 |x - y|^2), the Gaussian kernel exp(-|x - y|^2 / (2 sigma^2)) with sigma = sqrt(5).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new LabelSpreading<double>(new GaussianKernel<double>(Math.Sqrt(5.0)), maxIterations: 1000, tolerance: 1e-3, alpha: 0.2, seed: 0);

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LabelSpreading<double>();

    // Semi-supervised graph-based model — stores label distributions, not flat parameters
    protected override bool HasFlatParameters => false;
}
