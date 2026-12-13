using AiDotNet.Interfaces;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class LinearDiscriminantAnalysisTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver='lsqr', covariance_estimator=PooledWithinCovariance(n_samples=124, n_classes=3))";

    // No ridge on the pooled covariance, as the reference (AiDotNet adds 1e-4 to its diagonal by default).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double> { RegularizationParam = 0.0 });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LinearDiscriminantAnalysis<double>();
}
