using AiDotNet.Interfaces;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class QuadraticDiscriminantAnalysisTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis(solver='eigen', reg_param=0.0, covariance_estimator=UnbiasedCovariance())";

    // reg_param=0: no ridge on the class covariances (AiDotNet adds 1e-4 to their diagonals by default).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double> { RegularizationParam = 0.0 });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new QuadraticDiscriminantAnalysis<double>();
}
