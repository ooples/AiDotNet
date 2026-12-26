using AiDotNet.Interfaces;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class LinearDiscriminantAnalysisTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver='svd', tol=0.0001)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LinearDiscriminantAnalysis<double>();
}
