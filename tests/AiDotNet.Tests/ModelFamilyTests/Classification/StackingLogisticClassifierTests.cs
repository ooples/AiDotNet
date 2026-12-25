using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class StackingLogisticClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.LogisticRegression(C=1.0, solver='newton-cholesky', tol=1e-10, max_iter=10000)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new StackingLogisticClassifier<double>();
}
