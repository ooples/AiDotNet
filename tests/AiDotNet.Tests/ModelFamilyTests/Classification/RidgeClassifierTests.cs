using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class RidgeClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.RidgeClassifier(alpha=1.0, solver='svd')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new RidgeClassifier<double>();
}
