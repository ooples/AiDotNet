using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class PassiveAggressiveClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, max_iter=1000, tol=0.001)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new PassiveAggressiveClassifier<double>();
}
