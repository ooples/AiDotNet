using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class SGDClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.SGDClassifier(loss='hinge', penalty='l2', alpha=0.0001, learning_rate='optimal', max_iter=1000, tol=0.001)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SGDClassifier<double>();
}
