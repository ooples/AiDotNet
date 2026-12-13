using AiDotNet.Interfaces;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class BalancedBaggingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "imblearn.ensemble.BalancedBaggingClassifier(n_estimators=10)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BalancedBaggingClassifier<double>();
}
