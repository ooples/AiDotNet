using AiDotNet.Interfaces;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class GradientBoostingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GradientBoostingClassifier<double>();
}
