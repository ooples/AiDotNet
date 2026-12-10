using AiDotNet.Interfaces;
using AiDotNet.Classification.Boosting;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class DARTClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "lightgbm.LGBMClassifier(boosting_type='dart', n_estimators=100, learning_rate=0.1, drop_rate=0.1, max_depth=3, num_leaves=8, min_child_samples=1, verbose=-1)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DARTClassifier<double>();
}
