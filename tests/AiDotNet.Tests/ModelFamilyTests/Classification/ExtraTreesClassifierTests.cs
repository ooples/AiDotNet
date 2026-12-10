using AiDotNet.Interfaces;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class ExtraTreesClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.ExtraTreesClassifier(n_estimators=100, max_features='sqrt', bootstrap=False)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ExtraTreesClassifier<double>();
}
