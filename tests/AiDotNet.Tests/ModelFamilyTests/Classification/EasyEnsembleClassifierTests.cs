using AiDotNet.Interfaces;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class EasyEnsembleClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "imblearn.ensemble.EasyEnsembleClassifier(n_estimators=10)";

    // Binary by design: the model refuses more than two classes, so the shared data and its reference are two-class.
    protected override int NumClasses => 2;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new EasyEnsembleClassifier<double>();
}
