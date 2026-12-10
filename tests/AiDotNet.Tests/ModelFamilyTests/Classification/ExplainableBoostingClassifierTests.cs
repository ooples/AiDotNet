using AiDotNet.Interfaces;
using AiDotNet.Classification.Boosting;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class ExplainableBoostingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "interpret.glassbox.ExplainableBoostingClassifier(interactions=0, n_jobs=1)";

    // Binary by design: the model refuses more than two classes, so the shared data and its reference are two-class.
    protected override int NumClasses => 2;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ExplainableBoostingClassifier<double>();
}
