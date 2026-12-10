using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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

    // The defaults are InterpretML's; the reference boosts main effects only (interactions=0).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double> { MaxInteractions = 0 });
}
