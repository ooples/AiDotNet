using AiDotNet.Interfaces;
using AiDotNet.Classification.Boosting;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class NGBoostClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "ngboost.NGBClassifier(Dist=ngboost.distns.k_categorical(3), n_estimators=500, learning_rate=0.01, minibatch_frac=0.5, verbose=False)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NGBoostClassifier<double>();
}
