using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class BaggingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.BaggingClassifier(estimator=sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09), n_estimators=10, max_samples=1.0, max_features=1.0, bootstrap=True)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new BaggingClassifier<double>(() => new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BaggingClassifier<double>();

    protected override bool HasFlatParameters => false;
}
