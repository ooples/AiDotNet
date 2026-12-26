using AiDotNet.Interfaces;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class SelfTrainingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.semi_supervised.SelfTrainingClassifier(sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09), threshold=0.75, max_iter=10)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new SelfTrainingClassifier<double>(new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SelfTrainingClassifier<double>();
}
