using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OneVsOneClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.multiclass.OneVsOneClassifier(sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new OneVsOneClassifier<double>(() => new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OneVsOneClassifier<double>();

    protected override bool HasFlatParameters => false;
}
