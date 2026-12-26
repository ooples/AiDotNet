using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OneVsRestClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.multiclass.OneVsRestClassifier(sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new OneVsRestClassifier<double>(() => new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OneVsRestClassifier<double>();

    protected override bool HasFlatParameters => false;
}
