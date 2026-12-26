using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class MultiOutputClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.multioutput.MultiOutputClassifier(sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new MultiOutputClassifier<double>(() => new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultiOutputClassifier<double>();

    protected override bool HasFlatParameters => false;
}
