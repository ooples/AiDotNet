using AiDotNet.Interfaces;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class GaussianNaiveBayesTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GaussianNaiveBayes<double>();
}
