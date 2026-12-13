using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class ComplementNaiveBayesTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.naive_bayes.ComplementNB(alpha=1.0, norm=False)";

    // scikit-learn's ComplementNB(norm=False): AiDotNet normalizes the complement weights unless told not to.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new ComplementNaiveBayes<double>(new NaiveBayesOptions<double> { Alpha = 1.0 }, normalize: false);

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ComplementNaiveBayes<double>();

    // ComplementNB requires non-negative count features
    protected override (Matrix<double> X, Vector<double> Y) GenerateData(
        int samples, int features, int nClasses, Random rng)
        => ModelTestHelpers.GenerateCountClassificationData(samples, features, nClasses, rng);
}
