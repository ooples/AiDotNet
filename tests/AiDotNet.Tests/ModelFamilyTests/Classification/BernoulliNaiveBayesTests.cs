using AiDotNet.Interfaces;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class BernoulliNaiveBayesTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.naive_bayes.BernoulliNB(alpha=1.0, binarize=0.0)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BernoulliNaiveBayes<double>();

    // This model reads each feature as present or absent (above zero or not), so its three classes differ in
    // which features are present; the shared three-class data is positive everywhere and reads as all present.
    protected override (Matrix<double> X, Vector<double> Y) GenerateThreeClassData(int samples, int features, Random rng)
    {
        var x = new Matrix<double>(samples, features);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            int label = i % 3;
            for (int j = 0; j < features; j++)
            {
                x[i, j] = (j % 3 == label ? 3.0 : -3.0) + ModelTestHelpers.NextGaussian(rng) * 0.4;
            }

            y[i] = label;
        }

        return (x, y);
    }
}
