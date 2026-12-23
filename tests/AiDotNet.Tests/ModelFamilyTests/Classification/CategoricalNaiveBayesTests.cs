using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class CategoricalNaiveBayesTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.naive_bayes.CategoricalNB(alpha=1.0)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new CategoricalNaiveBayes<double>(new NaiveBayesOptions<double> { MinCategories = new[] { 101 } });

    // The shared data holds numbers from 0 to 100 that the training rows do not all contain, so CreateModel reserves room.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new CategoricalNaiveBayes<double>();
}
