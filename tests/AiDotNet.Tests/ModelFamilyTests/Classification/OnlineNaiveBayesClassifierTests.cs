using AiDotNet.Interfaces;
using AiDotNet.Classification.Online;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OnlineNaiveBayesClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.naive_bayes.GaussianNB(var_smoothing=0.0)";

    protected override Matrix<double>? PredictReferenceProbabilities(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x)
        => PerRow(x, row => ((OnlineNaiveBayesClassifier<double>)model).PredictProbabilities(row));

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OnlineNaiveBayesClassifier<double>();
}
