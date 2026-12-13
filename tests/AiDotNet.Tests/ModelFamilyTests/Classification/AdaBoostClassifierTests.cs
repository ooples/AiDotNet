using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class AdaBoostClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.AdaBoostClassifier(n_estimators=50, learning_rate=1.0)";

    // scikit-learn 1.10 implements SAMME only; AiDotNet's default is SAMME.R.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double>
        {
            NEstimators = 50,
            LearningRate = 1.0,
            Algorithm = AdaBoostAlgorithm.SAMME,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new AdaBoostClassifier<double>();
}
