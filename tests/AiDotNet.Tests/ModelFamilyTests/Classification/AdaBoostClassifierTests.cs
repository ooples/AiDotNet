using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class AdaBoostClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.AdaBoostClassifier(n_estimators=50, learning_rate=1.0)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double>
        {
            NEstimators = 50,
            LearningRate = 1.0,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new AdaBoostClassifier<double>();

    /// <summary>A saved model answers with the algorithm it was trained with, whatever the loading model is set to.</summary>
    [Theory]
    [InlineData(AdaBoostAlgorithm.SAMME, AdaBoostAlgorithm.SAMME_R)]
    [InlineData(AdaBoostAlgorithm.SAMME_R, AdaBoostAlgorithm.SAMME)]
    public void A_loaded_model_keeps_its_algorithm(AdaBoostAlgorithm trained, AdaBoostAlgorithm loading)
    {
        Assert.Equal(AdaBoostAlgorithm.SAMME, new AdaBoostClassifierOptions<double>().Algorithm);
        var x = new Matrix<double>(90, 2);
        var y = new Vector<double>(90);
        for (int i = 0; i < 90; i++)
        {
            x[i, 0] = i * 7 % 30;
            x[i, 1] = i * 11 % 17;
            y[i] = x[i, 0] + x[i, 1] < 15 ? 2 : x[i, 0] > 18 ? 5 : 9;
        }

        var model = new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double> { NEstimators = 20, Algorithm = trained });
        model.Train(x, y);
        var options = new AdaBoostClassifierOptions<double> { Algorithm = loading };
        var loaded = new AdaBoostClassifier<double>(options);
        loaded.Deserialize(model.Serialize());

        Assert.Equal(trained, options.Algorithm);
        Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        Assert.Equal(model.PredictProbabilities(x).ToArray(), loaded.PredictProbabilities(x).ToArray());
    }
}
