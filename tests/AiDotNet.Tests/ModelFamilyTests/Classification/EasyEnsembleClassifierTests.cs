using Xunit;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class EasyEnsembleClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "imblearn.ensemble.EasyEnsembleClassifier(n_estimators=10)";

    // Binary by design: the model refuses more than two classes, so the shared data and its reference are two-class.
    protected override int NumClasses => 2;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new EasyEnsembleClassifier<double>();

    /// <summary>
    /// With as many rows of either class every subset is the whole data, so the ensemble is one AdaBoost classifier.
    /// The chances are those of scikit-learn 1.10.0:
    /// AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth), n_estimators=4).
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(1, new[] { 0.11920292202211755, 0.25035666567379794, 0.11920292202211755, 0.7356311239241639, 0.7356311239241639, 0.7356311239241639 })]
    [InlineData(2, new[] { 0.7098413129906576, 0.11920292202211755, 0.11920292202211755, 0.8164651619605989, 0.8164651619605989, 0.8164651619605989 })]
    public async Task MaxDepth_IsTheDepthOfTheBoostedTrees(int depth, double[] expected)
    {
        await Task.Yield();
        const int rows = 120;
        var x = new Matrix<double>(rows, 3);
        var score = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i * 14 % 127;
            x[i, 1] = i * 35 % 131;
            x[i, 2] = i * 33 % 113;
            score[i] = (x[i, 0] - 63) * (x[i, 1] - 65) / 40 + 0.6 * x[i, 2] + i * 37 % 50;
        }

        double middle = score.OrderBy(value => value).ElementAt(rows / 2);
        var y = new Vector<double>(score.Select(value => value >= middle ? 1.0 : 0.0).ToArray());
        var points = new[,]
        {
            { 10.5, 20.5, 30.5 }, { 100.5, 20.5, 11.5 }, { 20.5, 110.5, 2.5 },
            { 110.5, 100.5, 90.5 }, { 60.5, 60.5, 100.5 }, { 62.5, 12.5, 57.5 },
        };
        var test = new Matrix<double>(6, 3);
        for (int i = 0; i < 6; i++)
        {
            for (int f = 0; f < 3; f++) test[i, f] = points[i, f];
        }

        var boosted = new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double> { NEstimators = 4 });
        boosted.Train(x, y, depth);
        var chances = boosted.PredictProbabilities(test);
        var ensemble = new EasyEnsembleClassifier<double>(nSubsets: 2, nEstimatorsPerSubset: 4, maxDepth: depth, seed: 1);
        ensemble.Train(x, y);
        var labels = ensemble.Predict(test);
        for (int i = 0; i < 6; i++)
        {
            Assert.Equal(expected[i], chances[i, 1], 9);
            Assert.Equal(expected[i] > 0.5 ? 1.0 : 0.0, labels[i]);
        }
    }
}
