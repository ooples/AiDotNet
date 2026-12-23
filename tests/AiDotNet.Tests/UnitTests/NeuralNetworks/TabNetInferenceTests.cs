using System;
using System.Linq;
using AiDotNet.NeuralNetworks.Tabular;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// TabNet's Predict runs in inference mode, as pytorch-tabnet's <c>TabModel.predict</c> (which calls
/// <c>network.eval()</c> first): the ghost batch norms use their running statistics, so a row's prediction does not
/// depend on its batch and predicting does not change the model (#2982).
/// </summary>
public class TabNetInferenceTests
{
    private const double Golden = 0.7548776662466927;

    private static Tensor<double> Rows(int rows, int offset = 0) =>
        new(new[] { rows, 6 }, new Vector<double>(Enumerable.Range(offset * 6, rows * 6).Select(k => Math.Sin(0.3 + (Golden * k))).ToArray()));

    [Fact]
    public void Regression_predict_is_row_independent_and_leaves_the_model_unchanged()
    {
        // A new model starts in training mode. Predict ran the batch-statistics forward: a row alone and the same row in
        // a batch of 8 differed by 0.19, and each call moved the running statistics in the parameter vector (by 0.02).
        // The first call sizes the lazily built layers, so the parameters are read after it.
        var model = new TabNetRegression<double>(6, 1);
        _ = model.Predict(Rows(8));
        var before = model.GetParameters().ToArray();
        var batch = model.Predict(Rows(8)).ToArray();
        Assert.Equal(before, model.GetParameters().ToArray());

        for (int r = 0; r < 8; r++)
            Assert.Equal(batch[r], model.Predict(Rows(1, r)).ToArray()[0], 12);

        // The training mode survives the call: Forward still normalizes with the batch's own statistics.
        var training = model.Forward(Rows(8)).ToArray();
        Assert.True(training.Zip(batch, (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }

    [Fact]
    public void Classifier_probabilities_are_row_independent()
    {
        var model = new TabNetClassifier<double>(6, 3);
        var batch = model.PredictProbabilities(Rows(8)).ToArray();
        for (int r = 0; r < 8; r++)
        {
            var alone = model.PredictProbabilities(Rows(1, r)).ToArray();
            for (int c = 0; c < 3; c++) Assert.Equal(batch[(r * 3) + c], alone[c], 12);
        }
    }
}
