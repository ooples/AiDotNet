using System;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Issue #2968 bug 1: a label that holds a single class in training leaves its binary base classifier with one class,
/// so PredictProbabilities returns one column. The wrappers read "column 1, else column 0" and reported P(absent) = 1
/// as P(present): a label that was never positive was predicted present for every row. scikit-learn's wrappers (and
/// LabelPowerset here) give P(present) = 0 for a never-positive label and 1 for an always-positive one.
/// </summary>
public class MultiLabelNeverPositiveLabelTests
{
    private const int Rows = 60;

    // Label 0 depends on the features, label 1 is never positive, label 2 is always positive.
    private static (Matrix<double> X, Matrix<double> Y) Data()
    {
        var rng = new ReferenceLcg(7);
        var x = new Matrix<double>(Rows, 2);
        var y = new Matrix<double>(Rows, 3);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = rng.Uniform();
            x[i, 1] = rng.Uniform();
            y[i, 0] = x[i, 0] > 0.5 ? 1 : 0;
            y[i, 1] = 0;
            y[i, 2] = 1;
        }

        return (x, y);
    }

    private static void AssertSingleClassLabels(Matrix<double> probabilities, Matrix<double> predictions)
    {
        Assert.Equal(Rows, probabilities.Rows);
        Assert.Equal(3, probabilities.Columns);
        Assert.Equal(Rows, predictions.Rows);
        Assert.Equal(3, predictions.Columns);
        for (int i = 0; i < probabilities.Rows; i++)
        {
            Assert.Equal(0.0, probabilities[i, 1], 12);
            Assert.Equal(1.0, probabilities[i, 2], 12);
            Assert.Equal(0.0, predictions[i, 1]);
            Assert.Equal(1.0, predictions[i, 2]);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void BinaryRelevance_NeverPositiveLabel_IsPredictedAbsent()
    {
        var (x, y) = Data();
        var model = new BinaryRelevance<double>();
        model.Train(x, y);
        AssertSingleClassLabels(model.PredictMultiLabelProbabilities(x), model.Predict(x));
    }

    [Fact]
    [Trait("category", "unit")]
    public void ClassifierChainClassifier_NeverPositiveLabel_IsPredictedAbsent()
    {
        var (x, y) = Data();
        var model = new ClassifierChainClassifier<double>();
        model.Train(x, y);
        AssertSingleClassLabels(model.PredictMultiLabelProbabilities(x), model.Predict(x));
    }

    [Fact]
    [Trait("category", "unit")]
    public void MultiOutputClassifier_NeverPositiveLabel_IsPredictedAbsent()
    {
        var (x, y) = Data();
        var model = new MultiOutputClassifier<double>();
        model.TrainMultiLabel(x, y);
        AssertSingleClassLabels(model.PredictMultiLabelProbabilities(x), model.PredictMultiLabel(x));
    }

    [Fact]
    [Trait("category", "unit")]
    public void ClassifierChain_NeverPositiveLabel_IsPredictedAbsent()
    {
        var (x, y) = Data();
        var model = new ClassifierChain<double>();
        model.TrainMultiLabel(x, y);
        AssertSingleClassLabels(model.PredictMultiLabelProbabilities(x), model.PredictMultiLabel(x));
    }

    [Fact]
    [Trait("category", "unit")]
    public void OneVsRest_NeverPositiveLabel_IsPredictedAbsent()
    {
        var (x, y) = Data();
        var model = new OneVsRestClassifier<double>();
        model.TrainMultiLabel(x, y);
        AssertSingleClassLabels(model.PredictMultiLabelProbabilities(x), model.PredictMultiLabel(x));
    }
}
