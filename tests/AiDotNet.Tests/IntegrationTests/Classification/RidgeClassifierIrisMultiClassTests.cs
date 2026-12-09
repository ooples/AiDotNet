using AiDotNet.Classification.Linear;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Classification;

/// <summary>
/// Multi-class RidgeClassifier against scikit-learn (issue #2763). RidgeClassifier fits one ridge
/// regression per class on +1/-1 targets and predicts the highest-scoring class, as scikit-learn does.
/// </summary>
/// <remarks>
/// The Iris rows and split are scikit-learn's load_iris() with
/// train_test_split(test_size=0.2, random_state=42, stratify=y): 120 train rows, 30 test rows.
/// scikit-learn's RidgeClassifier() (alpha=1.0, fit_intercept=True) scores 0.800 on the test rows.
/// </remarks>
public class RidgeClassifierIrisMultiClassTests
{
    private const double ScikitLearnIrisAccuracy = 0.800;
    private const double AccuracyTolerance = 0.05;

    private static readonly double[,] IrisTrainX =
    {
        { 5.1, 3.5, 1.4, 0.2 },
        { 4.9, 3.0, 1.4, 0.2 },
        { 4.7, 3.2, 1.3, 0.2 },
        { 4.6, 3.1, 1.5, 0.2 },
        { 5.0, 3.6, 1.4, 0.2 },
        { 5.4, 3.9, 1.7, 0.4 },
        { 4.6, 3.4, 1.4, 0.3 },
        { 4.4, 2.9, 1.4, 0.2 },
        { 4.9, 3.1, 1.5, 0.1 },
        { 4.8, 3.4, 1.6, 0.2 },
        { 4.8, 3.0, 1.4, 0.1 },
        { 4.3, 3.0, 1.1, 0.1 },
        { 5.7, 4.4, 1.5, 0.4 },
        { 5.4, 3.9, 1.3, 0.4 },
        { 5.1, 3.5, 1.4, 0.3 },
        { 5.1, 3.8, 1.5, 0.3 },
        { 5.1, 3.7, 1.5, 0.4 },
        { 5.1, 3.3, 1.7, 0.5 },
        { 4.8, 3.4, 1.9, 0.2 },
        { 5.0, 3.0, 1.6, 0.2 },
        { 5.0, 3.4, 1.6, 0.4 },
        { 5.2, 3.5, 1.5, 0.2 },
        { 4.7, 3.2, 1.6, 0.2 },
        { 4.8, 3.1, 1.6, 0.2 },
        { 5.4, 3.4, 1.5, 0.4 },
        { 5.2, 4.1, 1.5, 0.1 },
        { 5.5, 4.2, 1.4, 0.2 },
        { 4.9, 3.1, 1.5, 0.2 },
        { 5.0, 3.2, 1.2, 0.2 },
        { 5.5, 3.5, 1.3, 0.2 },
        { 4.9, 3.6, 1.4, 0.1 },
        { 5.1, 3.4, 1.5, 0.2 },
        { 5.0, 3.5, 1.3, 0.3 },
        { 4.5, 2.3, 1.3, 0.3 },
        { 5.0, 3.5, 1.6, 0.6 },
        { 5.1, 3.8, 1.9, 0.4 },
        { 4.8, 3.0, 1.4, 0.3 },
        { 5.1, 3.8, 1.6, 0.2 },
        { 4.6, 3.2, 1.4, 0.2 },
        { 5.3, 3.7, 1.5, 0.2 },
        { 7.0, 3.2, 4.7, 1.4 },
        { 6.9, 3.1, 4.9, 1.5 },
        { 5.5, 2.3, 4.0, 1.3 },
        { 6.5, 2.8, 4.6, 1.5 },
        { 5.7, 2.8, 4.5, 1.3 },
        { 5.2, 2.7, 3.9, 1.4 },
        { 5.0, 2.0, 3.5, 1.0 },
        { 5.9, 3.0, 4.2, 1.5 },
        { 6.0, 2.2, 4.0, 1.0 },
        { 5.6, 2.9, 3.6, 1.3 },
        { 6.7, 3.1, 4.4, 1.4 },
        { 5.6, 3.0, 4.5, 1.5 },
        { 5.8, 2.7, 4.1, 1.0 },
        { 6.2, 2.2, 4.5, 1.5 },
        { 5.9, 3.2, 4.8, 1.8 },
        { 6.1, 2.8, 4.0, 1.3 },
        { 6.3, 2.5, 4.9, 1.5 },
        { 6.1, 2.8, 4.7, 1.2 },
        { 6.4, 2.9, 4.3, 1.3 },
        { 6.8, 2.8, 4.8, 1.4 },
        { 6.0, 2.9, 4.5, 1.5 },
        { 5.7, 2.6, 3.5, 1.0 },
        { 5.5, 2.4, 3.8, 1.1 },
        { 5.5, 2.4, 3.7, 1.0 },
        { 5.8, 2.7, 3.9, 1.2 },
        { 6.0, 2.7, 5.1, 1.6 },
        { 6.0, 3.4, 4.5, 1.6 },
        { 6.7, 3.1, 4.7, 1.5 },
        { 6.3, 2.3, 4.4, 1.3 },
        { 5.6, 3.0, 4.1, 1.3 },
        { 5.5, 2.5, 4.0, 1.3 },
        { 5.5, 2.6, 4.4, 1.2 },
        { 6.1, 3.0, 4.6, 1.4 },
        { 5.8, 2.6, 4.0, 1.2 },
        { 5.6, 2.7, 4.2, 1.3 },
        { 5.7, 3.0, 4.2, 1.2 },
        { 5.7, 2.9, 4.2, 1.3 },
        { 6.2, 2.9, 4.3, 1.3 },
        { 5.1, 2.5, 3.0, 1.1 },
        { 5.7, 2.8, 4.1, 1.3 },
        { 6.3, 3.3, 6.0, 2.5 },
        { 5.8, 2.7, 5.1, 1.9 },
        { 7.1, 3.0, 5.9, 2.1 },
        { 6.3, 2.9, 5.6, 1.8 },
        { 7.6, 3.0, 6.6, 2.1 },
        { 4.9, 2.5, 4.5, 1.7 },
        { 6.7, 2.5, 5.8, 1.8 },
        { 7.2, 3.6, 6.1, 2.5 },
        { 6.5, 3.2, 5.1, 2.0 },
        { 6.4, 2.7, 5.3, 1.9 },
        { 6.8, 3.0, 5.5, 2.1 },
        { 5.7, 2.5, 5.0, 2.0 },
        { 5.8, 2.8, 5.1, 2.4 },
        { 6.4, 3.2, 5.3, 2.3 },
        { 7.7, 3.8, 6.7, 2.2 },
        { 7.7, 2.6, 6.9, 2.3 },
        { 6.0, 2.2, 5.0, 1.5 },
        { 6.9, 3.2, 5.7, 2.3 },
        { 5.6, 2.8, 4.9, 2.0 },
        { 7.7, 2.8, 6.7, 2.0 },
        { 6.3, 2.7, 4.9, 1.8 },
        { 6.7, 3.3, 5.7, 2.1 },
        { 7.2, 3.2, 6.0, 1.8 },
        { 6.2, 2.8, 4.8, 1.8 },
        { 6.4, 2.8, 5.6, 2.1 },
        { 7.2, 3.0, 5.8, 1.6 },
        { 7.4, 2.8, 6.1, 1.9 },
        { 7.9, 3.8, 6.4, 2.0 },
        { 6.3, 2.8, 5.1, 1.5 },
        { 7.7, 3.0, 6.1, 2.3 },
        { 6.3, 3.4, 5.6, 2.4 },
        { 6.4, 3.1, 5.5, 1.8 },
        { 6.9, 3.1, 5.4, 2.1 },
        { 5.8, 2.7, 5.1, 1.9 },
        { 6.8, 3.2, 5.9, 2.3 },
        { 6.7, 3.3, 5.7, 2.5 },
        { 6.7, 3.0, 5.2, 2.3 },
        { 6.3, 2.5, 5.0, 1.9 },
        { 6.2, 3.4, 5.4, 2.3 },
        { 5.9, 3.0, 5.1, 1.8 }
    };

    private static readonly double[] IrisTrainY = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 };

    private static readonly double[,] IrisTestX =
    {
        { 5.0, 3.4, 1.5, 0.2 },
        { 5.4, 3.7, 1.5, 0.2 },
        { 5.8, 4.0, 1.2, 0.2 },
        { 5.7, 3.8, 1.7, 0.3 },
        { 5.4, 3.4, 1.7, 0.2 },
        { 4.6, 3.6, 1.0, 0.2 },
        { 5.2, 3.4, 1.4, 0.2 },
        { 4.4, 3.0, 1.3, 0.2 },
        { 4.4, 3.2, 1.3, 0.2 },
        { 5.0, 3.3, 1.4, 0.2 },
        { 6.4, 3.2, 4.5, 1.5 },
        { 6.3, 3.3, 4.7, 1.6 },
        { 4.9, 2.4, 3.3, 1.0 },
        { 6.6, 2.9, 4.6, 1.3 },
        { 6.1, 2.9, 4.7, 1.4 },
        { 5.6, 2.5, 3.9, 1.1 },
        { 6.6, 3.0, 4.4, 1.4 },
        { 6.7, 3.0, 5.0, 1.7 },
        { 5.4, 3.0, 4.5, 1.5 },
        { 5.0, 2.3, 3.3, 1.0 },
        { 6.5, 3.0, 5.8, 2.2 },
        { 7.3, 2.9, 6.3, 1.8 },
        { 6.5, 3.0, 5.5, 1.8 },
        { 6.1, 3.0, 4.9, 1.8 },
        { 6.4, 2.8, 5.6, 2.2 },
        { 6.1, 2.6, 5.6, 1.4 },
        { 6.0, 3.0, 4.8, 1.8 },
        { 6.7, 3.1, 5.6, 2.4 },
        { 6.9, 3.1, 5.1, 2.3 },
        { 6.5, 3.0, 5.2, 2.0 }
    };

    private static readonly double[] IrisTestY = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2 };

    // Mean over samples and classes of half the squared error between each one-vs-all score and its +1/-1 target:
    // the loss whose per-sample-mean gradient ComputeGradients returns (summed over classes).
    private static double OneVsAllLoss(RidgeClassifier<double> model, Vector<double> parameters, Matrix<double> x, double[] y)
    {
        var p = parameters.ToArray();
        int k = 3, f = x.Columns;
        double loss = 0;
        for (int i = 0; i < x.Rows; i++)
            for (int c = 0; c < k; c++)
            {
                double score = p[k * f + c];
                for (int j = 0; j < f; j++) score += p[c * f + j] * x[i, j];
                double target = y[i] == c ? 1 : -1;
                loss += 0.5 * (score - target) * (score - target);
            }
        return loss / x.Rows;
    }

    [Fact]
    public void Iris_ThreeClasses_GradientsMatchFiniteDifferencesAndApplyMovesEveryParameter()
    {
        var model = CreateScikitLearnDefault();
        var x = new Matrix<double>(IrisTrainX);
        var y = new Vector<double>(IrisTrainY);
        model.Train(x, y);
        // Away from the ridge optimum, so the gradient is clearly non-zero.
        var start = model.GetParameters();
        var shifted = new Vector<double>(start.Length);
        for (int i = 0; i < start.Length; i++) shifted[i] = start[i] + 0.1 * ((i % 5) - 2);
        var moved = (RidgeClassifier<double>)model.WithParameters(shifted);

        var gradients = moved.ComputeGradients(x, y);
        Assert.Equal(shifted.Length, gradients.Length);
        const double h = 1e-6;
        for (int i = 0; i < shifted.Length; i++)
        {
            var plus = shifted.Clone(); plus[i] += h;
            var minus = shifted.Clone(); minus[i] -= h;
            double numeric = (OneVsAllLoss(moved, plus, x, IrisTrainY) - OneVsAllLoss(moved, minus, x, IrisTrainY)) / (2 * h);
            Assert.True(System.Math.Abs(numeric - gradients[i]) < 1e-5, $"parameter {i}: analytic {gradients[i]}, numeric {numeric}");
        }

        double before = OneVsAllLoss(moved, shifted, x, IrisTrainY);
        moved.ApplyGradients(gradients, 0.01);
        var after = moved.GetParameters();
        for (int i = 0; i < after.Length; i++)
            Assert.Equal(shifted[i] - 0.01 * gradients[i], after[i], 12);
        Assert.True(OneVsAllLoss(moved, after, x, IrisTrainY) < before, "a gradient step must lower the loss");
        Assert.Throws<System.ArgumentException>(() => moved.ApplyGradients(new Vector<double>(3), 0.01));
    }

    private static RidgeClassifier<double> CreateScikitLearnDefault()
        => new(new LinearClassifierOptions<double> { Alpha = 1.0, FitIntercept = true });

    private static double Accuracy(Vector<double> predicted, double[] actual)
    {
        int correct = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            if (predicted[i] == actual[i])
            {
                correct++;
            }
        }

        return (double)correct / actual.Length;
    }

    [Fact]
    public void Iris_ThreeClasses_MatchesScikitLearnAccuracy()
    {
        var model = CreateScikitLearnDefault();
        model.Train(new Matrix<double>(IrisTrainX), new Vector<double>(IrisTrainY));

        var predictions = model.Predict(new Matrix<double>(IrisTestX));
        double accuracy = Accuracy(predictions, IrisTestY);

        Assert.InRange(accuracy, ScikitLearnIrisAccuracy - AccuracyTolerance, ScikitLearnIrisAccuracy + AccuracyTolerance);
        foreach (var label in predictions)
        {
            Assert.Contains(label, new[] { 0.0, 1.0, 2.0 });
        }
    }

    [Fact]
    public void Iris_Binary_StillPredictsBothClassesCorrectly()
    {
        // Setosa vs. the rest: linearly separable, so the unchanged binary path must get every row right.
        var trainY = Array.ConvertAll(IrisTrainY, v => v == 0.0 ? 0.0 : 1.0);
        var testY = Array.ConvertAll(IrisTestY, v => v == 0.0 ? 0.0 : 1.0);
        var model = CreateScikitLearnDefault();
        model.Train(new Matrix<double>(IrisTrainX), new Vector<double>(trainY));

        Assert.Equal(1.0, Accuracy(model.Predict(new Matrix<double>(IrisTestX)), testY));
        Assert.Equal(IrisTrainX.GetLength(1) + 1, model.GetParameters().Length);
    }

    [Fact]
    public void Iris_ThreeClasses_ParametersAndSerializationRoundTrip()
    {
        var model = CreateScikitLearnDefault();
        model.Train(new Matrix<double>(IrisTrainX), new Vector<double>(IrisTrainY));
        var testX = new Matrix<double>(IrisTestX);
        var expected = model.Predict(testX);

        var parameters = model.GetParameters();
        Assert.Equal(3 * (IrisTrainX.GetLength(1) + 1), parameters.Length);

        var rebuilt = model.WithParameters(parameters);
        Assert.Equal(expected.ToArray(), rebuilt.Predict(testX).ToArray());

        // Different parameters must take effect: zero weights and a positive last-class intercept predict class 2
        // for every row, and the original model keeps its own parameters.
        var changed = new Vector<double>(parameters.Length);
        changed[changed.Length - 1] = 1.0;
        var updated = model.WithParameters(changed);
        Assert.Equal(changed.ToArray(), updated.GetParameters().ToArray());
        Assert.All(updated.Predict(testX).ToArray(), label => Assert.Equal(2.0, label));
        Assert.Equal(expected.ToArray(), model.Predict(testX).ToArray());

        var restored = new RidgeClassifier<double>();
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected.ToArray(), restored.Predict(testX).ToArray());
    }
}
