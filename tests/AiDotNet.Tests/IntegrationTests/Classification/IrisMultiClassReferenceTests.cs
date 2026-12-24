using System;
using System.Linq;
using AiDotNet.Classification;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Interfaces;
using AiDotNet.Classification.SVM;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Classification;

/// <summary>
/// Three-class fits on the Iris measurements, against scikit-learn 1.9 defaults on the same rows: every fifth row
/// is held out (30 rows, ten per class) and the other 120 are trained on, unscaled.
/// </summary>
/// <remarks>
/// The support vector classifiers fitted one machine, the last class against the rest, whatever the number of
/// classes, so a class was never predicted and the accuracy sat at two thirds.
/// </remarks>
public class IrisMultiClassReferenceTests
{
    // scikit-learn's predictions for the held-out rows, in row order.
    private const string SvcReference = "000000000011112111112222222222";
    private const string NuSvcReference = "000000000011112111112222222222";

    [Fact]
    public void Support_vector_classifier_predicts_what_scikit_learn_predicts()
    {
        var (trainX, trainY, testX, testY) = Split();
        var model = new SupportVectorClassifier<double>();
        model.Train(trainX, trainY);

        var predicted = model.Predict(testX).ToArray();

        Assert.Equal(SvcReference, string.Concat(predicted.Select(value => ((int)value).ToString())));
        Assert.Equal(29, predicted.Zip(testY.ToArray(), (p, t) => p == t ? 1 : 0).Sum());
        // 6, 26 and 22 support vectors per class in scikit-learn.
        Assert.InRange(model.NSupportVectors, 52, 56);
    }

    [Fact]
    public void Support_vector_classifier_decision_values_match_scikit_learn()
    {
        var (trainX, trainY, testX, _) = Split();
        var model = new SupportVectorClassifier<double>();
        model.Train(trainX, trainY);

        var decision = model.DecisionFunction(testX);

        // Rows 0, 12 and 25 of the held-out set, one per class.
        double[][] reference =
        {
            new[] { 2.234291, 1.141008, -0.252007 },
            new[] { -0.186332, 2.238365, 0.815317 },
            new[] { -0.227711, 0.918334, 2.237559 },
        };
        int[] rows = { 0, 12, 25 };
        Assert.Equal(3, decision.Columns);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int c = 0; c < 3; c++) Assert.Equal(reference[i][c], decision[rows[i], c], 2);
        }
    }

    [Fact]
    public void Nu_support_vector_classifier_predicts_what_scikit_learn_predicts()
    {
        var (trainX, trainY, testX, _) = Split();
        var model = new NuSupportVectorClassifier<double>();
        model.Train(trainX, trainY);

        Assert.Equal(NuSvcReference, string.Concat(model.Predict(testX).ToArray().Select(value => ((int)value).ToString())));
    }

    [Fact]
    public void Nu_support_vector_classifier_decision_values_match_scikit_learn()
    {
        // The bias pooled both classes' margin vectors and the solution was never rescaled to a unit margin, so
        // a two-class decision here read -0.005 and 0.17 where the reference has -1.042 and 0.604.
        var (trainX, trainY, testX, _) = Split();
        var model = new NuSupportVectorClassifier<double>();
        model.Train(trainX, trainY);
        var decision = model.DecisionFunction(testX);
        double[][] reference =
        {
            new[] { 2.2247, 1.16888, -0.25194 },
            new[] { -0.1307, 2.22343, 0.80625 },
            new[] { -0.22401, 0.91274, 2.2354 },
        };
        int[] rows = { 0, 12, 25 };
        for (int i = 0; i < rows.Length; i++)
        {
            for (int c = 0; c < 3; c++) AssertNear(reference[i][c], decision[rows[i], c]);
        }

        // The first two classes alone: one machine, positive for the second class.
        var keep = Enumerable.Range(0, trainY.Length).Where(row => trainY[row] < 2).ToArray();
        var binary = new NuSupportVectorClassifier<double>();
        binary.Train(trainX.GetRows(keep), new Vector<double>(keep.Select(row => trainY[row]).ToArray()));
        var binaryDecision = binary.DecisionFunction(testX);
        AssertNear(-1.04205, binaryDecision[0, 0]);
        AssertNear(0.60418, binaryDecision[12, 0]);
    }

    [Fact]
    public void Linear_support_vector_classifier_learns_every_class()
    {
        // scikit-learn's LinearSVC scores 0.933 here.
        var (trainX, trainY, testX, testY) = Split();
        var model = new LinearSupportVectorClassifier<double>();
        model.Train(trainX, trainY);

        var predicted = model.Predict(testX).ToArray();

        Assert.Equal(3, predicted.Distinct().Count());
        Assert.True(Accuracy(predicted, testY) >= 0.9, $"Accuracy {Accuracy(predicted, testY):F3} is below 0.9.");
    }

    [Fact]
    public void Gradient_boosting_classifier_matches_scikit_learn_accuracy()
    {
        var (trainX, trainY, testX, testY) = Split();
        var model = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { Seed = 0 });
        model.Train(trainX, trainY);

        // 0.967 in scikit-learn.
        Assert.True(Accuracy(model.Predict(testX).ToArray(), testY) >= 0.93);
    }

    [Theory]
    [InlineData("svc")]
    [InlineData("nu")]
    public void Probabilities_cover_every_class_and_sum_to_one(string name)
    {
        var (trainX, trainY, testX, testY) = Split();
        var model = Create(name, oneVsRest: false);
        model.Train(trainX, trainY);

        var probabilities = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(model).PredictProbabilities(testX);
        var likeliest = new double[testX.Rows];

        Assert.Equal(3, probabilities.Columns);
        for (int i = 0; i < probabilities.Rows; i++)
        {
            double total = 0.0;
            int best = 0;
            for (int c = 0; c < 3; c++)
            {
                total += probabilities[i, c];
                if (probabilities[i, c] > probabilities[i, best]) best = c;
            }

            Assert.Equal(1.0, total, 9);
            likeliest[i] = best;
        }

        // The likeliest class can differ from Predict close to a boundary: scikit-learn's Platt scaling does too.
        Assert.True(Accuracy(likeliest, testY) >= 0.9);
    }

    [Theory]
    [InlineData("svc")]
    [InlineData("nu")]
    public void One_vs_rest_is_honoured_and_learns_every_class(string name)
    {
        var (trainX, trainY, testX, testY) = Split();
        var model = Create(name, oneVsRest: true);
        model.Train(trainX, trainY);

        Assert.True(Accuracy(model.Predict(testX).ToArray(), testY) >= 0.9);
        Assert.Equal(3, Scores(model).DecisionFunction(testX).Columns);
    }

    [Theory]
    [InlineData("svc")]
    [InlineData("nu")]
    [InlineData("linear")]
    public void A_saved_three_class_fit_predicts_the_same_and_restores_its_parameters(string name)
    {
        var (trainX, trainY, testX, _) = Split();
        var model = Create(name, oneVsRest: false);
        model.Train(trainX, trainY);
        var expected = Scores(model).DecisionFunction(testX);

        var restored = Create(name, oneVsRest: false);
        restored.Deserialize(model.Serialize());
        AssertSame(expected, Scores(restored).DecisionFunction(testX));

        model.SetParameters(model.GetParameters());
        AssertSame(expected, Scores(model).DecisionFunction(testX));
    }

    [Theory]
    [InlineData("svc")]
    [InlineData("nu")]
    [InlineData("linear")]
    public void A_two_class_fit_after_a_three_class_fit_is_a_plain_two_class_model(string name)
    {
        var (trainX, trainY, testX, _) = Split();
        var binary = new Vector<double>(trainY.Length);
        for (int i = 0; i < trainY.Length; i++) binary[i] = trainY[i] == 0 ? 0 : 1;
        var fresh = Create(name, oneVsRest: false);
        fresh.Train(trainX, binary);
        var reused = Create(name, oneVsRest: false);
        reused.Train(trainX, trainY);

        reused.Train(trainX, binary);

        Assert.Equal(1, Scores(reused).DecisionFunction(testX).Columns);
        Assert.Equal(fresh.Predict(testX).ToArray(), reused.Predict(testX).ToArray());
    }

    private static IDecisionFunctionClassifier<double> Scores(ClassifierBase<double> model)
        => Assert.IsAssignableFrom<IDecisionFunctionClassifier<double>>(model);

    private static ClassifierBase<double> Create(string name, bool oneVsRest)
    {
        var options = new SVMOptions<double> { OneVsRest = oneVsRest, Probability = true, Seed = 1 };
        return name switch
        {
            "svc" => new SupportVectorClassifier<double>(options),
            "nu" => new NuSupportVectorClassifier<double>(options),
            "linear" => new LinearSupportVectorClassifier<double>(),
            _ => throw new ArgumentException($"Unknown model '{name}'.", nameof(name)),
        };
    }

    // Both solvers stop at a tolerance of 1e-3 on the optimality gap, so their decision values agree to about
    // that and not to the last digit.
    private static void AssertNear(double expected, double actual)
    {
        Assert.True(Math.Abs(expected - actual) <= 0.01, $"Expected {expected}, got {actual}.");
    }

    private static void AssertSame(Matrix<double> expected, Matrix<double> actual)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++) Assert.Equal(expected[i, j], actual[i, j], 10);
        }
    }

    private static double Accuracy(double[] predicted, Vector<double> actual)
    {
        int correct = 0;
        for (int i = 0; i < predicted.Length; i++)
        {
            if (predicted[i] == actual[i]) correct++;
        }

        return (double)correct / predicted.Length;
    }

    private static (Matrix<double> TrainX, Vector<double> TrainY, Matrix<double> TestX, Vector<double> TestY) Split()
    {
        int rows = Iris.GetLength(0);
        int held = Enumerable.Range(0, rows).Count(row => row % 5 == 0);
        var trainX = new Matrix<double>(rows - held, 4);
        var trainY = new Vector<double>(rows - held);
        var testX = new Matrix<double>(held, 4);
        var testY = new Vector<double>(held);
        int train = 0, test = 0;
        for (int row = 0; row < rows; row++)
        {
            bool isHeld = row % 5 == 0;
            for (int j = 0; j < 4; j++)
            {
                if (isHeld) testX[test, j] = Iris[row, j];
                else trainX[train, j] = Iris[row, j];
            }

            if (isHeld) testY[test++] = Iris[row, 4];
            else trainY[train++] = Iris[row, 4];
        }

        return (trainX, trainY, testX, testY);
    }

    // Fisher's Iris measurements: sepal length, sepal width, petal length, petal width, class.
    private static readonly double[,] Iris =
    {
        { 5.1, 3.5, 1.4, 0.2, 0 },
        { 4.9, 3.0, 1.4, 0.2, 0 },
        { 4.7, 3.2, 1.3, 0.2, 0 },
        { 4.6, 3.1, 1.5, 0.2, 0 },
        { 5.0, 3.6, 1.4, 0.2, 0 },
        { 5.4, 3.9, 1.7, 0.4, 0 },
        { 4.6, 3.4, 1.4, 0.3, 0 },
        { 5.0, 3.4, 1.5, 0.2, 0 },
        { 4.4, 2.9, 1.4, 0.2, 0 },
        { 4.9, 3.1, 1.5, 0.1, 0 },
        { 5.4, 3.7, 1.5, 0.2, 0 },
        { 4.8, 3.4, 1.6, 0.2, 0 },
        { 4.8, 3.0, 1.4, 0.1, 0 },
        { 4.3, 3.0, 1.1, 0.1, 0 },
        { 5.8, 4.0, 1.2, 0.2, 0 },
        { 5.7, 4.4, 1.5, 0.4, 0 },
        { 5.4, 3.9, 1.3, 0.4, 0 },
        { 5.1, 3.5, 1.4, 0.3, 0 },
        { 5.7, 3.8, 1.7, 0.3, 0 },
        { 5.1, 3.8, 1.5, 0.3, 0 },
        { 5.4, 3.4, 1.7, 0.2, 0 },
        { 5.1, 3.7, 1.5, 0.4, 0 },
        { 4.6, 3.6, 1.0, 0.2, 0 },
        { 5.1, 3.3, 1.7, 0.5, 0 },
        { 4.8, 3.4, 1.9, 0.2, 0 },
        { 5.0, 3.0, 1.6, 0.2, 0 },
        { 5.0, 3.4, 1.6, 0.4, 0 },
        { 5.2, 3.5, 1.5, 0.2, 0 },
        { 5.2, 3.4, 1.4, 0.2, 0 },
        { 4.7, 3.2, 1.6, 0.2, 0 },
        { 4.8, 3.1, 1.6, 0.2, 0 },
        { 5.4, 3.4, 1.5, 0.4, 0 },
        { 5.2, 4.1, 1.5, 0.1, 0 },
        { 5.5, 4.2, 1.4, 0.2, 0 },
        { 4.9, 3.1, 1.5, 0.2, 0 },
        { 5.0, 3.2, 1.2, 0.2, 0 },
        { 5.5, 3.5, 1.3, 0.2, 0 },
        { 4.9, 3.6, 1.4, 0.1, 0 },
        { 4.4, 3.0, 1.3, 0.2, 0 },
        { 5.1, 3.4, 1.5, 0.2, 0 },
        { 5.0, 3.5, 1.3, 0.3, 0 },
        { 4.5, 2.3, 1.3, 0.3, 0 },
        { 4.4, 3.2, 1.3, 0.2, 0 },
        { 5.0, 3.5, 1.6, 0.6, 0 },
        { 5.1, 3.8, 1.9, 0.4, 0 },
        { 4.8, 3.0, 1.4, 0.3, 0 },
        { 5.1, 3.8, 1.6, 0.2, 0 },
        { 4.6, 3.2, 1.4, 0.2, 0 },
        { 5.3, 3.7, 1.5, 0.2, 0 },
        { 5.0, 3.3, 1.4, 0.2, 0 },
        { 7.0, 3.2, 4.7, 1.4, 1 },
        { 6.4, 3.2, 4.5, 1.5, 1 },
        { 6.9, 3.1, 4.9, 1.5, 1 },
        { 5.5, 2.3, 4.0, 1.3, 1 },
        { 6.5, 2.8, 4.6, 1.5, 1 },
        { 5.7, 2.8, 4.5, 1.3, 1 },
        { 6.3, 3.3, 4.7, 1.6, 1 },
        { 4.9, 2.4, 3.3, 1.0, 1 },
        { 6.6, 2.9, 4.6, 1.3, 1 },
        { 5.2, 2.7, 3.9, 1.4, 1 },
        { 5.0, 2.0, 3.5, 1.0, 1 },
        { 5.9, 3.0, 4.2, 1.5, 1 },
        { 6.0, 2.2, 4.0, 1.0, 1 },
        { 6.1, 2.9, 4.7, 1.4, 1 },
        { 5.6, 2.9, 3.6, 1.3, 1 },
        { 6.7, 3.1, 4.4, 1.4, 1 },
        { 5.6, 3.0, 4.5, 1.5, 1 },
        { 5.8, 2.7, 4.1, 1.0, 1 },
        { 6.2, 2.2, 4.5, 1.5, 1 },
        { 5.6, 2.5, 3.9, 1.1, 1 },
        { 5.9, 3.2, 4.8, 1.8, 1 },
        { 6.1, 2.8, 4.0, 1.3, 1 },
        { 6.3, 2.5, 4.9, 1.5, 1 },
        { 6.1, 2.8, 4.7, 1.2, 1 },
        { 6.4, 2.9, 4.3, 1.3, 1 },
        { 6.6, 3.0, 4.4, 1.4, 1 },
        { 6.8, 2.8, 4.8, 1.4, 1 },
        { 6.7, 3.0, 5.0, 1.7, 1 },
        { 6.0, 2.9, 4.5, 1.5, 1 },
        { 5.7, 2.6, 3.5, 1.0, 1 },
        { 5.5, 2.4, 3.8, 1.1, 1 },
        { 5.5, 2.4, 3.7, 1.0, 1 },
        { 5.8, 2.7, 3.9, 1.2, 1 },
        { 6.0, 2.7, 5.1, 1.6, 1 },
        { 5.4, 3.0, 4.5, 1.5, 1 },
        { 6.0, 3.4, 4.5, 1.6, 1 },
        { 6.7, 3.1, 4.7, 1.5, 1 },
        { 6.3, 2.3, 4.4, 1.3, 1 },
        { 5.6, 3.0, 4.1, 1.3, 1 },
        { 5.5, 2.5, 4.0, 1.3, 1 },
        { 5.5, 2.6, 4.4, 1.2, 1 },
        { 6.1, 3.0, 4.6, 1.4, 1 },
        { 5.8, 2.6, 4.0, 1.2, 1 },
        { 5.0, 2.3, 3.3, 1.0, 1 },
        { 5.6, 2.7, 4.2, 1.3, 1 },
        { 5.7, 3.0, 4.2, 1.2, 1 },
        { 5.7, 2.9, 4.2, 1.3, 1 },
        { 6.2, 2.9, 4.3, 1.3, 1 },
        { 5.1, 2.5, 3.0, 1.1, 1 },
        { 5.7, 2.8, 4.1, 1.3, 1 },
        { 6.3, 3.3, 6.0, 2.5, 2 },
        { 5.8, 2.7, 5.1, 1.9, 2 },
        { 7.1, 3.0, 5.9, 2.1, 2 },
        { 6.3, 2.9, 5.6, 1.8, 2 },
        { 6.5, 3.0, 5.8, 2.2, 2 },
        { 7.6, 3.0, 6.6, 2.1, 2 },
        { 4.9, 2.5, 4.5, 1.7, 2 },
        { 7.3, 2.9, 6.3, 1.8, 2 },
        { 6.7, 2.5, 5.8, 1.8, 2 },
        { 7.2, 3.6, 6.1, 2.5, 2 },
        { 6.5, 3.2, 5.1, 2.0, 2 },
        { 6.4, 2.7, 5.3, 1.9, 2 },
        { 6.8, 3.0, 5.5, 2.1, 2 },
        { 5.7, 2.5, 5.0, 2.0, 2 },
        { 5.8, 2.8, 5.1, 2.4, 2 },
        { 6.4, 3.2, 5.3, 2.3, 2 },
        { 6.5, 3.0, 5.5, 1.8, 2 },
        { 7.7, 3.8, 6.7, 2.2, 2 },
        { 7.7, 2.6, 6.9, 2.3, 2 },
        { 6.0, 2.2, 5.0, 1.5, 2 },
        { 6.9, 3.2, 5.7, 2.3, 2 },
        { 5.6, 2.8, 4.9, 2.0, 2 },
        { 7.7, 2.8, 6.7, 2.0, 2 },
        { 6.3, 2.7, 4.9, 1.8, 2 },
        { 6.7, 3.3, 5.7, 2.1, 2 },
        { 7.2, 3.2, 6.0, 1.8, 2 },
        { 6.2, 2.8, 4.8, 1.8, 2 },
        { 6.1, 3.0, 4.9, 1.8, 2 },
        { 6.4, 2.8, 5.6, 2.1, 2 },
        { 7.2, 3.0, 5.8, 1.6, 2 },
        { 7.4, 2.8, 6.1, 1.9, 2 },
        { 7.9, 3.8, 6.4, 2.0, 2 },
        { 6.4, 2.8, 5.6, 2.2, 2 },
        { 6.3, 2.8, 5.1, 1.5, 2 },
        { 6.1, 2.6, 5.6, 1.4, 2 },
        { 7.7, 3.0, 6.1, 2.3, 2 },
        { 6.3, 3.4, 5.6, 2.4, 2 },
        { 6.4, 3.1, 5.5, 1.8, 2 },
        { 6.0, 3.0, 4.8, 1.8, 2 },
        { 6.9, 3.1, 5.4, 2.1, 2 },
        { 6.7, 3.1, 5.6, 2.4, 2 },
        { 6.9, 3.1, 5.1, 2.3, 2 },
        { 5.8, 2.7, 5.1, 1.9, 2 },
        { 6.8, 3.2, 5.9, 2.3, 2 },
        { 6.7, 3.3, 5.7, 2.5, 2 },
        { 6.7, 3.0, 5.2, 2.3, 2 },
        { 6.3, 2.5, 5.0, 1.9, 2 },
        { 6.5, 3.0, 5.2, 2.0, 2 },
        { 6.2, 3.4, 5.4, 2.3, 2 },
        { 5.9, 3.0, 5.1, 1.8, 2 }
    };
}
