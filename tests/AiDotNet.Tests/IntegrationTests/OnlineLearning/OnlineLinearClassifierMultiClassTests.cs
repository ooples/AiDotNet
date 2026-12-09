using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.OnlineLearning;

/// <summary>
/// The online linear classifiers learn every class in their stream. They used to fold every label onto two (the
/// SGD classifier read a label above one half as 1, the passive-aggressive one a positive label as +1), so a
/// model trained on labels 0, 1 and 2 predicted only 0 and 1 and said nothing.
/// </summary>
public class OnlineLinearClassifierMultiClassTests
{
    private const int Features = 4;

    public static IEnumerable<object[]> Classifiers() => new[]
    {
        new object[] { "sgd" },
        new object[] { "passive-aggressive" },
    };

    private static OnlineLinearClassifierBase<double> Create(string name) => name switch
    {
        "sgd" => new OnlineSGDClassifier<double>(learningRate: 0.1),
        "passive-aggressive" => new OnlinePassiveAggressiveClassifier<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // Well-separated blobs, one per label, the labels arriving in rotation.
    private static (Matrix<double> X, Vector<double> Y) Blobs(double[] labels, int samples, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Matrix<double>(samples, Features);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            int k = i % labels.Length;
            for (int j = 0; j < Features; j++)
            {
                double center = j % labels.Length == k ? 3.0 : -1.0;
                x[i, j] = center + (random.NextDouble() - 0.5) * 0.6;
            }

            y[i] = labels[k];
        }

        return (x, y);
    }

    private static double Accuracy(Vector<double> expected, Vector<double> actual) =>
        Enumerable.Range(0, expected.Length).Count(i => expected[i] == actual[i]) / (double)expected.Length;

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void Three_classes_are_all_learned(string name)
    {
        double[] labels = { 0, 1, 2 };
        var (x, y) = Blobs(labels, 300, seed: 1);
        var (probeX, probeY) = Blobs(labels, 90, seed: 2);
        var model = Create(name);

        model.Train(x, y);

        var predicted = model.Predict(probeX);
        Assert.Equal(labels, model.ClassLabels.ToArray());
        Assert.Equal(new HashSet<double>(labels), new HashSet<double>(predicted.ToArray()));
        Assert.True(Accuracy(probeY, predicted) >= 0.95, $"Accuracy {Accuracy(probeY, predicted):F3} on three separated classes.");

        // The predicted class is the one with the largest decision score.
        for (int i = 0; i < probeX.Rows; i++)
        {
            double[] scores = model.DecisionScores(probeX.GetRow(i)).ToArray();
            Assert.Equal(labels.Length, scores.Length);
            Assert.Equal(predicted[i], labels[Array.IndexOf(scores, scores.Max())]);
        }
    }

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void Labels_need_not_be_consecutive_integers_from_zero(string name)
    {
        double[] labels = { -3, 10, 42, 7 };
        var (x, y) = Blobs(labels, 400, seed: 3);
        var (probeX, probeY) = Blobs(labels, 80, seed: 4);
        var model = Create(name);

        model.Train(x, y);

        Assert.Equal(new double[] { -3, 7, 10, 42 }, model.ClassLabels.ToArray());
        Assert.True(Accuracy(probeY, model.Predict(probeX)) >= 0.95);
    }

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void A_class_first_seen_late_in_the_stream_is_learned(string name)
    {
        double[] labels = { 0, 1, 2 };
        var (early, earlyY) = Blobs(new double[] { 0, 1 }, 100, seed: 5);
        var (late, lateY) = Blobs(labels, 300, seed: 6);
        var (probeX, probeY) = Blobs(labels, 90, seed: 7);
        var model = Create(name);

        model.PartialFit(early, earlyY);
        Assert.Equal(new double[] { 0, 1 }, model.ClassLabels.ToArray());
        double earlyAccuracy = Accuracy(earlyY, model.Predict(early));
        Assert.True(earlyAccuracy >= 0.95, $"Two-class accuracy {earlyAccuracy:F3} before the third class arrived.");

        model.PartialFit(late, lateY);

        Assert.True(Accuracy(probeY, model.Predict(probeX)) >= 0.95);
    }

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void Two_classes_keep_one_learner_and_predict_their_own_labels(string name)
    {
        // Labels 1 and 2 both read as "positive" under the old folding, which made the model constant.
        double[] labels = { 1, 2 };
        var (x, y) = Blobs(labels, 200, seed: 8);
        var (probeX, probeY) = Blobs(labels, 60, seed: 9);
        var model = Create(name);

        model.Train(x, y);

        Assert.Equal(Features + 1, model.GetParameters().Length);
        Assert.True(Accuracy(probeY, model.Predict(probeX)) >= 0.95);
        for (int i = 0; i < probeX.Rows; i++)
        {
            double[] scores = model.DecisionScores(probeX.GetRow(i)).ToArray();
            Assert.Equal(2, scores.Length);
            Assert.Equal(-scores[0], scores[1], 12);
        }
    }

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void A_saved_three_class_model_predicts_the_same_after_loading(string name)
    {
        double[] labels = { 0, 1, 2 };
        var (x, y) = Blobs(labels, 300, seed: 10);
        var (probeX, _) = Blobs(labels, 60, seed: 11);
        var model = Create(name);
        model.Train(x, y);
        var expected = model.Predict(probeX);

        var restored = Create(name);
        restored.Deserialize(model.Serialize());
        var copy = (OnlineLinearClassifierBase<double>)model.WithParameters(model.GetParameters());

        Assert.Equal(3 * (Features + 1), model.GetParameters().Length);
        Assert.Equal(labels, restored.ClassLabels.ToArray());
        Assert.Equal(expected.ToArray(), restored.Predict(probeX).ToArray());
        Assert.Equal(expected.ToArray(), copy.Predict(probeX).ToArray());
    }

    [Theory]
    [MemberData(nameof(Classifiers))]
    public void The_two_class_accessors_name_the_classes_when_there_are_more(string name)
    {
        var (x, y) = Blobs(new double[] { 0, 1, 2 }, 90, seed: 12);
        var model = Create(name);
        model.Train(x, y);

        var error = Assert.Throws<InvalidOperationException>(() => model.GetWeights());

        Assert.Contains("3 classes", error.Message);
        Assert.Equal(Features, model.GetClassWeights(2).Length);
    }

    [Fact]
    public void Sgd_class_probabilities_sum_to_one_and_peak_on_the_predicted_class()
    {
        double[] labels = { 0, 1, 2 };
        var (x, y) = Blobs(labels, 300, seed: 13);
        var (probeX, _) = Blobs(labels, 30, seed: 14);
        var model = new OnlineSGDClassifier<double>(learningRate: 0.1);
        model.Train(x, y);

        for (int i = 0; i < probeX.Rows; i++)
        {
            double[] probabilities = model.PredictClassProbabilities(probeX.GetRow(i)).ToArray();
            Assert.Equal(1.0, probabilities.Sum(), 12);
            Assert.Equal(model.PredictSingle(probeX.GetRow(i)), labels[Array.IndexOf(probabilities, probabilities.Max())]);
        }
    }

    [Fact]
    public void Sgd_on_zero_one_labels_takes_the_steps_of_logistic_regression()
    {
        // The two-class path is the one learner it always was: one sample, one gradient step from zero weights.
        var model = new OnlineSGDClassifier<double>(learningRate: 0.5, learningRateSchedule: LearningRateSchedule.Constant, l2Penalty: 0.0);
        var x = new Vector<double>(new[] { 2.0, -1.0 });

        model.PartialFit(x, 1.0);

        // sigmoid(0) = 0.5, error = -0.5, so w = 0.5 * 0.5 * x and b = 0.25.
        Assert.Equal(new[] { 0.5, -0.25 }, model.GetClassWeights(0).ToArray());
        Assert.Equal(0.25, model.GetBias(), 12);
    }
}
