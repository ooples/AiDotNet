using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Classification;

/// <summary>
/// Comprehensive verification tests for all 5 multi-label classifiers:
/// BinaryRelevance, ClassifierChainClassifier, LabelPowerset, MLkNNClassifier, RAkELClassifier.
/// Covers reference accuracy, save/load/clone, options, AiModelBuilder, cancellation, and bad input.
/// </summary>
public class MultiLabelVerificationTests
{
    private const int TrainRows = 120;
    private const int TestRows = 40;
    private const int Features = 4;
    private const int NumLabels = 3;

    public static IEnumerable<object[]> AllMultiLabelModels()
    {
        yield return new object[] { "BinaryRelevance", (Func<MultiLabelClassifierBase<double>>)(() => new BinaryRelevance<double>()) };
        yield return new object[] { "ClassifierChainClassifier", (Func<MultiLabelClassifierBase<double>>)(() => new ClassifierChainClassifier<double>()) };
        yield return new object[] { "LabelPowerset", (Func<MultiLabelClassifierBase<double>>)(() => new LabelPowerset<double>()) };
        yield return new object[] { "MLkNNClassifier", (Func<MultiLabelClassifierBase<double>>)(() => new MLkNNClassifier<double>(new MLkNNOptions<double> { KNeighbors = 5, RandomSeed = 42 })) };
        yield return new object[] { "RAkELClassifier", (Func<MultiLabelClassifierBase<double>>)(() => new RAkELClassifier<double>(labelsetSize: 2, numLabelsets: 3, seed: 42)) };
    }

    private static (Matrix<double> X, Matrix<double> Y) CreateSeparableData(int rows, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, Features);
        var y = new Matrix<double>(rows, NumLabels);
        for (int i = 0; i < rows; i++)
        {
            double f0 = rng.NextDouble() * 4.0 - 2.0;
            double f1 = rng.NextDouble() * 4.0 - 2.0;
            double f2 = rng.NextDouble() * 4.0 - 2.0;
            double f3 = rng.NextDouble() * 4.0 - 2.0;
            x[i, 0] = f0;
            x[i, 1] = f1;
            x[i, 2] = f2;
            x[i, 3] = f3;

            // Cleanly separable multi-label targets (label 2 correlates with label 0)
            y[i, 0] = f0 > 0.0 ? 1.0 : 0.0;
            y[i, 1] = f1 > 0.0 ? 1.0 : 0.0;
            y[i, 2] = (f0 + f2) > 0.0 ? 1.0 : 0.0;
        }

        return (x, y);
    }

    private static double HammingAccuracy(Matrix<double> predicted, Matrix<double> actual)
    {
        int total = predicted.Rows * predicted.Columns;
        int correct = 0;
        for (int i = 0; i < predicted.Rows; i++)
        {
            for (int j = 0; j < predicted.Columns; j++)
            {
                if (Math.Abs(predicted[i, j] - actual[i, j]) < 1e-9)
                    correct++;
            }
        }
        return (double)correct / total;
    }

    private static void AssertMatricesEqual(Matrix<double> expected, Matrix<double> actual, string context)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) < 1e-6,
                    $"{context}: mismatch at [{i},{j}]: expected {expected[i, j]}, got {actual[i, j]}");
            }
        }
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void ReferenceAccuracy_ExceedsChanceOnSeparableData(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (xTrain, yTrain) = CreateSeparableData(TrainRows, 101);
        var (xTest, yTest) = CreateSeparableData(TestRows, 202);

        var model = create();
        model.Train(xTrain, yTrain);

        var probs = model.PredictMultiLabelProbabilities(xTest);
        Assert.Equal(TestRows, probs.Rows);
        Assert.Equal(NumLabels, probs.Columns);
        for (int i = 0; i < probs.Rows; i++)
        {
            for (int j = 0; j < probs.Columns; j++)
            {
                Assert.False(double.IsNaN(probs[i, j]), $"{name}: NaN probability at [{i},{j}]");
                Assert.InRange(probs[i, j], -1e-6, 1.0 + 1e-6);
            }
        }

        var preds = model.Predict(xTest);
        double acc = HammingAccuracy(preds, yTest);
        Assert.True(acc >= 0.75, $"{name}: expected Hamming accuracy >= 0.75, got {acc:F4}");
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void SaveLoadFreshInstance_AndClone_PreservePredictions(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (xTrain, yTrain) = CreateSeparableData(60, 11);
        var (xTest, _) = CreateSeparableData(20, 22);

        var model = create();
        model.Train(xTrain, yTrain);
        var expectedPreds = model.Predict(xTest);
        var expectedProbs = model.PredictMultiLabelProbabilities(xTest);

        // Save / Load into fresh instance
        byte[] bytes = model.Serialize();
        Assert.NotEmpty(bytes);
        var restored = create();
        restored.Deserialize(bytes);
        AssertMatricesEqual(expectedPreds, restored.Predict(xTest), $"{name} Serialize/Deserialize Predict");
        AssertMatricesEqual(expectedProbs, restored.PredictMultiLabelProbabilities(xTest), $"{name} Serialize/Deserialize Probs");

        // Clone
        var cloned = (MultiLabelClassifierBase<double>)model.Clone();
        AssertMatricesEqual(expectedPreds, cloned.Predict(xTest), $"{name} Clone Predict");
        AssertMatricesEqual(expectedProbs, cloned.PredictMultiLabelProbabilities(xTest), $"{name} Clone Probs");

        // DeepCopy
        var deepCopied = (MultiLabelClassifierBase<double>)model.DeepCopy();
        AssertMatricesEqual(expectedPreds, deepCopied.Predict(xTest), $"{name} DeepCopy Predict");
        AssertMatricesEqual(expectedProbs, deepCopied.PredictMultiLabelProbabilities(xTest), $"{name} DeepCopy Probs");
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void AiModelBuilder_BuildsAndPredicts(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (xTrain, yTrain) = CreateSeparableData(60, 33);
        var (xTest, yTest) = CreateSeparableData(20, 44);

        var result = new AiModelBuilder<double, Matrix<double>, Matrix<double>>()
            .ConfigureModel(create())
            .Build(xTrain, yTrain);

        var preds = result.Predict(xTest);
        Assert.Equal(20, preds.Rows);
        Assert.Equal(NumLabels, preds.Columns);
        double acc = HammingAccuracy(preds, yTest);
        Assert.True(acc >= 0.70, $"{name} via AiModelBuilder: expected Hamming accuracy >= 0.70, got {acc:F4}");
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public async Task AiModelBuilder_BuildAsync_RespectsCancellation(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (xTrain, yTrain) = CreateSeparableData(40, 55);
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var builder = new AiModelBuilder<double, Matrix<double>, Matrix<double>>()
            .ConfigureModel(create());

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => builder.BuildAsync(xTrain, yTrain, cts.Token));
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void BadInput_ThrowsExpectedExceptions(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (x, y) = CreateSeparableData(20, 66);

        // Predict before train
        var untrained = create();
        Assert.Throws<InvalidOperationException>(() => untrained.Predict(x));

        // Null inputs
        var m1 = create();
#nullable disable // passes null on purpose, to test the check
        Assert.Throws<ArgumentNullException>(() => m1.Train(null, y));
        Assert.Throws<ArgumentNullException>(() => m1.Train(x, null));
#nullable restore

        // Mismatched rows
        var shortY = new Matrix<double>(10, NumLabels);
        Assert.Throws<ArgumentException>(() => m1.Train(x, shortY));
    }

    [Fact]
    public void Options_AndSpecificConstructors_WorkAsDocumented()
    {
        var (x, y) = CreateSeparableData(60, 77);

        // BinaryRelevance with custom factory
        var br = new BinaryRelevance<double>(() => new GaussianNaiveBayes<double>());
        br.Train(x, y);
        Assert.Equal(NumLabels, br.Predict(x).Columns);

        // ClassifierChainClassifier with explicit order and random order
        var ccExplicit = new ClassifierChainClassifier<double>(
            () => new GaussianNaiveBayes<double>(),
            chainOrder: new[] { 2, 0, 1 });
        ccExplicit.Train(x, y);
        Assert.Equal(new[] { 2, 0, 1 }, ccExplicit.ChainOrder);

        var ccRandom = new ClassifierChainClassifier<double>(
            () => new GaussianNaiveBayes<double>(),
            useRandomOrder: true,
            seed: 123);
        ccRandom.Train(x, y);
        Assert.NotNull(ccRandom.ChainOrder);
        Assert.Equal(NumLabels, ccRandom.ChainOrder?.Length);

        // Invalid chain order throws
        var ccBad = new ClassifierChainClassifier<double>(
            () => new GaussianNaiveBayes<double>(),
            chainOrder: new[] { 0, 0, 1 });
        Assert.Throws<ArgumentException>(() => ccBad.Train(x, y));

        // LabelPowerset with custom factory & properties
        var lp = new LabelPowerset<double>(() => new GaussianNaiveBayes<double>());
        lp.Train(x, y);
        Assert.True(lp.NumLabelCombinations > 0);
        Assert.NotNull(lp.GetLabelsForClass(0));

        // MLkNNClassifier with custom options
        var mlknnOpts = new MLkNNOptions<double> { KNeighbors = 7, Smoothing = 2.0, RandomSeed = 99 };
        var mlknn = new MLkNNClassifier<double>(mlknnOpts);
        Assert.Same(mlknnOpts, mlknn.GetOptions());
        mlknn.Train(x, y);
        Assert.Equal(NumLabels, mlknn.Predict(x).Columns);

        // RAkELClassifier with custom labelsetSize & numLabelsets + invalid labelsetSize
        Assert.Throws<ArgumentOutOfRangeException>(() => new RAkELClassifier<double>(labelsetSize: 1));
        var rakel = new RAkELClassifier<double>(labelsetSize: 2, numLabelsets: 3, seed: 99);
        Assert.Equal(2, rakel.LabelsetSize);
        Assert.Equal(3, rakel.NumLabelsets);
        rakel.Train(x, y);
        Assert.Equal(NumLabels, rakel.Predict(x).Columns);
    }
    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void ACopyOfAnUntrainedModel_TrainsOnItsOwn(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (x, y) = CreateSeparableData(60, 11);
        var original = create();

        var copy = (MultiLabelClassifierBase<double>)original.DeepCopy();
        copy.Train(x, y);

        Assert.Throws<InvalidOperationException>(() => original.Predict(x));
        original.Train(x, y);
        AssertMatricesEqual(original.PredictProbabilities(x), copy.PredictProbabilities(x), $"{name} copied untrained");
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void ACopy_SharesNothingWithTheOriginal(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (xFirst, yFirst) = CreateSeparableData(60, 11);
        var (xSecond, ySecond) = CreateSeparableData(60, 12);
        var (xTest, _) = CreateSeparableData(20, 22);
        var original = create();
        original.Train(xFirst, yFirst);
        var expected = original.PredictProbabilities(xTest);
        var copy = (MultiLabelClassifierBase<double>)original.DeepCopy();
        var other = (MultiLabelClassifierBase<double>)original.DeepCopy();

        original.Train(xSecond, ySecond);
        AssertMatricesEqual(expected, copy.PredictProbabilities(xTest), $"{name} copy after the original was trained again");

        var retrained = original.PredictProbabilities(xTest);
        var changed = copy.GetParameters();
        for (int i = 0; i < changed.Length; i++) changed[i] *= 0.5;
        copy.SetParameters(changed);
        AssertMatricesEqual(retrained, original.PredictProbabilities(xTest), $"{name} original after its copy was changed");
        AssertMatricesEqual(expected, other.PredictProbabilities(xTest), $"{name} second copy after the first was changed");
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void ACopyAfterASecondTraining_HasTheSecondFit(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (xFirst, yFirst) = CreateSeparableData(60, 11);
        var (xSecond, ySecond) = CreateSeparableData(60, 12);
        var (xTest, _) = CreateSeparableData(20, 22);
        var model = create();
        model.Train(xFirst, yFirst);
        _ = model.DeepCopy(); // reads the parameters, which binds them to the parts of the first fit
        model.Train(xSecond, ySecond);
        var expected = model.PredictProbabilities(xTest);

        var copy = (MultiLabelClassifierBase<double>)model.DeepCopy();
        AssertMatricesEqual(expected, copy.PredictProbabilities(xTest), $"{name} copy after a second training");

        // A model that held another fit takes over the loaded one, and so does a copy of it
        var loaded = create();
        loaded.Train(xFirst, yFirst);
        _ = loaded.GetParameters();
        loaded.Deserialize(model.Serialize());
        AssertMatricesEqual(expected, loaded.PredictProbabilities(xTest), $"{name} loaded over another fit");
        var copyOfLoaded = (MultiLabelClassifierBase<double>)loaded.DeepCopy();
        AssertMatricesEqual(expected, copyOfLoaded.PredictProbabilities(xTest), $"{name} copy of a loaded model");
    }

    [Theory]
    [MemberData(nameof(AllMultiLabelModels))]
    public void WithItsOwnParameters_PredictsTheSame(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (x, y) = CreateSeparableData(60, 11);
        var model = create();
        model.Train(x, y);

        var same = (MultiLabelClassifierBase<double>)model.WithParameters(model.GetParameters());

        AssertMatricesEqual(model.PredictProbabilities(x), same.PredictProbabilities(x), $"{name} WithParameters");
    }

    // LabelPowerset trains a single classifier, so a stop is up to that one; Gaussian naive Bayes has no long loop to stop.
    public static IEnumerable<object[]> ModelsThatStop() => AllMultiLabelModels().Where(row => (string)row[0] != "LabelPowerset");

    [Theory]
    [MemberData(nameof(ModelsThatStop))]
    public void AStoppedTraining_LeavesAnUntrainedModel(string name, Func<MultiLabelClassifierBase<double>> create)
    {
        var (x, y) = CreateSeparableData(60, 11);
        var model = create();
        model.Train(x, y);
        var expected = model.PredictProbabilities(x);

        using var source = new CancellationTokenSource();
        source.Cancel();
        using (BuildCancellation.Enter(source.Token))
        {
            Assert.ThrowsAny<OperationCanceledException>(() => model.Train(x, y));
        }

        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
        model.Train(x, y);
        AssertMatricesEqual(expected, model.PredictProbabilities(x), $"{name} trained again after a stop");
    }

    [Fact]
    public void ATrainedModel_KeepsItsAnswersWhenTheCallerReusesItsArrays()
    {
        var (x, y) = CreateSeparableData(60, 11);
        var (xTest, _) = CreateSeparableData(20, 22);

        var order = new[] { 2, 0, 1 };
        var chain = new ClassifierChainClassifier<double>(() => new GaussianNaiveBayes<double>(), chainOrder: order);
        chain.Train(x, y);
        var chainExpected = chain.PredictProbabilities(xTest);
        Array.Reverse(order);
        AssertMatricesEqual(chainExpected, chain.PredictProbabilities(xTest), "chain after its order array was changed");

        var neighbors = new MLkNNClassifier<double>(new MLkNNOptions<double> { KNeighbors = 5 });
        neighbors.Train(x, y);
        var neighborsExpected = neighbors.PredictProbabilities(xTest);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = -x[i, j];
        }

        AssertMatricesEqual(neighborsExpected, neighbors.PredictProbabilities(xTest), "ML-kNN after the training matrix was changed");
    }
}
