using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Online;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.SVM;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.TimeSeries;
using AiDotNet.Classification.Trees;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.Classification;

/// <summary>
/// Tests that verify Serialize → Deserialize round-trip for ALL classifier families.
/// This is the #1 bug category: classifiers that don't override Serialize/Deserialize
/// lose their trained state (weights, biases, tree structures, etc.) during DeepCopy,
/// which the optimizer uses internally.
///
/// BUG PATTERN: ClassifierBase.Serialize() only saves ClassLabels, NumClasses, NumFeatures, TaskType.
/// Any classifier with additional state (Weights, Intercept, support vectors, feature probs, etc.)
/// MUST override Serialize/Deserialize or predictions will silently break after DeepCopy.
/// </summary>
public class ClassifierSerializationRoundTripTests
{
    #region Linear Classifiers — Weights + Intercept (Fixed in LinearClassifierBase)

    [Fact(Timeout = 120000)]
    public async Task RidgeClassifier_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(60, 3, separation: 5.0, seed: 42);
        var classifier = new RidgeClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new RidgeClassifier<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "RidgeClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task SGDClassifier_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 77);
        var classifier = new SGDClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 200);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new SGDClassifier<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "SGDClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task PerceptronClassifier_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 6.0, seed: 55);
        var classifier = new PerceptronClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 300);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new PerceptronClassifier<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "PerceptronClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task PassiveAggressiveClassifier_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 33);
        var classifier = new PassiveAggressiveClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 400);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new PassiveAggressiveClassifier<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "PassiveAggressiveClassifier");
    }

    #endregion

    #region Naive Bayes Classifiers — LogPriors + class-specific params

    [Fact(Timeout = 120000)]
    public async Task GaussianNaiveBayes_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new GaussianNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 500);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new GaussianNaiveBayes<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "GaussianNaiveBayes");
    }

    [Fact(Timeout = 120000)]
    public async Task MultinomialNaiveBayes_SerializeRoundTrip_PredictionsMatch()
    {
        // MultinomialNB needs non-negative features (counts/frequencies)
        var (trainX, trainY) = CreateNonNegativeBinaryData(80, 4, seed: 42);
        var classifier = new MultinomialNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateNonNegativeMatrix(10, 4, seed: 600);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new MultinomialNaiveBayes<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "MultinomialNaiveBayes");
    }

    [Fact(Timeout = 120000)]
    public async Task BernoulliNaiveBayes_SerializeRoundTrip_PredictionsMatch()
    {
        // BernoulliNB expects binary features
        var (trainX, trainY) = CreateBinaryFeatureBinaryData(80, 5, seed: 42);
        var classifier = new BernoulliNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateBinaryFeatureMatrix(10, 5, seed: 700);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new BernoulliNaiveBayes<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "BernoulliNaiveBayes");
    }

    #endregion

    #region SVM Classifiers — support vectors, weights, bias

    [Fact(Timeout = 120000)]
    public async Task LinearSVC_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 42);
        var classifier = new LinearSupportVectorClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 800);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new LinearSupportVectorClassifier<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "LinearSupportVectorClassifier");
    }

    #endregion

    #region Tree Classifiers — tree structure

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeClassifier_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new DecisionTreeClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 900);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new DecisionTreeClassifier<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "DecisionTreeClassifier");
    }

    #endregion

    #region Accuracy Validation — classifiers must learn, not just serialize

    [Fact(Timeout = 120000)]
    public async Task RidgeClassifier_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var classifier = new RidgeClassifier<double>();
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"RidgeClassifier accuracy {accuracy:P1} too low for linearly separable data (expected > 70%)");
    }

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeClassifier_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 4.0, seed: 42);
        var classifier = new DecisionTreeClassifier<double>();
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 4.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"DecisionTreeClassifier accuracy {accuracy:P1} too low for separable data (expected > 70%)");
    }

    [Fact(Timeout = 120000)]
    public async Task GaussianNaiveBayes_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(120, 3, separation: 4.0, seed: 42);
        var classifier = new GaussianNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 4.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.60,
            $"GaussianNaiveBayes accuracy {accuracy:P1} too low for Gaussian data (expected > 60%)");
    }

    [Fact(Timeout = 120000)]
    public async Task SGDClassifier_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var classifier = new SGDClassifier<double>();
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.60,
            $"SGDClassifier accuracy {accuracy:P1} too low for linearly separable data (expected > 60%)");
    }

    #endregion

    #region DeepCopy round-trip — tests the exact path the optimizer uses

    [Fact(Timeout = 120000)]
    public async Task RidgeClassifier_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(60, 3, separation: 5.0, seed: 42);
        var classifier = new RidgeClassifier<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        // DeepCopy is what the optimizer calls internally
        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "RidgeClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task GaussianNaiveBayes_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new GaussianNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "GaussianNaiveBayes DeepCopy");
    }

    #endregion

    #region Discriminant Analysis — ClassMeans + Covariance + Priors

    [Fact(Timeout = 120000)]
    public async Task LDA_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 6.0, seed: 42);
        var classifier = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 1000);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "LinearDiscriminantAnalysis");
    }

    [Fact(Timeout = 120000)]
    public async Task QDA_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 6.0, seed: 42);
        var classifier = new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 1100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "QuadraticDiscriminantAnalysis");
    }

    [Fact(Timeout = 120000)]
    public async Task LDA_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 6.0, seed: 42);
        var classifier = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 1000);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "LDA DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task QDA_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 6.0, seed: 42);
        var classifier = new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 1100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "QDA DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task LDA_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 6.0, seed: 42);
        var classifier = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 6.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.85,
            $"LDA accuracy {accuracy:P1} too low for well-separated data (expected > 85%)");
    }

    [Fact(Timeout = 120000)]
    public async Task QDA_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 6.0, seed: 42);
        var classifier = new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 6.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.85,
            $"QDA accuracy {accuracy:P1} too low for well-separated data (expected > 85%)");
    }

    [Fact(Timeout = 120000)]
    public async Task LDA_PredictProbabilities_SumsToOne()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 6.0, seed: 42);
        var classifier = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var probs = classifier.PredictProbabilities(trainX);

        for (int i = 0; i < trainX.Rows; i++)
        {
            double sum = 0;
            for (int c = 0; c < probs.Columns; c++)
            {
                sum += probs[i, c];
                Assert.True(probs[i, c] >= -1e-10 && probs[i, c] <= 1.0 + 1e-10,
                    $"LDA probability at [{i},{c}] = {probs[i, c]} should be in [0,1]");
            }
            Assert.True(Math.Abs(sum - 1.0) < 1e-6,
                $"LDA probabilities for sample {i} sum to {sum}, should be 1.0");
        }
    }

    #endregion

    #region Complement & Categorical Naive Bayes — complementLogProbs + categoryLogProbs

    [Fact(Timeout = 120000)]
    public async Task ComplementNaiveBayes_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateNonNegativeBinaryData(80, 4, seed: 42);
        var classifier = new ComplementNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateNonNegativeMatrix(10, 4, seed: 1200);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new ComplementNaiveBayes<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "ComplementNaiveBayes");
    }

    [Fact(Timeout = 120000)]
    public async Task ComplementNaiveBayes_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateNonNegativeBinaryData(80, 4, seed: 42);
        var classifier = new ComplementNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateNonNegativeMatrix(10, 4, seed: 1200);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "ComplementNB DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task CategoricalNaiveBayes_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateCategoricalBinaryData(80, 3, seed: 42);
        var classifier = new CategoricalNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateCategoricalMatrix(10, 3, seed: 1300);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new CategoricalNaiveBayes<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "CategoricalNaiveBayes");
    }

    [Fact(Timeout = 120000)]
    public async Task CategoricalNaiveBayes_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateCategoricalBinaryData(80, 3, seed: 42);
        var classifier = new CategoricalNaiveBayes<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateCategoricalMatrix(10, 3, seed: 1300);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "CategoricalNB DeepCopy");
    }

    #endregion

    #region Full SVM Serialize Round-trips

    [Fact(Timeout = 120000)]
    public async Task SVC_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(60, 2, separation: 5.0, seed: 42);
        var classifier = new SupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 2, seed: 1600);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new SupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "SupportVectorClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task NuSVC_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(60, 2, separation: 5.0, seed: 42);
        var classifier = new NuSupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 2, seed: 1700);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new NuSupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "NuSupportVectorClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task SVC_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(60, 2, separation: 5.0, seed: 42);
        var classifier = new SupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 2, seed: 1600);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "SVC DeepCopy");
    }

    #endregion

    #region SVM Accuracy Validation

    [Fact(Timeout = 120000)]
    public async Task SVC_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(80, 2, separation: 5.0, seed: 42);
        var classifier = new SupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 2, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"SVC accuracy {accuracy:P1} too low for well-separated data (expected > 70%)");
    }

    [Fact(Timeout = 120000)]
    public async Task NuSVC_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(80, 2, separation: 5.0, seed: 42);
        var classifier = new NuSupportVectorClassifier<double>(new SVMOptions<double>
        {
            C = 1.0,
            Kernel = KernelType.RBF,
            MaxIterations = 200,
            Tolerance = 1e-3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 2, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.60,
            $"NuSVC accuracy {accuracy:P1} too low for well-separated data (expected > 60%)");
    }

    [Fact(Timeout = 120000)]
    public async Task LinearSVC_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var classifier = new LinearSupportVectorClassifier<double>();
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"LinearSVC accuracy {accuracy:P1} too low for linearly separable data (expected > 70%)");
    }

    #endregion

    #region Ensemble Classifiers — Estimators + FeatureImportances + weights

    [Fact(Timeout = 120000)]
    public async Task RandomForest_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new RandomForestClassifier<double>(new RandomForestClassifierOptions<double>
        {
            NEstimators = 5,
            MaxDepth = 4,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2000);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new RandomForestClassifier<double>(new RandomForestClassifierOptions<double>
        {
            NEstimators = 5,
            MaxDepth = 4,
            Seed = 42
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "RandomForestClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForest_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new RandomForestClassifier<double>(new RandomForestClassifierOptions<double>
        {
            NEstimators = 5,
            MaxDepth = 4,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2000);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "RandomForest DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForest_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 4.0, seed: 42);
        var classifier = new RandomForestClassifier<double>(new RandomForestClassifierOptions<double>
        {
            NEstimators = 10,
            MaxDepth = 5,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 4.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"RandomForest accuracy {accuracy:P1} too low for separable data (expected > 70%)");
    }

    [Fact(Timeout = 120000)]
    public async Task AdaBoost_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 42);
        var classifier = new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double>
        {
            NEstimators = 10,
            LearningRate = 1.0,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double>
        {
            NEstimators = 10,
            LearningRate = 1.0,
            Seed = 42
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "AdaBoostClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task AdaBoost_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 42);
        var classifier = new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double>
        {
            NEstimators = 10,
            LearningRate = 1.0,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "AdaBoost DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task ExtraTrees_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new ExtraTreesClassifier<double>(new ExtraTreesClassifierOptions<double>
        {
            NEstimators = 5,
            MaxDepth = 4,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2200);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new ExtraTreesClassifier<double>(new ExtraTreesClassifierOptions<double>
        {
            NEstimators = 5,
            MaxDepth = 4,
            Seed = 42
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "ExtraTreesClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task ExtraTrees_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 4.0, seed: 42);
        var classifier = new ExtraTreesClassifier<double>(new ExtraTreesClassifierOptions<double>
        {
            NEstimators = 5,
            MaxDepth = 4,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2200);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "ExtraTrees DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task GradientBoosting_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 42);
        var classifier = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double>
        {
            NEstimators = 10,
            LearningRate = 0.1,
            MaxDepth = 3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2300);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double>
        {
            NEstimators = 10,
            LearningRate = 0.1,
            MaxDepth = 3,
            Seed = 42
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "GradientBoostingClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task GradientBoosting_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(80, 3, separation: 5.0, seed: 42);
        var classifier = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double>
        {
            NEstimators = 10,
            LearningRate = 0.1,
            MaxDepth = 3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2300);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "GradientBoosting DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task GradientBoosting_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var classifier = new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double>
        {
            NEstimators = 20,
            LearningRate = 0.1,
            MaxDepth = 3,
            Seed = 42
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"GradientBoosting accuracy {accuracy:P1} too low for separable data (expected > 70%)");
    }

    #endregion

    #region Boosting Classifiers — HistTree + BinBoundaries + InitPrediction

    [Fact(Timeout = 120000)]
    public async Task HistGradientBoosting_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var classifier = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
        {
            MaxBins = 32, MaxDepth = 3, NumberOfIterations = 5, MinSamplesLeaf = 5, Seed = 42,
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2400);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
        {
            MaxBins = 32, MaxDepth = 3, NumberOfIterations = 5, MinSamplesLeaf = 5, Seed = 42,
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "HistGradientBoostingClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task HistGradientBoosting_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var classifier = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
        {
            MaxBins = 32, MaxDepth = 3, NumberOfIterations = 5, MinSamplesLeaf = 5, Seed = 42,
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2400);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "HistGradientBoosting DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task HistGradientBoosting_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(120, 3, separation: 5.0, seed: 42);
        var classifier = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
        {
            MaxBins = 64, MaxDepth = 4, NumberOfIterations = 20, MinSamplesLeaf = 5, Seed = 42,
        });
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 5.0, seed: 999);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy > 0.70,
            $"HistGradientBoosting accuracy {accuracy:P1} too low for separable data (expected > 70%)");
    }

    #endregion

    #region Multi-class Serialize Round-trips

    [Fact(Timeout = 120000)]
    public async Task LDA_MultiClass_SerializeRoundTrip()
    {
        var (trainX, trainY) = CreateMultiClassData(90, 3, numClasses: 3, separation: 6.0, seed: 42);
        var classifier = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 1400);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "LDA MultiClass");
    }

    [Fact(Timeout = 120000)]
    public async Task QDA_MultiClass_SerializeRoundTrip()
    {
        var (trainX, trainY) = CreateMultiClassData(90, 3, numClasses: 3, separation: 6.0, seed: 42);
        var classifier = new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 1500);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new QuadraticDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double>
        {
            RegularizationParam = 0.01
        });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "QDA MultiClass");
    }

    #endregion

    #region Ordinal Classifiers — Coefficients + Thresholds + Bias

    [Fact(Timeout = 120000)]
    public async Task OrdinalLogisticRegression_SerializeRoundTrip_PredictionsMatch()
    {
        // Create ordinal data (3 ordered classes: 0, 1, 2)
        var (trainX, trainY) = CreateMultiClassData(40, 3, numClasses: 3, separation: 5.0, seed: 42);
        var classifier = new OrdinalLogisticRegression<double>(new OrdinalLogisticRegressionOptions<double> { MaxIterations = 500 });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2500);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new OrdinalLogisticRegression<double>(new OrdinalLogisticRegressionOptions<double> { MaxIterations = 500 });
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "OrdinalLogisticRegression");
    }

    [Fact(Timeout = 120000)]
    public async Task OrdinalLogisticRegression_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateMultiClassData(40, 3, numClasses: 3, separation: 5.0, seed: 42);
        var classifier = new OrdinalLogisticRegression<double>(new OrdinalLogisticRegressionOptions<double> { MaxIterations = 500 });
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2500);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "OrdinalLogisticRegression DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task OrdinalRidgeRegression_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateMultiClassData(40, 3, numClasses: 3, separation: 5.0, seed: 42);
        var classifier = new OrdinalRidgeRegression<double>(alpha: 1.0);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2600);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new OrdinalRidgeRegression<double>(alpha: 1.0);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "OrdinalRidgeRegression");
    }

    [Fact(Timeout = 120000)]
    public async Task OrdinalRidgeRegression_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateMultiClassData(40, 3, numClasses: 3, separation: 5.0, seed: 42);
        var classifier = new OrdinalRidgeRegression<double>(alpha: 1.0);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 2600);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "OrdinalRidgeRegression DeepCopy");
    }

    #endregion

    #region ImbalancedEnsemble Classifiers — Internal tree/AdaBoost state

    [Fact(Timeout = 120000)]
    public async Task BalancedRandomForest_SerializeRoundTrip_PredictionsMatch()
    {
        // Create imbalanced binary data (majority:minority = 4:1)
        var (trainX, trainY) = CreateImbalancedBinaryData(100, 3, majorityRatio: 4.0, separation: 4.0, seed: 42);
        var classifier = new BalancedRandomForestClassifier<double>(nEstimators: 10, maxDepth: 5, seed: 42);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new BalancedRandomForestClassifier<double>(nEstimators: 10, maxDepth: 5, seed: 99);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "BalancedRandomForestClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task BalancedRandomForest_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(100, 3, majorityRatio: 4.0, separation: 4.0, seed: 42);
        var classifier = new BalancedRandomForestClassifier<double>(nEstimators: 10, maxDepth: 5, seed: 42);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "BalancedRandomForestClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task BalancedRandomForest_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(120, 3, majorityRatio: 3.0, separation: 5.0, seed: 42);
        var classifier = new BalancedRandomForestClassifier<double>(nEstimators: 20, maxDepth: 5, seed: 42);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateImbalancedBinaryData(40, 3, majorityRatio: 3.0, separation: 5.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.60,
            $"BalancedRandomForestClassifier accuracy {accuracy:P1} is below 60% threshold.");
    }

    [Fact(Timeout = 120000)]
    public async Task BalancedBagging_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(100, 3, majorityRatio: 4.0, separation: 4.0, seed: 42);
        var classifier = new BalancedBaggingClassifier<double>(nEstimators: 10, maxDepth: 5, seed: 42);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new BalancedBaggingClassifier<double>(nEstimators: 10, maxDepth: 5, seed: 99);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "BalancedBaggingClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task BalancedBagging_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(100, 3, majorityRatio: 4.0, separation: 4.0, seed: 42);
        var classifier = new BalancedBaggingClassifier<double>(nEstimators: 10, maxDepth: 5, seed: 42);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "BalancedBaggingClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task BalancedBagging_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(120, 3, majorityRatio: 3.0, separation: 5.0, seed: 42);
        var classifier = new BalancedBaggingClassifier<double>(nEstimators: 20, maxDepth: 5, seed: 42);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateImbalancedBinaryData(40, 3, majorityRatio: 3.0, separation: 5.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.60,
            $"BalancedBaggingClassifier accuracy {accuracy:P1} is below 60% threshold.");
    }

    [Fact(Timeout = 120000)]
    public async Task EasyEnsemble_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(100, 3, majorityRatio: 4.0, separation: 4.0, seed: 42);
        var classifier = new EasyEnsembleClassifier<double>(nSubsets: 5, nEstimatorsPerSubset: 10, seed: 42);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new EasyEnsembleClassifier<double>(nSubsets: 5, nEstimatorsPerSubset: 10, seed: 99);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "EasyEnsembleClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task EasyEnsemble_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(100, 3, majorityRatio: 4.0, separation: 4.0, seed: 42);
        var classifier = new EasyEnsembleClassifier<double>(nSubsets: 5, nEstimatorsPerSubset: 10, seed: 42);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "EasyEnsembleClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task EasyEnsemble_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateImbalancedBinaryData(120, 3, majorityRatio: 3.0, separation: 5.0, seed: 42);
        var classifier = new EasyEnsembleClassifier<double>(nSubsets: 5, nEstimatorsPerSubset: 20, seed: 42);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateImbalancedBinaryData(40, 3, majorityRatio: 3.0, separation: 5.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.60,
            $"EasyEnsembleClassifier accuracy {accuracy:P1} is below 60% threshold.");
    }

    #endregion

    #region Online Classifiers — Per-class running statistics

    [Fact(Timeout = 120000)]
    public async Task OnlineNaiveBayes_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(60, 3, separation: 5.0, seed: 42);
        var options = new OnlineNaiveBayesOptions<double> { Seed = 42 };
        var classifier = new OnlineNaiveBayesClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new OnlineNaiveBayesClassifier<double>(options);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "OnlineNaiveBayesClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task OnlineNaiveBayes_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(60, 3, separation: 5.0, seed: 42);
        var options = new OnlineNaiveBayesOptions<double> { Seed = 42 };
        var classifier = new OnlineNaiveBayesClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "OnlineNaiveBayesClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task OnlineNaiveBayes_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(100, 3, separation: 5.0, seed: 42);
        var options = new OnlineNaiveBayesOptions<double> { Seed = 42 };
        var classifier = new OnlineNaiveBayesClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(40, 3, separation: 5.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.70,
            $"OnlineNaiveBayesClassifier accuracy {accuracy:P1} is below 70% threshold.");
    }

    [Fact(Timeout = 120000)]
    public async Task HoeffdingTree_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(200, 3, separation: 5.0, seed: 42);
        var options = new HoeffdingTreeOptions<double> { GracePeriod = 20, MaxDepth = 5, Seed = 42 };
        var classifier = new HoeffdingTreeClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new HoeffdingTreeClassifier<double>(options);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "HoeffdingTreeClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task HoeffdingTree_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(200, 3, separation: 5.0, seed: 42);
        var options = new HoeffdingTreeOptions<double> { GracePeriod = 20, MaxDepth = 5, Seed = 42 };
        var classifier = new HoeffdingTreeClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "HoeffdingTreeClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task HoeffdingTree_TrainAndPredict_AchievesReasonableAccuracy()
    {
        // Online learners need shuffled data and relaxed Hoeffding bound (Delta)
        // Default Delta=1e-7 is too conservative for small datasets — tree never splits
        var (trainX, trainY) = CreateBinaryData(2000, 3, separation: 8.0, seed: 42);
        ShuffleData(trainX, trainY, seed: 42);
        var options = new HoeffdingTreeOptions<double>
        {
            GracePeriod = 50, MaxDepth = 10, Seed = 42,
            Delta = 0.1, TieThreshold = 0.1
        };
        var classifier = new HoeffdingTreeClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(100, 3, separation: 8.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.55,
            $"HoeffdingTreeClassifier accuracy {accuracy:P1} is below 55% threshold.");
    }

    [Fact(Timeout = 120000)]
    public async Task AdaptiveRandomForest_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(200, 4, separation: 5.0, seed: 42);
        var options = new AdaptiveRandomForestOptions<double>
        {
            NumTrees = 5, GracePeriod = 20, MaxTreeDepth = 5, Seed = 42
        };
        var classifier = new AdaptiveRandomForestClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 4, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new AdaptiveRandomForestClassifier<double>(options);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "AdaptiveRandomForestClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task AdaptiveRandomForest_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(200, 4, separation: 5.0, seed: 42);
        var options = new AdaptiveRandomForestOptions<double>
        {
            NumTrees = 5, GracePeriod = 20, MaxTreeDepth = 5, Seed = 42
        };
        var classifier = new AdaptiveRandomForestClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 4, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "AdaptiveRandomForestClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task AdaptiveRandomForest_TrainAndPredict_AchievesReasonableAccuracy()
    {
        // Online learners need shuffled data and relaxed Hoeffding bound (Delta)
        var (trainX, trainY) = CreateBinaryData(2000, 4, separation: 8.0, seed: 42);
        ShuffleData(trainX, trainY, seed: 42);
        var options = new AdaptiveRandomForestOptions<double>
        {
            NumTrees = 5, GracePeriod = 50, MaxTreeDepth = 10, Seed = 42,
            HoeffdingDelta = 0.1, TieThreshold = 0.1
        };
        var classifier = new AdaptiveRandomForestClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(100, 4, separation: 8.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.55,
            $"AdaptiveRandomForestClassifier accuracy {accuracy:P1} is below 55% threshold.");
    }

    #endregion

    #region TimeSeries Classifiers — Interval trees, convolutional kernels, biases

    [Fact(Timeout = 120000)]
    public async Task TimeSeriesForest_SerializeRoundTrip_PredictionsMatch()
    {
        // TimeSeriesForest wraps Matrix into Tensor internally via Train(Matrix, Vector)
        var (trainX, trainY) = CreateBinaryData(100, 20, separation: 5.0, seed: 42);
        var options = new TimeSeriesForestOptions<double> { NumTrees = 5, MaxDepth = 5, Seed = 42 };
        var classifier = new TimeSeriesForestClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 20, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new TimeSeriesForestClassifier<double>(options);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "TimeSeriesForestClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task TimeSeriesForest_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(100, 20, separation: 5.0, seed: 42);
        var options = new TimeSeriesForestOptions<double> { NumTrees = 5, MaxDepth = 5, Seed = 42 };
        var classifier = new TimeSeriesForestClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 20, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "TimeSeriesForestClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task TimeSeriesForest_TrainAndPredict_AchievesReasonableAccuracy()
    {
        var (trainX, trainY) = CreateBinaryData(200, 20, separation: 5.0, seed: 42);
        var options = new TimeSeriesForestOptions<double> { NumTrees = 10, MaxDepth = 5, Seed = 42 };
        var classifier = new TimeSeriesForestClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var (testX, testY) = CreateBinaryData(100, 20, separation: 5.0, seed: 99);
        var predictions = classifier.Predict(testX);

        double accuracy = ComputeAccuracy(predictions, testY);
        Assert.True(accuracy >= 0.55,
            $"TimeSeriesForestClassifier accuracy {accuracy:P1} is below 55% threshold.");
    }

    [Fact(Timeout = 120000)]
    public async Task Rocket_SerializeRoundTrip_PredictionsMatch()
    {
        // Use few kernels (100) to keep test fast — default 10000 is too slow for tests
        var (trainX, trainY) = CreateBinaryData(60, 20, separation: 5.0, seed: 42);
        var options = new RocketOptions<double> { NumKernels = 100, RandomSeed = 42 };
        var classifier = new RocketClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 20, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new RocketClassifier<double>(options);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "RocketClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task Rocket_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(60, 20, separation: 5.0, seed: 42);
        var options = new RocketOptions<double> { NumKernels = 100, RandomSeed = 42 };
        var classifier = new RocketClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 20, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "RocketClassifier DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task MiniRocket_SerializeRoundTrip_PredictionsMatch()
    {
        // MiniRocket uses 84 fixed kernels × dilations × biases — needs enough sequence length
        var (trainX, trainY) = CreateBinaryData(60, 20, separation: 5.0, seed: 42);
        var options = new MiniRocketOptions<double> { Seed = 42 };
        var classifier = new MiniRocketClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 20, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new MiniRocketClassifier<double>(options);
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "MiniRocketClassifier");
    }

    [Fact(Timeout = 120000)]
    public async Task MiniRocket_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(60, 20, separation: 5.0, seed: 42);
        var options = new MiniRocketOptions<double> { Seed = 42 };
        var classifier = new MiniRocketClassifier<double>(options);
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 20, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "MiniRocketClassifier DeepCopy");
    }

    #endregion

    #region SemiSupervised Classifiers — Graph-based with training data matrices

    [Fact(Timeout = 120000)]
    public async Task LabelPropagation_SerializeRoundTrip_PredictionsMatch()
    {
        // LabelPropagation stores training data + label distributions for kernel-based prediction
        var (trainX, trainY) = CreateBinaryData(40, 3, separation: 5.0, seed: 42);
        var classifier = new LabelPropagation<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new LabelPropagation<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "LabelPropagation");
    }

    [Fact(Timeout = 120000)]
    public async Task LabelPropagation_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(40, 3, separation: 5.0, seed: 42);
        var classifier = new LabelPropagation<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "LabelPropagation DeepCopy");
    }

    [Fact(Timeout = 120000)]
    public async Task LabelSpreading_SerializeRoundTrip_PredictionsMatch()
    {
        var (trainX, trainY) = CreateBinaryData(40, 3, separation: 5.0, seed: 42);
        var classifier = new LabelSpreading<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var bytes = classifier.Serialize();
        var restored = new LabelSpreading<double>();
        restored.Deserialize(bytes);
        var restoredPreds = restored.Predict(testX);

        AssertPredictionsMatch(original, restoredPreds, "LabelSpreading");
    }

    [Fact(Timeout = 120000)]
    public async Task LabelSpreading_DeepCopy_PreservesTrainedState()
    {
        var (trainX, trainY) = CreateBinaryData(40, 3, separation: 5.0, seed: 42);
        var classifier = new LabelSpreading<double>();
        classifier.Train(trainX, trainY);

        var testX = CreateRandomMatrix(10, 3, seed: 100);
        var original = classifier.Predict(testX);

        var copy = classifier.DeepCopy();
        var copyPreds = copy.Predict(testX);

        AssertPredictionsMatch(original, (Vector<double>)copyPreds, "LabelSpreading DeepCopy");
    }

    #endregion

    #region Helper Methods

    private static void ShuffleData(Matrix<double> x, Vector<double> y, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int n = x.Rows;
        for (int i = n - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            // Swap rows i and j in both x and y
            (y[i], y[j]) = (y[j], y[i]);
            for (int k = 0; k < x.Columns; k++)
            {
                (x[i, k], x[j, k]) = (x[j, k], x[i, k]);
            }
        }
    }

    private static (Matrix<double> x, Vector<double> y) CreateBinaryData(
        int totalSamples, int features, double separation, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int samplesPerClass = totalSamples / 2;
        var x = new Matrix<double>(totalSamples, features);
        var y = new Vector<double>(totalSamples);

        for (int i = 0; i < totalSamples; i++)
        {
            int classLabel = i < samplesPerClass ? 0 : 1;
            y[i] = classLabel;
            for (int j = 0; j < features; j++)
            {
                double noise = NextGaussian(random);
                x[i, j] = classLabel * separation + noise;
            }
        }
        return (x, y);
    }

    private static (Matrix<double> x, Vector<double> y) CreateImbalancedBinaryData(
        int totalSamples, int features, double majorityRatio, double separation, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int minoritySamples = (int)(totalSamples / (1 + majorityRatio));
        if (minoritySamples < 2) minoritySamples = 2;
        int majoritySamples = totalSamples - minoritySamples;
        int n = minoritySamples + majoritySamples;

        var x = new Matrix<double>(n, features);
        var y = new Vector<double>(n);

        // Minority class (label 1)
        for (int i = 0; i < minoritySamples; i++)
        {
            y[i] = 1;
            for (int j = 0; j < features; j++)
                x[i, j] = separation + NextGaussian(random);
        }

        // Majority class (label 0)
        for (int i = minoritySamples; i < n; i++)
        {
            y[i] = 0;
            for (int j = 0; j < features; j++)
                x[i, j] = NextGaussian(random);
        }

        return (x, y);
    }

    private static (Matrix<double> x, Vector<double> y) CreateNonNegativeBinaryData(
        int totalSamples, int features, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int samplesPerClass = totalSamples / 2;
        var x = new Matrix<double>(totalSamples, features);
        var y = new Vector<double>(totalSamples);

        for (int i = 0; i < totalSamples; i++)
        {
            int classLabel = i < samplesPerClass ? 0 : 1;
            y[i] = classLabel;
            for (int j = 0; j < features; j++)
            {
                // Class 0: low counts, Class 1: high counts
                x[i, j] = classLabel == 0
                    ? random.Next(0, 5)
                    : random.Next(5, 15);
            }
        }
        return (x, y);
    }

    private static (Matrix<double> x, Vector<double> y) CreateBinaryFeatureBinaryData(
        int totalSamples, int features, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int samplesPerClass = totalSamples / 2;
        var x = new Matrix<double>(totalSamples, features);
        var y = new Vector<double>(totalSamples);

        for (int i = 0; i < totalSamples; i++)
        {
            int classLabel = i < samplesPerClass ? 0 : 1;
            y[i] = classLabel;
            for (int j = 0; j < features; j++)
            {
                // Binary features correlated with class
                double prob = classLabel == 0 ? 0.2 + j * 0.05 : 0.7 + j * 0.05;
                x[i, j] = random.NextDouble() < Math.Min(prob, 0.95) ? 1.0 : 0.0;
            }
        }
        return (x, y);
    }

    private static Matrix<double> CreateRandomMatrix(int rows, int cols, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var matrix = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                matrix[i, j] = random.NextDouble() * 10 - 5;
        return matrix;
    }

    private static Matrix<double> CreateNonNegativeMatrix(int rows, int cols, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var matrix = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                matrix[i, j] = random.Next(0, 10);
        return matrix;
    }

    private static Matrix<double> CreateBinaryFeatureMatrix(int rows, int cols, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var matrix = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                matrix[i, j] = random.NextDouble() < 0.5 ? 1.0 : 0.0;
        return matrix;
    }

    private static (Matrix<double> x, Vector<double> y) CreateCategoricalBinaryData(
        int totalSamples, int features, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int samplesPerClass = totalSamples / 2;
        var x = new Matrix<double>(totalSamples, features);
        var y = new Vector<double>(totalSamples);

        for (int i = 0; i < totalSamples; i++)
        {
            int classLabel = i < samplesPerClass ? 0 : 1;
            y[i] = classLabel;
            for (int j = 0; j < features; j++)
            {
                // Class 0 leans toward category 0, class 1 toward category 2
                x[i, j] = classLabel == 0
                    ? (random.NextDouble() < 0.8 ? 0 : random.Next(0, 3))
                    : (random.NextDouble() < 0.8 ? 2 : random.Next(0, 3));
            }
        }
        return (x, y);
    }

    private static Matrix<double> CreateCategoricalMatrix(int rows, int cols, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var matrix = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                matrix[i, j] = random.Next(0, 3);
        return matrix;
    }

    private static (Matrix<double> x, Vector<double> y) CreateMultiClassData(
        int samplesPerClass, int features, int numClasses, double separation, int seed)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        int totalSamples = samplesPerClass * numClasses;
        var x = new Matrix<double>(totalSamples, features);
        var y = new Vector<double>(totalSamples);

        for (int c = 0; c < numClasses; c++)
        {
            for (int i = 0; i < samplesPerClass; i++)
            {
                int idx = c * samplesPerClass + i;
                y[idx] = c;
                for (int j = 0; j < features; j++)
                {
                    x[idx, j] = c * separation + NextGaussian(random);
                }
            }
        }
        return (x, y);
    }

    private static double NextGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static void AssertPredictionsMatch(Vector<double> original, Vector<double> restored, string modelName)
    {
        Assert.Equal(original.Length, restored.Length);
        for (int i = 0; i < original.Length; i++)
        {
            Assert.True(Math.Abs(original[i] - restored[i]) < 1e-10,
                $"{modelName}: Prediction mismatch at index {i}: original={original[i]}, restored={restored[i]}. " +
                $"This indicates the Serialize/Deserialize round-trip is losing trained model state.");
        }
    }

    private static double ComputeAccuracy(Vector<double> predictions, Vector<double> actual)
    {
        int correct = 0;
        for (int i = 0; i < predictions.Length; i++)
        {
            double rounded = Math.Round(predictions[i]);
            if (Math.Abs(rounded - actual[i]) < 0.5)
                correct++;
        }
        return (double)correct / predictions.Length;
    }

    #endregion
}
