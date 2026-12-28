using System;
using System.IO;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Tabular;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Tabular;

/// <summary>
/// Verifies Serialize, Deserialize, Clone, data privacy (opt-in context serialization),
/// options preservation, constructor identity validation, and class label order preservation
/// for TabPFNClassifier and TabPFNRegression.
/// </summary>
public class TabPFNSerializationParityTests
{
    private const double Tolerance = 1e-12;

    private static TabPFNOptions<double> CreateCustomOptions(int? seed = 42) => new TabPFNOptions<double>
    {
        Seed = seed,
        NumFeatures = 3,
        ConfidenceLevel = 0.90,
        TimeHorizon = 5,
        LearningRate = 3e-4,
        EmbeddingDimension = 8,
        NumLayers = 2,
        NumHeads = 2,
        FeedForwardMultiplier = 2,
        DropoutRate = 0.0,
        MaxContextSamples = 64,
        MaxClasses = 6,
        UsePositionalEncoding = true,
        UsePreNorm = true,
        InitScale = 0.05,
        OutputHeadDimensions = new[] { 6 },
        UseEnsemble = true,
        CategoricalCardinalities = null
    };

    private static Tensor<double> CreateContextFeatures() =>
        new Tensor<double>(
            new[] { 4, 3 },
            new Vector<double>(new[]
            {
                0.1, 0.2, 0.3,
                0.9, 0.8, 0.7,
                0.2, 0.9, 0.1,
                0.8, 0.1, 0.9
            }));

    private static Tensor<double> CreateQueryFeatures() =>
        new Tensor<double>(
            new[] { 3, 3 },
            new Vector<double>(new[]
            {
                0.15, 0.25, 0.35,
                0.85, 0.75, 0.65,
                0.50, 0.50, 0.50
            }));

    [Fact]
    public void Classifier_TrainAndSetContext_SerializeIncludeContext_RoundTripParity()
    {
        var options = CreateCustomOptions(seed: 101);
        var model = new TabPFNClassifier<double>(3, 3, options);
        var contextX = CreateContextFeatures();
        var contextY = new Vector<int>(new[] { 0, 1, 2, 1 });
        var queryX = CreateQueryFeatures();

        model.SetContext(contextX, contextY);
        model.TrainStep(queryX, new Vector<int>(new[] { 0, 2, 1 }), 0.02);

        var expectedProbs = model.PredictProbabilities(queryX).ToArray();
        var expectedPreds = model.Predict(queryX).ToArray();

        byte[] payload = model.Serialize(includeContext: true);

        var restored = new TabPFNClassifier<double>(3, 3, CreateCustomOptions(seed: 999));
        restored.Deserialize(payload);

        Assert.True(restored.HasContext);
        var actualProbs = restored.PredictProbabilities(queryX).ToArray();
        var actualPreds = restored.Predict(queryX).ToArray();

        Assert.Equal(expectedProbs.Length, actualProbs.Length);
        for (int i = 0; i < expectedProbs.Length; i++)
        {
            Assert.True(
                Math.Abs(expectedProbs[i] - actualProbs[i]) <= Tolerance,
                $"Probability mismatch at index {i}: expected {expectedProbs[i]}, got {actualProbs[i]}");
        }

        Assert.Equal(expectedPreds, actualPreds);
    }

    [Fact]
    public void Regression_TrainAndSetContext_SerializeIncludeContext_RoundTripParity()
    {
        var options = CreateCustomOptions(seed: 202);
        var model = new TabPFNRegression<double>(3, 2, options);
        var contextX = CreateContextFeatures();
        var contextY = new Tensor<double>(
            new[] { 4, 2 },
            new Vector<double>(new[] { 0.1, 1.1, 0.2, 1.2, 0.3, 1.3, 0.4, 1.4 }));
        var queryX = CreateQueryFeatures();
        var targets = new Tensor<double>(
            new[] { 3, 2 },
            new Vector<double>(new[] { 0.5, 1.5, 0.6, 1.6, 0.7, 1.7 }));

        model.SetContext(contextX, contextY);
        model.TrainStep(queryX, targets, 0.02);

        var expectedPreds = model.Predict(queryX).ToArray();

        byte[] payload = model.Serialize(includeContext: true);

        var restored = new TabPFNRegression<double>(3, 2, CreateCustomOptions(seed: 888));
        restored.Deserialize(payload);

        Assert.True(restored.HasContext);
        var actualPreds = restored.Predict(queryX).ToArray();

        Assert.Equal(expectedPreds.Length, actualPreds.Length);
        for (int i = 0; i < expectedPreds.Length; i++)
        {
            Assert.True(
                Math.Abs(expectedPreds[i] - actualPreds[i]) <= Tolerance,
                $"Prediction mismatch at index {i}: expected {expectedPreds[i]}, got {actualPreds[i]}");
        }
    }

    [Fact]
    public void DefaultSerialize_OmitsRawContextForPrivacy_AndMatchesWhenContextReapplied()
    {
        var options = CreateCustomOptions(seed: 303);
        var model = new TabPFNClassifier<double>(3, 3, options);
        var contextX = CreateContextFeatures();
        var contextY = new Vector<int>(new[] { 2, 0, 1, 2 });
        var queryX = CreateQueryFeatures();

        model.SetContext(contextX, contextY);
        var expectedProbs = model.PredictProbabilities(queryX).ToArray();

        // Default Serialize() must NOT serialize raw training context rows
        byte[] privatePayload = model.Serialize();
        byte[] withContextPayload = model.Serialize(includeContext: true);
        Assert.True(privatePayload.Length < withContextPayload.Length);

        var restored = new TabPFNClassifier<double>(3, 3, CreateCustomOptions(seed: 777));
        restored.Deserialize(privatePayload);

        Assert.False(restored.HasContext);

        // Once the caller supplies context again, predictions match within 1e-12
        restored.SetContext(contextX, contextY);
        var actualProbs = restored.PredictProbabilities(queryX).ToArray();
        for (int i = 0; i < expectedProbs.Length; i++)
        {
            Assert.True(Math.Abs(expectedProbs[i] - actualProbs[i]) <= Tolerance);
        }
    }

    [Fact]
    public void Clone_ClassifierAndRegression_PreserveParityAndAreIndependent()
    {
        var classifier = new TabPFNClassifier<double>(3, 3, CreateCustomOptions(seed: 404));
        var contextX = CreateContextFeatures();
        var contextY = new Vector<int>(new[] { 1, 2, 0, 1 });
        var queryX = CreateQueryFeatures();
        classifier.SetContext(contextX, contextY);

        var classifierClone = classifier.Clone(includeContext: true);
        Assert.True(classifierClone.HasContext);

        var origProbs = classifier.PredictProbabilities(queryX).ToArray();
        var cloneProbs = classifierClone.PredictProbabilities(queryX).ToArray();
        for (int i = 0; i < origProbs.Length; i++)
        {
            Assert.True(Math.Abs(origProbs[i] - cloneProbs[i]) <= Tolerance);
        }

        // Mutating the clone does not affect the original
        classifierClone.TrainStep(queryX, new Vector<int>(new[] { 0, 1, 2 }), 0.1);
        classifierClone.ClearContext();
        Assert.True(classifier.HasContext);
        var origProbsAfter = classifier.PredictProbabilities(queryX).ToArray();
        Assert.Equal(origProbs, origProbsAfter);

        // Regression clone parity
        var regressor = new TabPFNRegression<double>(3, 1, CreateCustomOptions(seed: 505));
        var regContextY = new Tensor<double>(new[] { 4, 1 }, new Vector<double>(new[] { 0.2, 0.4, 0.6, 0.8 }));
        regressor.SetContext(contextX, regContextY);

        var regressorClone = regressor.Clone(includeContext: true);
        var origReg = regressor.Predict(queryX).ToArray();
        var cloneReg = regressorClone.Predict(queryX).ToArray();
        for (int i = 0; i < origReg.Length; i++)
        {
            Assert.True(Math.Abs(origReg[i] - cloneReg[i]) <= Tolerance);
        }
    }

    [Fact]
    public void OptionsAndSettings_ArePreservedAcrossSerializeAndClone()
    {
        var options = CreateCustomOptions(seed: 606);
        var model = new TabPFNClassifier<double>(3, 3, options);

        // Mutating caller's options object after construction must not mutate the model
        options.LearningRate = 0.999;
        options.MaxContextSamples = 9999;

        var modelOpts = model.GetOptions();
        Assert.Equal(3e-4, modelOpts.LearningRate);
        Assert.Equal(64, modelOpts.MaxContextSamples);

        byte[] payload = model.Serialize();
        var targetOpts = CreateCustomOptions(seed: 1);
        targetOpts.LearningRate = 1e-2;
        targetOpts.ConfidenceLevel = 0.5;
        targetOpts.TimeHorizon = 1;
        targetOpts.MaxContextSamples = 16;
        targetOpts.UseEnsemble = false;

        var restored = new TabPFNClassifier<double>(3, 3, targetOpts);
        restored.Deserialize(payload);

        var restoredOpts = restored.GetOptions();
        Assert.Equal(606, restoredOpts.Seed);
        Assert.Equal(3, restoredOpts.NumFeatures);
        Assert.Equal(0.90, restoredOpts.ConfidenceLevel);
        Assert.Equal(5, restoredOpts.TimeHorizon);
        Assert.Equal(3e-4, restoredOpts.LearningRate);
        Assert.Equal(8, restoredOpts.EmbeddingDimension);
        Assert.Equal(2, restoredOpts.NumLayers);
        Assert.Equal(2, restoredOpts.NumHeads);
        Assert.Equal(2, restoredOpts.FeedForwardMultiplier);
        Assert.Equal(64, restoredOpts.MaxContextSamples);
        Assert.Equal(6, restoredOpts.MaxClasses);
        Assert.True(restoredOpts.UsePositionalEncoding);
        Assert.True(restoredOpts.UsePreNorm);
        Assert.Equal(0.05, restoredOpts.InitScale);
        Assert.Equal(new[] { 6 }, restoredOpts.OutputHeadDimensions);
        Assert.True(restoredOpts.UseEnsemble);
    }

    [Fact]
    public void Deserialize_RejectsMismatchedModelKindAndConstructorIdentity()
    {
        var classifier = new TabPFNClassifier<double>(3, 3, CreateCustomOptions(seed: 707));
        byte[] classifierBytes = classifier.Serialize();

        // Classifier payload into Regression target
        var regressor = new TabPFNRegression<double>(3, 3, CreateCustomOptions(seed: 707));
        Assert.Throws<InvalidOperationException>(() => regressor.Deserialize(classifierBytes));

        // Wrong class count
        var wrongClasses = new TabPFNClassifier<double>(3, 4, CreateCustomOptions(seed: 707));
        Assert.Throws<InvalidOperationException>(() => wrongClasses.Deserialize(classifierBytes));

        // Wrong feature count
        var wrongFeatures = new TabPFNClassifier<double>(4, 3, CreateCustomOptions(seed: 707));
        Assert.Throws<InvalidOperationException>(() => wrongFeatures.Deserialize(classifierBytes));

        // Corrupt header
        Assert.Throws<InvalidDataException>(() => classifier.Deserialize(new byte[] { 0, 1, 2, 3 }));
    }

    [Fact]
    public void Classifier_ClassLabelOrder_IsPreservedAcrossSerializeAndClone()
    {
        var model = new TabPFNClassifier<double>(3, 3, CreateCustomOptions(seed: 808));
        var contextX = CreateContextFeatures();
        var queryX = CreateQueryFeatures();

        // Set context with distinct class order [2, 0, 1, 2]
        var labelsA = new Vector<int>(new[] { 2, 0, 1, 2 });
        var labelsB = new Vector<int>(new[] { 0, 1, 2, 0 });

        model.SetContext(contextX, labelsA);
        var probsA = model.PredictProbabilities(queryX).ToArray();

        byte[] payload = model.Serialize(includeContext: true);
        var restored = new TabPFNClassifier<double>(3, 3, CreateCustomOptions(seed: 123));
        restored.Deserialize(payload);

        var restoredProbsA = restored.PredictProbabilities(queryX).ToArray();
        for (int i = 0; i < probsA.Length; i++)
        {
            Assert.True(Math.Abs(probsA[i] - restoredProbsA[i]) <= Tolerance);
        }

        // Changing class label order changes probabilities identically on both original and restored
        model.SetContext(contextX, labelsB);
        restored.SetContext(contextX, labelsB);
        var probsB = model.PredictProbabilities(queryX).ToArray();
        var restoredProbsB = restored.PredictProbabilities(queryX).ToArray();

        Assert.False(probsA.SequenceEqual(probsB));
        for (int i = 0; i < probsB.Length; i++)
        {
            Assert.True(Math.Abs(probsB[i] - restoredProbsB[i]) <= Tolerance);
        }
    }
}
