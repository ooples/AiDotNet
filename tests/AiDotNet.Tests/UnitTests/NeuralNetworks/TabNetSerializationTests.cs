using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Tabular;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Verifies that <see cref="TabNetClassifier{T}"/> and <see cref="TabNetRegression{T}"/> preserve
/// all trained weights, lazy layer layouts, and Ghost Batch Normalization running statistics across
/// <c>Serialize</c>/<c>Deserialize</c> and <c>Clone</c>.
/// </summary>
public class TabNetSerializationTests
{
    private static TabNetOptions<double> CreateOptions(int seed = 42) => new()
    {
        NumDecisionSteps = 3,
        FeatureDimension = 8,
        OutputDimension = 8,
        NumSharedLayers = 2,
        NumStepSpecificLayers = 2,
        VirtualBatchSize = 4,
        BatchNormalizationMomentum = 0.1,
        Seed = seed
    };

    private static (Tensor<double> X, Tensor<double> YClass, Tensor<double> YReg) CreateDataset(int rows, int features, int classes)
    {
        var xData = new double[rows * features];
        var yClass = new double[rows];
        var yReg = new double[rows];
        var rng = new Random(1234);

        for (int r = 0; r < rows; r++)
        {
            int cls = r % classes;
            yClass[r] = cls;
            double sum = 0.0;
            for (int f = 0; f < features; f++)
            {
                double val = (cls - 1.0) * 1.5 + (rng.NextDouble() - 0.5) * 0.4 + 0.1 * f;
                xData[r * features + f] = val;
                sum += val * (f + 1);
            }
            yReg[r] = sum / features;
        }

        return (
            new Tensor<double>(new[] { rows, features }, new Vector<double>(xData)),
            new Tensor<double>(new[] { rows, 1 }, new Vector<double>(yClass)),
            new Tensor<double>(new[] { rows, 1 }, new Vector<double>(yReg)));
    }

    [Fact]
    public void Classifier_SerializeDeserialize_And_Clone_Preserve_Exact_Predictions()
    {
        const int features = 6;
        const int numClasses = 3;
        var (xTrain, yTrain, _) = CreateDataset(16, features, numClasses);
        var (xTest, _, _) = CreateDataset(8, features, numClasses);

        var options = CreateOptions(seed: 17);
        var model = new TabNetClassifier<double>(features, numClasses, options);

        // Run several training steps so both weights and GhostBatchNormalization running stats move.
        for (int step = 0; step < 6; step++)
        {
            model.TrainStep(xTrain, yTrain, 0.05);
        }

        var expectedProbs = model.PredictProbabilities(xTest).ToArray();
        var expectedPreds = model.Predict(xTest);

        // Reload into a brand-new instance (never forwarded) with a different seed.
        var reloaded = new TabNetClassifier<double>(features, numClasses, CreateOptions(seed: 999));
        reloaded.Deserialize(model.Serialize());

        var reloadedProbs = reloaded.PredictProbabilities(xTest).ToArray();
        var reloadedPreds = reloaded.Predict(xTest);

        Assert.Equal(expectedPreds, reloadedPreds);
        Assert.Equal(expectedProbs.Length, reloadedProbs.Length);
        for (int i = 0; i < expectedProbs.Length; i++)
        {
            Assert.Equal(expectedProbs[i], reloadedProbs[i], 12);
        }

        // Verify Clone() also produces identical predictions and probabilities.
        var cloned = model.Clone();
        var clonedProbs = cloned.PredictProbabilities(xTest).ToArray();
        var clonedPreds = cloned.Predict(xTest);

        Assert.Equal(expectedPreds, clonedPreds);
        for (int i = 0; i < expectedProbs.Length; i++)
        {
            Assert.Equal(expectedProbs[i], clonedProbs[i], 12);
        }
    }

    [Fact]
    public void Regression_SerializeDeserialize_And_Clone_Preserve_Exact_Predictions()
    {
        const int features = 6;
        var (xTrain, _, yTrain) = CreateDataset(16, features, 3);
        var (xTest, _, _) = CreateDataset(8, features, 3);

        var options = CreateOptions(seed: 23);
        var model = new TabNetRegression<double>(features, 1, options);

        for (int step = 0; step < 6; step++)
        {
            model.TrainStep(xTrain, yTrain, 0.02);
        }

        var expectedPreds = model.Predict(xTest).ToArray();

        // Reload into a brand-new instance (never forwarded) with a different seed.
        var reloaded = new TabNetRegression<double>(features, 1, CreateOptions(seed: 888));
        reloaded.Deserialize(model.Serialize());

        var reloadedPreds = reloaded.Predict(xTest).ToArray();
        Assert.Equal(expectedPreds.Length, reloadedPreds.Length);
        for (int i = 0; i < expectedPreds.Length; i++)
        {
            Assert.Equal(expectedPreds[i], reloadedPreds[i], 12);
        }

        // Verify Clone() also produces identical predictions.
        var cloned = model.Clone();
        var clonedPreds = cloned.Predict(xTest).ToArray();
        for (int i = 0; i < expectedPreds.Length; i++)
        {
            Assert.Equal(expectedPreds[i], clonedPreds[i], 12);
        }
    }
}
