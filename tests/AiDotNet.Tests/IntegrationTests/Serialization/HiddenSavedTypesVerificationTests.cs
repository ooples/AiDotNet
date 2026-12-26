using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Interfaces;
using AiDotNet.PhysicsInformed.ScientificML;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Serialization;

/// <summary>
/// End-to-end save/load/clone verification for the 11 hidden saved-types tracked in CrowdTrainer #538.
/// </summary>
public class HiddenSavedTypesVerificationTests
{
    private const int Rows = 40;
    private const int Features = 4;

    public static IEnumerable<object[]> AllElevenTypes()
    {
        yield return Case("AutoencoderDetector", () => new AutoencoderDetector<double>(encodingDim: 2, epochs: 5, batchSize: 16, randomSeed: 42));
        yield return Case("GANomalyDetector", () => new GANomalyDetector<double>(latentDim: 4, hiddenDim: 8, epochs: 3, randomSeed: 42));
        yield return Case("RandomSubspaceDetector", () => new RandomSubspaceDetector<double>(nEstimators: 5, maxFeatures: 2, randomSeed: 42));
        yield return Case("SCiForest", () => new SCiForest<double>(numTrees: 10, maxSamples: 32, randomSeed: 42));
        yield return Case("SymbolicPhysicsLearner", () => new SymbolicPhysicsLearner<double>());
        yield return Case("VAEDetector", () => new VAEDetector<double>(latentDim: 2, hiddenDim: 8, epochs: 3, randomSeed: 42));
        yield return Case("OCSVMDetector", () => new OCSVMDetector<double>(nu: 0.2, gamma: 0.5, randomSeed: 42));
        yield return Case("OneClassSVM", () => new OneClassSVM<double>(nu: 0.2, gamma: 0.5, randomSeed: 42));
        yield return Case("Denclue", () => new Denclue<double>());
        yield return Case("KaplanMeierEstimator", () => new KaplanMeierEstimator<double>());
        yield return Case("AgglomerativeClustering", () => new AgglomerativeClustering<double>());
    }

    private static object[] Case<TModel>(string name, Func<TModel> create) => new object[] { name, create };

    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Query) MakeData()
    {
        var rng = new Random(17);
        var x = new Matrix<double>(Rows, Features);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = i % 3 == 0 ? 0.0 : 1.0; // event indicator for survival models
            for (int j = 1; j < Features; j++)
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
            y[i] = 1.0 + 2.0 * Math.Abs(x[i, 1]) + Math.Abs(x[i, 2]);
        }

        var q = new Matrix<double>(8, Features);
        for (int i = 0; i < 8; i++)
        {
            q[i, 0] = i % 2 == 0 ? 1.0 : 0.0;
            for (int j = 1; j < Features; j++)
                q[i, j] = rng.NextDouble() * 3.0 - 1.5;
        }

        return (x, y, q);
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(AllElevenTypes))]
    public async Task SaveLoadAndClone_PreservePredictions(
        string name, Func<IFullModel<double, Matrix<double>, Vector<double>>> create)
    {
        await Task.Yield();
        var (x, y, q) = MakeData();

        var model = create();
        model.Train(x, y);

        var expectedPred = model.Predict(q).ToArray();
        double[]? expectedScores = model is AnomalyDetectorBase<double> det ? det.ScoreAnomalies(q).ToArray() : null;

        // 1. Save & Load into fresh instance
        var bytes = model.Serialize();
        Assert.NotNull(bytes);
        Assert.NotEmpty(bytes);

        var restored = create();
        restored.Deserialize(bytes);

        var actualPred = restored.Predict(q).ToArray();
        AssertSame(name + " (Save/Load Predict)", expectedPred, actualPred);

        if (expectedScores is not null && restored is AnomalyDetectorBase<double> restoredDet)
        {
            var actualScores = restoredDet.ScoreAnomalies(q).ToArray();
            AssertSame(name + " (Save/Load ScoreAnomalies)", expectedScores, actualScores);
        }

        // 2. DeepCopy / Clone
        var copy = model.DeepCopy();
        var copyPred = copy.Predict(q).ToArray();
        AssertSame(name + " (DeepCopy Predict)", expectedPred, copyPred);

        if (expectedScores is not null && copy is AnomalyDetectorBase<double> copyDet)
        {
            var copyScores = copyDet.ScoreAnomalies(q).ToArray();
            AssertSame(name + " (DeepCopy ScoreAnomalies)", expectedScores, copyScores);
        }
    }

    private static void AssertSame(string label, double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double diff = Math.Abs(expected[i] - actual[i]);
            double tol = 1e-9 + 1e-9 * Math.Abs(expected[i]);
            Assert.True(
                diff <= tol || (double.IsNaN(expected[i]) && double.IsNaN(actual[i])),
                $"{label} diverged at index {i}: expected={expected[i]}, actual={actual[i]}, diff={diff}");
        }
    }
}
