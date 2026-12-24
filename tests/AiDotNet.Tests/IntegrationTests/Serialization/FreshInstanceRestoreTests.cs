using AiDotNet.Models.Options;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Clustering.Density;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.PhysicsInformed.ScientificML;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Serialization;

/// <summary>
/// Train, save, then load into a freshly constructed instance built the same way: the loaded model must predict
/// exactly what the trained one does. This is how an application reloads a saved model, and each model here failed
/// it in the CrowdTrainer catalog run - by refusing to load, by reporting itself unfitted after loading, or by
/// predicting something else.
/// </summary>
public class FreshInstanceRestoreTests
{
    private const int Rows = 40;
    private const int Features = 4;

    public static IEnumerable<object[]> VectorModels()
    {
        yield return Case("AnomalyTransformerDetector",
            () => new AnomalyTransformerDetector<double>(modelDim: 8, numHeads: 2, seqLength: 8, epochs: 1));
        yield return Case("GMMDetector", () => new GMMDetector<double>(nComponents: 2, maxIterations: 20));
        yield return Case("SymbolicPhysicsLearner", () => new SymbolicPhysicsLearner<double>());
        yield return Case("ExtendedIsolationForest", () => new ExtendedIsolationForest<double>(numTrees: 10, maxSamples: 32));
        yield return Case("SCiForest", () => new SCiForest<double>(numTrees: 10, maxSamples: 32));
        yield return Case("Denclue", () => new Denclue<double>());
        yield return Case("CoxProportionalHazards", () => new CoxProportionalHazards<double>(
            new CoxProportionalHazardsOptions { MaxIterations = 100 }));
        yield return Case("KaplanMeierEstimator", () => new KaplanMeierEstimator<double>());
    }

    public static IEnumerable<object[]> MultiLabelModels()
    {
        yield return Case("LabelPowerset", () => new LabelPowerset<double>());
        yield return Case("RAkELClassifier", () => new RAkELClassifier<double>(labelsetSize: 2, seed: 7));
        yield return Case("BinaryRelevance", () => new BinaryRelevance<double>());
    }

    public static IEnumerable<object[]> TensorModels()
    {
        // GOGGLE takes a [rows, features] batch. TabTransformer-Gen reconstructs one row per forward and reads a
        // [rows, features] input as a single row of rows * features columns, so it gets one [features] row.
        yield return new object[] { "GOGGLEGenerator", (Func<IFullModel<double, Tensor<double>, Tensor<double>>>)(() => new GOGGLEGenerator<double>()), false };
        yield return new object[] { "TabTransformerGenGenerator", (Func<IFullModel<double, Tensor<double>, Tensor<double>>>)(() => new TabTransformerGenGenerator<double>()), true };
    }

    private static object[] Case<TModel>(string name, Func<TModel> create) => new object[] { name, create };

    private static Matrix<double> Features_(int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(Rows, Features);
        for (int i = 0; i < Rows; i++)
            for (int j = 0; j < Features; j++)
                x[i, j] = rng.NextDouble();
        return x;
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(VectorModels))]
    public async Task MatrixToVectorModel_PredictsTheSameAfterLoadingIntoAFreshInstance(
        string name, Func<IFullModel<double, Matrix<double>, Vector<double>>> create)
    {
        await Task.Yield();
        var x = Features_(1);
        // Column 0 is the event indicator the survival models require (every third subject censored); the others
        // ignore that it is binary. Positive, varied targets: survival times for the survival models, a smooth
        // function for the symbolic learner; detectors and clustering ignore them.
        for (int i = 0; i < Rows; i++) x[i, 0] = i % 3 == 0 ? 0 : 1;
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++) y[i] = 1.0 + 2.0 * x[i, 1] + x[i, 2];

        var model = create();
        model.Train(x, y);
        var expected = model.Predict(x);

        var restored = create();
        restored.Deserialize(model.Serialize());
        var actual = restored.Predict(x);

        AssertSame(name, expected.ToArray(), actual.ToArray());
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(MultiLabelModels))]
    public async Task MultiLabelModel_PredictsTheSameAfterLoadingIntoAFreshInstance(
        string name, Func<IFullModel<double, Matrix<double>, Matrix<double>>> create)
    {
        await Task.Yield();
        var x = Features_(2);
        var y = new Matrix<double>(Rows, 3);
        for (int i = 0; i < Rows; i++)
        {
            y[i, 0] = x[i, 0] > 0.5 ? 1 : 0;
            y[i, 1] = x[i, 1] > 0.5 ? 1 : 0;
            y[i, 2] = x[i, 0] + x[i, 2] > 1.0 ? 1 : 0;
        }

        var model = create();
        model.Train(x, y);
        var expected = model.Predict(x);

        var restored = create();
        restored.Deserialize(model.Serialize());
        var actual = restored.Predict(x);

        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        AssertSame(name, Flatten(expected), Flatten(actual));
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(TensorModels))]
    public async Task TensorModel_PredictsTheSameAfterLoadingIntoAFreshInstance(
        string name, Func<IFullModel<double, Tensor<double>, Tensor<double>>> create, bool singleRow)
    {
        await Task.Yield();
        var x = Features_(3);
        Tensor<double> data;
        if (singleRow)
        {
            data = new Tensor<double>(new[] { Features });
            for (int j = 0; j < Features; j++) data[j] = x[0, j];
        }
        else
        {
            data = new Tensor<double>(new[] { Rows, Features });
            for (int i = 0; i < Rows; i++)
                for (int j = 0; j < Features; j++)
                    data[i, j] = x[i, j];
        }

        var model = create();
        model.Train(data, data);
        var expected = model.Predict(data);

        var restored = create();
        restored.Deserialize(model.Serialize());
        var actual = restored.Predict(data);

        Assert.Equal(expected.Shape, actual.Shape);
        AssertSame(name, expected.ToArray(), actual.ToArray());
    }

    private static double[] Flatten(Matrix<double> m)
    {
        var values = new double[m.Rows * m.Columns];
        for (int i = 0; i < m.Rows; i++)
            for (int j = 0; j < m.Columns; j++)
                values[i * m.Columns + j] = m[i, j];
        return values;
    }

    private static void AssertSame(string name, double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(expected[i].Equals(actual[i]),
                $"{name}: prediction {i} changed after loading into a fresh instance: {expected[i]} -> {actual[i]}");
        }
    }
}
