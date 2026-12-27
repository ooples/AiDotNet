using System;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Verifies exact Serialize/Deserialize and Clone prediction parity across all 16 standalone
/// tabular classifier and regressor models (8 families).
/// </summary>
public class TabularSerializationParityTests
{
    private const int BatchSize = 6;
    private const int NumFeatures = 4;
    private const int NumClasses = 3;
    private const double Tolerance = 1e-12;

    private static Tensor<double> CreateInput(int rows = BatchSize, int cols = NumFeatures, int seed = 101)
    {
        var rng = new Random(seed);
        var data = new double[rows * cols];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (rng.NextDouble() * 2.0) - 1.0;
        }

        return new Tensor<double>(data, [rows, cols]);
    }

    private static Matrix<int> CreateCategoricalInput(int rows = BatchSize, int[]? cardinalities = null, int seed = 202)
    {
        cardinalities ??= [4, 3];
        var rng = new Random(seed);
        var mat = new Matrix<int>(rows, cardinalities.Length);
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cardinalities.Length; c++)
            {
                mat[r, c] = rng.Next(0, cardinalities[c]);
            }
        }

        return mat;
    }

    private static void AssertTensorParity(Tensor<double> expected, Tensor<double> actual, string label)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= Tolerance,
                $"{label} mismatch at index {i}: expected={expected[i]}, actual={actual[i]}");
        }
    }

    [Fact]
    public void MambularClassifier_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new MambularClassifier<double>(NumFeatures, NumClasses, new MambularOptions<double> { Seed = 11, EmbeddingDimension = 8, NumLayers = 1, StateDimension = 4, DropoutRate = 0.0 });
        var expected = model.PredictProbabilities(x);

        var reloaded = new MambularClassifier<double>(NumFeatures, NumClasses, new MambularOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, StateDimension = 4, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(MambularClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(MambularClassifier<double>) + ".Clone");
    }

    [Fact]
    public void MambularRegression_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new MambularRegression<double>(NumFeatures, 2, new MambularOptions<double> { Seed = 12, EmbeddingDimension = 8, NumLayers = 1, StateDimension = 4, DropoutRate = 0.0 });
        var expected = model.Predict(x);

        var reloaded = new MambularRegression<double>(NumFeatures, 2, new MambularOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, StateDimension = 4, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(MambularRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(MambularRegression<double>) + ".Clone");
    }

    [Fact]
    public void NODEClassifier_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new NODEClassifier<double>(NumFeatures, NumClasses, new NODEOptions<double> { Seed = 13, NumTrees = 4, TreeDepth = 2 });
        var expected = model.PredictProbabilities(x);

        var reloaded = new NODEClassifier<double>(NumFeatures, NumClasses, new NODEOptions<double> { Seed = 99, NumTrees = 4, TreeDepth = 2 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(NODEClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(NODEClassifier<double>) + ".Clone");
    }

    [Fact]
    public void NODERegression_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new NODERegression<double>(NumFeatures, 2, new NODEOptions<double> { Seed = 14, NumTrees = 4, TreeDepth = 2 });
        var expected = model.Predict(x);

        var reloaded = new NODERegression<double>(NumFeatures, 2, new NODEOptions<double> { Seed = 99, NumTrees = 4, TreeDepth = 2 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(NODERegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(NODERegression<double>) + ".Clone");
    }

    [Fact]
    public void SAINTClassifier_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new SAINTClassifier<double>(NumFeatures, NumClasses, new SAINTOptions<double> { Seed = 15, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        var expected = model.PredictProbabilities(x);

        var reloaded = new SAINTClassifier<double>(NumFeatures, NumClasses, new SAINTOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(SAINTClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(SAINTClassifier<double>) + ".Clone");
    }

    [Fact]
    public void SAINTRegression_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new SAINTRegression<double>(NumFeatures, 2, new SAINTOptions<double> { Seed = 16, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        var expected = model.Predict(x);

        var reloaded = new SAINTRegression<double>(NumFeatures, 2, new SAINTOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(SAINTRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(SAINTRegression<double>) + ".Clone");
    }

    [Fact]
    public void TabDPTClassifier_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new TabDPTClassifier<double>(NumFeatures, NumClasses, new TabDPTOptions<double> { Seed = 17, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        var expected = model.PredictProbabilities(x);

        var reloaded = new TabDPTClassifier<double>(NumFeatures, NumClasses, new TabDPTOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(TabDPTClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(TabDPTClassifier<double>) + ".Clone");
    }

    [Fact]
    public void TabDPTRegression_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new TabDPTRegression<double>(NumFeatures, 2, new TabDPTOptions<double> { Seed = 18, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        var expected = model.Predict(x);

        var reloaded = new TabDPTRegression<double>(NumFeatures, 2, new TabDPTOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(TabDPTRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(TabDPTRegression<double>) + ".Clone");
    }

    [Fact]
    public void TabMClassifier_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new TabMClassifier<double>(NumFeatures, NumClasses, new TabMOptions<double> { Seed = 19, NumEnsembleMembers = 4, HiddenDimensions = [8, 8], DropoutRate = 0.0 });
        var expected = model.PredictProbabilities(x);

        var reloaded = new TabMClassifier<double>(NumFeatures, NumClasses, new TabMOptions<double> { Seed = 99, NumEnsembleMembers = 4, HiddenDimensions = [8, 8], DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(TabMClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(TabMClassifier<double>) + ".Clone");
    }

    [Fact]
    public void TabMRegression_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var model = new TabMRegression<double>(NumFeatures, 2, new TabMOptions<double> { Seed = 20, NumEnsembleMembers = 4, HiddenDimensions = [8, 8], DropoutRate = 0.0 });
        var expected = model.Predict(x);

        var reloaded = new TabMRegression<double>(NumFeatures, 2, new TabMOptions<double> { Seed = 99, NumEnsembleMembers = 4, HiddenDimensions = [8, 8], DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(TabMRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(TabMRegression<double>) + ".Clone");
    }

    [Fact]
    public void TabPFNClassifier_WithContext_SerializeDeserializeAndClone_ExactParity()
    {
        var ctxX = CreateInput(rows: 8, seed: 301);
        var ctxY = new Vector<int>(new[] { 0, 1, 2, 0, 1, 2, 0, 1 });
        var x = CreateInput(rows: 4, seed: 302);

        var model = new TabPFNClassifier<double>(NumFeatures, NumClasses, new TabPFNOptions<double> { Seed = 21, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        model.SetContext(ctxX, ctxY);
        var expected = model.PredictProbabilities(x);

        var reloaded = new TabPFNClassifier<double>(NumFeatures, NumClasses, new TabPFNOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(TabPFNClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(TabPFNClassifier<double>) + ".Clone");
    }

    [Fact]
    public void TabPFNRegression_WithContext_SerializeDeserializeAndClone_ExactParity()
    {
        var ctxX = CreateInput(rows: 8, seed: 303);
        var ctxY = CreateInput(rows: 8, cols: 2, seed: 304);
        var x = CreateInput(rows: 4, seed: 305);

        var model = new TabPFNRegression<double>(NumFeatures, 2, new TabPFNOptions<double> { Seed = 22, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        model.SetContext(ctxX, ctxY);
        var expected = model.Predict(x);

        var reloaded = new TabPFNRegression<double>(NumFeatures, 2, new TabPFNOptions<double> { Seed = 99, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(TabPFNRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(TabPFNRegression<double>) + ".Clone");
    }

    [Fact]
    public void TabRClassifier_WithIndexAndBatchNorm_SerializeDeserializeAndClone_ExactParity()
    {
        var trainX = CreateInput(rows: 10, seed: 401);
        var trainY = new[] { 0, 1, 2, 0, 1, 2, 0, 1, 2, 0 };
        var x = CreateInput(rows: 4, seed: 402);

        var opts = new TabROptions<double>
        {
            Seed = 23,
            EmbeddingDimension = 8,
            NumNeighbors = 4,
            DropoutRate = 0.0,
            Normalization = TabRNormalization.BatchNorm,
        };
        var model = new TabRClassifier<double>(NumFeatures, NumClasses, opts);
        model.BuildIndex(trainX, trainY);
        model.TrainStep(trainX, new Vector<int>(trainY), 0.01);
        model.BuildIndex(trainX, trainY);
        var expected = model.PredictProbabilities(x);

        var reloaded = new TabRClassifier<double>(NumFeatures, NumClasses, new TabROptions<double>
        {
            Seed = 99,
            EmbeddingDimension = 8,
            NumNeighbors = 4,
            DropoutRate = 0.0,
            Normalization = TabRNormalization.BatchNorm,
        });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x), nameof(TabRClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x), nameof(TabRClassifier<double>) + ".Clone");
    }

    [Fact]
    public void TabRRegression_WithIndexAndBatchNorm_SerializeDeserializeAndClone_ExactParity()
    {
        var trainX = CreateInput(rows: 10, seed: 403);
        var trainY = CreateInput(rows: 10, cols: 1, seed: 404);
        var x = CreateInput(rows: 4, seed: 405);

        var opts = new TabROptions<double>
        {
            Seed = 24,
            EmbeddingDimension = 8,
            NumNeighbors = 4,
            DropoutRate = 0.0,
            Normalization = TabRNormalization.BatchNorm,
        };
        var model = new TabRRegression<double>(NumFeatures, 1, opts);
        model.BuildIndex(trainX, trainY);
        model.TrainStep(trainX, trainY, 0.01);
        model.BuildIndex(trainX, trainY);
        var expected = model.Predict(x);

        var reloaded = new TabRRegression<double>(NumFeatures, 1, new TabROptions<double>
        {
            Seed = 99,
            EmbeddingDimension = 8,
            NumNeighbors = 4,
            DropoutRate = 0.0,
            Normalization = TabRNormalization.BatchNorm,
        });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x), nameof(TabRRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x), nameof(TabRRegression<double>) + ".Clone");
    }

    [Fact]
    public void TabTransformerClassifier_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var cat = CreateCategoricalInput();
        var opts = new TabTransformerOptions<double> { Seed = 25, CategoricalCardinalities = [4, 3], EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 };
        var model = new TabTransformerClassifier<double>(NumFeatures, NumClasses, opts);
        var expected = model.PredictProbabilities(x, cat);

        var reloaded = new TabTransformerClassifier<double>(NumFeatures, NumClasses, new TabTransformerOptions<double> { Seed = 99, CategoricalCardinalities = [4, 3], EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.PredictProbabilities(x, cat), nameof(TabTransformerClassifier<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.PredictProbabilities(x, cat), nameof(TabTransformerClassifier<double>) + ".Clone");
    }

    [Fact]
    public void TabTransformerRegression_SerializeDeserializeAndClone_ExactParity()
    {
        var x = CreateInput();
        var cat = CreateCategoricalInput();
        var opts = new TabTransformerOptions<double> { Seed = 26, CategoricalCardinalities = [4, 3], EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 };
        var model = new TabTransformerRegression<double>(NumFeatures, 2, opts);
        var expected = model.Predict(x, cat);

        var reloaded = new TabTransformerRegression<double>(NumFeatures, 2, new TabTransformerOptions<double> { Seed = 99, CategoricalCardinalities = [4, 3], EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0.0 });
        reloaded.Deserialize(model.Serialize());
        AssertTensorParity(expected, reloaded.Predict(x, cat), nameof(TabTransformerRegression<double>) + ".Deserialize");

        var cloned = model.Clone();
        AssertTensorParity(expected, cloned.Predict(x, cat), nameof(TabTransformerRegression<double>) + ".Clone");
    }
}
