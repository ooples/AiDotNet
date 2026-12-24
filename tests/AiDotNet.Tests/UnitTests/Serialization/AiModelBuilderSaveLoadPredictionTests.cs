using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>
/// A model saved and loaded again gives the same answers, whichever way it was saved: through the builder
/// (<c>AiModelBuilder.SaveModel</c>/<c>LoadModel</c>), the result (<c>AiModelResult.SaveModel</c>/<c>LoadModel</c>) or bytes.
/// Feature scaling and target scaling are part of the answer.
/// </summary>
public class AiModelBuilderSaveLoadPredictionTests
{
    public enum Kind { ExtraTrees, KNeighbors, Ridge }

    private const int Rows = 90;

    private static IFullModel<double, Matrix<double>, Vector<double>> NewModel(Kind kind) => kind switch
    {
        Kind.ExtraTrees => new ExtraTreesClassifier<double>(new ExtraTreesClassifierOptions<double> { NEstimators = 20, Seed = 1 }),
        Kind.KNeighbors => new KNeighborsClassifier<double>(),
        _ => new RidgeRegression<double>(),
    };

    // Three columns of very different size; classes 3, 5 and 9, or targets around 100,000.
    private static (double[][] X, double[] Y) Table(Kind kind)
    {
        var random = new Random(1);
        var labels = new[] { 3.0, 5.0, 9.0 };
        var x = Enumerable.Range(0, Rows)
            .Select(i => new[] { 500 + 100 * (i % 3) + 20 * random.NextDouble(), -4 + 0.5 * (i % 3) + random.NextDouble(), 0.01 * random.NextDouble() })
            .ToArray();
        var y = x.Select((row, i) => kind == Kind.Ridge ? 100000 + 50 * row[0] - 3000 * row[1] : labels[i % 3]).ToArray();
        return (x, y);
    }

    private static Matrix<double> ToMatrix(double[][] rows)
    {
        var m = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[0].Length; j++) m[i, j] = rows[i][j];
        return m;
    }

    private static async Task<(AiModelBuilder<double, Matrix<double>, Vector<double>> Builder,
        AiModelResult<double, Matrix<double>, Vector<double>> Result, Matrix<double> X, double[] Expected)> Train(Kind kind)
    {
        var (x, y) = Table(kind);
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureModel(NewModel(kind));
        builder.ConfigurePreprocessing(pipeline => pipeline.Add(new StandardScaler<double>()));
        if (kind == Kind.Ridge) builder.ConfigureTargetScaling();
        builder.ConfigureDataLoader(DataLoaders.FromArrays(x, y));
        var result = await builder.BuildAsync();
        var matrix = ToMatrix(x);
        return (builder, result, matrix, result.Predict(matrix).ToArray());
    }

    private static async Task WithFile(Func<string, Task> body)
    {
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.model");
        try
        {
            await body(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(Kind.ExtraTrees)]
    [InlineData(Kind.KNeighbors)]
    [InlineData(Kind.Ridge)]
    public Task BuilderFile_GivesTheSameAnswers(Kind kind) => WithFile(async path =>
    {
        var (builder, result, x, expected) = await Train(kind);
        builder.SaveModel(result, path);
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    });

    [Theory(Timeout = 120000)]
    [InlineData(Kind.ExtraTrees)]
    [InlineData(Kind.KNeighbors)]
    [InlineData(Kind.Ridge)]
    public Task ResultFile_GivesTheSameAnswers(Kind kind) => WithFile(async path =>
    {
        var (_, result, x, expected) = await Train(kind);
        result.SaveModel(path);
        var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => NewModel(kind));
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    });

    [Theory(Timeout = 120000)]
    [InlineData(Kind.ExtraTrees)]
    [InlineData(Kind.KNeighbors)]
    [InlineData(Kind.Ridge)]
    public Task ResultFile_OpensThroughTheBuilder(Kind kind) => WithFile(async path =>
    {
        var (_, result, x, expected) = await Train(kind);
        result.SaveModel(path);
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    });

    [Theory(Timeout = 120000)]
    [InlineData(Kind.ExtraTrees)]
    [InlineData(Kind.KNeighbors)]
    [InlineData(Kind.Ridge)]
    public Task BuilderFile_OpensThroughTheResult(Kind kind) => WithFile(async path =>
    {
        var (builder, result, x, expected) = await Train(kind);
        builder.SaveModel(result, path);
        var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => NewModel(kind));
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    });

    [Theory(Timeout = 120000)]
    [InlineData(Kind.ExtraTrees)]
    [InlineData(Kind.KNeighbors)]
    [InlineData(Kind.Ridge)]
    public async Task Bytes_GiveTheSameAnswers(Kind kind)
    {
        var (builder, result, x, expected) = await Train(kind);
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(builder.SerializeModel(result));
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    }

    /// <summary>A file name without a folder means the current folder, for both ways to save.</summary>
    [Fact(Timeout = 120000)]
    public async Task FileNameWithoutFolder_IsSavedInTheCurrentFolder()
    {
        var (builder, result, x, expected) = await Train(Kind.Ridge);
        string name = $"aidn-{Guid.NewGuid():N}.model";
        try
        {
            builder.SaveModel(result, name);
            Assert.Equal(expected, new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(name).Predict(x).ToArray());
            result.SaveModel(name);
            Assert.Equal(expected, new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(name).Predict(x).ToArray());
        }
        finally
        {
            File.Delete(name);
        }
    }

    /// <summary>
    /// The graph a causal discovery run found is part of the result, so both ways to save it keep it. Needs commit
    /// a6ac3cabe6 (#3219): without it the graph isn't in the saved result.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public Task DirectLiNGAMResult_IsKept(bool throughBuilder) => WithFile(async path =>
    {
        // Uniform noise: DirectLiNGAM needs noise that isn't Gaussian to find the direction.
        var random = new Random(17);
        var x = new Matrix<double>(300, 3);
        var y = new Vector<double>(300);
        for (int i = 0; i < 300; i++)
        {
            x[i, 0] = random.NextDouble();
            x[i, 1] = -1.5 * x[i, 0] + random.NextDouble();
            x[i, 2] = 0.8 * x[i, 1] + random.NextDouble();
            y[i] = x[i, 1] + 0.5 * x[i, 2] + random.NextDouble();
        }

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        builder.ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y));
        builder.ConfigureModel(new RidgeRegression<double>());
        builder.ConfigureCausalDiscovery(new CausalDiscoveryOptions
        {
            Algorithm = CausalDiscoveryAlgorithmType.DirectLiNGAM,
            FeatureNames = ["cause", "middle", "effect"],
        });
        var result = await builder.BuildAsync();
        var built = result.CausalDiscoveryResult ?? throw new InvalidOperationException("The build has no causal result.");
        Assert.True(built.EdgeCount > 0);

        if (throughBuilder) builder.SaveModel(result, path);
        else result.SaveModel(path);

        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().LoadModel(path);
        var restored = loaded.CausalDiscoveryResult ?? throw new InvalidOperationException("The file lost the causal result.");
        Assert.Equal(CausalDiscoveryAlgorithmType.DirectLiNGAM, restored.AlgorithmUsed);
        Assert.Equal(built.Graph.FeatureNames, restored.Graph.FeatureNames);
        for (int i = 0; i < built.Graph.NumVariables; i++)
            for (int j = 0; j < built.Graph.NumVariables; j++)
                Assert.Equal(built.Graph.AdjacencyMatrix[i, j], restored.Graph.AdjacencyMatrix[i, j]);
    });

    /// <summary>A network can only be built from an architecture, so loading must rebuild it from what the file holds.</summary>
    [Fact(Timeout = 120000)]
    public Task Network_WithTargetScaling_GivesTheSameAnswers() => WithFile(async path =>
    {
        var random = new Random(3);
        var x = new Tensor<double>(new[] { 40, 2 });
        var y = new Tensor<double>(new[] { 40, 1 });
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = random.NextDouble();
            x[i, 1] = random.NextDouble();
            y[i, 0] = 5000 + 800 * x[i, 0] - 300 * x[i, 1];
        }
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(new FeedForwardNeuralNetwork<double>(architecture));
        builder.ConfigureTargetScaling();
        builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y));
        var result = await builder.BuildAsync();
        var expected = result.Predict(x).ToArray();
        builder.SaveModel(result, path);
        var loaded = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().LoadModel(path);
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    });
}
