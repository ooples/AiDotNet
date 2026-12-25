using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// TabTransformerNetwork with class targets against pytorch_widedeep's TabTransformer: outputs, losses and weights over three
/// Adam steps. Fixture: tools/reference-data/tab_transformer_reference.py.
/// </summary>
public class TabTransformerNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("tab_transformer_reference.json");

    private static TabTransformerOptions<double> Small() => new()
    {
        EmbeddingDimension = 8, HiddenDimension = 8, NumHeads = 2, NumLayers = 1, LearningRate = 1e-2, WeightDecay = 0, MaxGradNorm = 0, Seed = 3,
    };

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static TabTransformerNetwork<double> Classifier()
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 3, 3), Small());

    // Three columns; the class is the column with the largest value.
    private static (Tensor<double> X, Tensor<double> Y) Table(int rows)
    {
        var x = new Tensor<double>([rows, 3]);
        var y = new Tensor<double>([rows, 3]);
        for (int i = 0; i < rows; i++)
        {
            for (int c = 0; c < 3; c++) x[i, c] = 0.3 * Math.Sin(i + 2 * c);
            x[i, i % 3] = 1.5;
            y[i, i % 3] = 1;
        }
        return (x, y);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Classes_ReproduceTheReferenceOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var fixture = Fixture.Value;
        var reference = fixture.GetProperty("cases")[index];
        int rows = fixture.GetProperty("rows").GetInt32();
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        var options = Small();
        options.HiddenDimension = fixture.GetProperty("width").GetInt32();
        options.NumHeads = fixture.GetProperty("heads").GetInt32();
        options.NumLayers = reference.GetProperty("blocks").GetInt32();
        options.LearningRate = fixture.GetProperty("rate").GetDouble();
        var task = reference.GetProperty("task").GetString() switch
        {
            "multiclass" => NeuralNetworkTaskType.MultiClassClassification,
            "multilabel" => NeuralNetworkTaskType.MultiLabelClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            var other => throw new InvalidDataException(other),
        };
        var network = new TabTransformerNetwork<double>(Architecture(task, columns, outputs), options);
        var x = new Tensor<double>([rows, columns], new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>([rows, outputs], new Vector<double>(Values(reference.GetProperty("target"))));
        network.Predict(x); // sizes the layers
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Theory(Timeout = 60000)]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification, 3, true)]
    [InlineData(NeuralNetworkTaskType.BinaryClassification, 1, true)]
    [InlineData(NeuralNetworkTaskType.Regression, 1, false)]
    public async Task Columns_StaySideBySideForClassesOnly(NeuralNetworkTaskType task, int outputs, bool sideBySide)
    {
        await Task.Yield();
        var network = new TabTransformerNetwork<double>(Architecture(task, 3, outputs), Small());
        Assert.Equal(sideBySide, network.Layers.Any(layer => layer is FlattenLayer<double>));
        Assert.Equal(!sideBySide, network.Layers.Any(layer => layer is GlobalPoolingLayer<double>));
        Assert.Equal(new[] { 1, outputs }, network.Predict(new Tensor<double>([1, 3])).Shape.ToArray());
    }

    [Fact]
    public void LayerOfAnEarlierFile_KeepsTheApproximatedGelu()
    {
        var metadata = new TransformerEncoderLayer<double>(2, 32, 8, exactGelu: true).GetMetadata().ToDictionary(p => p.Key, p => (object)p.Value);
        TransformerEncoderLayer<double> Restore() => (TransformerEncoderLayer<double>)AiDotNet.Helpers.DeserializationHelper
            .CreateLayerFromType<double>("TransformerEncoderLayer`1", new[] { 3, 8 }, new[] { 3, 8 }, metadata);

        Assert.Equal(bool.TrueString, Restore().GetMetadata()["exactGelu"], ignoreCase: true);
        metadata.Remove("exactGelu");
        Assert.Equal(bool.FalseString, Restore().GetMetadata()["exactGelu"], ignoreCase: true);
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_KeepsItsAnswers()
    {
        await Task.Yield();
        // The layers the network built for classes before: the column vectors averaged.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 3, outputSize: 3, layers:
            [
                new FeatureTokenizerLayer<double>(3, 8), new TransformerEncoderLayer<double>(2, 32),
                new GlobalPoolingLayer<double>(PoolingType.Average),
                new DenseLayer<double>(8, (IActivationFunction<double>)new GELUActivation<double>()),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new TabTransformerNetwork<double>(architecture, Small());
        var (x, y) = Table(6);
        earlier.Train(x, y);
        var expected = earlier.Predict(x).ToVector().ToArray();

        var restored = Classifier();
        restored.Deserialize(earlier.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, restored.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone of the restored network");
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var network = Classifier();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 80 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var probabilities = result.Predict(x);
        for (int i = 0; i < 24; i++) Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Classifier();
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
    }
}
