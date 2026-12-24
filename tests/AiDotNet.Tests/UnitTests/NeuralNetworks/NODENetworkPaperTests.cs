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
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// NODENetwork against the authors' code: the start from data, then outputs, losses and weights over three steps of
/// quasi-hyperbolic Adam. Fixture: tools/reference-data/node_reference.py.
/// </summary>
public class NODENetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("node_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static NODEOptions<double> Small() => new()
    {
        NumTrees = 16, TreeDepth = 3, NumLayers = 2, CategoricalColumns = [0, 2], CategoricalCardinalities = [3, 3], Seed = 3,
        LearningRate = 0.02,
    };

    // Four columns, the first and third of three categories that are always equal; the class is that category.
    private static (Tensor<double> X, Tensor<double> Y) Table(int rows)
    {
        var x = new Tensor<double>([rows, 4]);
        var y = new Tensor<double>([rows, 3]);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = x[i, 2] = i % 3;
            x[i, 1] = Math.Sin(i);
            x[i, 3] = Math.Cos(2 * i);
            y[i, i % 3] = 1;
        }
        return (x, y);
    }

    private static NODENetwork<double> Classifier(NODEOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 4, 3), options ?? Small());

    private static ObliviousTreeBlockLayer<double> Trees(NODENetwork<double> network)
        => network.Layers.OfType<ObliviousTreeBlockLayer<double>>().Single();

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task Network_ReproducesTheAuthorsStartOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        int maxFeatures = reference.GetProperty("maxFeatures").GetInt32();
        var options = new NODEOptions<double>
        {
            NumTrees = reference.GetProperty("trees").GetInt32(),
            TreeDepth = reference.GetProperty("depth").GetInt32(),
            TreeOutputDimension = reference.GetProperty("channels").GetInt32(),
            NumLayers = reference.GetProperty("layers").GetInt32(),
            MaxFeatures = maxFeatures > 0 ? maxFeatures : null,
            ThresholdInitCutoff = reference.GetProperty("cutoff").GetDouble(),
            ChoiceFunction = reference.GetProperty("choice").GetString() switch
            {
                "sparsemax" => ObliviousTreeChoiceFunction.Sparsemax,
                "softmax" => ObliviousTreeChoiceFunction.SoftmaxSigmoid,
                _ => ObliviousTreeChoiceFunction.Entmax15,
            },
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            CategoricalEmbeddingDimensions = Integers(reference.GetProperty("embeddingDimensions")),
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
        };
        var task = reference.GetProperty("task").GetString() switch
        {
            "classes" => NeuralNetworkTaskType.MultiClassClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            _ => NeuralNetworkTaskType.Regression,
        };
        var network = new NODENetwork<double>(Architecture(task, columns, outputs), options);
        Tensor<double> Read(string name, int width)
        {
            var values = Values(reference.GetProperty(name));
            return new Tensor<double>([values.Length / width, width], new Vector<double>(values));
        }
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));

        network.SetTrainingMode(false);
        var start = Read("start", columns);
        if (network.Layers[0] is TabularFeatureEncoderLayer<double> encoder) start = encoder.Forward(start);
        Trees(network).InitializeFrom(start, reference.GetProperty("shares").EnumerateArray().Select(Values).ToArray());
        AssertClose(Values(reference.GetProperty("started")), TrainedWeights(network), 1e-10, "weights after the start");

        var x = Read("x", columns);
        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, Read("target", outputs));
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePapers()
    {
        await Task.Yield();
        // Popov et al. 2019, section 4.1: "a single layer with 2048 decision trees of depth six".
        var options = new NODEOptions<double>();
        Assert.Equal((1, 2048, 6, ObliviousTreeChoiceFunction.Entmax15), (options.NumLayers, options.NumTrees, options.TreeDepth, options.ChoiceFunction));
        // The authors' notebooks and tree layer.
        Assert.Equal((1.0, 1.0, 0.0, 0.0), (options.ThresholdInitBeta, options.ThresholdInitCutoff, options.InputDropoutRate, options.MaxGradNorm));
        Assert.Equal((1e-3, 0.95, 0.998, 0.7, 1.0), (options.LearningRate, options.Beta1, options.Beta2, options.Nu1, options.Nu2));
        Assert.Equal((5, 100), (options.AveragedCheckpoints, options.CheckpointInterval));
        // Three values per leaf for one regression target, one more than the classes for classification.
        Assert.Equal(3, options.ResolveTreeOutputDimension(1, regression: true));
        Assert.Equal(3, options.ResolveTreeOutputDimension(1, regression: false));
        Assert.Equal(5, options.ResolveTreeOutputDimension(4, regression: false));
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_FollowTheAuthorsDistributions()
    {
        await Task.Yield();
        const int columns = 20, trees = 200, depth = 5;
        var weights = TrainedWeights(new NODENetwork<double>(Architecture(NeuralNetworkTaskType.Regression, columns, 1),
            new NODEOptions<double> { NumTrees = trees, TreeDepth = depth, Seed = 9 }));
        var scores = weights.Take(columns * trees * depth).ToArray();
        Assert.All(scores, score => Assert.InRange(score, 0.0, 1.0));
        Assert.InRange(scores.Average(), 0.49, 0.51);
        Assert.InRange(scores.Max() - scores.Min(), 0.99, 1.0);
        // Split points at 0 and temperatures of 1 until the first batch.
        Assert.All(weights.Skip(scores.Length).Take(2 * trees * depth), value => Assert.Equal(0.0, value));
        var leaves = weights.Skip(scores.Length + 2 * trees * depth).ToArray();
        Assert.Equal(trees * 32 * 3, leaves.Length);
        Assert.InRange(leaves.Average(), -0.03, 0.03);
        Assert.InRange(Math.Sqrt(leaves.Average(value => value * value)), 0.97, 1.03);
    }

    [Fact(Timeout = 60000)]
    public async Task FirstTrainingBatch_SetsTheSplitPointsOnce()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(30);
        var untouched = network.GetParameters().ToArray();
        network.Predict(x);
        Assert.Equal(untouched, network.GetParameters().ToArray());
        Assert.False(Trees(network).StartedFromData);
        network.Train(x, y);
        Assert.True(Trees(network).StartedFromData);

        // A loaded or copied network has its split points already: one more step moves them only as far as the optimizer does.
        var restored = Classifier(Small());
        restored.Deserialize(network.Serialize());
        foreach (var other in new[] { restored, Assert.IsType<NODENetwork<double>>(network.Clone()) })
        {
            Assert.True(Trees(other).StartedFromData);
            var before = TrainedWeights(other);
            other.Train(Table(9).X, Table(9).Y);
            Assert.All(TrainedWeights(other).Zip(before, (after, start) => Math.Abs(after - start)), change => Assert.InRange(change, 0.0, 0.1));
        }
    }

    [Fact(Timeout = 60000)]
    public async Task ThresholdInitBeta_GathersTheSplitPoints()
    {
        await Task.Yield();
        double Spread(double beta)
        {
            var layer = new ObliviousTreeBlockLayer<double>(1, treeCount: 500, depth: 2, thresholdInitBeta: beta);
            // One column with the values 0 to 1, so the thresholds are the percentiles themselves.
            layer.InitializeFrom(new Tensor<double>([101, 1], new Vector<double>(Enumerable.Range(0, 101).Select(i => i / 100.0).ToArray())),
                RandomHelper.CreateSeededRandom(4));
            var thresholds = layer.GetParameters().ToArray().Skip(1000).Take(1000).ToArray();
            Assert.InRange(thresholds.Average(), 0.45, 0.55);
            return Math.Sqrt(thresholds.Average(value => (value - 0.5) * (value - 0.5)));
        }
        // The deviation of a beta distribution with equal parameters b is sqrt(1 / (4 (2b + 1))).
        Assert.InRange(Spread(1), 0.27, 0.31);
        Assert.InRange(Spread(10), 0.10, 0.12);
        Assert.InRange(Spread(0.1), 0.43, 0.48);
    }

    [Fact(Timeout = 60000)]
    public async Task AverageCheckpoints_SetsTheMeanOfTheLastOnes()
    {
        await Task.Yield();
        var options = Small();
        options.CheckpointInterval = 2;
        options.AveragedCheckpoints = 3;
        var network = Classifier(options);
        var (x, y) = Table(12);
        network.Train(x, y);
        Assert.Contains("2 training steps", Assert.Throws<InvalidOperationException>(() => network.AverageCheckpoints()).Message);
        var history = new System.Collections.Generic.List<double[]> { network.GetParameters().ToArray() };
        for (int step = 2; step <= 10; step++)
        {
            network.Train(x, y);
            history.Add(network.GetParameters().ToArray());
        }

        Assert.Equal(3, network.AverageCheckpoints());

        // After steps 6, 8 and 10.
        var expected = history[5].Select((value, i) => (value + history[7][i] + history[9][i]) / 3).ToArray();
        AssertClose(expected, network.GetParameters().ToArray(), 1e-12, "average");
        options = Small();
        options.CheckpointInterval = 0;
        network = Classifier(options);
        network.Train(x, y);
        Assert.Contains("CheckpointInterval is 0", Assert.Throws<InvalidOperationException>(() => network.AverageCheckpoints()).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task Importance_FollowsTheChosenColumns()
    {
        await Task.Yield();
        var network = Classifier();
        var importance = network.GetFeatureImportance();
        Assert.Equal(new[] { "feature_0", "feature_1", "feature_2", "feature_3" }, importance.Keys);
        Assert.Equal(1.0, importance.Values.Sum(), 9);

        // Every split of a single layer looks at the last column only.
        var single = new NODENetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 3, 1),
            new NODEOptions<double> { NumTrees = 2, TreeDepth = 2, Seed = 1 });
        var weights = TrainedWeights(single);
        for (int i = 0; i < 12; i++) weights[i] = i % 3 == 2 ? 10 : 0;
        SetTrainedWeights(single, weights);
        Assert.Equal(new[] { 0.0, 0.0, 1.0 }, single.GetFeatureImportance().Values);
    }

    [Theory(Timeout = 60000)]
    [InlineData(3.0)]
    [InlineData(-1.0)]
    [InlineData(0.5)]
    [InlineData(double.NaN)]
    public async Task InvalidCategory_IsRefusedWithItsRowAndColumn(double code)
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(6);
        x[4, 2] = code;
        Assert.Contains("Row 4, column 2", Assert.Throws<ArgumentException>(() => network.Predict(x)).Message);
        Assert.Contains("Row 4, column 2", Assert.Throws<ArgumentException>(() => network.Train(x, y)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<NODEOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [0, 4]);
        Refused(o => o.CategoricalEmbeddingDimensions = [2]);
        Refused(o => o.NumLayers = 0);
        Refused(o => o.NumTrees = 0);
        Refused(o => o.TreeDepth = 0);
        Refused(o => o.TreeDepth = 21);
        Refused(o => o.TreeOutputDimension = 2); // three classes
        Refused(o => o.MaxFeatures = 5);         // two numbers and two vectors of two
        Refused(o => o.InputDropoutRate = 1);
        Refused(o => o.ChoiceFunction = (ObliviousTreeChoiceFunction)9);
        Refused(o => o.ThresholdInitBeta = 0);
        Refused(o => o.ThresholdInitCutoff = 0);
        Refused(o => o.LearningRate = 0);
        Refused(o => o.Beta1 = 1);
        Refused(o => o.Beta2 = -0.1);
        Refused(o => o.Nu1 = 1.1);
        Refused(o => o.Nu2 = -0.1);
        Refused(o => o.CheckpointInterval = -1);
        Refused(o => o.AveragedCheckpoints = 0);
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StepInParts_StartsFromAllRowsAndKeepsCheckpoints(bool streaming)
    {
        await Task.Yield();
        var (x, y) = Table(9);
        Tensor<double> Part(Tensor<double> table, int from, int to)
        {
            int columns = table.Shape[1];
            return new Tensor<double>([to - from, columns],
                new Vector<double>(table.ToArray().Skip(from * columns).Take((to - from) * columns).ToArray()));
        }
        NODENetwork<double> Build()
        {
            var options = Small();
            options.CheckpointInterval = 1;
            return Classifier(options);
        }
        var whole = Build();
        var split = Build();
        for (int step = 0; step < 2; step++)
        {
            whole.Train(x, y);
            if (streaming) split.TrainWithTapeAccumulated([(Part(x, 0, 5), Part(y, 0, 5)), (Part(x, 5, 9), Part(y, 5, 9))]);
            else split.TrainWithGradientAccumulation(x, y, batchSize: 4);
        }
        Assert.True(Trees(split).StartedFromData);
        AssertClose(TrainedWeights(whole), TrainedWeights(split), 1e-9, "weights");
        Assert.Equal(whole.AverageCheckpoints(), split.AverageCheckpoints());
        AssertClose(TrainedWeights(whole), TrainedWeights(split), 1e-9, "averaged weights");
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before the trees were stacked and averaged.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 4, outputSize: 3, layers:
            [
                new NodeEnsembleLayer<double>(4, 2, 2, 3),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new NODENetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var network = Classifier();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new QHAdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new QHAdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, Beta1 = 0.95, Beta2 = 0.998, MaxIterations = 150 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var probabilities = result.Predict(x);
        for (int i = 0; i < 24; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Classifier(Small());
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
    }
}
