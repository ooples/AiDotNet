using System;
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
/// NODENetwork against the authors' ODST layer: the start from data, outputs, losses and weights over three Adam steps. Fixture:
/// tools/reference-data/node_reference.py.
/// </summary>
public class NODENetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("node_reference.json");

    private static NODEOptions<double> Small(int trees = 3, int depth = 2, int treeDim = 3) => new() { TreeOutputDimension = treeDim, NumTrees = trees, TreeDepth = depth, MaxGradNorm = 0, Seed = 3 };

    private static NODENetwork<double> Network(NeuralNetworkTaskType task, int columns, int outputs, NODEOptions<double> options, double rate = 1e-2)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs), options,
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = rate, UseAdaptiveBetas = false }));

    private static NODENetwork<double> Regression() => Network(NeuralNetworkTaskType.Regression, 3, 1, Small());

    private static (Tensor<double> X, Tensor<double> Y) Table(int rows, double shift = 0)
    {
        var x = new Tensor<double>([rows, 3]);
        var y = new Tensor<double>([rows, 1]);
        for (int i = 0; i < rows; i++)
        {
            for (int c = 0; c < 3; c++) x[i, c] = shift + Math.Sin(1.3 * i + 2 * c);
            y[i, 0] = x[i, 0] > shift ? 1 : -1;
        }
        return (x, y);
    }

    // The layer's parameters are the choices, thresholds, log temperatures and answers, in this order.
    private static double[] Starts(NODENetwork<double> network) => network.GetParameters().ToArray().Skip(3 * 2 * 3).Take(2 * 3 * 2).ToArray();

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Network_ReproducesTheAuthorsStartOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int rows = Fixture.Value.GetProperty("rows").GetInt32();
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        int trees = reference.GetProperty("trees").GetInt32(), depth = reference.GetProperty("depth").GetInt32();
        var task = reference.GetProperty("task").GetString() == "regression"
            ? NeuralNetworkTaskType.Regression : NeuralNetworkTaskType.MultiClassClassification;
        var network = Network(task, columns, outputs, Small(trees, depth, reference.GetProperty("tree_dim").GetInt32()), Fixture.Value.GetProperty("rate").GetDouble());
        var x = new Tensor<double>([rows, columns], new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>([rows, outputs], new Vector<double>(Values(reference.GetProperty("target"))));
        var weights = Values(reference.GetProperty("weights"));

        // Only the choices and answers are given; the thresholds and temperatures come from the first 32 of the 40 rows.
        int splits = trees * depth;
        var unstarted = weights.ToArray();
        Array.Clear(unstarted, splits * columns, 2 * splits);
        network.SetParameters(new Vector<double>(unstarted));
        var layer = Assert.IsType<ObliviousTreesLayer<double>>(network.Layers[0]);
        Assert.False(layer.HasStarted);
        layer.StartFromRows(x, Values(reference.GetProperty("quantiles")));
        Assert.True(layer.HasStarted);
        AssertClose(weights, network.GetParameters().ToArray(), 1e-10, "start");

        network.SetParameters(new Vector<double>(weights));
        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        var losses = Values(reference.GetProperty("losses"));
        for (int step = 0; step < losses.Length; step++)
        {
            network.Train(x, target);
            Assert.Equal(losses[step], network.GetLastLoss(), 8);
            if (step == 0) AssertClose(Values(reference.GetProperty("afterOne")), network.GetParameters().ToArray(), 1e-8, "weights after one step");
        }
        AssertClose(Values(reference.GetProperty("after")), network.GetParameters().ToArray(), 1e-7, "weights after three steps");
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task RegressionAndClassifier_TakeTheAuthorsGradientStep(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int rows = Fixture.Value.GetProperty("rows").GetInt32();
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        var options = Small(reference.GetProperty("trees").GetInt32(), reference.GetProperty("depth").GetInt32(),
            reference.GetProperty("tree_dim").GetInt32());
        var x = new Tensor<double>([rows, columns], new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>([rows, outputs], new Vector<double>(Values(reference.GetProperty("target"))));
        var weights = Values(reference.GetProperty("weights"));

        // Plain gradient descent, so the step shows the gradients themselves.
        const double rate = 0.1;
        double[] after;
        if (index == 0)
        {
            var model = new NODERegression<double>(columns, outputs, options);
            model.SetParameters(new Vector<double>(weights));
            AssertClose(Values(reference.GetProperty("output")), model.Predict(x).ToVector().ToArray(), 1e-10, "output");
            model.TrainStep(x, target, rate);
            after = model.GetParameters().ToArray();
        }
        else
        {
            var model = new NODEClassifier<double>(columns, outputs, options);
            model.SetParameters(new Vector<double>(weights));
            AssertClose(Values(reference.GetProperty("output")), model.PredictProbabilities(x).ToVector().ToArray(), 1e-10, "output");
            model.TrainStep(x, new Vector<int>(Enumerable.Range(0, rows).Select(row => row % outputs).ToArray()), rate);
            after = model.GetParameters().ToArray();
        }

        var gradients = after.Select((value, i) => (weights[i] - value) / rate).ToArray();
        AssertClose(Values(reference.GetProperty("gradients")), gradients, 1e-9, "gradients");
    }

    [Fact(Timeout = 60000)]
    public async Task Trees_StartFromTheFirstTrainingBatchAndNeverFromAPrediction()
    {
        await Task.Yield();
        var network = Regression();
        network.Predict(new Tensor<double>([4, 3]));
        network.Predict(Table(8).X);
        Assert.All(Starts(network), value => Assert.Equal(0.0, value));

        // All values lie between 99 and 101, so the thresholds must too.
        var (x, y) = Table(16, shift: 100);
        network.Train(x, y);
        var started = Starts(network);
        Assert.All(started.Take(6), threshold => Assert.InRange(threshold, 98.9, 101.1));

        var (other, otherY) = Table(16, shift: -500);
        network.Train(other, otherY);
        Assert.All(Starts(network).Take(6), threshold => Assert.InRange(threshold, 98.8, 101.2));
    }

    [Fact(Timeout = 60000)]
    public async Task Trees_StartFromTheWholeBatchWhenTheStepIsSplit()
    {
        await Task.Yield();
        var network = Regression();
        var (x, y) = Table(16, shift: 100);
        network.TrainWithGradientAccumulation(x, y, 4);
        Assert.All(Starts(network).Take(6), threshold => Assert.InRange(threshold, 98.9, 101.1));
    }

    [Fact(Timeout = 60000)]
    public async Task GivenWeights_AreNotReplacedByTheStart()
    {
        await Task.Yield();
        var (x, y) = Table(16);
        var trained = Regression();
        for (int i = 0; i < 5; i++) trained.Train(x, y);

        // Copying only the weights into a new network and training on far-away values keeps the learned thresholds.
        var copy = Regression();
        copy.SetParameters(trained.GetParameters());
        var before = Starts(copy);
        var (far, farY) = Table(16, shift: 100);
        copy.Train(far, farY);
        AssertClose(before, Starts(copy), 0.05, "thresholds after the copy's first step");
    }

    [Fact(Timeout = 60000)]
    public async Task NetworkSavedBeforeTraining_StillStartsFromData()
    {
        await Task.Yield();
        var restored = Regression();
        restored.Deserialize(Regression().Serialize());
        var (x, y) = Table(16, shift: 100);
        restored.Train(x, y);
        Assert.All(Starts(restored).Take(6), threshold => Assert.InRange(threshold, 98.9, 101.1));
    }

    [Fact(Timeout = 60000)]
    public async Task OneRowOrEqualRows_KeepTheTemperatureAtOne()
    {
        await Task.Yield();
        var network = Regression();
        var layer = Assert.IsType<ObliviousTreesLayer<double>>(network.Layers[0]);
        layer.StartFromRows(new Tensor<double>([1, 3], new Vector<double>(new[] { 2.0, 2.0, 2.0 })));
        var starts = Starts(network);
        Assert.All(starts.Take(6), threshold => Assert.Equal(2.0, threshold, 10));
        Assert.All(starts.Skip(6), logTemperature => Assert.Equal(0.0, logTemperature));
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfAnEarlierRelease_KeepsItsAnswersAndCanBeTrained()
    {
        await Task.Yield();
        // The layers the network built before: trees without temperatures, and a dense layer behind them.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 3, outputSize: 1, layers:
            [
                new NodeEnsembleLayer<double>(3, 3, 2, 3),
                new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()),
            ]);
        var earlier = new NODENetwork<double>(architecture, Small());
        var (x, y) = Table(16);
        earlier.Train(x, y);
        var expected = earlier.Predict(x).ToVector().ToArray();

        var restored = Regression();
        Assert.NotEqual(earlier.GetParameters().Length, restored.GetParameters().Length);
        restored.Deserialize(earlier.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, restored.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone of the restored network");
        restored.Train(x, y);
        Assert.All(restored.Predict(x).ToVector().ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(48);
        var network = Network(NeuralNetworkTaskType.Regression, 3, 1, Small(trees: 8, depth: 3));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 3e-2, MaxIterations = 150 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var predicted = result.Predict(x);
        double error = Enumerable.Range(0, 48).Average(i => Math.Pow(predicted[i, 0] - y[i, 0], 2));
        Assert.True(error < 0.5, $"mean squared error {error}; the target's variance is about 1");

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Network(NeuralNetworkTaskType.Regression, 3, 1, Small(trees: 8, depth: 3));
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
        Assert.Equal(1.0, network.GetFeatureImportance().Values.Sum(), 10);
    }
}
