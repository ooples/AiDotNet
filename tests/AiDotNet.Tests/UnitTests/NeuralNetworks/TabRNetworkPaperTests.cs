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
/// TabRNetwork against the authors' code: outputs, losses and weights over three steps of AdamW on batches of the known rows.
/// Fixture: tools/reference-data/tabr_reference.py.
/// </summary>
public class TabRNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("tabr_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static TabROptions<double> Small() => new()
    {
        EmbeddingDimension = 8, NumNeighbors = 4, CategoricalColumns = [0], CategoricalCardinalities = [3], Seed = 3,
        LearningRate = 0.01, DropoutRate = 0, ContextDropoutRate = 0,
    };

    // Three columns, the first of three categories; the class is that category.
    private static (Tensor<double> X, Tensor<double> Y) Table(int rows, int first = 0)
    {
        var x = new Tensor<double>([rows, 3]);
        var y = new Tensor<double>([rows, 3]);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i % 3;
            x[i, 1] = Math.Sin(first + i);
            x[i, 2] = Math.Cos(2 * (first + i));
            y[i, i % 3] = 1;
        }
        return (x, y);
    }

    private static TabRNetwork<double> Classifier(TabROptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 3, 3), options ?? Small());

    private static Tensor<double> Rows(Tensor<double> table, params int[] rows)
    {
        int columns = table.Shape[1];
        var values = table.ToArray();
        return new Tensor<double>([rows.Length, columns],
            new Vector<double>(rows.SelectMany(row => values.Skip(row * columns).Take(columns)).ToArray()));
    }

    private static double[] Predicted(TabRNetwork<double> network, Tensor<double> x) => network.Predict(x).ToVector().ToArray();

    [Theory(Timeout = 120000)]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    [InlineData(3, false)]
    [InlineData(3, true)]
    public async Task Network_ReproducesTheAuthorsOutputLossesAndUpdates(int index, bool memoryEfficient)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        int frequencies = reference.GetProperty("frequencies").GetInt32();
        var options = new TabROptions<double>
        {
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            BinaryColumns = Integers(reference.GetProperty("binaryColumns")),
            EmbeddingDimension = reference.GetProperty("width").GetInt32(),
            BlockWidthMultiplier = reference.GetProperty("multiplier").GetDouble(),
            EncoderNumBlocks = reference.GetProperty("encoder").GetInt32(),
            PredictorNumBlocks = reference.GetProperty("predictor").GetInt32(),
            NumNeighbors = reference.GetProperty("neighbors").GetInt32(),
            Normalization = reference.GetProperty("normalization").GetString() == "LayerNorm" ? TabRNormalization.LayerNorm : TabRNormalization.BatchNorm,
            Activation = reference.GetProperty("activation").GetString() switch
            {
                "SiLU" => ActivationFunction.Swish,
                "Tanh" => ActivationFunction.Tanh,
                _ => ActivationFunction.ReLU,
            },
            NumericEmbedding = frequencies > 0 ? TabRNumericEmbedding.PeriodicLinearReLU : TabRNumericEmbedding.None,
            NumFrequencies = Math.Max(1, frequencies),
            NumericEmbeddingDimension = Math.Max(1, reference.GetProperty("embeddingDimension").GetInt32()),
            LiteNumericEmbedding = reference.GetProperty("lite").GetBoolean(),
            DropoutRate = 0,
            ContextDropoutRate = 0,
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
            WeightDecay = Fixture.Value.GetProperty("decay").GetDouble(),
            MemoryEfficient = memoryEfficient,
            CandidateBatchSize = reference.GetProperty("chunk").GetInt32(),
        };
        var task = reference.GetProperty("task").GetString() switch
        {
            "classes" => NeuralNetworkTaskType.MultiClassClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            _ => NeuralNetworkTaskType.Regression,
        };
        var network = new TabRNetwork<double>(Architecture(task, columns, outputs), options);
        Tensor<double> Read(string name, int width)
        {
            var values = Values(reference.GetProperty(name));
            return new Tensor<double>([values.Length / width, width], new Vector<double>(values));
        }
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));
        var candidates = Read("candidates", columns);
        var targets = Read("targets", outputs);
        network.SetCandidates(candidates, targets);

        var x = Read("x", columns);
        AssertClose(Values(reference.GetProperty("output")), Predicted(network, x), 1e-10, "output");
        var losses = Values(reference.GetProperty("losses"));
        var batches = Fixture.Value.GetProperty("batches").EnumerateArray().Select(Integers).ToArray();
        for (int step = 0; step < losses.Length; step++)
        {
            network.Train(Rows(candidates, batches[step]), Rows(targets, batches[step]));
            Assert.Equal(losses[step], network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
        AssertClose(Values(reference.GetProperty("outputAfter")), Predicted(network, x), 1e-7, "output after three steps");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePapers()
    {
        await Task.Yield();
        // exp/tabr/adult/default-evaluation/0.toml of the authors' code (TabR-S).
        var options = new TabROptions<double>();
        Assert.Equal((96, 265, 2.0, 0, 1), (options.NumNeighbors, options.EmbeddingDimension, options.BlockWidthMultiplier, options.EncoderNumBlocks, options.PredictorNumBlocks));
        Assert.Equal((0.38852797479169876, 0.0, 0.38920071545944357), (options.DropoutRate, options.BlockOutputDropoutRate, options.ContextDropoutRate));
        Assert.Equal((0.0003121273641315169, 1.2260352006404615e-06, 0.0), (options.LearningRate, options.WeightDecay, options.MaxGradNorm));
        Assert.Equal((TabRNormalization.LayerNorm, ActivationFunction.ReLU, TabRNumericEmbedding.None), (options.Normalization, options.Activation, options.NumericEmbedding));
        Assert.Equal((true, 1.0, false, BiasMode.Never), (options.IncludeNeighborTargets, options.RetrievalTemperature, options.NormalizeEmbeddings, options.ValueOutputBiasMode));
        Assert.False(options.MemoryEfficient);
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_FollowTheAuthorsDistributions()
    {
        await Task.Yield();
        const int columns = 4, width = 60, frequencies = 50, vector = 40;
        double[] Weights(NeuralNetworkTaskType task, int outputs) => TrainedWeights(new TabRNetwork<double>(Architecture(task, columns, outputs),
            new TabROptions<double>
            {
                EmbeddingDimension = width, NumericEmbedding = TabRNumericEmbedding.PeriodicLinearReLU, NumFrequencies = frequencies,
                NumericEmbeddingDimension = vector, FrequencyInitScale = 0.5, Seed = 9,
            }));
        static void Uniform(double[] values, double bound)
        {
            Assert.InRange(values.Max(), bound * 0.9, bound);
            Assert.InRange(values.Min(), -bound, -bound * 0.9);
            Assert.InRange(values.Average(), -bound * 0.2, bound * 0.2);
        }
        // Classes start uniform from -1 to 1, a number's linear layer within 1 / sqrt(2).
        Uniform(Weights(NeuralNetworkTaskType.MultiClassClassification, 5).Take(5 * width).ToArray(), 1);
        var weights = Weights(NeuralNetworkTaskType.Regression, 1);
        Uniform(weights.Take(2 * width).ToArray(), 1 / Math.Sqrt(2));
        var waves = weights.Skip(2 * width).Take(columns * frequencies).ToArray();
        Assert.InRange(Math.Sqrt(waves.Average(value => value * value)), 0.42, 0.58);
        int position = 2 * width + waves.Length;
        Uniform(weights.Skip(position).Take(2 * frequencies * vector).ToArray(), 1 / Math.Sqrt(2 * frequencies));
        position += (2 * frequencies + 1) * vector;
        Uniform(weights.Skip(position).Take(columns * vector * width).ToArray(), 1 / Math.Sqrt(columns * vector));
    }

    [Fact(Timeout = 60000)]
    public async Task TrainingRow_NeverSeesItsOwnTarget()
    {
        await Task.Yield();
        var (x, y) = Table(9);
        double Loss(Tensor<double> batchX, Tensor<double> batchY, Tensor<double> known, Tensor<double> knownTargets)
        {
            var network = Classifier();
            network.SetCandidates(known, knownTargets);
            network.Train(batchX, batchY);
            return network.GetLastLoss();
        }
        // One row of the batch: the loss is the same whether the row is among the known rows or not.
        var others = Enumerable.Range(1, 8).ToArray();
        double alone = Loss(Rows(x, 0), Rows(y, 0), Rows(x, others), Rows(y, others));
        Assert.Equal(alone, Loss(Rows(x, 0), Rows(y, 0), x, y), 12);
        // The row twice in one batch counts once.
        Assert.Equal(alone, Loss(Rows(x, 0, 0), Rows(y, 0, 0), x, y), 12);
        // A second known row with the same columns and target is a row of its own, and so is one with another target.
        Assert.NotEqual(alone, Loss(Rows(x, 0), Rows(y, 0), Rows(x, 0, 0, 1, 2), Rows(y, 0, 0, 1, 2)), 6);
        Assert.NotEqual(Loss(Rows(x, 0), Rows(y, 0), Rows(x, 0, 0, 1, 2), Rows(y, 0, 0, 1, 2)),
            Loss(Rows(x, 0), Rows(y, 0), Rows(x, 0, 0, 1, 2), Rows(y, 0, 1, 1, 2)), 6);
    }

    [Fact(Timeout = 60000)]
    public async Task RowsStreamingIn_AreRememberedOnce()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(12);
        // Without known rows a prediction comes from the row alone.
        Assert.Equal(0, network.CandidateCount);
        Assert.Throws<InvalidOperationException>(() => network.GetNeighbors(x));
        Assert.All(Predicted(network, x), value => Assert.InRange(value, 0.0, 1.0));
        int[] first = [0, 1, 2, 3, 4, 5], second = [6, 7, 8, 9, 10, 11];
        foreach (var batch in new[] { first, second, first, second })
            network.Train(Rows(x, batch), Rows(y, batch));
        Assert.Equal(12, network.CandidateCount);

        // The same as knowing them all from the start, once they have all been seen.
        var chosen = Classifier();
        chosen.SetParameters(network.GetParameters());
        chosen.SetCandidates(x, y);
        AssertClose(Predicted(chosen, x), Predicted(network, x), 1e-12, "prediction");

        // Chosen rows stay as they are, and a class number is as good as its share.
        chosen.Train(Table(6, first: 50).X, Table(6, first: 50).Y);
        Assert.Equal(12, chosen.CandidateCount);
        var before = Predicted(chosen, x);
        chosen.SetCandidates(x, new Tensor<double>([12], new Vector<double>(Enumerable.Range(0, 12).Select(i => i % 3.0).ToArray())));
        AssertClose(before, Predicted(chosen, x), 1e-12, "class numbers");
    }

    [Fact(Timeout = 60000)]
    public async Task NumberOfNeighborsAndTemperature_ShapeTheWeights()
    {
        await Task.Yield();
        var (x, y) = Table(9);
        double[] Weights(double temperature)
        {
            var options = Small();
            options.RetrievalTemperature = temperature;
            var network = Classifier(options);
            network.SetCandidates(x, y);
            var (neighbors, weights) = network.GetNeighbors(x);
            Assert.Equal(new[] { 9, 4 }, neighbors.Shape.ToArray());
            // Outside training a row is its own nearest neighbour.
            Assert.All(Enumerable.Range(0, 9), row => Assert.Equal(row, neighbors[row, 0]));
            var values = weights.ToArray();
            Assert.All(Enumerable.Range(0, 9), row =>
            {
                Assert.Equal(1.0, values.Skip(4 * row).Take(4).Sum(), 12);
                Assert.Equal(values.Skip(4 * row).Take(4).OrderByDescending(value => value), values.Skip(4 * row).Take(4));
            });
            return values;
        }
        // The weights are a softmax, so twice the temperature halves the logarithm of their ratios.
        double[] one = Weights(1), two = Weights(2);
        for (int row = 0; row < 9; row++)
            Assert.Equal(Math.Log(one[4 * row] / one[4 * row + 3]), 2 * Math.Log(two[4 * row] / two[4 * row + 3]), 9);
    }

    [Fact(Timeout = 60000)]
    public async Task ContextDropout_DropsNeighborsInTrainingOnly()
    {
        await Task.Yield();
        var (x, y) = Table(9);
        (double[] Before, double Loss) Run(double rate)
        {
            var options = Small();
            options.ContextDropoutRate = rate;
            var network = Classifier(options);
            network.SetCandidates(x, y);
            var before = Predicted(network, x);
            Assert.Equal(before, Predicted(network, x));
            network.Train(x, y);
            return (before, network.GetLastLoss());
        }
        var without = Run(0);
        var with = Run(0.5);
        Assert.Equal(without.Before, with.Before);
        Assert.NotEqual(without.Loss, with.Loss, 6);
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StepInParts_GivesTheSameWeightsAndKnownRows(bool streaming)
    {
        await Task.Yield();
        // No known rows are set, so each step also has to add its own rows to them.
        var (x, y) = Table(9);
        var whole = Classifier();
        var split = Classifier();
        for (int step = 0; step < 2; step++)
        {
            whole.Train(x, y);
            if (streaming)
                split.TrainWithTapeAccumulated([(Rows(x, 0, 1, 2, 3, 4), Rows(y, 0, 1, 2, 3, 4)), (Rows(x, 5, 6, 7, 8), Rows(y, 5, 6, 7, 8))]);
            else
                split.TrainWithGradientAccumulation(x, y, batchSize: 4);
        }
        Assert.Equal(9, split.CandidateCount);
        AssertClose(TrainedWeights(whole), TrainedWeights(split), 1e-9, "weights");
        AssertClose(Predicted(whole, x), Predicted(split, x), 1e-9, "output");
    }

    [Fact(Timeout = 60000)]
    public async Task MemorySettings_ChangeTheBlocksAndNotTheResult()
    {
        await Task.Yield();
        // A step on 4 of the 12 known rows encodes the other 8.
        var (x, y) = Table(12);
        ((int, bool)[] Blocks, double Loss, double[] Weights, double[] Output) Run(bool memoryEfficient, int candidateBatchSize)
        {
            var options = Small();
            (options.MemoryEfficient, options.CandidateBatchSize) = (memoryEfficient, candidateBatchSize);
            var network = Classifier(options);
            network.SetCandidates(x, y);
            network.Train(Rows(x, 0, 1, 2, 3), Rows(y, 0, 1, 2, 3));
            return (network.TrainingBlocks.ToArray(), network.GetLastLoss(), TrainedWeights(network), Predicted(network, x));
        }
        var plain = Run(false, 0);
        Assert.Equal(new[] { (8, true) }, plain.Blocks);

        void SameResult((int, bool)[] blocks, bool memoryEfficient, int candidateBatchSize)
        {
            var run = Run(memoryEfficient, candidateBatchSize);
            Assert.Equal(blocks, run.Blocks);
            Assert.Equal(plain.Loss, run.Loss, 12);
            AssertClose(plain.Weights, run.Weights, 1e-10, "weights");
            AssertClose(plain.Output, run.Output, 1e-10, "output");
        }
        SameResult([(5, true), (3, true)], false, 5);
        // Everything without gradients, then the four neighbours of each of the four rows with them.
        SameResult([(8, false), (16, true)], true, 0);
        SameResult([(5, false), (3, false), (16, true)], true, 5);
    }

    [Fact(Timeout = 60000)]
    public async Task ManyRows_ArePredictedOneByOne()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(30);
        network.SetCandidates(x, y);
        // More rows than go through the network at once.
        var many = Table(1100, first: 7).X;
        var together = Predicted(network, many);
        foreach (int row in new[] { 0, 1023, 1024, 1099 })
            AssertClose(together.Skip(3 * row).Take(3).ToArray(), Predicted(network, Rows(many, row)), 1e-10, $"row {row}");
        // New weights and new known rows count at once, although the keys of the known rows are kept between predictions.
        var weights = network.GetParameters();
        for (int i = 0; i < weights.Length; i++) weights[i] *= 1.1;
        network.SetParameters(weights);
        var changed = Classifier();
        changed.SetParameters(weights);
        changed.SetCandidates(x, y);
        AssertClose(Predicted(changed, x), Predicted(network, x), 1e-12, "new weights");
        network.SetCandidates(Rows(x, 0, 1, 2, 3), Rows(y, 1, 2, 0, 1));
        changed = Classifier();
        changed.SetParameters(weights);
        changed.SetCandidates(Rows(x, 0, 1, 2, 3), Rows(y, 1, 2, 0, 1));
        AssertClose(Predicted(changed, x), Predicted(network, x), 1e-12, "new known rows");
    }

    [Theory(Timeout = 60000)]
    [InlineData(NeuralNetworkTaskType.MultiLabelClassification, 2)]
    [InlineData(NeuralNetworkTaskType.Regression, 2)]
    [InlineData(NeuralNetworkTaskType.BinaryClassification, 1)]
    public async Task EveryTask_LearnsFromItsKnownRows(NeuralNetworkTaskType task, int outputs)
    {
        await Task.Yield();
        var x = Table(12).X;
        var y = new Tensor<double>([12, outputs]);
        for (int i = 0; i < 12; i++)
            for (int output = 0; output < outputs; output++) y[i, output] = (i % 3 + output) % 2;
        var network = new TabRNetwork<double>(Architecture(task, 3, outputs), Small());
        network.Train(x, y);
        double first = network.GetLastLoss();
        for (int i = 0; i < 60; i++) network.Train(x, y);
        Assert.True(network.GetLastLoss() < 0.3 * first, $"{first} -> {network.GetLastLoss()}");
        Assert.Throws<ArgumentException>(() => network.SetCandidates(x, new Tensor<double>([11, outputs])));
        Assert.Throws<ArgumentException>(() => network.SetCandidates(new Tensor<double>([12, 4]), y));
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
        x[4, 0] = code;
        Assert.Contains("Row 4, column 0", Assert.Throws<ArgumentException>(() => network.Predict(x)).Message);
        Assert.Contains("Row 4, column 0", Assert.Throws<ArgumentException>(() => network.Train(x, y)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<TabROptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [3]);
        Refused(o => o.BinaryColumns = [0]);
        Refused(o => o.BinaryColumns = [3]);
        Refused(o => o.NumNeighbors = 0);
        Refused(o => o.EmbeddingDimension = 0);
        Refused(o => o.BlockWidthMultiplier = 0.1);
        Refused(o => o.EncoderNumBlocks = -1);
        Refused(o => o.PredictorNumBlocks = -1);
        Refused(o => o.MixerNormalization = true); // without encoder blocks, as in the authors' code
        Refused(o => o.Normalization = (TabRNormalization)9);
        Refused(o => o.Activation = ActivationFunction.Softmax);
        Refused(o => o.NumericEmbedding = (TabRNumericEmbedding)9);
        Refused(o => o.NumFrequencies = 0);
        Refused(o => o.FrequencyInitScale = 0);
        Refused(o => o.NumericEmbeddingDimension = 0);
        Refused(o => o.DropoutRate = 1);
        Refused(o => o.BlockOutputDropoutRate = -0.1);
        Refused(o => o.ContextDropoutRate = 1);
        Refused(o => o.RetrievalTemperature = 0);
        Refused(o => o.LearningRate = 0);
        Refused(o => o.WeightDecay = -1);
        Refused(o => o.CandidateBatchSize = -1);
        Assert.Throws<NotSupportedException>(() => Classifier().GetFeatureImportance());
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before it looked anything up.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 3, outputSize: 3, layers:
            [
                new DenseLayer<double>(8, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(4, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new TabRNetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones(bool configureOptimizer)
    {
        var (x, y) = Table(24);
        var network = Classifier();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(network);
        if (configureOptimizer)
            builder = builder.ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 60, BatchSize = 8 }));
        var result = await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
        var probabilities = result.Predict(x);
        for (int i = 0; i < 24; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");

        // The rows it looks at travel with the weights.
        Assert.InRange(network.CandidateCount, 1, 24);
        var expected = Predicted(network, x);
        var restored = Classifier();
        restored.Deserialize(network.Serialize());
        var clone = Assert.IsType<TabRNetwork<double>>(network.Clone());
        foreach (var other in new[] { restored, clone })
        {
            Assert.Equal(network.CandidateCount, other.CandidateCount);
            AssertClose(expected, Predicted(other, x), 1e-12, "copy");
            other.Train(x, y);
        }
        AssertClose(expected, Predicted(network, x), 0, "original after training its copies");
    }
}
