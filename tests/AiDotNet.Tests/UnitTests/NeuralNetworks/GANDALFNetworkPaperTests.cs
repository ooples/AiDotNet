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
/// GANDALFNetwork against the authors' pytorch_tabular: outputs, losses and weights over three Adam steps. Fixture:
/// tools/reference-data/gandalf_reference.py.
/// </summary>
public class GANDALFNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("gandalf_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static GANDALFOptions<double> Small() => new()
    {
        NumStages = 2, CategoricalColumns = [1], CategoricalCardinalities = [3], Seed = 3, LearningRate = 1e-2,
    };

    // Three columns, the second of three categories; the class is the category.
    private static (Tensor<double> X, Tensor<double> Y) Table(int rows)
    {
        var x = new Tensor<double>([rows, 3]);
        var y = new Tensor<double>([rows, 3]);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            x[i, 1] = i % 3;
            x[i, 2] = Math.Cos(2 * i);
            y[i, i % 3] = 1;
        }
        return (x, y);
    }

    private static GANDALFNetwork<double> Classifier(GANDALFOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 3, 3), options ?? Small());

    public static TheoryData<int> Cases() => [.. Enumerable.Range(0, 5)];

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Network_ReproducesTheAuthorsOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int rows = Fixture.Value.GetProperty("rows").GetInt32(), columns = reference.GetProperty("columns").GetInt32();
        int outputs = reference.GetProperty("outputs").GetInt32(), virtualBatch = reference.GetProperty("virtualBatch").GetInt32();
        var options = new GANDALFOptions<double>
        {
            NumStages = reference.GetProperty("stages").GetInt32(),
            UseInputBatchNorm = reference.GetProperty("norm").GetBoolean(),
            VirtualBatchSize = virtualBatch > 0 ? virtualBatch : null,
            InitialFeatureSparsity = reference.GetProperty("sparsity").GetDouble(),
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            CategoricalEmbeddingDimensions = Integers(reference.GetProperty("widths")),
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
        };
        var task = reference.GetProperty("regression").GetBoolean()
            ? NeuralNetworkTaskType.Regression : NeuralNetworkTaskType.MultiClassClassification;
        var network = new GANDALFNetwork<double>(Architecture(task, columns, outputs), options);
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));
        var x = new Tensor<double>([rows, columns], new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>([rows, outputs], new Vector<double>(Values(reference.GetProperty("target"))));

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
        // Predictions after training also depend on the running statistics of the batch norm.
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreTheAuthors()
    {
        await Task.Yield();
        // GANDALFConfig and ModelConfig of pytorch_tabular.
        var options = new GANDALFOptions<double>();
        Assert.Equal((6, 0.0, 0.3, true), (options.NumStages, options.DropoutRate, options.InitialFeatureSparsity, options.LearnSparsity));
        Assert.Equal((true, 0.0, 1e-3, 0.0), (options.UseInputBatchNorm, options.EmbeddingDropoutRate, options.LearningRate, options.MaxGradNorm));
        Assert.Null(options.VirtualBatchSize);
        Assert.Null(options.CategoricalEmbeddingDimensions);
        // min(50, (categories + 1) // 2)
        Assert.Equal(new[] { 1, 2, 3, 50 }, TabularFeatureEncoderLayer<double>.ResolveEmbeddingDimensions([2, 3, 6, 400], null));
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_HaveTheAuthorsDistributions()
    {
        await Task.Yield();
        const int categories = 200, width = 50, features = width + 14;
        var options = new GANDALFOptions<double> { NumStages = 1, CategoricalCardinalities = [categories], Seed = 9 };
        double[] Build() => TrainedWeights(new GANDALFNetwork<double>(
            Architecture(NeuralNetworkTaskType.Regression, 15, 40), options.Clone()));
        var weights = Build();
        Assert.Equal(weights, Build());
        int position = 0;
        double[] Next(int count) => weights.Skip((position += count) - count).Take(count).ToArray();
        AssertDeviation(Next(categories * width), 1.0);
        Assert.All(Next(14), scale => Assert.Equal(1.0, scale));
        Assert.All(Next(14), shift => Assert.Equal(0.0, shift));
        // One Beta distribution per stage, and the sparsity at which 30% of the features are ignored.
        var masks = Next(features);
        Assert.All(masks, mask => Assert.InRange(mask, 0.0, 1.0));
        Assert.Equal(GandalfGFLULayer<double>.InitialSparsity(masks, 0.3), Next(1)[0], 12);
        // PyTorch's linear layers: weights and biases uniform within 1 / sqrt(inputs).
        double bound = 1 / Math.Sqrt(2 * features);
        foreach (int outputs in new[] { 2 * features, features })
        {
            var linear = Next(2 * features * outputs);
            AssertDeviation(linear, bound / Math.Sqrt(3));
            Assert.InRange(linear.Max(), 0.98 * bound, bound);
            Assert.InRange(Next(outputs).Max(Math.Abs), 0.5 * bound, bound);
        }
        // The head: normal weights for a ReLU, uniform biases, and an offset between 0 and 1.
        AssertDeviation(Next(features * 40), Math.Sqrt(2.0 / features));
        Assert.InRange(Next(40).Max(Math.Abs), 0.5 / Math.Sqrt(features), 1 / Math.Sqrt(features));
        var offset = Next(40);
        Assert.InRange(offset.Min(), 0.0, 0.2);
        Assert.InRange(offset.Max(), 0.8, 1.0);
        Assert.Equal(weights.Length, position);
    }

    private static void AssertDeviation(double[] values, double deviation)
    {
        Assert.InRange(values.Average(), -0.08 * deviation, 0.08 * deviation);
        Assert.InRange(Math.Sqrt(values.Average(v => v * v)), 0.94 * deviation, 1.06 * deviation);
    }

    [Theory(Timeout = 60000)]
    [InlineData(3.0)]
    [InlineData(-1.0)]
    [InlineData(0.5)]
    public async Task InvalidCategory_IsRefusedWithItsRowAndColumn(double code)
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(6);
        x[4, 1] = code;
        Assert.Contains("Row 4, column 1", Assert.Throws<ArgumentException>(() => network.Predict(x)).Message);
        Assert.Contains("Row 4, column 1", Assert.Throws<ArgumentException>(() => network.Train(x, y)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<GANDALFOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [3]);
        Refused(o => o.NumStages = 0);
        Refused(o => o.DropoutRate = 1);
        Refused(o => o.InitialFeatureSparsity = 1.1);
        Refused(o => o.VirtualBatchSize = 1);
        Refused(o => o.CategoricalEmbeddingDimensions = [2, 2]);
        Refused(o => o.EmbeddingDropoutRate = -0.1);
        Refused(o => o.LearningRate = 0);
    }

    private static void AssertPredictsTheCategory(Tensor<double> probabilities)
    {
        for (int i = 0; i < probabilities.Shape[0]; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");
    }

    [Fact(Timeout = 60000)]
    public async Task EveryPartTogether_LearnsTheCategoryAndRanksItFirst()
    {
        await Task.Yield();
        var options = Small();
        options.DropoutRate = 0.05;
        options.EmbeddingDropoutRate = 0.05;
        options.VirtualBatchSize = 12;
        options.CategoricalEmbeddingDimensions = [4];
        var network = Classifier(options);
        var (x, y) = Table(24);
        for (int i = 0; i < 200; i++) network.Train(x, y);
        AssertPredictsTheCategory(network.Predict(x));

        var importance = network.GetFeatureImportance();
        Assert.Equal(new[] { "feature_0", "feature_1", "feature_2" }, importance.Keys);
        // The masks of a stage sum to 1 over the six features, of which the category has four.
        Assert.Equal(2.0, importance["feature_0"] + importance["feature_2"] + 4 * importance["feature_1"], 9);
        Assert.All(importance.Values, value => Assert.InRange(value, 0.0, 2.0));
    }

    [Fact(Timeout = 60000)]
    public async Task FixedSparsity_StaysAsItStarted()
    {
        await Task.Yield();
        var options = Small();
        var learned = Classifier(options.Clone());
        options.LearnSparsity = false;
        var network = Classifier(options);
        Assert.Equal(TrainedWeights(learned).Length - 2, TrainedWeights(network).Length);

        // The parameter vector also holds what is not trained: the sparsities and the statistics of the batch norm.
        double[] Untrained() => network.Layers[1].GetParameters().ToArray().Skip(2 * 4).Take(2).ToArray();
        var before = Untrained();
        Assert.All(before, sparsity => Assert.InRange(sparsity, 0.0, 1.0));
        var (x, y) = Table(12);
        for (int i = 0; i < 5; i++) network.Train(x, y);
        Assert.Equal(before, Untrained());
    }

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Regression_StartsFromTheMeanOfTheFirstBatchOnly(bool start)
    {
        await Task.Yield();
        var options = Small();
        options.StartFromTargetMean = start;
        options.LearningRate = 1e-6;
        var network = new GANDALFNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 3, 1), options);
        var x = Table(8).X;
        var y = new Tensor<double>([8, 1]);
        for (int i = 0; i < 8; i++) y[i, 0] = 996.5 + i;

        double Offset(GANDALFNetwork<double> of) => of.Layers.OfType<OutputOffsetLayer<double>>().Single().GetParameters()[0];
        network.Train(x, y);
        if (start) Assert.Equal(1000.0, Offset(network), 4);
        else Assert.InRange(Offset(network), 0.0, 1.0);

        // Training that continues after loading keeps the offset it has.
        var restored = new GANDALFNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 3, 1), options.Clone());
        restored.Deserialize(network.Serialize());
        double kept = Offset(restored);
        for (int i = 0; i < 8; i++) y[i, 0] = 0;
        restored.Train(x, y);
        Assert.Equal(kept, Offset(restored), 4);
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Regression_AccumulationTakesTheFullBatchMeanOnce(bool streaming)
    {
        await Task.Yield();
        var options = Small();
        options.StartFromTargetMean = true;
        options.LearningRate = 1e-6;
        var network = new GANDALFNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 3, 2), options);
        var x = Table(8).X;
        var y = new Tensor<double>([8, 2]);
        for (int i = 0; i < 8; i++)
        {
            y[i, 0] = 996.5 + i;
            y[i, 1] = 27.0 - 2 * i;
        }

        Tensor<double> Half(int first) => new([4, 2], new Vector<double>(y.ToArray().Skip(2 * first).Take(8).ToArray()));

        var offset = network.Layers.OfType<OutputOffsetLayer<double>>().Single();
        if (streaming)
            network.TrainWithTapeAccumulated([(Table(4).X, Half(0)), (Table(4).X, Half(4))]);
        else
            network.TrainWithGradientAccumulation(x, y, batchSize: 3);
        Assert.Equal(1000.0, offset.GetParameters()[0], 4);
        Assert.Equal(20.0, offset.GetParameters()[1], 4);

        network.Train(x, new Tensor<double>([8, 2]));
        Assert.Equal(1000.0, offset.GetParameters()[0], 4);
        Assert.Equal(20.0, offset.GetParameters()[1], 4);
    }

    private sealed class RegressionProbe : GANDALFNetwork<double>
    {
        internal RegressionProbe()
            : base(GANDALFNetworkPaperTests.Architecture(NeuralNetworkTaskType.Regression, 3, 2), Small()) { }

        internal void StartStep(Tensor<double> input, Tensor<double> target) => OnTrainingStepStarting(input, target);
    }

    [Fact]
    public void Regression_InvalidTargetLeavesMeanInitializationAvailable()
    {
        var network = new RegressionProbe();
        var x = Table(3).X;
        var offset = network.Layers.OfType<OutputOffsetLayer<double>>().Single();
        var initial = offset.GetParameters().ToArray();
        network.StartStep(x, new Tensor<double>([3, 1]));
        Assert.Equal(initial, offset.GetParameters().ToArray());

        network.StartStep(x, new Tensor<double>([3, 2], new Vector<double>([2, 4, 10, 8, 6, 3])));
        Assert.Equal(new[] { 6.0, 5.0 }, offset.GetParameters().ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task GhostBatchNorm_NormalizesUnevenChunksAsTorchChunk()
    {
        await Task.Yield();
        var norm = new GhostBatchNormalization<double>(1, virtualBatchSize: 3, momentum: 0.5, epsilon: 1e-12);
        var output = norm.Forward(new Tensor<double>([6, 1], new Vector<double>([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])));
        double unit = Math.Sqrt(1.5);
        AssertClose([-unit, 0, unit, -unit, 0, unit], output.ToVector().ToArray(), 1e-9, "chunks");
        // Two updates with rate 0.5: means 2 and 20 from 0; unbiased variances 1 and 100 from 1.
        AssertClose([10.5], norm.RunningMean.ToArray(), 1e-12, "running mean");
        AssertClose([50.5], norm.RunningVar.ToArray(), 1e-12, "running variance");

        // Five rows in chunks of 3 and 2.
        output = norm.Forward(new Tensor<double>([5, 1], new Vector<double>([1.0, 2.0, 3.0, 5.0, 9.0])));
        AssertClose([-unit, 0, unit, -1, 1], output.ToVector().ToArray(), 1e-9, "uneven chunks");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void Gflu_RefusesEarlierProjectionOrderBeforeRebinding(int stage)
    {
        static ParameterLayoutNode Layout(LayerBase<double> layer)
        {
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
                layer.WriteParameterLayout(writer);
            stream.Position = 0;
            using var reader = new BinaryReader(stream);
            return ParameterLayoutNode.Read(reader);
        }

        var layer = new GandalfGFLULayer<double>(3, 2);
        var x = Table(4).X;
        var before = layer.Forward(x).ToArray();
        var layout = Layout(layer);
        layer.ApplyParameterLayout(layout); // The current layout is valid.

        // These are the child layers a custom network stored previously. The square gate
        // matrix alone cannot tell us the saved orientation of either projection.
        layout.Children[2 * stage] = Layout(new FullyConnectedLayer<double>(6, 6));
        layout.Children[2 * stage + 1] = Layout(new FullyConnectedLayer<double>(6, 3));
        var error = Assert.Throws<InvalidDataException>(() => layer.ApplyParameterLayout(layout));
        Assert.Contains("GandalfGFLULayer", error.Message);
        Assert.Contains("FullyConnectedLayer", error.Message);
        Assert.Equal(before, layer.Forward(x).ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before it followed the authors' code.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 3, outputSize: 3, layers:
            [
                new GandalfGFLULayer<double>(3, 2),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new GANDALFNetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var options = Small();
        options.VirtualBatchSize = 12;
        options.LearnSparsity = false;
        var network = Classifier(options);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 80 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        AssertPredictsTheCategory(result.Predict(x));

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Classifier(options.Clone());
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
        // The restored network keeps its column description.
        x[0, 1] = 3;
        Assert.Throws<ArgumentException>(() => restored.Predict(x));
    }
}
