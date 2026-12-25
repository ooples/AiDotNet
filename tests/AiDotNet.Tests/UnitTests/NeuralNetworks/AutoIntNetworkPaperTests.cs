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
/// AutoIntNetwork against the authors' TensorFlow code: outputs, losses and weights over three Adam steps. Fixture:
/// tools/reference-data/autoint_reference.py.
/// </summary>
public class AutoIntNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("autoint_reference.json");

    [Theory]
    [InlineData(-0.1)]
    [InlineData(double.NaN)]
    [InlineData(1.0)]
    [InlineData(double.PositiveInfinity)]
    public void LayerConstructors_RejectInvalidOptionalDropoutRates(double rate)
    {
        Assert.Throws<ArgumentOutOfRangeException>("embeddingDropoutRate",
            () => new AutoIntLayer<double>(3, 1, embeddingDropoutRate: rate));
        Assert.Throws<ArgumentOutOfRangeException>("deepDropoutRate",
            () => new AutoIntLayer<double>(3, 1, deepHiddenDimensions: [4], deepDropoutRate: rate));
        Assert.Throws<ArgumentOutOfRangeException>("deepDropoutRate",
            () => new AutoIntLayer<double>(3, 1, deepDropoutRate: rate));
        Assert.Throws<ArgumentOutOfRangeException>("dropoutRate",
            () => new TabularFeatureEncoderLayer<double>(3, dropoutRate: rate));
    }

    [Fact]
    public void LayerConstructors_AcceptZeroToDisableDropout()
    {
        _ = new AutoIntLayer<double>(3, 1, embeddingDropoutRate: 0, deepHiddenDimensions: [4], deepDropoutRate: 0);
        _ = new TabularFeatureEncoderLayer<double>(3, dropoutRate: 0);
    }

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static AutoIntOptions<double> Small() => new()
    {
        EmbeddingDimension = 6, NumHeads = 2, AttentionDimension = 4, NumLayers = 2, CategoricalColumns = [1],
        CategoricalCardinalities = [3], Seed = 3, LearningRate = 1e-2,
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

    private static AutoIntNetwork<double> Classifier(AutoIntOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 3, 3), options ?? Small());

    public static TheoryData<int> Cases() => [.. Enumerable.Range(0, 6)];

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Network_ReproducesTheAuthorsOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int rows = Fixture.Value.GetProperty("rows").GetInt32(), columns = reference.GetProperty("columns").GetInt32();
        int[] deep = Integers(reference.GetProperty("deep"));
        var options = new AutoIntOptions<double>
        {
            EmbeddingDimension = Fixture.Value.GetProperty("embedding").GetInt32(),
            NumLayers = reference.GetProperty("blocks").GetInt32(),
            NumHeads = reference.GetProperty("heads").GetInt32(),
            AttentionDimension = reference.GetProperty("width").GetInt32(),
            UseResidual = reference.GetProperty("residual").GetBoolean(),
            UseFirstOrderTerm = reference.GetProperty("firstOrder").GetBoolean(),
            DeepHiddenDimensions = deep.Length > 0 ? deep : null,
            UseDeepBatchNorm = reference.GetProperty("norm").GetBoolean(),
            DeepDropoutRate = 0,
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
        };
        var task = reference.GetProperty("task").GetString() == "regression"
            ? NeuralNetworkTaskType.Regression : NeuralNetworkTaskType.BinaryClassification;
        var network = new AutoIntNetwork<double>(Architecture(task, columns, 1), options);
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));
        var x = new Tensor<double>([rows, columns], new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>([rows, 1], new Vector<double>(Values(reference.GetProperty("target"))));

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePapers()
    {
        await Task.Yield();
        // Section 5.1.4: embedding 16, three interacting layers, two heads of 32 units, no dropout on the large data sets.
        // The rate and the settings of the optional parts are the defaults of the authors' train.py.
        var options = new AutoIntOptions<double>();
        Assert.Equal((16, 3, 2, 32), (options.EmbeddingDimension, options.NumLayers, options.NumHeads, options.AttentionDimension));
        Assert.Equal((true, false, false), (options.UseResidual, options.UseFirstOrderTerm, options.UseDeepBatchNorm));
        Assert.Equal((0.0, 0.0, 0.5), (options.AttentionDropoutRate, options.EmbeddingDropoutRate, options.DeepDropoutRate));
        Assert.Equal((1e-3, 0.995, 0.0), (options.LearningRate, options.DeepBatchNormDecay, options.MaxGradNorm));
        Assert.Null(options.DeepHiddenDimensions);
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_HaveTheAuthorsDistributions()
    {
        await Task.Yield();
        var options = new AutoIntOptions<double> { EmbeddingDimension = 64, NumLayers = 1, AttentionDimension = 64, Seed = 9 };
        var weights = new AutoIntNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 40, 1), options).GetParameters().ToArray();
        const int embeddings = 40 * 64, query = 64 * 128;
        AssertDeviation(weights.Take(embeddings).ToArray(), 0.01);
        var projection = weights.Skip(embeddings).Take(query).ToArray();
        double bound = Math.Sqrt(6.0 / (64 + 128));
        Assert.InRange(projection.Max(), 0.98 * bound, bound);
        Assert.InRange(projection.Min(), -bound, -0.98 * bound);
        AssertDeviation(projection, bound / Math.Sqrt(3));
        Assert.All(weights.Skip(embeddings + query).Take(128), bias => Assert.Equal(0.0, bias));
        // The output layer comes last: 40 columns of 128 values, and its bias.
        AssertDeviation(weights.Skip(weights.Length - 1 - 40 * 128).Take(40 * 128).ToArray(), Math.Sqrt(2.0 / (40 * 128 + 1)));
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
        void Refused(Action<AutoIntOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [3]);
        Refused(o => o.AttentionDimension = 0);
        Refused(o => o.EmbeddingDropoutRate = 1);
        Refused(o => o.DeepHiddenDimensions = [4, 0]);
        Refused(o => o.UseDeepBatchNorm = true);
        Refused(o => o.DeepBatchNormDecay = 1);
    }

    private static void AssertPredictsTheCategory(Tensor<double> probabilities)
    {
        for (int i = 0; i < probabilities.Shape[0]; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");
    }

    [Fact(Timeout = 60000)]
    public async Task EveryPartTogether_LearnsTheCategory()
    {
        await Task.Yield();
        var options = Small();
        options.UseFirstOrderTerm = true;
        options.DeepHiddenDimensions = [8, 8];
        options.UseDeepBatchNorm = true;
        options.DeepBatchNormDecay = 0.9;
        options.DeepDropoutRate = 0.1;
        options.AttentionDropoutRate = 0.1;
        options.EmbeddingDropoutRate = 0.1;
        var network = Classifier(options);
        var (x, y) = Table(24);
        for (int i = 0; i < 200; i++) network.Train(x, y);
        AssertPredictsTheCategory(network.Predict(x));
    }

    [Fact(Timeout = 60000)]
    public async Task AttentionMaps_AreInTableOrderAndRowsSumToOne()
    {
        await Task.Yield();
        var options = Small();
        var network = Classifier(options);
        var (x, y) = Table(12);
        for (int i = 0; i < 40; i++) network.Train(x, y);
        var maps = network.GetAttentionMaps(x);
        Assert.Equal(2, maps.Length);
        foreach (var map in maps)
        {
            Assert.Equal(new[] { 3, 3 }, map.Shape.ToArray());
            for (int i = 0; i < 3; i++) Assert.Equal(1.0, map[i, 0] + map[i, 1] + map[i, 2], 10);
        }

        // Training can leave a head's ReLU projections at zero. Give every weight and projection
        // bias a known value so both axes of the first map have an exact, nonuniform reference.
        const double weight = 0.25;
        SetTrainedWeights(network, Enumerable.Repeat(weight, TrainedWeights(network).Length).ToArray());
        var first = network.GetAttentionMaps(new Tensor<double>([1, 3]))[0];

        // The two numeric tokens are zero, while the category token has equal channels.
        // Within each head, subtracting the numeric key score leaves this logit gap.
        double category = weight + options.EmbeddingDimension * weight * weight;
        for (int row = 0; row < 3; row++)
        {
            double query = row == 1 ? category : weight;
            double ratio = Math.Exp(Math.Sqrt(options.AttentionDimension) * query * (category - weight));
            for (int column = 0; column < 3; column++)
                Assert.Equal((column == 1 ? ratio : 1.0) / (ratio + 2.0), first[row, column], 10);
        }
        Assert.Throws<NotSupportedException>(() => network.GetFeatureImportance());
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before it followed the authors' code.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 3, outputSize: 3, layers:
            [
                new FeatureTokenizerLayer<double>(3, 6), new TransformerEncoderLayer<double>(2, 24), new FlattenLayer<double>(),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new AutoIntNetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var options = Small();
        options.UseFirstOrderTerm = true;
        options.DeepHiddenDimensions = [8];
        options.DeepDropoutRate = 0;
        options.UseDeepBatchNorm = true;
        options.DeepBatchNormDecay = 0.9;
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
