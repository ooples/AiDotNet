using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// FTTransformerNetwork against the authors' rtdl_revisiting_models package: outputs, losses and weights over three AdamW
/// steps. Fixture: tools/reference-data/ft_transformer_reference.py.
/// </summary>
public class FTTransformerNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "ft_transformer_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative))).RootElement;
    });

    private static double[] Values(JsonElement element) => element.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Integers(JsonElement element) => element.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static FTTransformerOptions<double> Small() => new()
    {
        EmbeddingDimension = 8, NumHeads = 2, NumLayers = 2, CategoricalColumns = [1], CategoricalCardinalities = [3], Seed = 3,
        AttentionDropoutRate = 0, FeedForwardDropoutRate = 0, LearningRate = 1e-2,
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

    private static FTTransformerNetwork<double> Classifier(FTTransformerOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 3, 3), options ?? Small());

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]:G12}, got {actual[i]:G12}");
    }

    public static TheoryData<int> Cases() => [.. Enumerable.Range(0, 6)];

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Network_ReproducesTheAuthorsOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        int rows = Fixture.Value.GetProperty("rows").GetInt32();
        int columns = reference.GetProperty("columns").GetInt32(), outputs = reference.GetProperty("outputs").GetInt32();
        double ratio = reference.GetProperty("ratio").GetDouble();
        var options = new FTTransformerOptions<double>
        {
            EmbeddingDimension = 8,
            NumHeads = reference.GetProperty("heads").GetInt32(),
            NumLayers = reference.GetProperty("blocks").GetInt32(),
            FeedForwardMultiplier = 1.5,
            FeedForwardActivation = reference.GetProperty("activation").GetString() == "ReLU"
                ? TabularFeedForwardActivation.ReLU : TabularFeedForwardActivation.ReGLU,
            AttentionDropoutRate = 0,
            FeedForwardDropoutRate = 0,
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            KeyValueCompressionRatio = ratio > 0 ? ratio : null,
            ShareKeyValueCompression = reference.GetProperty("shared").GetBoolean(),
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
            WeightDecay = Fixture.Value.GetProperty("decay").GetDouble(),
        };
        var task = reference.GetProperty("task").GetString() switch
        {
            "multiclass" => NeuralNetworkTaskType.MultiClassClassification,
            "multilabel" => NeuralNetworkTaskType.MultiLabelClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            "regression" => NeuralNetworkTaskType.Regression,
            var other => throw new InvalidDataException(other),
        };
        var network = new FTTransformerNetwork<double>(Architecture(task, columns, outputs), options);
        network.SetParameters(new Vector<double>(Values(reference.GetProperty("weights"))));
        var x = new Tensor<double>([rows, columns], new Vector<double>(Values(reference.GetProperty("x"))));
        var target = new Tensor<double>([rows, outputs], new Vector<double>(Values(reference.GetProperty("target"))));

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), network.GetParameters().ToArray(), 1e-7, "weights after three steps");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreTheAuthors()
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("defaults");
        var options = new FTTransformerOptions<double>();
        Assert.Equal(reference.GetProperty("n_blocks").GetInt32(), options.NumLayers);
        Assert.Equal(reference.GetProperty("d_block").GetInt32(), options.EmbeddingDimension);
        Assert.Equal(reference.GetProperty("attention_n_heads").GetInt32(), options.NumHeads);
        Assert.Equal(reference.GetProperty("attention_dropout").GetDouble(), options.AttentionDropoutRate);
        Assert.Equal(reference.GetProperty("ffn_d_hidden_multiplier").GetDouble(), options.FeedForwardMultiplier);
        Assert.Equal(reference.GetProperty("ffn_dropout").GetDouble(), options.FeedForwardDropoutRate);
        Assert.Equal(reference.GetProperty("residual_dropout").GetDouble(), options.ResidualDropoutRate);
        Assert.Equal((256, 1e-4, 1e-5, 0.0), (options.FeedForwardDimension, options.LearningRate, options.WeightDecay, options.MaxGradNorm));
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_HaveTheAuthorsRanges()
    {
        await Task.Yield();
        var options = new FTTransformerOptions<double> { NumLayers = 1, Seed = 9 };
        var weights = new FTTransformerNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 10, 1), options).GetParameters().ToArray();
        const int d = 192, tokens = 21 * d;
        // [CLS], ten weight and ten bias rows, then the query matrix: all uniform within 1/sqrt(d); its bias is zero.
        AssertUniform(weights.Take(tokens).ToArray(), 1 / Math.Sqrt(d));
        AssertUniform(weights.Skip(tokens).Take(d * d).ToArray(), 1 / Math.Sqrt(d));
        Assert.All(weights.Skip(tokens + d * d).Take(d), bias => Assert.Equal(0.0, bias));
    }

    private static void AssertUniform(double[] values, double bound)
    {
        Assert.InRange(values.Max(), 0.99 * bound, bound);
        Assert.InRange(values.Min(), -bound, -0.99 * bound);
        Assert.InRange(values.Average(), -0.05 * bound, 0.05 * bound);
        Assert.InRange(values.Average(v => v * v), 0.31 * bound * bound, 0.36 * bound * bound);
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
        x[4, 1] = code;
        Assert.Contains("Row 4, column 1", Assert.Throws<ArgumentException>(() => network.Predict(x)).Message);
        Assert.Contains("Row 4, column 1", Assert.Throws<ArgumentException>(() => network.Train(x, y)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<FTTransformerOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [3]);
        Refused(o => o.CategoricalColumns = [0, 1]);
        Refused(o => { o.CategoricalColumns = [1, 1]; o.CategoricalCardinalities = [3, 3]; });
        Refused(o => o.CategoricalCardinalities = [0]);
        Refused(o => o.NumHeads = 3);
        Refused(o => o.AttentionDropoutRate = 1);
        Refused(o => o.KeyValueCompressionRatio = 1);
        Refused(o => o.ShareKeyValueCompression = true);
    }

    [Theory(Timeout = 60000)]
    [InlineData(true, TabularFeedForwardActivation.GEGLU)]
    [InlineData(false, TabularFeedForwardActivation.ReGLU)]
    [InlineData(false, TabularFeedForwardActivation.GELU)]
    public async Task EveryNormAndActivation_LearnsTheCategory(bool preNorm, TabularFeedForwardActivation activation)
    {
        await Task.Yield();
        var options = Small();
        options.UsePreLayerNorm = preNorm;
        options.FeedForwardActivation = activation;
        var network = Classifier(options);
        var (x, y) = Table(12);
        for (int i = 0; i < 80; i++) network.Train(x, y);
        AssertPredictsTheCategory(network.Predict(x));
    }

    private static void AssertPredictsTheCategory(Tensor<double> probabilities)
    {
        for (int i = 0; i < probabilities.Shape[0]; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");
    }

    [Fact]
    public void Tokenizer_ForwardUsesReboundEmbeddingTensors()
    {
        // A copy-on-write clone installs new handles for all five tensors at once.
        var layer = new TabularTokenizerLayer<double>(3, 1, [1], [3], prependClassToken: true);
        var replacements = layer.GetTrainableParameters().Select((old, i) =>
        {
            var tensor = new Tensor<double>(old.Shape.ToArray());
            tensor.AsWritableSpan().Fill(i + 1);
            return tensor;
        }).ToArray();
        layer.SetTrainableParameters(replacements);

        // Class token, two numerical columns (2*x + 3), then the category embedding plus its bias (4 + 5).
        var row = new Tensor<double>([1, 3], new Vector<double>(new[] { 2.0, 1.0, 4.0 }));
        Assert.Equal(new[] { 1.0, 7.0, 11.0, 9.0 }, layer.Forward(row).ToArray());
    }

    [Fact]
    public void AttentionImportance_MapsNumericAndCategoricalTokensBackToTableOrder()
    {
        var options = Small();
        options.EmbeddingDimension = 2;
        options.NumHeads = 1;
        options.NumLayers = 1;
        options.UseNumericalBias = false;
        options.UseCategoricalBias = false;
        using var network = Classifier(options);
        network.SetParameters(new Vector<double>(Enumerable.Repeat(0.5, network.GetParameters().Length).ToArray()));
        var row = new Tensor<double>([1, 3], new Vector<double>(new[] { 0.0, 1.0, 3.0 }));

        // All weights and projection biases are 1/2. The class query is (1, 1). In table order
        // the keys are (0.5, 0.5), (1, 1) and (2, 2). The extra class key (1, 1) also enters the softmax.
        double scale = Math.Sqrt(2);
        double first = Math.Exp(0.5 * scale), category = Math.Exp(scale), last = Math.Exp(2 * scale);
        double denominator = first + category + last + Math.Exp(scale);
        var expected = new[] { first / denominator, category / denominator, last / denominator };
        AssertClose(expected, network.GetAttentionFeatureImportance(row).ToArray(), 1e-12, "table-order attention");
    }

    [Theory]
    [InlineData(1)] // Before the first attention block.
    [InlineData(2)] // Between the two attention blocks.
    public void AttentionImportance_RejectsCustomLayersEvenWithTheDefaultTokenizer(int position)
    {
        var options = Small();
        var layers = LayerHelper<double>.CreateDefaultFTTransformerLayers(
            Architecture(NeuralNetworkTaskType.MultiClassClassification, 3, 3), options).ToList();
        layers.Insert(position, new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()));
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: 3, outputSize: 3, layers: layers);
        using var network = new FTTransformerNetwork<double>(architecture, options);
        Assert.Throws<InvalidOperationException>(() => network.GetAttentionFeatureImportance(Table(2).X));
    }

    [Fact(Timeout = 60000)]
    public async Task AttentionImportance_AfterTrainingSumsToAtMostOne()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(12);
        for (int i = 0; i < 40; i++) network.Train(x, y);
        var importance = network.GetAttentionFeatureImportance(x).ToArray();
        Assert.Equal(3, importance.Length);
        Assert.All(importance, value => Assert.InRange(value, 0.0, 1.0));
        Assert.InRange(importance.Sum(), double.Epsilon, 1.0);
        Assert.Throws<NotSupportedException>(() => network.GetFeatureImportance());

        var compressed = Small();
        compressed.KeyValueCompressionRatio = 0.5;
        Assert.Throws<InvalidOperationException>(() => Classifier(compressed).GetAttentionFeatureImportance(x));
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before it followed the authors' code.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 3, outputSize: 3, layers:
            [
                new FeatureTokenizerLayer<double>(3, 8), new PrependCLSTokenLayer<double>(8), new TransformerEncoderLayer<double>(2, 32),
                new SequenceTokenSliceLayer<double>(SequenceTokenSliceLayer<double>.Position.First),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new FTTransformerNetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task MaxGradNormOfOne_ClipsAlsoWhenTheOptimizerDoesNot()
    {
        await Task.Yield();
        var (x, _) = Table(6);
        var y = new Tensor<double>(Enumerable.Repeat(1e4, 6).ToArray(), [6, 1]);
        Assert.True(StepLength(0.0) > 10);
        Assert.InRange(StepLength(1.0), 0.99, 1.0 + 1e-9);

        // With a rate of 1, a step of plain gradient descent is as long as the clipped gradient.
        double StepLength(double norm)
        {
            var options = Small();
            options.MaxGradNorm = norm;
            var network = new FTTransformerNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, x.Shape[1], 1), options,
                new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    { InitialLearningRate = 1.0, UseAdaptiveLearningRate = false, EnableGradientClipping = false }));
            network.Predict(x);
            var before = network.GetParameters().ToArray();
            network.Train(x, y);
            return Math.Sqrt(before.Zip(network.GetParameters().ToArray(), (a, b) => (a - b) * (a - b)).Sum());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var network = Classifier();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 60 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var expected = result.Predict(x);
        AssertPredictsTheCategory(expected);

        var restored = Classifier();
        restored.Deserialize(network.Serialize());
        AssertClose(network.Predict(x).ToVector().ToArray(), restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(network.Predict(x).ToVector().ToArray(), network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
        // The restored network keeps its column description.
        x[0, 1] = 3;
        Assert.Throws<ArgumentException>(() => restored.Predict(x));
    }
}
