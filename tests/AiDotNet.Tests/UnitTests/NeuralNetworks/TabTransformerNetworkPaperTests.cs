using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Models.Results;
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
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// TabTransformerNetwork against a torch model written from the paper (the authors published no code) and against the
/// tab-transformer-pytorch package: outputs, losses and weights over three AdamW steps. Fixture:
/// tools/reference-data/tab_transformer_reference.py.
/// </summary>
public class TabTransformerNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("tab_transformer_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static TabTransformerOptions<double> Small() => new()
    {
        EmbeddingDimension = 8, NumHeads = 2, NumLayers = 1, CategoricalColumns = [0, 2], CategoricalCardinalities = [3, 3],
        Seed = 3, LearningRate = 1e-2,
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

    private static TabTransformerNetwork<double> Classifier(TabTransformerOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 4, 3), options ?? Small());

    public static TheoryData<int> Cases() => [.. Enumerable.Range(0, 5)];

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task Network_ReproducesTheReferenceOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var fixture = Fixture.Value;
        var reference = fixture.GetProperty("cases")[index];
        int rows = fixture.GetProperty("rows").GetInt32(), columns = reference.GetProperty("columns").GetInt32();
        int outputs = reference.GetProperty("outputs").GetInt32();
        bool paper = reference.GetProperty("paper").GetBoolean();
        var options = new TabTransformerOptions<double>
        {
            EmbeddingDimension = fixture.GetProperty("width").GetInt32(),
            NumHeads = fixture.GetProperty("heads").GetInt32(),
            NumLayers = fixture.GetProperty("layers").GetInt32(),
            HeadMultipliers = Integers(fixture.GetProperty("hidden")),
            ColumnEmbedding = (TabularColumnEmbedding)Enum.Parse(
                typeof(TabularColumnEmbedding), reference.GetProperty("columnEmbedding").GetString() ?? ""),
            AttentionDropoutRate = 0, FeedForwardDropoutRate = 0, ResidualDropoutRate = 0,
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            LearningRate = fixture.GetProperty("rate").GetDouble(),
            WeightDecay = fixture.GetProperty("decay").GetDouble(),
        };
        if (!paper)
        {
            options.AddMissingCategory = false;
            options.UsePreLayerNorm = true;
            options.UseProjectionBias = false;
            options.HeadDimension = fixture.GetProperty("headWidth").GetInt32();
            options.FeedForwardActivation = TabularFeedForwardActivation.GEGLU;
            options.HeadActivation = ActivationFunction.ReLU;
            options.UseHeadBatchNorm = false;
        }
        var task = reference.GetProperty("task").GetString() switch
        {
            "classes" => NeuralNetworkTaskType.MultiClassClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            "labels" => NeuralNetworkTaskType.MultiLabelClassification,
            _ => NeuralNetworkTaskType.Regression,
        };
        var network = new TabTransformerNetwork<double>(Architecture(task, columns, outputs), options);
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
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePapers()
    {
        await Task.Yield();
        // Huang et al. 2020, sections 2 and 3 and appendix B.
        var options = new TabTransformerOptions<double>();
        Assert.Equal((32, 8, 6, 128), (options.EmbeddingDimension, options.NumHeads, options.NumLayers, options.FeedForwardDimension));
        Assert.Equal((TabularColumnEmbedding.Concatenate, 8, true), (options.ColumnEmbedding, options.ColumnEmbeddingDivisor, options.AddMissingCategory));
        Assert.Equal(new[] { 4, 2 }, options.HeadMultipliers);
        Assert.Equal((ActivationFunction.SELU, true, false), (options.HeadActivation, options.UseHeadBatchNorm, options.UsePreLayerNorm));
        Assert.Equal((TabularPretrainingMethod.ReplacedTokenDetection, 0.3), (options.PretrainingMethod, options.PretrainingReplacementRate));
        // The paper searches these per table; the defaults lie inside its ranges.
        Assert.InRange(options.LearningRate, 1e-6, 1e-3);
        Assert.InRange(options.WeightDecay, 1e-6, 1e-1);
        Assert.InRange(options.AttentionDropoutRate, 0.0, 0.5);
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_HaveTheirScales()
    {
        await Task.Yield();
        const int categories = 300;
        var options = new TabTransformerOptions<double> { CategoricalCardinalities = [categories, categories], Seed = 9, NumLayers = 1 };
        var weights = TrainedWeights(new TabTransformerNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 2, 1), options));
        int position = 0;
        double[] Next(int count) => weights.Skip((position += count) - count).Take(count).ToArray();
        static double Deviation(double[] values) => Math.Sqrt(values.Average(v => v * v));
        // One vector more per column, for missing values; an eighth of the width belongs to the whole column.
        Assert.InRange(Deviation(Next(2 * (categories + 1) * 28)), 0.97, 1.03);
        Assert.InRange(Deviation(Next(2 * 4)), 0.004, 0.05);
        Assert.All(Next(32), scale => Assert.Equal(1.0, scale));
        Assert.All(Next(32), shift => Assert.Equal(0.0, shift));
        // torch's linear layers: weights and biases uniform within 1 / sqrt(inputs).
        double bound = 1 / Math.Sqrt(32);
        var query = Next(32 * 32);
        Assert.InRange(query.Max(Math.Abs), 0.97 * bound, bound);
        Assert.InRange(Next(32).Max(Math.Abs), 0.7 * bound, bound);
    }

    [Theory(Timeout = 60000)]
    [InlineData(4.0)]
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
    public async Task MissingCategory_HasItsOwnCode()
    {
        await Task.Yield();
        var (x, _) = Table(6);
        x[4, 2] = 3;
        Assert.All(Classifier().Predict(x).ToVector().ToArray(), value => Assert.InRange(value, 0.0, 1.0));
        var options = Small();
        options.AddMissingCategory = false;
        Assert.Throws<ArgumentException>(() => Classifier(options).Predict(x));
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<TabTransformerOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [0, 4]);
        Refused(o => o.NumHeads = 3);
        Refused(o => o.HeadDimension = 0);
        Refused(o => o.NumLayers = 0);
        Refused(o => o.AttentionDropoutRate = 1);
        Refused(o => o.ColumnEmbeddingDivisor = 1);
        Refused(o => o.ColumnEmbeddingDivisor = 9);
        Refused(o => o.HeadMultipliers = [4, 0]);
        Refused(o => o.HeadActivation = ActivationFunction.Softmax);
        Refused(o => o.PretrainingReplacementRate = 0);
        Refused(o => o.PretrainingBatchSize = 0);
        Refused(o => o.LearningRate = 0);
    }

    [Theory(Timeout = 60000)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task NumericColumns_AreNormalizedPerRowOnlyWhenThereAreSeveral(int columns)
    {
        await Task.Yield();
        var network = new TabTransformerNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, columns, 1),
            new TabTransformerOptions<double> { Seed = 3 });
        var row = new Tensor<double>([1, columns]);
        var scaled = new Tensor<double>([1, columns]);
        for (int i = 0; i < columns; i++)
        {
            row[0, i] = 10.0 * i + 5;
            scaled[0, i] = 3 * row[0, i] + 2;
        }
        double difference = Math.Abs(network.Predict(row)[0] - network.Predict(scaled)[0]);
        if (columns == 1) Assert.True(difference > 1e-3, $"The only numeric column has no effect ({difference}).");
        else Assert.InRange(difference, 0.0, 1e-5);
    }

    private static void AssertPredictsTheCategory(Tensor<double> probabilities)
    {
        for (int i = 0; i < probabilities.Shape[0]; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");
    }

    [Theory(Timeout = 120000)]
    [InlineData(TabularPretrainingMethod.ReplacedTokenDetection)]
    [InlineData(TabularPretrainingMethod.MaskedLanguageModeling)]
    public async Task Pretraining_LearnsHowTheColumnsBelongTogether(TabularPretrainingMethod method)
    {
        await Task.Yield();
        var options = Small();
        options.PretrainingMethod = method;
        options.PretrainingEpochs = 60;
        options.PretrainingBatchSize = 16;
        options.AttentionDropoutRate = options.FeedForwardDropoutRate = options.ResidualDropoutRate = 0;
        var network = Classifier(options);
        int trainedHere = TrainedWeights(network).Length;
        var encoder = network.Layers[0].GetParameters().ToArray();
        var head = network.Layers.Skip(1).SelectMany(layer => layer.GetParameters().ToArray()).ToArray();

        var losses = network.Pretrain(Table(48).X);

        Assert.Equal(60, losses.Count);
        // Two equal columns with one spoiled cell. Naming a masked cell from the other column is possible exactly, so its loss
        // can reach 0. Which of two different cells was replaced can't be told, so 1 bit per two cells remains: ln(2) / 2 to
        // ln(2), starting around ln(2).
        double untrained = method == TabularPretrainingMethod.MaskedLanguageModeling ? Math.Log(3) : Math.Log(2);
        Assert.InRange(losses[0], 0.5 * untrained, 2.0 * untrained);
        if (method == TabularPretrainingMethod.MaskedLanguageModeling) Assert.InRange(losses[59], 0.0, 0.2);
        // Only the encoder learned, and the classifiers are gone.
        Assert.Equal(trainedHere, TrainedWeights(network).Length);
        Assert.NotEqual(encoder, network.Layers[0].GetParameters().ToArray());
        Assert.Equal(head, network.Layers.Skip(1).SelectMany(layer => layer.GetParameters().ToArray()).ToArray());

        var (x, y) = Table(24);
        for (int i = 0; i < 100; i++) network.Train(x, y);
        AssertPredictsTheCategory(network.Predict(x));
    }

    [Theory(Timeout = 60000)]
    [InlineData(TabularPretrainingMethod.ReplacedTokenDetection)]
    [InlineData(TabularPretrainingMethod.MaskedLanguageModeling)]
    public async Task PretrainingBatches_SpoilTheAskedShareOfEachRow(TabularPretrainingMethod method)
    {
        await Task.Yield();
        const int rows = 50, columns = 11;
        int[] cardinalities = [.. Enumerable.Range(0, 10).Select(i => 2 + i % 3)];
        var options = new TabTransformerOptions<double>
        {
            EmbeddingDimension = 8, NumHeads = 2, NumLayers = 1, CategoricalCardinalities = cardinalities, PretrainingMethod = method,
            PretrainingBatchSize = 20,
        };
        var network = new TabTransformerNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, columns, 1), options);
        var table = new Tensor<double>([rows, columns]);
        for (int row = 0; row < rows; row++)
        {
            // The numeric column names the row, so a shuffled batch can be compared with it.
            table[row, 0] = row;
            for (int c = 0; c < 10; c++) table[row, c + 1] = (row + c) % cardinalities[c];
        }

        var task = new TabularPretrainingTask<double>(AiDotNetEngine.Current, (TabTransformerEncoderLayer<double>)network.Layers[0], options,
            RandomHelper.CreateSeededRandom(4));
        var batches = task.Batches(table, options.PretrainingBatchSize).ToList();

        Assert.Equal(new[] { 20, 20, 10 }, batches.Select(batch => batch[0].Shape[0]));
        var seen = batches.SelectMany(batch => Enumerable.Range(0, batch[0].Shape[0]).Select(row => (int)batch[0][row, 0])).ToArray();
        Assert.NotEqual(Enumerable.Range(0, rows), seen);
        Assert.Equal(Enumerable.Range(0, rows), seen.OrderBy(row => row));
        foreach (var batch in batches)
        {
            int size = batch[0].Shape[0];
            for (int i = 0; i < size; i++)
            {
                int row = (int)batch[0][i, 0], spoiled = 0;
                for (int c = 0, first = 0; c < 10; first += cardinalities[c++])
                {
                    double before = table[row, c + 1], after = batch[0][i, c + 1];
                    if (before != after) spoiled++;
                    if (method == TabularPretrainingMethod.ReplacedTokenDetection)
                    {
                        Assert.InRange(after, 0, cardinalities[c] - 1);
                        Assert.Equal(before != after ? 1.0 : 0.0, batch[1][i, c]);
                        continue;
                    }
                    if (before != after) Assert.Equal(cardinalities[c], after);
                    for (int k = 0; k < cardinalities[c]; k++)
                        Assert.Equal(before != after && k == before ? 1.0 / (3 * size) : 0.0, batch[1][i, first + k], 12);
                }
                Assert.Equal(3, spoiled);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Pretraining_ThatCannotWork_IsRefused()
    {
        await Task.Yield();
        var numbersOnly = new TabTransformerNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, 3, 1));
        Assert.Contains("CategoricalCardinalities", Assert.Throws<InvalidOperationException>(() => numbersOnly.Pretrain(new Tensor<double>([4, 3]))).Message);
        var masked = Small();
        masked.PretrainingMethod = TabularPretrainingMethod.MaskedLanguageModeling;
        masked.AddMissingCategory = false;
        Assert.Contains("AddMissingCategory", Assert.Throws<InvalidOperationException>(() => Classifier(masked).Pretrain(Table(4).X)).Message);
        var single = Small();
        single.CategoricalCardinalities = [1, 3];
        Assert.Contains("at least 2", Assert.Throws<InvalidOperationException>(() => Classifier(single).Pretrain(new Tensor<double>([4, 4]))).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task AttentionImportance_IsAShareForEachCategoricalColumn()
    {
        await Task.Yield();
        var network = Classifier();
        var importance = network.GetAttentionFeatureImportance(Table(12).X);
        Assert.Equal(new[] { "feature_0", "feature_2" }, importance.Keys);
        Assert.Equal(1.0, importance.Values.Sum(), 9);
        Assert.All(importance.Values, value => Assert.InRange(value, 0.0, 1.0));
        Assert.Throws<NotSupportedException>(() => network.GetFeatureImportance());
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before it followed the paper.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 4, outputSize: 3, layers:
            [
                new FeatureTokenizerLayer<double>(4, 8), new TransformerEncoderLayer<double>(2, 32),
                new GlobalPoolingLayer<double>(PoolingType.Average),
                new DenseLayer<double>(8, (IActivationFunction<double>)new GELUActivation<double>()),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new TabTransformerNetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_PretrainsBeforeTraining()
    {
        var (x, y) = Table(48);
        var network = Classifier();
        network.Predict(x);
        var before = network.Layers[0].GetParameters().ToArray();
        // A step of training is far too small here to change a weight visibly.
        Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(Action<SelfSupervisedLearningConfig<double>> settings)
            => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(network)
                .ConfigureSelfSupervisedLearning(settings)
                .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                    new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-9, MinLearningRate = 0, MaxIterations = 1 }))
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .BuildAsync();

        var report = (await Build(settings => { settings.PretrainingEpochs = 5; settings.BatchSize = 8; })).SelfSupervisedLearningPretrainingResult;

        Assert.NotNull(report);
        Assert.Equal(5, report?.EpochsRun);
        Assert.Equal(5, report?.EpochLosses.Count);
        Assert.True(report?.StepsRun >= 5);
        Assert.True(report?.RepresentationStdDev > 0);
        var after = network.Layers[0].GetParameters().ToArray();
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-4, "Pre-training left the encoder as it was.");
        // A setting the network doesn't take is refused instead of ignored.
        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => Build(settings => settings.Temperature = 0.5));
        Assert.Contains("Temperature", refused.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var network = Classifier();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 80 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        AssertPredictsTheCategory(result.Predict(x));

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Classifier(Small());
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
    }
}
