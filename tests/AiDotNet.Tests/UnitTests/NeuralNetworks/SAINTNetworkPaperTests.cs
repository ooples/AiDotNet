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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// SAINTNetwork against the authors' code, github.com/somepago/saint: outputs, losses and weights over three AdamW steps, and
/// the pre-training loss with a gradient. Fixture: tools/reference-data/saint_reference.py.
/// </summary>
public class SAINTNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("saint_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static SAINTOptions<double> Small(TabularAttention attention = TabularAttention.ColumnsAndRows) => new()
    {
        Attention = attention, EmbeddingDimension = 8, NumHeads = 2, HeadDimension = 4, RowHeadDimension = 8, NumLayers = 1,
        OutputHiddenDimension = 32, NumericalHiddenDimension = 16, AttentionDropoutRate = 0, FeedForwardDropoutRate = 0,
        CategoricalColumns = [0, 2], CategoricalCardinalities = [3, 3], Seed = 3, LearningRate = 1e-2,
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

    private static SAINTNetwork<double> Classifier(SAINTOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 4, 3), options ?? Small());

    private static (SAINTNetwork<double> Network, SAINTOptions<double> Options, JsonElement Case) Build(int index)
    {
        var fixture = Fixture.Value;
        var reference = fixture.GetProperty("cases")[index];
        var options = new SAINTOptions<double>
        {
            Attention = reference.GetProperty("attention").GetString() switch
            {
                "col" => TabularAttention.Columns,
                "row" => TabularAttention.Rows,
                _ => TabularAttention.ColumnsAndRows,
            },
            EmbeddingDimension = fixture.GetProperty("width").GetInt32(),
            NumHeads = fixture.GetProperty("heads").GetInt32(),
            NumLayers = reference.GetProperty("layers").GetInt32(),
            AttentionDropoutRate = 0, FeedForwardDropoutRate = 0,
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            LearningRate = fixture.GetProperty("rate").GetDouble(),
            WeightDecay = fixture.GetProperty("decay").GetDouble(),
            PretrainingMixupWeight = fixture.GetProperty("mixup").GetDouble(),
            PretrainingTemperature = fixture.GetProperty("temperature").GetDouble(),
            PretrainingContrastiveWeight = fixture.GetProperty("contrastiveWeight").GetDouble(),
            PretrainingCategoryWeight = fixture.GetProperty("categoryWeight").GetDouble(),
            PretrainingNumberWeight = fixture.GetProperty("numberWeight").GetDouble(),
        };
        var task = reference.GetProperty("task").GetString() switch
        {
            "classes" => NeuralNetworkTaskType.MultiClassClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            _ => NeuralNetworkTaskType.Regression,
        };
        var network = new SAINTNetwork<double>(
            Architecture(task, reference.GetProperty("columns").GetInt32(), reference.GetProperty("outputs").GetInt32()), options);
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));
        return (network, options, reference);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Network_ReproducesTheAuthorsOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var (network, options, reference) = Build(index);
        int rows = Fixture.Value.GetProperty("rows").GetInt32(), columns = reference.GetProperty("columns").GetInt32();
        var cells = Values(reference.GetProperty("x"));
        foreach (int cell in Integers(reference.GetProperty("missing")))
        {
            int category = Array.IndexOf(options.CategoricalColumns ?? [], cell % columns);
            cells[cell] = category < 0 ? double.NaN : (options.CategoricalCardinalities ?? [])[category];
        }
        var x = new Tensor<double>([rows, columns], new Vector<double>(cells));
        var target = new Tensor<double>([rows, reference.GetProperty("outputs").GetInt32()], new Vector<double>(Values(reference.GetProperty("target"))));

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        int every = Fixture.Value.GetProperty("every").GetInt32();
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network).Where((_, i) => i % every == 0).ToArray(), 1e-7,
            "weights after three steps");
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task PretrainingLoss_IsTheAuthorsWithItsGradient(int index)
    {
        await Task.Yield();
        var (network, options, reference) = Build(index);
        var pretraining = reference.GetProperty("pretraining");
        var encoder = (SAINTEncoderLayer<double>)network.Layers[0];
        network.SetTrainingMode(false);

        double Loss(out Tensor<double> gradient)
        {
            var task = new SAINTPretrainingTask<double>(AiDotNetEngine.Current, encoder, options, RandomHelper.CreateSeededRandom(1));
            var weights = Values(pretraining.GetProperty("weights"));
            int position = 0;
            foreach (var layer in task.TaskLayers)
            {
                int count = layer.GetParameters().Length;
                layer.SetParameters(new Vector<double>(weights.Skip(position).Take(count).ToArray()));
                position += count;
            }
            if (options.PretrainingContrastiveWeight > 0) Assert.Equal(weights.Length, position);
            var batch = task.Batch(Values(reference.GetProperty("x")), Values(pretraining.GetProperty("corrupted")),
                Integers(pretraining.GetProperty("partners")));
            // The output projection of the first attention: after the vectors, its norm and three projections without bias.
            bool numbers = encoder.TokenColumns.Length > encoder.CategoricalCount;
            var weight = task.Parameters[1 + (encoder.CategoricalCount > 0 ? 1 : 0) + (numbers ? 5 : 0) + 2 + 3];
            using var tape = new GradientTape<double>();
            var loss = task.Loss(batch);
            gradient = tape.ComputeGradients(loss, new[] { weight })[weight];
            return loss[0];
        }

        // The first case's reference table has values in the cells the other test treats as missing.
        Assert.Equal(pretraining.GetProperty("loss").GetDouble(), Loss(out var actual), 9);
        AssertClose(Values(pretraining.GetProperty("blockGradient")), actual.ToVector().ToArray(), 1e-9, "gradient");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePapers()
    {
        await Task.Yield();
        // Somepalli et al. 2021, sections 4 and 5 and appendix C; the number of stages is that of the authors' train.py.
        var both = new SAINTOptions<double>();
        Assert.Equal((TabularAttention.ColumnsAndRows, 32, 8, 16, 64), (both.Attention, both.EmbeddingDimension, both.NumHeads, both.HeadDimension, both.RowHeadDimension));
        Assert.Equal((1, 0.1, 0.8), (both.EffectiveNumLayers, both.AttentionDropoutRate, both.EffectiveFeedForwardDropoutRate));
        Assert.Equal((1e-4, 0.01, 0.0), (both.LearningRate, both.WeightDecay, both.MaxGradNorm));
        Assert.Equal((0.3, 0.2, 0.7, 256), (both.PretrainingReplacementRate, both.PretrainingMixupWeight, both.PretrainingTemperature, both.PretrainingBatchSize));
        Assert.Equal((0.5, 1.0, 10.0, 50), (both.PretrainingContrastiveWeight, both.PretrainingCategoryWeight, both.PretrainingNumberWeight, both.PretrainingEpochs));
        var columns = new SAINTOptions<double> { Attention = TabularAttention.Columns };
        Assert.Equal((6, 0.1), (columns.EffectiveNumLayers, columns.EffectiveFeedForwardDropoutRate));
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_HaveTorchsScales()
    {
        await Task.Yield();
        const int width = 32, hidden = 100, numbers = 20;
        var options = new SAINTOptions<double> { CategoricalCardinalities = [300, 300], Seed = 9, Attention = TabularAttention.Columns, NumLayers = 1 };
        var weights = TrainedWeights(new SAINTNetwork<double>(Architecture(NeuralNetworkTaskType.Regression, numbers + 2, 1), options));
        int position = 0;
        double[] Next(int count) => weights.Skip((position += count) - count).Take(count).ToArray();
        void Normal(int count) => Assert.InRange(Math.Sqrt(Next(count).Average(v => v * v)), 0.6, 1.5);
        void Uniform(int count, double bound) => Assert.InRange(Next(count).Max(Math.Abs), 0.97 * bound, bound);
        Normal(width);              // [CLS]
        Normal(2 * 301 * width);    // a vector per category and one for missing values
        Normal(numbers * width);    // missing numbers
        Uniform(numbers * hidden, 1.0);
        Uniform(numbers * hidden, 1.0);
        Uniform(numbers * hidden * width, 0.1);
        Uniform(numbers * width, 0.1);
        Assert.All(Next(width), scale => Assert.Equal(1.0, scale));
        Assert.All(Next(width), shift => Assert.Equal(0.0, shift));
        Uniform(width * 8 * 16, 1 / Math.Sqrt(width));
    }

    [Theory(Timeout = 60000)]
    [InlineData(TabularAttention.Columns, false)]
    [InlineData(TabularAttention.Rows, true)]
    [InlineData(TabularAttention.ColumnsAndRows, true)]
    public async Task OnlyAttentionBetweenRows_LetsRowsInfluenceEachOther(TabularAttention attention, bool influences)
    {
        await Task.Yield();
        var network = Classifier(Small(attention));
        var (x, _) = Table(6);
        var before = network.Predict(x);
        x[5, 1] += 1;
        var after = network.Predict(x);
        double change = Enumerable.Range(0, 3).Max(k => Math.Abs(before[0, k] - after[0, k]));
        if (influences) Assert.True(change > 1e-9, $"Row 0 ignores row 5 ({change}).");
        else Assert.InRange(change, 0.0, 1e-12);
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
        Assert.Throws<ArgumentException>(() => network.Pretrain(x));
    }

    [Fact(Timeout = 60000)]
    public async Task MissingValues_TrainAndPredict()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(12);
        x[4, 2] = 3;
        x[7, 1] = x[8, 1] = x[8, 3] = double.NaN;
        for (int i = 0; i < 3; i++) network.Train(x, y);
        Assert.All(network.Predict(x).ToVector().ToArray(), value => Assert.InRange(value, 0.0, 1.0));
        Assert.All(network.Pretrain(x), loss => Assert.InRange(loss, 0.0, 1e3));
        Assert.All(TrainedWeights(network), weight => Assert.False(double.IsNaN(weight)));
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<SAINTOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [0, 4]);
        Refused(o => o.NumHeads = 0);
        Refused(o => o.HeadDimension = 0);
        Refused(o => o.RowHeadDimension = 0);
        Refused(o => o.NumLayers = 0);
        Refused(o => o.FeedForwardDropoutRate = 1);
        Refused(o => o.NumericalHiddenDimension = 0);
        Refused(o => o.OutputHiddenDimension = 0);
        Refused(o => o.PretrainingMixupWeight = 0);
        Refused(o => o.PretrainingReplacementRate = 1.1);
        Refused(o => o.PretrainingTemperature = 0);
        Refused(o => o.PretrainingNumberWeight = -1);
        Refused(o => o.LearningRate = 0);
    }

    private static void AssertPredictsTheCategory(Tensor<double> probabilities)
    {
        for (int i = 0; i < probabilities.Shape[0]; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");
    }

    [Theory(Timeout = 240000)]
    [InlineData(ContrastiveProjection.Separate, 1.0)]
    [InlineData(ContrastiveProjection.Shared, 1.0)]
    [InlineData(ContrastiveProjection.None, 1.0)]
    [InlineData(ContrastiveProjection.Separate, 0.0)]
    public async Task Pretraining_LowersItsLossAndTrainsOnlyTheEncoder(ContrastiveProjection projection, double recovery)
    {
        await Task.Yield();
        var options = Small();
        options.PretrainingProjection = projection;
        options.PretrainingCategoryWeight = recovery;
        options.PretrainingNumberWeight = recovery;
        options.PretrainingEpochs = 40;
        options.PretrainingMixupWeight = 0.8; // with the paper's 0.2 a view looks more like its partner, which takes far longer to learn
        options.PretrainingBatchSize = 16;
        options.LearningRate = 3e-3;
        var network = Classifier(options);
        int count = TrainedWeights(network).Length;
        var encoder = network.Layers[0].GetParameters().ToArray();
        var head = network.Layers.Skip(1).SelectMany(layer => layer.GetParameters().ToArray()).ToArray();

        var losses = network.Pretrain(Table(48).X);

        Assert.Equal(40, losses.Count);
        Assert.True(losses.Skip(35).Average() < 0.9 * losses[0], $"The loss went from {losses[0]} to {losses[39]}.");
        Assert.Equal(count, TrainedWeights(network).Length);
        Assert.NotEqual(encoder, network.Layers[0].GetParameters().ToArray());
        Assert.Equal(head, network.Layers.Skip(1).SelectMany(layer => layer.GetParameters().ToArray()).ToArray());

        var (x, y) = Table(24);
        for (int i = 0; i < 100; i++) network.Train(x, y);
        AssertPredictsTheCategory(network.Predict(x));
    }

    [Fact(Timeout = 60000)]
    public async Task PretrainingBatches_SpoilTheAskedShareWithCellsOfTheSameColumn()
    {
        await Task.Yield();
        const int rows = 500, columns = 4;
        var options = Small();
        options.PretrainingBatchSize = 200;
        var network = Classifier(options);
        var table = new Tensor<double>([rows, columns]);
        for (int i = 0; i < rows; i++)
        {
            table[i, 0] = i % 3;
            table[i, 2] = (i / 3) % 3;
            table[i, 1] = i;            // names the row
            table[i, 3] = 1000 + i;
        }
        var task = new SAINTPretrainingTask<double>(AiDotNetEngine.Current, (SAINTEncoderLayer<double>)network.Layers[0], options, RandomHelper.CreateSeededRandom(4));
        var batches = task.Batches(table, options.PretrainingBatchSize).ToList();

        Assert.Equal(new[] { 200, 200, 100 }, batches.Select(batch => batch[0].Shape[0]));
        Assert.Equal(Enumerable.Range(0, rows), batches.SelectMany(batch => Enumerable.Range(0, batch[0].Shape[0]).Select(i => (int)batch[0][i, 1])).OrderBy(i => i));
        int changed = 0;
        foreach (var batch in batches)
        {
            int size = batch[0].Shape[0];
            var donors = Enumerable.Range(0, size).Select(i => batch[0][i, 3]).ToHashSet();
            for (int i = 0; i < size; i++)
            {
                if (batch[1][i, 3] != batch[0][i, 3]) changed++;
                Assert.Contains(batch[1][i, 3], donors);
                Assert.Equal(1.0 / size, batch[3][i, i], 12);
            }
            Assert.Equal(Enumerable.Range(0, size).Select(i => batch[1][i, 3]).OrderBy(v => v), Enumerable.Range(0, size).Select(i => batch[2][i, 3]).OrderBy(v => v));
        }
        // Binomial(500, 0.3) has a deviation of 10.
        Assert.InRange(changed, 100, 200);
    }

    [Fact(Timeout = 60000)]
    public async Task Pretraining_WithNothingToLearn_IsRefused()
    {
        await Task.Yield();
        var options = Small();
        options.PretrainingContrastiveWeight = options.PretrainingCategoryWeight = options.PretrainingNumberWeight = 0;
        Assert.Throws<InvalidOperationException>(() => Classifier(options).Pretrain(Table(4).X));
        Assert.Throws<ArgumentException>(() => Classifier().Pretrain(new Tensor<double>([4])));
    }

    [Fact(Timeout = 60000)]
    public async Task AttentionImportance_HasAShareForEachColumnInTableOrder()
    {
        await Task.Yield();
        var importance = Classifier().GetAttentionFeatureImportance(Table(12).X);
        Assert.Equal(new[] { "feature_0", "feature_1", "feature_2", "feature_3" }, importance.Keys);
        Assert.All(importance.Values, value => Assert.InRange(value, 0.0, 1.0));
        // The rest is the share of [CLS] itself.
        Assert.InRange(importance.Values.Sum(), 0.01, 1.0);
        Assert.Throws<NotSupportedException>(() => Classifier().GetFeatureImportance());
        Assert.Throws<InvalidOperationException>(() => Classifier(Small(TabularAttention.Rows)).GetAttentionFeatureImportance(Table(4).X));
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before it followed the authors' code.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 4, outputSize: 3, layers:
            [
                new FeatureTokenizerLayer<double>(4, 8), new PrependCLSTokenLayer<double>(8), new TransformerEncoderLayer<double>(2, 32),
                new IntersampleAttentionLayer<double>(8, 2, 0.1),
                new SequenceTokenSliceLayer<double>(SequenceTokenSliceLayer<double>.Position.First),
                new DenseLayer<double>(4, (IActivationFunction<double>)new GELUActivation<double>()),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new SAINTNetwork<double>(architecture, Small());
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
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 3e-3, MaxIterations = 80 }))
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
