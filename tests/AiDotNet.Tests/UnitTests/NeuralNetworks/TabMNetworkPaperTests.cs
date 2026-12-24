using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// TabMNetwork against the authors' packages: outputs, losses and weights over three steps of AdamW with clipped gradients, for
/// every way of sharing weights and every number embedding. Fixture: tools/reference-data/tabm_reference.py.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class TabMNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("tabm_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static TabMOptions<double> Small() => new()
    {
        NumEnsembleMembers = 4, HiddenDimension = 16, NumLayers = 2, DropoutRate = 0, CategoricalColumns = [0, 2],
        CategoricalCardinalities = [3, 3], Seed = 3, LearningRate = 0.01,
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

    private static Tensor<double> Rows(Tensor<double> table, int from, int to)
    {
        int columns = table.Shape[1];
        return new Tensor<double>([to - from, columns],
            new Vector<double>(table.ToArray().Skip(from * columns).Take((to - from) * columns).ToArray()));
    }

    private static TabMNetwork<double> Classifier(TabMOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 4, 3), options ?? Small());

    private static TabMOptions<double> Binned()
    {
        var options = Small();
        options.NumberEmbedding = TabMNumberEmbedding.PiecewiseLinear;
        options.NumBins = 4;
        return options;
    }

    private static TabMNetwork<double> FromReference(JsonElement reference, out Func<string, int, Tensor<double>> read)
    {
        string embedding = reference.GetProperty("embedding").GetString() ?? "";
        int dimension = reference.GetProperty("dimension").GetInt32();
        var options = new TabMOptions<double>
        {
            NetworkArchitecture = reference.GetProperty("arch").GetString() switch
            {
                "tabm-mini" => TabMArchitecture.Mini,
                "tabm-packed" => TabMArchitecture.Packed,
                _ => TabMArchitecture.BatchEnsemble,
            },
            NumEnsembleMembers = reference.GetProperty("members").GetInt32(),
            NumLayers = reference.GetProperty("blocks").GetInt32(),
            HiddenDimension = reference.GetProperty("width").GetInt32(),
            Activation = (ActivationFunction)Enum.Parse(typeof(ActivationFunction), reference.GetProperty("activation").GetString() ?? ""),
            NumberEmbedding = (TabMNumberEmbedding)Enum.Parse(typeof(TabMNumberEmbedding), embedding),
            NumberEmbeddingDimension = dimension > 0 ? dimension : null,
            NumBins = reference.GetProperty("bins").GetInt32(),
            NumFrequencies = reference.GetProperty("frequencies").GetInt32(),
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            DropoutRate = 0,
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
            WeightDecay = Fixture.Value.GetProperty("decay").GetDouble(),
        };
        var task = reference.GetProperty("task").GetString() switch
        {
            "classes" => NeuralNetworkTaskType.MultiClassClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            _ => NeuralNetworkTaskType.Regression,
        };
        read = (name, width) =>
        {
            var values = Values(reference.GetProperty(name));
            return new Tensor<double>([values.Length / width, width], new Vector<double>(values));
        };
        int columns = reference.GetProperty("columns").GetInt32();
        var network = new TabMNetwork<double>(Architecture(task, columns, reference.GetProperty("outputs").GetInt32()), options);
        if (options.NumberEmbedding == TabMNumberEmbedding.PiecewiseLinear) network.InitializeFrom(read("table", columns));
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));
        return network;
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public async Task Network_ReproducesTheAuthorsOutputLossesAndUpdates(int index)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[index];
        var network = FromReference(reference, out var read);
        var x = read("x", reference.GetProperty("columns").GetInt32());
        var target = read("target", reference.GetProperty("outputs").GetInt32());

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");
    }

    [Theory(Timeout = 120000)]
    [InlineData("eager")]
    [InlineData("compiled")]
    [InlineData("streaming")]
    [InlineData("accumulated")]
    [InlineData("micro-batches")]
    public async Task EveryTrainingPath_UsesTheMembersOwnLosses(string path)
    {
        await Task.Yield();
        var reference = Fixture.Value.GetProperty("cases")[0];
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = path == "compiled" });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            var network = FromReference(reference, out var read);
            if (path == "streaming") network.StreamingTraining = StreamingTrainingMode.ForceOn;
            var x = read("x", reference.GetProperty("columns").GetInt32());
            var target = read("target", reference.GetProperty("outputs").GetInt32());
            foreach (double loss in Values(reference.GetProperty("losses")))
            {
                if (path == "accumulated") network.TrainWithGradientAccumulation(x, target, batchSize: 4);
                else if (path == "micro-batches")
                    network.TrainWithTapeAccumulated([(Rows(x, 0, 5), Rows(target, 0, 5)), (Rows(x, 5, 9), Rows(target, 5, 9))]);
                else network.Train(x, target);
                // The loss of the averaged prediction is lower.
                Assert.Equal(loss, network.GetLastLoss(), 7);
            }
            if (path == "compiled") Assert.Equal(3, CompiledTapeTrainingStep<double>.GetFusedStepCount());
            if (path == "eager") Assert.Equal("eager tape", network.LastTrainingRoute);
            if (path == "streaming") Assert.Contains("streaming", network.LastTrainingRoute);
            AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-6, "weights after three steps");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreTheAuthors()
    {
        await Task.Yield();
        var options = new TabMOptions<double>();
        Assert.Equal((TabMArchitecture.BatchEnsemble, 32, 3, 512, 0.1, ActivationFunction.ReLU),
            (options.NetworkArchitecture, options.NumEnsembleMembers, options.ResolvedNumLayers, options.HiddenDimension, options.DropoutRate, options.Activation));
        Assert.Equal((2e-3, 3e-4, 1.0), (options.LearningRate, options.WeightDecay, options.MaxGradNorm));
        Assert.Equal((TabMNumberEmbedding.None, TabMScalingInitialization.RandomSigns), (options.NumberEmbedding, options.ResolvedStartScaling));
        foreach (var (embedding, dimension) in new[]
                 { (TabMNumberEmbedding.LinearReLU, 32), (TabMNumberEmbedding.Periodic, 24), (TabMNumberEmbedding.PiecewiseLinear, 16) })
        {
            options.NumberEmbedding = embedding;
            Assert.Equal((2, dimension, TabMScalingInitialization.Normal),
                (options.ResolvedNumLayers, options.ResolvedNumberEmbeddingDimension, options.ResolvedStartScaling));
        }
        Assert.Equal((48, 0.01, 48), (options.NumFrequencies, options.FrequencyInitScale, options.NumBins));
    }

    [Fact(Timeout = 60000)]
    public async Task InitialWeights_FollowTheAuthorsDistributions()
    {
        await Task.Yield();
        const int members = 50, width = 100;
        double[] Start(TabMNumberEmbedding embedding) => TrainedWeights(new TabMNetwork<double>(
            Architecture(NeuralNetworkTaskType.Regression, 2, 1),
            new TabMOptions<double>
            {
                NumEnsembleMembers = members, HiddenDimension = width, NumLayers = 1, NumberEmbedding = embedding, NumberEmbeddingDimension = 8,
                CategoricalColumns = [1], CategoricalCardinalities = [3], Seed = 5,
            }));

        // One number and three categories: weights, a sign per member and column, ones, and one shared bias.
        var plain = Start(TabMNumberEmbedding.None);
        AssertUniform(plain.Take(4 * width).ToArray(), 0.5);
        var signs = plain.Skip(4 * width).Take(4 * members).ToArray();
        Assert.All(signs, sign => Assert.Equal(1.0, Math.Abs(sign)));
        Assert.InRange(signs.Where((_, i) => i % 4 < 2).Average(), -0.4, 0.4);
        for (int member = 0; member < members; member++)
            Assert.Equal((signs[4 * member + 1], signs[4 * member + 1]), (signs[4 * member + 2], signs[4 * member + 3]));
        Assert.All(plain.Skip(4 * width + 4 * members).Take(members * width), scale => Assert.Equal(1.0, scale));
        var bias = plain.Skip(4 * width + 4 * members + members * width).Take(members * width).ToArray();
        AssertUniform(bias.Take(width).ToArray(), 0.5);
        for (int i = width; i < bias.Length; i++) Assert.Equal(bias[i % width], bias[i]);
        var head = plain.Skip(4 * width + 4 * members + 2 * members * width).ToArray();
        Assert.Equal(members * width + members, head.Length);
        AssertUniform(head, 0.1);

        // A number's eight values share one normal scale; the bent part of its vector starts at zero.
        var embedded = Start(TabMNumberEmbedding.PiecewiseLinear);
        var scales = embedded.Skip(11 * width).Take(11 * members).ToArray();
        for (int member = 0; member < members; member++)
            Assert.Single(scales.Skip(11 * member).Take(8).Distinct());
        var normal = scales.Where((_, i) => i % 11 is 0 or 8).ToArray();
        Assert.InRange(Math.Sqrt(normal.Average(value => value * value)), 0.75, 1.25);
        var numbers = embedded.Skip(embedded.Length - 2 * 8 - 48 * 8).ToArray();
        AssertUniform(numbers.Take(16).ToArray(), 1 / Math.Sqrt(8), 0.5);
        Assert.All(numbers.Skip(16), value => Assert.Equal(0.0, value));

        static void AssertUniform(double[] values, double bound, double reach = 0.9)
        {
            Assert.All(values, value => Assert.InRange(value, -bound, bound));
            Assert.True(values.Max() > reach * bound && values.Min() < -reach * bound, $"{values.Min()} to {values.Max()}, expected {bound}");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Bins_ComeFromTheFirstTrainingRowsOnce()
    {
        await Task.Yield();
        var (x, y) = Table(30);
        var network = Classifier(Binned());
        var given = Classifier(Binned());
        given.InitializeFrom(x);
        Assert.NotEqual(given.GetParameters().ToArray(), network.GetParameters().ToArray());
        network.Train(x, y);
        given.Train(x, y);
        AssertClose(given.GetParameters().ToArray(), network.GetParameters().ToArray(), 1e-12, "weights and bins");

        // Later batches, and those of a loaded or copied network, leave the bins alone.
        double[] Bins(TabMNetwork<double> of) => of.Layers.OfType<TabMBackboneLayer<double>>().Single().GetSubLayers()
            .OfType<PiecewiseLinearEmbeddingLayer<double>>().Single().GetRegisteredBuffers().SelectMany(buffer => buffer.Tensor.ToArray()).ToArray();
        var restored = Classifier(Binned());
        restored.Deserialize(network.Serialize());
        foreach (var other in new[] { network, restored, Assert.IsType<TabMNetwork<double>>(network.Clone()) })
        {
            var before = Bins(other);
            other.Train(Table(9).X, Table(9).Y);
            Assert.Equal(before, Bins(other));
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Bins_NeedEnoughRowsAndDifferentValues()
    {
        await Task.Yield();
        var (x, y) = Table(4);
        Assert.Contains("more than 4 rows", Assert.Throws<ArgumentException>(() => Classifier(Binned()).Train(x, y)).Message);
        var table = Table(12).X;
        for (int i = 0; i < 12; i++) table[i, 3] = 1;
        Assert.Contains("same value in every row", Assert.Throws<ArgumentException>(() => Classifier(Binned()).InitializeFrom(table)).Message);
        Assert.Throws<InvalidOperationException>(() => Classifier().InitializeFrom(table));
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StepInParts_GivesTheWeightsOfAWholeStep(bool streaming)
    {
        await Task.Yield();
        var (x, y) = Table(9);
        var whole = Classifier(Binned());
        var split = Classifier(Binned());
        for (int step = 0; step < 2; step++)
        {
            whole.Train(x, y);
            if (streaming) split.TrainWithTapeAccumulated([(Rows(x, 0, 5), Rows(y, 0, 5)), (Rows(x, 5, 9), Rows(y, 5, 9))]);
            else split.TrainWithGradientAccumulation(x, y, batchSize: 4);
        }
        AssertClose(whole.GetParameters().ToArray(), split.GetParameters().ToArray(), 1e-9, "weights");
    }

    [Fact(Timeout = 60000)]
    public async Task SingleRow_TrainsWithAndWithoutItsRowAxis()
    {
        await Task.Yield();
        var (x, y) = Table(1);
        var table = Classifier();
        var row = Classifier();
        table.Train(x, y);
        row.Train(new Tensor<double>([4], x.ToVector()), new Tensor<double>([3], y.ToVector()));
        AssertClose(table.GetParameters().ToArray(), row.GetParameters().ToArray(), 1e-12, "weights");
    }

    [Fact(Timeout = 60000)]
    public async Task FeatureImportance_SaysWhatToDoInstead()
    {
        await Task.Yield();
        Assert.Contains("Shuffle one column", Assert.Throws<NotSupportedException>(() => Classifier().GetFeatureImportance()).Message);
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
        void Refused(Action<TabMOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [0, 4]);
        Refused(o => o.NetworkArchitecture = (TabMArchitecture)9);
        Refused(o => o.NumEnsembleMembers = 0);
        Refused(o => o.NumLayers = 0);
        Refused(o => o.HiddenDimension = 0);
        Refused(o => o.DropoutRate = 1);
        Refused(o => o.Activation = (ActivationFunction)999);
        Refused(o => o.StartScaling = (TabMScalingInitialization)9);
        Refused(o => { o.NetworkArchitecture = TabMArchitecture.Packed; o.StartScaling = TabMScalingInitialization.Normal; });
        Refused(o => o.NumberEmbedding = (TabMNumberEmbedding)9);
        Refused(o => o.NumberEmbeddingDimension = 0);
        Refused(o => o.NumFrequencies = 0);
        Refused(o => o.FrequencyInitScale = 0);
        Refused(o => o.NumBins = 1);
        Refused(o =>
        {
            o.NumberEmbedding = TabMNumberEmbedding.LinearReLU;
            o.CategoricalColumns = [0, 1, 2, 3];
            o.CategoricalCardinalities = [3, 3, 3, 3];
        });
        Refused(o => o.LearningRate = 0);
        Refused(o => o.WeightDecay = -0.1);
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // An earlier file names a layer that is gone. The two names have the same length, so the rest of the file stays valid.
        byte[] file = Classifier().Serialize();
        byte[] now = Encoding.UTF8.GetBytes("TabMBackboneLayer"), then = Encoding.UTF8.GetBytes("TabMEnsembleLayer");
        int found = Enumerable.Range(0, file.Length - now.Length).First(i => now.SequenceEqual(file.Skip(i).Take(now.Length)));
        then.CopyTo(file, found);
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData(TabMArchitecture.BatchEnsemble, TabMNumberEmbedding.PiecewiseLinear)]
    [InlineData(TabMArchitecture.Mini, TabMNumberEmbedding.Periodic)]
    [InlineData(TabMArchitecture.Packed, TabMNumberEmbedding.LinearReLU)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones(TabMArchitecture kind, TabMNumberEmbedding embedding)
    {
        TabMOptions<double> Options()
        {
            var options = Binned();
            options.NetworkArchitecture = kind;
            options.NumberEmbedding = embedding;
            return options;
        }
        var (x, y) = Table(24);
        var network = Classifier(Options());
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, MaxIterations = 100 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var probabilities = result.Predict(x);
        Assert.Equal(new[] { 24, 3 }, probabilities.Shape.ToArray());
        for (int i = 0; i < 24; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Classifier(Options());
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
    }
}
