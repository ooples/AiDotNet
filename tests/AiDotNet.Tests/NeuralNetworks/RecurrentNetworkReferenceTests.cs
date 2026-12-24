using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Helpers;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.NeuralNetworks;

/// <summary>
/// <see cref="LSTMNeuralNetwork{T}"/> and <see cref="GRUNeuralNetwork{T}"/> against torch.nn.LSTM and torch.nn.GRU with the
/// same weights: predictions, and the loss and updated weights of a training step
/// (tools/reference-data/recurrent_network_reference.py).
/// </summary>
public class RecurrentNetworkReferenceTests
{
    private const int Batch = 3, Steps = 6, Inputs = 4, Outputs = 3;
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(FixturePath())));

    private static string FixturePath(string file = "recurrent_network_reference.json")
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", file);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
    }

    private static JToken Get(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Values(JToken token) => token.Select(value => (double)value).ToArray();

    private static void Same(double[] expected, IReadOnlyList<double> actual, string what, double tolerance = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, List<ILayer<double>>? layers = null) =>
        new(InputType.TwoDimensional, task, inputHeight: Steps, inputWidth: Inputs, outputSize: Outputs, layers: layers) { RandomSeed = 5 };

    private static GradientDescentOptimizer<double, Tensor<double>, Tensor<double>> PlainStep() => new(null,
        new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = (double)Get(Fixture.Value, "learning_rate"),
            EnableGradientClipping = false,
        });

    private static GatedRecurrentNetworkBase<double> Model(string name, bool load = true, ILossFunction<double>? loss = null, double dropout = 0)
    {
        bool both = name.EndsWith("_both", StringComparison.Ordinal), gates = name.EndsWith("_gates", StringComparison.Ordinal);
        var sizes = new[] { 5, 4 };
        GatedRecurrentNetworkBase<double> model;
        if (name.StartsWith("lstm", StringComparison.Ordinal))
        {
            model = new LSTMNeuralNetwork<double>(
                Architecture(both ? NeuralNetworkTaskType.TokenClassification : NeuralNetworkTaskType.Regression), PlainStep(), loss,
                new LSTMOptions { HiddenSizes = sizes, Bidirectional = both, MaxGradNorm = 0, DropoutRate = dropout },
                outputActivation: gates ? new SigmoidActivation<double>() : null,
                forgetGateActivation: gates ? new ReLUActivation<double>() : null,
                inputGateActivation: gates ? new TanhActivation<double>() : null,
                cellGateActivation: gates ? new SigmoidActivation<double>() : null,
                outputGateActivation: gates ? new SiLUActivation<double>() : null);
        }
        else
        {
            model = new GRUNeuralNetwork<double>(
                Architecture(both ? NeuralNetworkTaskType.SequenceClassification : NeuralNetworkTaskType.Regression), PlainStep(), loss,
                new GRUOptions { HiddenSizes = sizes, Bidirectional = both, MaxGradNorm = 0, DropoutRate = dropout },
                activation: gates ? new SigmoidActivation<double>() : null,
                recurrentActivation: gates ? new TanhActivation<double>() : null);
        }

        if (!load) return model;
        _ = model.Predict(Input(name));
        var weights = Get(Get(Fixture.Value, name), "weights");
        var layers = Weighted(model);
        Assert.Equal(weights.Count(), layers.Count);
        for (int i = 0; i < layers.Count; i++)
        {
            var values = Values(weights.ElementAt(i));
            Assert.Equal(values.Length, layers[i].ParameterCount);
            layers[i].SetParameters(new Vector<double>(values));
        }

        return model;
    }

    private static List<ILayer<double>> Weighted(GatedRecurrentNetworkBase<double> model)
        => model.LayersReadOnly.Where(layer => layer.ParameterCount > 0).ToList();

    private static Tensor<double> Input(string name) => new(Values(Get(Get(Fixture.Value, name), "input")), new[] { Batch, Steps, Inputs });

    private static Tensor<double> Target(string name)
    {
        var values = Values(Get(Get(Fixture.Value, name), "target"));
        return new Tensor<double>(values, name == "lstm_both" ? new[] { Batch, Steps, Outputs } : new[] { Batch, Outputs });
    }

    public static IEnumerable<object[]> Cases() =>
        new[] { "lstm", "lstm_both", "lstm_gates", "gru", "gru_both", "gru_gates" }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Cases))]
    public void Predictions_MatchTorch(string name)
    {
        var output = Model(name).Predict(Input(name));
        Assert.Equal(Target(name).Shape.ToArray(), output.Shape.ToArray());
        Same(Values(Get(Get(Fixture.Value, name), "prediction")), output.ToArray(), name);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void OneStep_MatchesTorch(string name)
    {
        var model = Model(name);
        model.Train(Input(name), Target(name));
        var reference = Get(Fixture.Value, name);
        Same(new[] { (double)Get(reference, "loss") }, new[] { model.GetLastLoss() }, "loss");
        var layers = Weighted(model);
        for (int i = 0; i < layers.Count; i++)
            Same(Values(Get(reference, "updated").ElementAt(i)), layers[i].GetParameters().ToArray(), $"{name} layer {i}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void OneSequence_IsPredictedAsInItsBatch(string name)
    {
        var model = Model(name);
        var all = model.Predict(Input(name));
        int width = all.Length / Batch;
        for (int b = 0; b < Batch; b++)
        {
            var one = model.Predict(new Tensor<double>(Input(name).ToArray().Skip(b * Steps * Inputs).Take(Steps * Inputs).ToArray(), new[] { Steps, Inputs }));
            Assert.Equal(all.Shape.ToArray().Skip(1), one.Shape.ToArray());
            Same(all.ToArray().Skip(b * width).Take(width).ToArray(), one.ToArray(), $"{name} sample {b}");
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void ASavedModel_AndAClone_PredictTheSame(string name)
    {
        var model = Model(name);
        var expected = model.Predict(Input(name)).ToArray();
        Same(expected, model.Clone().Predict(Input(name)).ToArray(), "clone");

        // A network with other settings takes all of them, activations included, from the saved one.
        GatedRecurrentNetworkBase<double> loaded = model is LSTMNeuralNetwork<double> ? new LSTMNeuralNetwork<double>() : new GRUNeuralNetwork<double>();
        loaded.Deserialize(model.Serialize());
        Same(expected, loaded.Predict(Input(name)).ToArray(), "loaded");
    }

    // A batch gives each sequence the prediction it gets alone.
    private static void EachSequenceStandsAlone(IFullModel<double, Tensor<double>, Tensor<double>> network, string name)
    {
        double[] Sequence(int which) => Enumerable.Range(0, 20).Select(i => Math.Sin((0.7 + (0.4 * which)) * i)).ToArray();
        var together = network.Predict(new Tensor<double>(Sequence(0).Concat(Sequence(1)).Concat(Sequence(2)).ToArray(), new[] { 3, 5, 4 }));
        Assert.Equal(3, together.Shape[0]);
        var alone = Enumerable.Range(0, 3).SelectMany(which => network.Predict(new Tensor<double>(Sequence(which), new[] { 1, 5, 4 })).ToArray());
        Same(alone.ToArray(), together.ToArray(), name + " in a batch");

        // Training runs the batch the same way, and its gradient reaches the first recurrent layer.
        var trained = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(network.Clone());
        var batch = new Tensor<double>(Sequence(0).Concat(Sequence(1)).Concat(Sequence(2)).ToArray(), new[] { 3, 5, 4 });
        trained.SetTrainingMode(false);
        Same(alone.ToArray(), trained.ForwardForTraining(batch).ToArray(), name + " in the training forward");
        var target = new Tensor<double>(Enumerable.Range(0, together.Length).Select(i => i % 3 == 0 ? 1.0 : 0.0).ToArray(), together.Shape.ToArray());
        double[] First() => trained.Layers.First(layer => layer.ParameterCount > 0).GetParameters().ToArray();
        var before = First();
        trained.Train(batch, target);
        Assert.Contains(before.Zip(First(), (a, b) => Math.Abs(a - b)), change => change > 0);
    }

    /// <summary>Files written by release 0.236.1, with the predictions that release made. Its LSTM gave one output
    /// per step, its GRU one per sequence, and both read a flat batch as one sequence; a loaded one keeps doing so. The
    /// bidirectional and the deep GRU are compared on one sequence, because that release mixed the sequences of a batch.</summary>
    [Theory]
    [InlineData("lstm_flat")]
    [InlineData("lstm_classes")]
    [InlineData("gru_flat")]
    [InlineData("gru_both")]
    [InlineData("gru_deep")]
    public void AFileOfRelease0236_PredictsAsItDid(string name)
    {
        var saved = Get(JObject.Parse(File.ReadAllText(FixturePath("recurrent_0.236.1.json"))), name);
        using var packed = new MemoryStream(Convert.FromBase64String((string?)Get(saved, "file") ?? string.Empty));
        using var bytes = new MemoryStream();
        using (var unpack = new System.IO.Compression.GZipStream(packed, System.IO.Compression.CompressionMode.Decompress)) unpack.CopyTo(bytes);

        GatedRecurrentNetworkBase<double> model = name.StartsWith("lstm", StringComparison.Ordinal)
            ? new LSTMNeuralNetwork<double>() : new GRUNeuralNetwork<double>();
        model.Deserialize(bytes.ToArray());
        var shape = Get(saved, "input_shape").Select(value => (int)value).ToArray();
        var input = new Tensor<double>(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => Math.Sin(0.7 * i)).ToArray(), shape);
        foreach (var network in new IFullModel<double, Tensor<double>, Tensor<double>>[] { model, model.Clone() })
        {
            var output = network.Predict(input);
            // The deep GRU of that release dropped the batch axis.
            if (name != "gru_deep")
                Assert.Equal(Get(saved, "output_shape").Select(value => (int)value).ToArray(), output.Shape.ToArray());
            Same(Values(Get(saved, "output")), output.ToArray(), name);
            EachSequenceStandsAlone(network, name);
        }
    }

    [Theory]
    [InlineData("lstm_both")]
    [InlineData("gru_both")]
    public void ALossOverLogits_TakesTheSameStep(string name)
    {
        var logits = Model(name, loss: new CrossEntropyWithLogitsLoss<double>());
        logits.Train(Input(name), Target(name));
        var layers = Weighted(logits);
        for (int i = 0; i < layers.Count; i++)
            Same(Values(Get(Get(Fixture.Value, name), "updated").ElementAt(i)), layers[i].GetParameters().ToArray(), $"{name} layer {i}");
    }

    [Theory]
    [InlineData("lstm")]
    [InlineData("gru")]
    public void Dropout_IsBetweenTheLayers_AndOnlyInTraining(string name)
    {
        var model = Model(name, dropout: 0.5);
        Same(Values(Get(Get(Fixture.Value, name), "prediction")), model.Predict(Input(name)).ToArray(), "prediction");
        Assert.IsType<DropoutLayer<double>>(model.LayersReadOnly[1]);
        Assert.Single(model.LayersReadOnly.OfType<DropoutLayer<double>>());
        model.Train(Input(name), Target(name));
        Assert.NotEqual((double)Get(Get(Fixture.Value, name), "loss"), model.GetLastLoss(), 6);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FlatSamples_AreABatch_NotASequence(bool lstm)
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2) { RandomSeed = 5 };
        GatedRecurrentNetworkBase<double> model = lstm
            ? new LSTMNeuralNetwork<double>(architecture) : new GRUNeuralNetwork<double>(architecture);
        var rows = new Tensor<double>(Enumerable.Range(0, 12).Select(i => Math.Sin(i)).ToArray(), new[] { 3, 4 });
        var all = model.Predict(rows);
        Assert.Equal(new[] { 3, 2 }, all.Shape.ToArray());
        for (int r = 0; r < 3; r++)
        {
            var one = model.Predict(new Tensor<double>(rows.ToArray().Skip(r * 4).Take(4).ToArray(), new[] { 4 }));
            Assert.Equal(new[] { 2 }, one.Shape.ToArray());
            Same(all.ToArray().Skip(r * 2).Take(2).ToArray(), one.ToArray(), $"row {r}");
        }

        model.Train(rows, new Tensor<double>(new[] { 3, 2 }));
        Assert.True(model.GetLastLoss() > 0);
    }

    private const int StartInputs = 48, StartHidden = 64;

    // The layer's parameters after its first use: every weight, then every bias.
    private static double[] Start(LayerBase<double> layer, IInitializationStrategy<double>? strategy = null)
    {
        layer.InitializationStrategy = strategy;
        _ = layer.Forward(new Tensor<double>(new[] { 1, 2, StartInputs }));
        return layer.GetParameters().ToArray();
    }

    public static IEnumerable<object[]> StartCases() => new[]
    {
        new object[] { "rnn", 1, 1 }, new object[] { "lstm", 4, 4 }, new object[] { "gru", 3, 3 },
    };

    private static LayerBase<double> StartLayer(string name) => name switch
    {
        "rnn" => new RecurrentLayer<double>(StartHidden),
        "lstm" => new LSTMLayer<double>(StartHidden),
        _ => new GRULayer<double>(StartHidden),
    };

    [Theory]
    [MemberData(nameof(StartCases))]
    public void NewLayers_StartWithinTorchsBound(string name, int gates, int biases)
    {
        var values = Start(StartLayer(name));
        int weights = gates * StartHidden * (StartInputs + StartHidden);
        Assert.Equal(weights + biases * StartHidden, values.Length);

        // torch.nn.RNNBase.reset_parameters: uniform within 1 / sqrt(hidden size). Per matrix, so that none keeps another rule.
        double bound = 1.0 / Math.Sqrt(StartHidden);
        var sizes = Enumerable.Repeat(StartHidden * StartInputs, gates).Concat(Enumerable.Repeat(StartHidden * StartHidden, gates));
        int offset = 0;
        foreach (int size in sizes)
        {
            var matrix = values.Skip(offset).Take(size).ToArray();
            offset += size;
            Assert.InRange(matrix.Max(Math.Abs), 0.98 * bound, bound);
            Assert.InRange(Math.Sqrt(matrix.Average(v => v * v)), 0.94 * bound / Math.Sqrt(3), 1.06 * bound / Math.Sqrt(3));
        }

        var bias = values.Skip(weights).ToArray();
        if (name == "lstm")
        {
            Assert.Equal(StartHidden, bias.Count(v => v == 1.0)); // the forget gate
            Assert.Equal(3 * StartHidden, bias.Count(v => v == 0.0));
        }
        else
        {
            Assert.InRange(bias.Max(Math.Abs), bound, 2 * bound); // the sum of torch's two biases
        }
    }

    [Theory]
    [MemberData(nameof(StartCases))]
    public void AnInitializationStrategy_ReplacesTheDefaultStart(string name, int gates, int biases)
    {
        var values = Start(StartLayer(name), new ConstantInitializationStrategy<double>(0.25));
        int weights = gates * StartHidden * (StartInputs + StartHidden);
        Assert.All(values.Take(weights), v => Assert.Equal(0.25, v));
        var expected = new Tensor<double>(new[] { biases * StartHidden });
        new ConstantInitializationStrategy<double>(0.25).InitializeBiases(expected);
        Assert.Equal(expected.ToArray(), values.Skip(weights).ToArray());
    }

    [Fact]
    public void ReturnSequences_OverridesTheTask()
    {
        var x = Input("lstm");
        Assert.Equal(new[] { Batch, Steps, Outputs }, new LSTMNeuralNetwork<double>(Architecture(NeuralNetworkTaskType.Regression),
            options: new LSTMOptions { ReturnSequences = true }).Predict(x).Shape.ToArray());
        Assert.Equal(new[] { Batch, Outputs }, new GRUNeuralNetwork<double>(Architecture(NeuralNetworkTaskType.TextGeneration),
            options: new GRUOptions { ReturnSequences = false }).Predict(x).Shape.ToArray());
    }

    [Theory]
    [InlineData(NeuralNetworkTaskType.SequenceClassification)]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification)]
    [InlineData(NeuralNetworkTaskType.MultiLabelClassification)]
    public void ClassificationOutputs_AreProbabilities(NeuralNetworkTaskType task)
    {
        foreach (var model in new GatedRecurrentNetworkBase<double>[] { new LSTMNeuralNetwork<double>(Architecture(task)), new GRUNeuralNetwork<double>(Architecture(task)) })
        {
            var output = model.Predict(Input("lstm")).ToArray();
            Assert.All(output, p => Assert.InRange(p, 0, 1));
            if (task != NeuralNetworkTaskType.MultiLabelClassification)
                for (int b = 0; b < Batch; b++) Assert.Equal(1.0, output.Skip(b * Outputs).Take(Outputs).Sum(), 10);
        }
    }

    [Fact]
    public void TheGruTrainsWithThePapersOptimizer_AndTheOptionsReachBoth()
    {
        var gru = Assert.IsType<AdaDeltaOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            Assert.IsAssignableFrom<AdaDeltaOptimizer<double, Tensor<double>, Tensor<double>>>(new GRUNeuralNetwork<double>(
                Architecture(NeuralNetworkTaskType.Regression), options: new GRUOptions { Rho = 0.9, LearningRate = 0.5, Epsilon = 1e-5 }).TrainingOptimizer).GetOptions());
        Assert.Equal((0.9, 0.5, 1e-5, false), (gru.Rho, gru.InitialLearningRate, gru.Epsilon, gru.UseAdaptiveRho));

        var lstm = Assert.IsType<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            Assert.IsAssignableFrom<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(new LSTMNeuralNetwork<double>(
                Architecture(NeuralNetworkTaskType.Regression), options: new LSTMOptions { LearningRate = 0.02 }).TrainingOptimizer).GetOptions());
        Assert.Equal(0.02, lstm.InitialLearningRate);
    }

    [Fact]
    public void MaxGradNorm_LimitsTheStep()
    {
        double Moved(double norm)
        {
            var model = new LSTMNeuralNetwork<double>(Architecture(NeuralNetworkTaskType.Regression), PlainStep(),
                options: new LSTMOptions { HiddenSizes = new[] { 5 }, MaxGradNorm = norm });
            model.Predict(Input("lstm"));
            var before = model.GetParameters().ToArray();
            model.Train(Input("lstm"), Target("lstm"));
            return Math.Sqrt(model.GetParameters().ToArray().Zip(before, (a, b) => (a - b) * (a - b)).Sum());
        }

        double rate = (double)Get(Fixture.Value, "learning_rate");
        Assert.Equal(0.001 * rate, Moved(0.001), 9);
        Assert.True(Moved(0) > 0.002 * rate);
    }

    [Fact]
    public void WrongOptions_AreNamed()
    {
        var architecture = Architecture(NeuralNetworkTaskType.Regression);
        Assert.Contains("HiddenSizes", Assert.Throws<ArgumentException>(() => new LSTMNeuralNetwork<double>(architecture, options: new LSTMOptions { HiddenSizes = Array.Empty<int>() })).Message);
        Assert.Contains("HiddenSizes", Assert.Throws<ArgumentException>(() => new LSTMNeuralNetwork<double>(architecture, options: new LSTMOptions { HiddenSizes = new[] { 4, 0 } })).Message);
        Assert.Contains("DropoutRate", Assert.Throws<ArgumentException>(() => new GRUNeuralNetwork<double>(architecture, options: new GRUOptions { DropoutRate = 1 })).Message);
        Assert.Contains("Rho", Assert.Throws<ArgumentException>(() => new GRUNeuralNetwork<double>(architecture, options: new GRUOptions { Rho = 1 })).Message);
    }

    /// <summary>LSTNet's official code runs torch.nn.GRU; DeepState's and DeepFactor's runs mxnet's gluon.rnn.GRU, the
    /// same cuDNN form: the reset gate after the recurrent product, whose bias it scales too.</summary>
    [Fact]
    public void TheForecastersGrus_HaveTheFormOfTheirOfficialCode()
    {
        foreach (var layers in new[]
        {
            LayerHelper<double>.CreateDefaultLSTNetLayers(lookbackWindow: 16, convolutionKernelSize: 3, skipPeriod: 4),
            LayerHelper<double>.CreateDefaultDeepStateLayers(),
            LayerHelper<double>.CreateDefaultDeepFactorLayers(),
        })
        {
            var grus = layers.OfType<GRULayer<double>>().ToList();
            Assert.Equal(2, grus.Count);
            foreach (var gru in grus)
            {
                Assert.Equal(bool.TrueString, gru.GetMetadata()["ResetAfter"]);
                Assert.Equal(bool.TrueString, gru.GetMetadata()["RecurrentBias"]);
            }
        }
    }

    /// <summary>A forecaster saved with a GRU of an earlier release keeps that GRU when it is loaded.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AForecasterSavedWithAnotherGru_ForecastsAsItDid(bool resetAfter)
    {
        static NeuralNetworkArchitecture<double> Series(List<ILayer<double>>? layers = null) =>
            new(InputType.TwoDimensional, NeuralNetworkTaskType.Regression, inputHeight: 12, inputWidth: 1, layers: layers);
        static DeepFactorOptions<double> Options() => new()
        {
            LookbackWindow = 12, ForecastHorizon = 4, NumFactors = 2, FactorHiddenDimension = 5, LocalHiddenDimension = 3, Seed = 3,
        };

        var before = LayerHelper<double>.CreateDefaultDeepFactorLayers(12, 4, 1, 2, 5, 3)
            .Select(layer => layer is GRULayer<double> gru
                ? new GRULayer<double>(5, returnSequences: gru.GetMetadata()["ReturnSequences"] == bool.TrueString, resetAfter: resetAfter)
                : layer)
            .ToList();
        var history = new Tensor<double>(Enumerable.Range(0, 12).Select(i => Math.Sin(0.7 * i)).ToArray(), new[] { 1, 12, 1 });
        var saved = new DeepFactor<double>(Series(before), Options());
        var forecast = saved.Predict(history).ToArray();

        var loaded = new DeepFactor<double>(Series(), Options());
        Assert.NotEqual(forecast, loaded.Predict(history).ToArray());
        loaded.Deserialize(saved.Serialize());
        Same(forecast, loaded.Predict(history).ToArray(), "loaded");
        Same(forecast, loaded.Clone().Predict(history).ToArray(), "clone");
    }

    [Fact]
    public void ABidirectionalLayerOfFinalStates_KeepsEachSampleToItself()
    {
        var layer = new BidirectionalLayer<double>(new GRULayer<double>(5), activationFunction: new IdentityActivation<double>() as IActivationFunction<double>, concatenate: true);
        layer.SetTrainingMode(false);
        var all = layer.Forward(Input("gru")).ToArray();
        for (int b = 0; b < Batch; b++)
        {
            var one = layer.Forward(new Tensor<double>(Input("gru").ToArray().Skip(b * Steps * Inputs).Take(Steps * Inputs).ToArray(), new[] { 1, Steps, Inputs }));
            Same(all.Skip(b * 10).Take(10).ToArray(), one.ToArray(), $"sample {b}");
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ThroughTheBuilder_ItLearnsPredictsSavesAndLoads(bool lstm)
    {
        await Task.Yield();
        // The label is the kind of the first step, so the state has to carry it to the end.
        const int rows = 96;
        var random = new Random(11);
        var x = new Tensor<double>(new[] { rows, Steps, Inputs });
        var y = new Tensor<double>(new[] { rows, Outputs });
        for (int row = 0; row < rows; row++)
        {
            for (int step = 0; step < Steps; step++)
                for (int f = 0; f < Inputs; f++) x[row, step, f] = 0.2 * (random.NextDouble() - 0.5);
            x[row, 0, row % Outputs] = 2;
            y[row, row % Outputs] = 1;
        }

        var architecture = Architecture(NeuralNetworkTaskType.SequenceClassification);
        GatedRecurrentNetworkBase<double> model = lstm
            ? new LSTMNeuralNetwork<double>(architecture, options: new LSTMOptions { HiddenSizes = new[] { 12 } })
            : new GRUNeuralNetwork<double>(architecture, options: new GRUOptions { HiddenSizes = new[] { 12 } });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1e-2, MaxIterations = 60, BatchSize = 16,
            }))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .BuildAsync();

        var predicted = result.Predict(x);
        Assert.Equal(new[] { rows, Outputs }, predicted.Shape.ToArray());
        int right = Enumerable.Range(0, rows).Count(row => Enumerable.Range(0, Outputs).OrderByDescending(c => predicted[row, c]).First() == row % Outputs);
        Assert.True(right > 0.95 * rows, $"{right} of {rows} sequences are right.");

        string path = Path.Combine(Path.GetTempPath(), "aidotnet-recurrent-" + Guid.NewGuid().ToString("N") + ".model");
        try
        {
            AiModelResult<double, Tensor<double>, Tensor<double>> loaded;
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path,
                    _ => lstm ? new LSTMNeuralNetwork<double>() : new GRUNeuralNetwork<double>());
            }

            Same(predicted.ToArray(), loaded.Predict(x).ToArray(), "loaded");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
