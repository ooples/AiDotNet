using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using System.Collections.Generic;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>Every setting of the recurrent, convolutional and extreme-learning networks changes the network it is given to.</summary>
public class ClassicNetworkOptionTests
{
    private static NeuralNetworkArchitecture<double> Architecture(
        NeuralNetworkTaskType task = NeuralNetworkTaskType.Regression, NetworkComplexity complexity = NetworkComplexity.Simple)
        => new(inputType: InputType.TwoDimensional, taskType: task, complexity: complexity,
            inputHeight: 5, inputWidth: 3, outputSize: 2);

    private static Tensor<double> Sequence()
        => new(new[] { 1, 5, 3 }, new Vector<double>(Enumerable.Range(0, 15).Select(i => Math.Sin(i + 1.0)).ToArray()));

    private static int[] Widths(NeuralNetworkBase<double> network) => network.Layers
        .Where(l => l is LSTMLayer<double> or GRULayer<double> or RecurrentLayer<double>).Select(l => l.GetOutputShape()[^1]).ToArray();

    // Adam's first step moves every parameter with a gradient by almost exactly the learning rate.
    private static double FirstStep(NeuralNetworkBase<double> network)
    {
        using (network)
        {
            var input = Sequence();
            var target = network.Predict(input);
            var shifted = new Tensor<double>(target.Shape.ToArray(), new Vector<double>(target.ToArray().Select(v => v + 1.0).ToArray()));
            var before = network.GetParameters().ToArray();
            network.Train(input, shifted);
            var after = network.GetParameters().ToArray();
            return before.Select((v, i) => Math.Abs(after[i] - v)).Max();
        }
    }

    [Fact(Timeout = 60000)]
    public async Task WidthDepthAndDropout_ShapeTheStack()
    {
        await Task.Yield();
        using var lstm = new LSTMNeuralNetwork<double>(Architecture(), outputActivation: null,
            options: new LSTMOptions { HiddenSize = 7, NumLayers = 3, DropoutRate = 0.25 });
        Assert.Equal(new[] { 7, 7, 7 }, Widths(lstm));
        Assert.Equal(2, lstm.Layers.Count(l => l is DropoutLayer<double>));

        using var gru = new GRUNeuralNetwork<double>(Architecture(), options: new GRUOptions { HiddenSize = 6, NumLayers = 2, DropoutRate = 0 });
        Assert.Equal(new[] { 6, 6 }, Widths(gru));
        Assert.DoesNotContain(gru.Layers, l => l is DropoutLayer<double>);

        using var both = new GRUNeuralNetwork<double>(Architecture(), options: new GRUOptions { HiddenSize = 6, Bidirectional = true });
        Assert.Contains(both.Layers, l => l is BidirectionalLayer<double>);

        using var plain = new RecurrentNeuralNetwork<double>(Architecture(),
            options: new RecurrentNeuralNetworkOptions { HiddenSize = 5, NumLayers = 3, DropoutRate = 0.1 });
        Assert.Equal(new[] { 5, 5, 5 }, Widths(plain));
        Assert.Equal(2, plain.Layers.Count(l => l is DropoutLayer<double>));
    }

    [Theory(Timeout = 120000)]
    [InlineData(0.001)]
    [InlineData(0.02)]
    public async Task LearningRate_SetsTheStep(double rate)
    {
        await Task.Yield();
        Assert.Equal(rate, FirstStep(new LSTMNeuralNetwork<double>(Architecture(), outputActivation: null,
            options: new LSTMOptions { HiddenSize = 4, LearningRate = rate })), rate * 0.01);
        Assert.Equal(rate, FirstStep(new GRUNeuralNetwork<double>(Architecture(),
            options: new GRUOptions { HiddenSize = 4, DropoutRate = 0, LearningRate = rate })), rate * 0.01);
        Assert.Equal(rate, FirstStep(new RecurrentNeuralNetwork<double>(Architecture(),
            options: new RecurrentNeuralNetworkOptions { HiddenSize = 4, LearningRate = rate })), rate * 0.01);
    }

    // Loading a file into a network that has trained must not leave the old learning rate in its default optimizer.
    [Fact(Timeout = 120000)]
    public async Task LoadingInPlace_UsesTheSavedLearningRate_AndKeepsAGivenOptimizer()
    {
        await Task.Yield();
        RecurrentNeuralNetwork<double> Build(double rate, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
            => new(Architecture(), options: new RecurrentNeuralNetworkOptions { HiddenSize = 4, LearningRate = rate }, optimizer: optimizer);
        using var saved = Build(0.001);
        saved.Predict(Sequence());
        var file = saved.Serialize();

        var trained = Build(0.02);
        trained.Train(Sequence(), new Tensor<double>(trained.Predict(Sequence()).Shape.ToArray()));
        trained.Deserialize(file);
        Assert.Equal(0.001, FirstStep(trained), 0.00001);

        var own = Build(0.02, new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.03 }));
        own.Deserialize(file);
        Assert.Equal(0.03, FirstStep(own), 0.0003);
    }

    [Fact(Timeout = 120000)]
    public async Task TheGivenOptimizer_Trains()
    {
        await Task.Yield();
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> Optimizer() => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.03 });
        Assert.Equal(0.03, FirstStep(new LSTMNeuralNetwork<double>(Optimizer(), Architecture(), lossFunction: null,
            cellActivation: null, gateActivation: null, options: new LSTMOptions { HiddenSize = 4 })), 0.0003);
        Assert.Equal(0.03, FirstStep(new LSTMNeuralNetwork<double>(Optimizer(), Architecture(), lossFunction: null,
            cellVectorActivation: null, gateVectorActivation: null, options: new LSTMOptions { HiddenSize = 4 })), 0.0003);
        Assert.Equal(0.03, FirstStep(new RecurrentNeuralNetwork<double>(Architecture(),
            options: new RecurrentNeuralNetworkOptions { HiddenSize = 4 }, optimizer: Optimizer())), 0.0003);
    }

    [Fact(Timeout = 60000)]
    public async Task LstmActivations_ReachTheCells()
    {
        await Task.Yield();
        LSTMNeuralNetwork<double> Build(IActivationFunction<double>? cell, IActivationFunction<double>? output) => new(
            Architecture(), outputActivation: output, cellGateActivation: cell, options: new LSTMOptions { HiddenSize = 4, Seed = 1 });
        using var tanh = Build(null, null);
        using var relu = Build(new ReLUActivation<double>(), new ReLUActivation<double>());
        tanh.Predict(Sequence());
        relu.Predict(Sequence());
        relu.SetParameters(tanh.GetParameters());
        Assert.NotEqual(tanh.Predict(Sequence()).ToArray(), relu.Predict(Sequence()).ToArray());

        // One LSTM layer cannot give its candidate and its output different functions.
        Assert.Throws<NotSupportedException>(() => Build(new ReLUActivation<double>(), null));
        Assert.Throws<NotSupportedException>(() => new LSTMNeuralNetwork<double>(
            Architecture(), outputActivation: null, forgetGateActivation: new TanhActivation<double>()));
    }

    private sealed class LegacyRnn : RecurrentNeuralNetwork<double>
    {
        public LegacyRnn() : base(ClassicNetworkOptionTests.Architecture(),
            options: new RecurrentNeuralNetworkOptions { HiddenSize = 4, LearningRate = 0.025 }) { }

        public void RestoreLegacyLayout()
        {
            var state = new AiDotNet.Models.ModelStateRegistry<double>();
            RegisterState(state);
            state.RestoreAbsentAfterParameters();
        }
    }

    [Fact]
    public void LegacyRnn_RestartsOnlyTheCachedDefaultOptimizer()
    {
        using var network = new LegacyRnn();
        var cached = network.ResolveTrainingOptimizer();
        network.RestoreLegacyLayout();
        Assert.NotSame(cached, network.ResolveTrainingOptimizer());

        var configured = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.03 });
        network.SetBaseTrainOptimizer(configured);
        network.RestoreLegacyLayout();
        Assert.Same(configured, network.ResolveTrainingOptimizer());
    }

    [Fact(Timeout = 60000)]
    public async Task GruSequenceToSequence_GivesLinearScoresForEveryStep()
    {
        await Task.Yield();
        using var gru = new GRUNeuralNetwork<double>(Architecture(NeuralNetworkTaskType.SequenceToSequence), options: new GRUOptions { HiddenSize = 8, Seed = 2 });
        gru.Predict(Sequence());
        var readout = Assert.IsType<TimeDistributedLayer<double>>(gru.Layers.Last());
        var parameters = new double[readout.GetParameters().Length];
        parameters[parameters.Length - 2] = -2;
        parameters[parameters.Length - 1] = 3;
        readout.SetParameters(new Vector<double>(parameters));
        var scores = gru.Predict(Sequence());
        Assert.Equal(new[] { 1, 5, 2 }, scores.Shape.ToArray());
        Assert.Equal(Enumerable.Repeat(new[] { -2.0, 3.0 }, 5).SelectMany(pair => pair), scores.ToArray());
    }

    [Theory]
    [InlineData(6)]
    [InlineData(7)]
    public void BidirectionalGru_AddsTwoFullWidthDirections(int width)
    {
        using var gru = new GRUNeuralNetwork<double>(Architecture(),
            options: new GRUOptions { HiddenSize = width, Bidirectional = true });
        gru.Predict(Sequence());
        var first = Assert.IsType<BidirectionalLayer<double>>(gru.Layers.First());
        Assert.Equal(width, first.GetOutputShape()[^1]);
    }

    [Fact(Timeout = 60000)]
    public async Task BadSettings_AreRejected()
    {
        await Task.Yield();
        Assert.ThrowsAny<ArgumentException>(() => new LSTMNeuralNetwork<double>(Architecture(), outputActivation: null, options: new LSTMOptions { HiddenSize = 0 }));
        Assert.ThrowsAny<ArgumentException>(() => new GRUNeuralNetwork<double>(Architecture(), options: new GRUOptions { DropoutRate = 1.0 }));
        Assert.ThrowsAny<ArgumentException>(() => new RecurrentNeuralNetwork<double>(Architecture(), options: new RecurrentNeuralNetworkOptions { LearningRate = 0 }));
    }

    private static NeuralNetworkArchitecture<double> Image() => new(inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.Regression, inputDepth: 1, inputHeight: 8, inputWidth: 8, outputSize: 2);

    [Fact(Timeout = 60000)]
    public async Task ConvolutionalSettings_ShapeTheStack()
    {
        await Task.Yield();
        using var network = new ConvolutionalNeuralNetwork<double>(Image(), options: new ConvolutionalNeuralNetworkOptions
        {
            ConvolutionLayerCount = 3, FilterCount = 4, KernelSize = 5, DenseLayerCount = 2, DenseLayerSize = 6, DropoutRate = 0.5,
        });
        Assert.Equal(2, network.Predict(new Tensor<double>(new[] { 1, 8, 8 })).Length);
        // Padding of 2 keeps each 5x5 convolution at the image size, so three poolings leave 1x1.
        long expected = (25 * 1 * 4 + 4) + 2 * (25 * 4 * 4 + 4) + (4 * 6 + 6) + (6 * 6 + 6) + (6 * 2 + 2);
        Assert.Equal(expected, network.GetParameterCount());
        Assert.Equal(2, network.Layers.Count(l => l is DropoutLayer<double>));
    }

    [Fact(Timeout = 60000)]
    public async Task Predict_KeepsEvaluationMode()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 2);
        using var network = new FeedForwardNeuralNetwork<double>(architecture);
        network.SetTrainingMode(false);
        network.Predict(new Tensor<double>(new[] { 1, 3 }));
        Assert.False(network.IsTrainingMode);
    }

    private static ExtremeLearningMachine<double> Machine(int hidden, double regularization) => new(
        new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1),
        hidden, options: new ExtremeLearningMachineOptions { Regularization = regularization, Seed = 5 });

    private static Tensor<double> Table(int from, int to, int columns, Func<int, int, double> value)
        => new(new[] { to - from, columns }, new Vector<double>(Enumerable.Range(from * columns, (to - from) * columns)
            .Select(i => value(i / columns, i % columns)).ToArray()));

    [Fact(Timeout = 60000)]
    public async Task ExtremeLearningMachine_LearnsFromEveryBatch()
    {
        await Task.Yield();
        double X(int row, int column) => Math.Sin(1.7 * row + column);
        double Y(int row, int column) => X(row, 0) * X(row, 1);
        using var whole = Machine(6, 0.01);
        using var parts = Machine(6, 0.01);
        whole.Train(Table(0, 40, 2, X), Table(0, 40, 1, Y));
        parts.Train(Table(0, 15, 2, X), Table(0, 15, 1, Y));
        using var clone = Assert.IsType<ExtremeLearningMachine<double>>(parts.Clone());
        using var restored = Machine(6, 0.01);
        restored.Deserialize(parts.Serialize());

        var expected = whole.Predict(Table(0, 40, 2, X)).ToArray();
        foreach (var resumed in new[] { parts, clone, restored })
        {
            resumed.Train(Table(15, 40, 2, X), Table(15, 40, 1, Y));
            var actual = resumed.Predict(Table(0, 40, 2, X)).ToArray();
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-8);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task ExtremeLearningMachine_UsesItsRidgeStrength()
    {
        await Task.Yield();
        var x = Table(0, 30, 2, (row, column) => Math.Cos(row * (column + 1.3)));
        var y = Table(0, 30, 1, (row, _) => 1.0 + row % 3);
        // One hidden unit and one output is a valid network.
        using var small = Machine(1, 0.0);
        using var strong = Machine(1, 1e6);
        small.Train(x, y);
        strong.Train(x, y);
        Assert.True(strong.Predict(x).ToArray().Max(Math.Abs) < 0.01 * small.Predict(x).ToArray().Max(Math.Abs));

        // Without a ridge term the pseudoinverse gives the smallest exact fit, here of one sample by six weights.
        using var smallest = Machine(6, 0.0);
        smallest.Train(Table(0, 1, 2, (_, column) => column), Table(0, 1, 1, (_, _) => 1.0));
        Assert.Equal(1.0, smallest.Predict(Table(0, 1, 2, (_, column) => column))[0], 1e-9);
        var hidden = smallest.Layers[1].Forward(smallest.Layers[0].Forward(Table(0, 1, 2, (_, column) => column))).ToArray();
        var weights = smallest.Layers[2].GetParameters().ToArray();
        double square = hidden.Sum(h => h * h);
        for (int i = 0; i < 6; i++) Assert.Equal(hidden[i] / square, weights[i], 1e-9);
        Assert.Equal(0.01, new ExtremeLearningMachineOptions().Regularization);
        Assert.Throws<ArgumentOutOfRangeException>(() => Machine(6, -1.0));
    }

    [Theory(Timeout = 60000)]
    [InlineData(60)]
    [InlineData(100)]
    public async Task ExtremeLearningMachine_SmallTableDefaultRegularization_GeneralizesAndReloads(int nTrain)
    {
        await Task.Yield();
        const int nTest = 80, d = 4;
        var rng = new Random(42);
        var xTrain = new Tensor<double>([nTrain, d]);
        var yTrain = new Tensor<double>([nTrain, 1]);
        var xTest = new Tensor<double>([nTest, d]);
        var yTest = new Tensor<double>([nTest, 1]);

        void Fill(Tensor<double> x, Tensor<double> y, int rows)
        {
            for (int i = 0; i < rows; i++)
            {
                double x0 = rng.NextDouble() * 4.0 - 2.0;
                double x1 = rng.NextDouble() * 4.0 - 2.0;
                double x2 = rng.NextDouble() * 4.0 - 2.0;
                double x3 = rng.NextDouble() * 4.0 - 2.0;
                x[i, 0] = x0;
                x[i, 1] = x1;
                x[i, 2] = x2;
                x[i, 3] = x3;
                y[i, 0] = 0.5 * x0 + 0.3 * x1 * x1 - 0.4 * x2 + 0.1 * (rng.NextDouble() * 2.0 - 1.0);
            }
        }

        Fill(xTrain, yTrain, nTrain);
        Fill(xTest, yTest, nTest);

        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: d,
            outputSize: 1);
        using var elm = new ExtremeLearningMachine<double>(arch, 100, options: new ExtremeLearningMachineOptions { Seed = 5 });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(elm)
            .BuildAsync(xTrain, yTrain);

        var pred = result.Predict(xTest).ToArray();
        var truth = yTest.ToArray();
        double meanY = truth.Average();
        double ssTot = truth.Sum(v => (v - meanY) * (v - meanY));
        double ssRes = pred.Zip(truth, (p, t) => (p - t) * (p - t)).Sum();
        double r2 = 1.0 - ssRes / ssTot;
        Assert.True(r2 > 0.6, $"Expected small-table ELM test R^2 > 0.6 for N={nTrain}, got {r2:F4}.");

        using var restored = new ExtremeLearningMachine<double>(arch, 100, options: new ExtremeLearningMachineOptions { Seed = 5 });
        restored.Deserialize(elm.Serialize());
        Assert.Equal(pred, restored.Predict(xTest).ToArray());
    }

    // Files written by scripts/reference-fixtures/released_classic_networks.
    private static byte[] PredictsAsSaved(NeuralNetworkBase<double> network, string release, string name)
    {
        string relative = Path.Combine("UnitTests", "NeuralNetworks", "ReferenceData", $"released_classic_networks_{release}.json");
        using var file = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, relative)));
        var saved = file.RootElement.GetProperty(name);
        double[] Values(string key) => saved.GetProperty(key).EnumerateArray().Select(v => v.GetDouble()).ToArray();

        var bytes = Convert.FromBase64String(saved.GetProperty("saved").GetString() ?? string.Empty);
        network.Deserialize(bytes);
        var expected = Values("outputs");
        var actual = network.Predict(new Tensor<double>(new[] { 3, 2 }, new Vector<double>(Values("inputs")))).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-9);
        return bytes;
    }

    [Theory(Timeout = 60000)]
    [InlineData("0.236.1")]
    [InlineData("0.237.1")]
    public async Task FilesFromEarlierReleases_PredictAsBefore(string release)
    {
        await Task.Yield();
        NeuralNetworkArchitecture<double> Vectors() => new(inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1);

        // This file holds the layer of an auxiliary classifier, which the network no longer has.
        using var residual = new ResidualNeuralNetwork<double>(Vectors());
        var old = PredictsAsSaved(residual, release, "residualNeuralNetwork");
        static bool HoldsClassifier(byte[] file) => System.Text.Encoding.ASCII.GetString(file).Contains("_auxiliaryClassifiers");
        Assert.True(HoldsClassifier(old));

        // Saved again, it is gone, and the network still predicts the same.
        var resaved = residual.Serialize();
        Assert.False(HoldsClassifier(resaved));
        using var again = new ResidualNeuralNetwork<double>(Vectors());
        again.Deserialize(resaved);
        var probe = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 0.3, -0.7 }));
        Assert.Equal(residual.Predict(probe).ToArray(), again.Predict(probe).ToArray());

        var options = new ExtremeLearningMachineOptions();
        using var machine = new ExtremeLearningMachine<double>(Vectors(), 5, options: options);
        PredictsAsSaved(machine, release, "extremeLearningMachine");
        // Training it again uses the ridge strength those releases always used.
        var retrained = Assert.IsType<ExtremeLearningMachineOptions>(machine.GetOptions());
        Assert.Equal(0.01, retrained.Regularization);
    }

    // The default optimizer keeps the model's rate when memory pressure or the caller turns streaming on.
    [Fact(Timeout = 120000)]
    public async Task LearningRate_SetsTheStreamingStep()
    {
        await Task.Yield();
        const double rate = 0.02;
        NeuralNetworkBase<double>[] Networks() =>
        [
            new RecurrentNeuralNetwork<double>(Architecture(), options: new RecurrentNeuralNetworkOptions { HiddenSize = 4, LearningRate = rate }),
            new LSTMNeuralNetwork<double>(Architecture(), outputActivation: null, options: new LSTMOptions { HiddenSize = 4, LearningRate = rate }),
        ];
        foreach (var network in Networks())
        {
            network.StreamingTraining = StreamingTrainingMode.ForceOn;
            Assert.Equal(rate, FirstStep(network), rate * 0.02);
        }
        foreach (var network in Networks())
        {
            network.StreamingTraining = StreamingTrainingMode.ForceOn;
            network.StreamingTrainingLearningRate = 0.003;
            Assert.Equal(0.003, FirstStep(network), 0.003 * 0.02);
        }

        using var other = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 2));
        Assert.Equal(1e-4, other.StreamingTrainingLearningRate);
    }

    [Fact(Timeout = 60000)]
    public async Task ExtremeLearningMachine_TakesItsWidthFromCustomLayers()
    {
        await Task.Yield();
        ExtremeLearningMachine<double> Create(int outputSize) => new(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: outputSize,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(4) { RandomSeed = 3 }, new ActivationLayer<double>(new SigmoidActivation<double>() as IActivationFunction<double>),
                new DenseLayer<double>(1), new ActivationLayer<double>(new IdentityActivation<double>() as IActivationFunction<double>),
            }), 4);
        var x = Table(0, 4, 2, (row, column) => Math.Sin(2.3 * row + column));
        var y = Table(0, 4, 1, (row, _) => row - 1.0);
        using var implied = Create(0);
        using var stated = Create(1);
        implied.Train(x, y);
        stated.Train(x, y);
        Assert.Equal(stated.Predict(x).ToArray(), implied.Predict(x).ToArray());
        Assert.Throws<ArgumentException>(() => implied.Train(x, Table(0, 4, 2, (_, _) => 1.0)));
    }

    [Theory(Timeout = 60000)]
    [InlineData(double.NaN, 0.0)]
    [InlineData(double.PositiveInfinity, 0.01)]
    public async Task ExtremeLearningMachine_RefusesValuesThatAreNotFinite(double bad, double regularization)
    {
        await Task.Yield();
        var x = Table(0, 20, 2, (row, column) => Math.Sin(1.7 * row + column));
        var y = Table(0, 20, 1, (row, _) => Math.Cos(row));
        using var clean = Machine(6, regularization);
        using var tried = Machine(6, regularization);
        clean.Train(x, y);
        Assert.Equal("expectedOutput", Assert.Throws<ArgumentException>(
            () => tried.Train(x, Table(0, 20, 1, (row, _) => row == 7 ? bad : 1.0))).ParamName);
        Assert.Equal("input", Assert.Throws<ArgumentException>(
            () => tried.Train(Table(0, 20, 2, (row, _) => row == 7 ? bad : 1.0), y)).ParamName);
        tried.Train(x, y);
        Assert.Equal(clean.Predict(x).ToArray(), tried.Predict(x).ToArray());
    }
}
