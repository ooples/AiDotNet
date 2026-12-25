using System.IO;
using System.Reflection;
using System.Text.Json;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Checks <see cref="EchoStateNetwork{T}"/> against Jaeger 2001 written out in numpy
/// (tools/reference-data/echo_state_network_reference.py), and files saved by earlier releases
/// (scripts/reference-fixtures/released_classic_networks).
/// </summary>
public class EchoStateNetworkPaperTests
{
    private const int Batch = 2, Steps = 30, Inputs = 2, Outputs = 2, Reservoir = 8;

    private static JsonElement Fixture(string name)
    {
        string relative = Path.Combine("UnitTests", "NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e, string name) => e.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static void Close(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what} {i}: expected {expected[i]}, got {actual[i]}");
    }

    private static NeuralNetworkArchitecture<double> Architecture(int inputs, int outputs) => new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs);

    private static EchoStateNetworkOptions Options() => new() { Seed = 3, LeakingRate = 0.3, Regularization = 1e-3, WarmupPeriod = 4 };

    private static EchoStateNetwork<double> Network(JsonElement reference, IActivationFunction<double>? output = null)
    {
        var network = new EchoStateNetwork<double>(Architecture(Inputs, Outputs), Reservoir,
            reservoirInputScalarActivation: null, outputScalarActivation: output, options: Options());
        Set(network, "_inputWeights", Matrix(Values(reference, "inputWeights"), Inputs, Reservoir));
        Set(network, "_reservoirWeights", Matrix(Values(reference, "reservoirWeights"), Reservoir, Reservoir));
        Set(network, "_reservoirBias", new Vector<double>(Values(reference, "reservoirBias")));
        return network;
    }

    private static void Set(object target, string field, object value)
        => (target.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingFieldException(field)).SetValue(target, value);

    private static Matrix<double> Matrix(double[] values, int rows, int columns)
    {
        var matrix = new Matrix<double>(rows, columns);
        for (int i = 0; i < values.Length; i++) matrix[i / columns, i % columns] = values[i];
        return matrix;
    }

    private static Tensor<double> Sequences(JsonElement reference, string name, double scale = 1.0)
        => new(new[] { Batch, Steps, Inputs }, new Vector<double>(Values(reference, name).Select(v => v * scale).ToArray()));

    [Fact(Timeout = 60000)]
    public async Task StatesReadoutAndPredictions_MatchNumpy()
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        using var network = Network(reference);
        var inputs = Sequences(reference, "inputs");
        Close(Values(reference, "states"), network.GetNamedLayerActivations(inputs)["Reservoir"].ToArray(), 1e-12, "state");

        network.Train(inputs, Sequences(reference, "targets"));
        var predictions = network.Predict(inputs);
        Assert.Equal(new[] { Batch, Steps, Outputs }, predictions.Shape.ToArray());
        Close(Values(reference, "predictions"), predictions.ToArray(), 1e-9, "prediction");
    }

    [Fact(Timeout = 60000)]
    public async Task SequencesTrainedOneByOne_GiveTheSameReadout()
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        using var network = Network(reference);
        double[] inputs = Values(reference, "inputs"), targets = Values(reference, "targets");
        int length = Steps * Inputs;
        for (int b = 0; b < Batch; b++)
        {
            network.Train(
                new Tensor<double>(new[] { Steps, Inputs }, new Vector<double>(inputs.Skip(b * length).Take(length).ToArray())),
                new Tensor<double>(new[] { Steps, Outputs }, new Vector<double>(targets.Skip(b * length).Take(length).ToArray())));
        }

        Close(Values(reference, "predictions"), network.Predict(Sequences(reference, "inputs")).ToArray(), 1e-9, "prediction");
    }

    [Fact(Timeout = 60000)]
    public async Task TanhReadout_IsFittedBeforeTheActivation()
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        using var network = Network(reference, new TanhActivation<double>());
        network.Train(Sequences(reference, "inputs"), Sequences(reference, "targets", 0.9));
        Close(Values(reference, "tanhPredictions"), network.Predict(Sequences(reference, "inputs")).ToArray(), 1e-8, "prediction");
    }

    [Fact(Timeout = 60000)]
    public async Task PredictSequence_CarriesTheState()
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        using var network = Network(reference);
        network.Train(Sequences(reference, "inputs"), Sequences(reference, "targets"));
        double[] first = Values(reference, "inputs").Take(Steps * Inputs).ToArray();
        var steps = Enumerable.Range(0, Steps)
            .Select(t => new Tensor<double>(new[] { 1, Inputs }, new Vector<double>(first.Skip(t * Inputs).Take(Inputs).ToArray()))).ToList();

        var outputs = network.PredictSequence(steps.Take(10).ToList());
        outputs.AddRange(network.PredictSequence(steps.Skip(10).ToList(), resetState: false));
        Close(Values(reference, "predictions").Take(Steps * Outputs).ToArray(), outputs.SelectMany(o => o.ToArray()).ToArray(), 1e-9, "prediction");
    }

    [Fact(Timeout = 60000)]
    public async Task SaveLoadAndClone_KeepPredictions()
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        using var network = Network(reference);
        var inputs = Sequences(reference, "inputs");
        network.Train(inputs, Sequences(reference, "targets"));
        using var loaded = new EchoStateNetwork<double>(Architecture(Inputs, Outputs), Reservoir,
            reservoirInputScalarActivation: null, options: Options());
        loaded.Deserialize(network.Serialize());
        Close(Values(reference, "predictions"), loaded.Predict(inputs).ToArray(), 1e-9, "loaded");
        Close(Values(reference, "predictions"), network.Clone().Predict(inputs).ToArray(), 1e-9, "clone");
    }

    [Theory(Timeout = 60000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ACopyMadeWhileTraining_CountsTheEarlierSequences(bool file)
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        double[] inputs = Values(reference, "inputs"), targets = Values(reference, "targets");
        int length = Steps * Inputs;
        Tensor<double> Part(double[] values, int b) => new(new[] { Steps, Inputs }, new Vector<double>(values.Skip(b * length).Take(length).ToArray()));

        using var network = Network(reference);
        network.Train(Part(inputs, 0), Part(targets, 0));
        using var loaded = new EchoStateNetwork<double>(Architecture(Inputs, Outputs), Reservoir,
            reservoirInputScalarActivation: null, options: Options());
        if (file) loaded.Deserialize(network.Serialize());
        using var copy = file ? loaded : Assert.IsType<EchoStateNetwork<double>>(network.Clone());
        copy.Train(Part(inputs, 1), Part(targets, 1));
        Close(Values(reference, "predictions"), copy.Predict(Sequences(reference, "inputs")).ToArray(), 1e-9, "prediction");
    }

    [Theory(Timeout = 60000)]
    [InlineData("0.236.1")]
    [InlineData("0.237.1")]
    public async Task AFileFromAnEarlierRelease_PredictsWhatThatReleaseDid(string release)
    {
        await Task.Yield();
        var saved = Fixture($"released_classic_networks_{release}.json").GetProperty("echoStateNetwork");
        EchoStateNetwork<double> Empty() => new(Architecture(2, 1), 12, reservoirInputScalarActivation: null, options: new EchoStateNetworkOptions());
        using var network = Empty();
        network.Deserialize(Convert.FromBase64String(saved.GetProperty("saved").GetString() ?? string.Empty));
        // Saving it again keeps it a model of that release.
        using var again = Empty();
        again.Deserialize(network.Serialize());

        var rows = saved.GetProperty("inputs").EnumerateArray()
            .Select(row => new Tensor<double>(new[] { 1, 2 }, new Vector<double>(row.EnumerateArray().Select(v => v.GetDouble()).ToArray()))).ToList();
        Close(Values(saved, "outputs"), rows.Select(row => network.Predict(row)[0]).ToArray(), 1e-9, "output");
        Close(Values(saved, "outputs"), rows.Select(row => again.Predict(row)[0]).ToArray(), 1e-9, "output");
        Assert.Throws<NotSupportedException>(() => network.Predict(new Tensor<double>(new[] { 3, 2 })));
        Assert.Throws<NotSupportedException>(() => network.PredictSequence(rows));
    }

    [Fact(Timeout = 60000)]
    public async Task RejectedFit_PreservesLegacySettledStateAndProjection()
    {
        await Task.Yield();
        using var network = new EchoStateNetwork<double>(Architecture(2, 1), 2,
            reservoirInputScalarActivation: new TanhActivation<double>(),
            reservoirOutputScalarActivation: new TanhActivation<double>(),
            outputScalarActivation: new SigmoidActivation<double>(),
            options: new EchoStateNetworkOptions { Seed = 4, WarmupPeriod = 0, LeakingRate = 1.0 });
        Set(network, "_readoutUsesSettledState", true);
        Set(network, "_inputWeights", Matrix(new[] { 1.0, 0.0, 0.0, 1.0 }, 2, 2));
        Set(network, "_reservoirWeights", new Matrix<double>(2, 2));
        Set(network, "_reservoirBias", new Vector<double>(2));
        Set(network, "_outputWeights", new Tensor<double>(new[] { 2, 1 }, new Vector<double>(new[] { 1.0, -1.0 })));
        Set(network, "_outputBias", new Vector<double>(1));
        var row = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 1.0, 2.0 }));
        double expected = 1.0 / (1.0 + Math.Exp(Math.Tanh(2.0) - Math.Tanh(1.0)));
        Assert.Equal(expected, network.Predict(row)[0], 10);
        Assert.Throws<ArgumentException>(() => network.Train(row, new Tensor<double>(new[] { 1, 1 })));
        Assert.Equal(expected, network.Predict(row)[0], 10);
        Assert.Throws<NotSupportedException>(() => network.Predict(new Tensor<double>(new[] { 2, 2 })));
    }

    [Fact(Timeout = 60000)]
    public async Task InputsThatCannotTrain_AreRejected()
    {
        await Task.Yield();
        using var network = new EchoStateNetwork<double>(Architecture(2, 1), 12, reservoirInputScalarActivation: null, options: Options());
        // Four steps are all warm-up.
        Assert.Throws<ArgumentException>(() => network.Train(new Tensor<double>(new[] { 4, 2 }), new Tensor<double>(new[] { 4, 1 })));
        Assert.Throws<ArgumentException>(() => network.Train(new Tensor<double>(new[] { 9, 2 }), new Tensor<double>(new[] { 1, 1 })));
        Assert.Throws<ArgumentException>(() => network.Predict(new Tensor<double>(new[] { 9, 3 })));

        network.SetRegularization(0);
        Assert.Throws<InvalidOperationException>(() => network.Train(new Tensor<double>(new[] { 9, 2 }), new Tensor<double>(new[] { 9, 1 })));

        var custom = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 2, outputSize: 1, layers: new List<ILayer<double>> { new DenseLayer<double>(1) });
        Assert.Throws<NotSupportedException>(() => new EchoStateNetwork<double>(custom, 12, reservoirInputScalarActivation: null));
    }

    private sealed class DividedByItsNorm : ActivationFunctionBase<double>
    {
        protected override bool SupportsScalarOperations() => false;

        public override Vector<double> Activate(Vector<double> input)
        {
            double size = 1 + input.ToArray().Sum(Math.Abs);
            return new Vector<double>(input.ToArray().Select(v => v / size).ToArray());
        }
    }

    [Fact(Timeout = 60000)]
    public async Task AVectorActivation_IsAppliedToEachRow()
    {
        await Task.Yield();
        var activation = new DividedByItsNorm();
        var rows = activation.Activate(new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new[] { 1.0, 2.0, 30.0, -9.0 })));
        Assert.Equal(new[] { 1.0 / 4, 2.0 / 4, 30.0 / 40, -9.0 / 40 }, rows.ToArray());

        var reference = Fixture("echo_state_network_reference.json");
        EchoStateNetwork<double> Create(IVectorActivationFunction<double>? output) => new(Architecture(Inputs, Outputs), Reservoir,
            reservoirInputVectorActivation: activation, reservoirVectorActivation: activation, outputVectorActivation: output, options: Options());
        using var plain = Create(null);
        using var network = Create(activation);
        plain.Train(Sequences(reference, "inputs"), Sequences(reference, "targets"));
        foreach (string name in new[] { "_outputWeights", "_outputBias" })
        {
            var field = typeof(EchoStateNetwork<double>).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingFieldException(name);
            field.SetValue(network, field.GetValue(plain));
        }
        Set(network, "_readoutUsesSettledState", false);

        // The output activation sees one step of one sequence at a time.
        var linear = plain.Predict(Sequences(reference, "inputs")).ToArray();
        var expected = Enumerable.Range(0, linear.Length / Outputs).SelectMany(row =>
            activation.Activate(new Vector<double>(linear.Skip(row * Outputs).Take(Outputs).ToArray())).ToArray()).ToArray();
        Close(expected, network.Predict(Sequences(reference, "inputs")).ToArray(), 1e-12, "batched prediction");

        double[] first = Values(reference, "inputs").Take(Steps * Inputs).ToArray();
        var steps = Enumerable.Range(0, Steps)
            .Select(t => new Tensor<double>(new[] { 1, Inputs }, new Vector<double>(first.Skip(t * Inputs).Take(Inputs).ToArray()))).ToList();
        var split = network.PredictSequence(steps.Take(7).ToList());
        split.AddRange(network.PredictSequence(steps.Skip(7).ToList(), resetState: false));
        Close(expected.Take(Steps * Outputs).ToArray(), split.SelectMany(o => o.ToArray()).ToArray(), 1e-12, "split prediction");
    }

    [Fact(Timeout = 60000)]
    public async Task ValuesThatAreNotFinite_DoNotReachTheRunningSums()
    {
        await Task.Yield();
        var reference = Fixture("echo_state_network_reference.json");
        using var network = Network(reference);
        var spoiled = Values(reference, "targets");
        spoiled[^1] = double.NaN;
        var shape = new[] { Batch, Steps, Inputs };
        Assert.Equal("expectedOutput", Assert.Throws<ArgumentException>(() => network.Train(
            Sequences(reference, "inputs"), new Tensor<double>(shape, new Vector<double>(spoiled)))).ParamName);
        spoiled = Values(reference, "inputs");
        spoiled[3] = double.PositiveInfinity;
        Assert.Equal("input", Assert.Throws<ArgumentException>(() => network.Train(
            new Tensor<double>(shape, new Vector<double>(spoiled)), Sequences(reference, "targets"))).ParamName);

        network.Train(Sequences(reference, "inputs"), Sequences(reference, "targets"));
        Close(Values(reference, "predictions"), network.Predict(Sequences(reference, "inputs")).ToArray(), 1e-9, "prediction");
    }
}
