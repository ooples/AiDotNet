using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Newtonsoft.Json.Linq;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.NeuralNetworks;

/// <summary>
/// The feed-forward, convolutional, voxel, gated recurrent and densely connected networks and designs of single layers against the same PyTorch networks
/// (tools/reference-data/classic_networks_reference.py): shapes, outputs, loss and gradients of the first step, five steps
/// with the default optimizer, and training through the builder.
/// </summary>
public class ClassicNetworksReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(FixturePath())));
    private readonly ITestOutputHelper _output;

    public ClassicNetworksReferenceTests(ITestOutputHelper output) => _output = output;

    private static string FixturePath()
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "classic_networks_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
    }

    private static JToken Get(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Values(JToken token) => token.Select(value => (double)value).ToArray();

    // The formulas of the Python script.
    private static double[] Formula(int[] shape, int k)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        double scale = shape.Length > 1 ? Math.Sqrt(3.0 / (count / shape[0])) : 0.05;
        return Enumerable.Range(0, count).Select(i => scale * Math.Sin(i * 12.9898 + k * 78.233 + 0.5)).ToArray();
    }

    private static Tensor<double> Data(params int[] shape) => new(
        Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b))
            .Select(i => Math.Sin(i * 0.7391 + 0.3) + 0.5 * Math.Cos((double)i * i * 0.0137)).ToArray(), shape);

    private static Tensor<double> Targets(string kind, params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        double[] values = kind switch
        {
            "class" or "scores" => Enumerable.Range(0, count).Select(i => i % shape[1] == i / shape[1] * 2 % shape[1] ? 1.0 : 0.0).ToArray(),
            "binary" or "multilabel" => Enumerable.Range(0, count).Select(i => i * 7 % 5 < 2 ? 1.0 : 0.0).ToArray(),
            _ => Data(shape).ToArray().Select(v => v * 0.5).ToArray(),
        };
        return new Tensor<double>(values, shape);
    }

    private static NeuralNetworkTaskType Task(string kind) => kind switch
    {
        "class" => NeuralNetworkTaskType.MultiClassClassification,
        "binary" => NeuralNetworkTaskType.BinaryClassification,
        "multilabel" => NeuralNetworkTaskType.MultiLabelClassification,
        _ => NeuralNetworkTaskType.Regression,
    };

    private static NeuralNetworkArchitecture<double> Image(NeuralNetworkTaskType task, int channels, int side, int outputs, List<ILayer<double>>? layers = null)
        => new(InputType.ThreeDimensional, task, inputDepth: channels, inputHeight: side, inputWidth: side, outputSize: outputs, layers: layers);

    private static IActivationFunction<double> Linear => new IdentityActivation<double>();

    private static (NeuralNetworkBase<double> Network, Tensor<double> Input, Tensor<double> Target) Case(string name)
    {
        string kind = name.Substring(name.IndexOf('-') + 1);
        int outputs = kind switch { "binary" => 1, "regression" => 2, _ => 3 };
        switch (name.Split('-')[0])
        {
            case "mlp":
                return (new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, Task(kind),
                    inputSize: 6, outputSize: outputs), options: new FeedForwardNeuralNetworkOptions { HiddenLayers = new[] { 8, 7 } }),
                    Data(5, 6), Targets(kind, 5, outputs));
            case "cnn":
                return (new ConvolutionalNeuralNetwork<double>(Image(Task(kind), 2, 12, outputs),
                    options: new ConvolutionalNeuralNetworkOptions { FilterCount = 4, DenseLayerSize = 9 }),
                    Data(5, 2, 12, 12), Targets(kind, 5, outputs));
            case "voxel":
                bool two = name == "voxel-2-blocks";
                if (two) kind = "class";
                return (new VoxelCNN<double>(Image(Task(kind), 16, 16, outputs), options: new VoxelCNNOptions
                {
                    VoxelResolution = 16, BaseFilters = two ? 12 : 6, NumConvBlocks = two ? 2 : 3,
                }), Data(3, 1, 16, 16, 16), Targets(kind, 3, outputs));
        }

        switch (name)
        {
            case "gru-sequence":
                return (new GRUNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional,
                    NeuralNetworkTaskType.SequenceClassification, inputHeight: 6, inputWidth: 4, outputSize: 3),
                    options: new GRUOptions { HiddenSize = 8, Bidirectional = true }), Data(5, 6, 4), Targets("class", 5, 3));
            case "densenet-small":
                return (Dense(3, 16, 4, 2, 2), Data(4, 3, 16, 16), Targets("scores", 4, 3));
            case "densenet-large":
                return (Dense(3, 66, 4, 2, 1), Data(2, 3, 66, 66), Targets("scores", 2, 3));
            case "design-dense":
                var dense = new List<ILayer<double>>
                {
                    new DenseLayer<double>(9, (IActivationFunction<double>)new TanhActivation<double>()),
                    new DenseLayer<double>(5, (IActivationFunction<double>)new SigmoidActivation<double>()),
                    new DenseLayer<double>(4, (IActivationFunction<double>)new LeakyReLUActivation<double>(0.01)),
                    new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
                };
                return (new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
                    NeuralNetworkTaskType.MultiClassClassification, inputSize: 6, outputSize: 3, layers: dense)), Data(5, 6), Targets("class", 5, 3));
            case "design-mask":
                var mask = new List<ILayer<double>>
                {
                    new ConvolutionalLayer<double>(5, 3, 1, 1, (IActivationFunction<double>)new ReLUActivation<double>()),
                    new ConvolutionalLayer<double>(1, 1, 1, 0, (IActivationFunction<double>)new SigmoidActivation<double>()),
                };
                return (new ConvolutionalNeuralNetwork<double>(Image(NeuralNetworkTaskType.ImageSegmentation, 2, 8, 64, mask),
                    lossFunction: new BinaryCrossEntropyLoss<double>()), Data(4, 2, 8, 8),
                    new Tensor<double>(Targets("binary", 32, 8).ToArray(), new[] { 4, 1, 8, 8 }));
            case "design-grid":
                var grid = new List<ILayer<double>>
                {
                    new ConvolutionalLayer<double>(5, 3, 1, 1, Linear),
                    new BatchNormalizationLayer<double>(),
                    new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
                    new MaxPoolingLayer<double>(2, 2),
                    new ConvolutionalLayer<double>(6, 1, 1, 0, Linear),
                };
                return (new ConvolutionalNeuralNetwork<double>(Image(NeuralNetworkTaskType.Regression, 2, 8, 96, grid)),
                    Data(4, 2, 8, 8), Targets("regression", 4, 6, 4, 4));
            default:
                throw new ArgumentException(name);
        }
    }

    private static DenseNetNetwork<double> Dense(int channels, int side, int growth, params int[] blocks)
        => new(Seeded(Image(NeuralNetworkTaskType.MultiClassClassification, channels, side, 3)), options: new DenseNetOptions
        {
            Variant = DenseNetVariant.Custom, CustomBlockLayers = blocks, GrowthRate = growth, NumClasses = 3,
            InputChannels = channels, InputHeight = side, InputWidth = side,
        });

    private static void Same(double expected, double actual, string what)
        => Assert.True(Math.Abs(expected - actual) <= 1e-8 * Math.Max(1, Math.Abs(expected)), $"{what}: PyTorch {expected:R}, here {actual:R}");

    private static void Same(double[] expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++) Same(expected[i], values[i], $"{what}[{i}]");
    }

    private static void SameSums(JToken expected, IReadOnlyList<Tensor<double>> actual, string what)
    {
        for (int k = 0; k < actual.Count; k++)
        {
            var pair = Values(expected[k] ?? throw new InvalidDataException(what));
            var values = actual[k].ToArray();
            Same(pair[0], values.Sum(), $"{what} {k}, sum");
            Same(pair[1], values.Sum(v => v * v), $"{what} {k}, sum of squares");
        }
    }

    public static IEnumerable<object[]> Names() => Get(Fixture.Value, "cases").Select(c => new object[] { (string)Get(c, "name")! });

    [Theory]
    [MemberData(nameof(Names))]
    public void Network_MatchesTorch_InOutputGradientsAndFiveDefaultSteps(string name)
    {
        var expected = Get(Fixture.Value, "cases").Single(c => (string)Get(c, "name")! == name);
        var (network, input, target) = Case(name);
        using var owned = network;
        network.Predict(input);   // creates the weights
        var weights = TapeTrainingStep<double>.CollectParameters(network.Layers, structureVersion: -1);
        var linear = Get(expected, "linear").Select(v => (int)v).ToHashSet();
        var scales = Get(expected, "scales").Select(v => (int)v).ToHashSet();
        var shapes = Get(expected, "shapes").Select(s => s.Select(v => (int)v).ToArray()).ToArray();
        Assert.Equal(shapes.Length, weights.Count);
        Assert.Equal((long)Get(expected, "parameters"), weights.Sum(w => (long)w.Length));
        for (int k = 0; k < weights.Count; k++)
        {
            var values = Formula(shapes[k], k);
            bool dense = linear.Contains(k);   // torch keeps [outputs, inputs]
            Assert.Equal(dense ? shapes[k].Reverse() : shapes[k], weights[k].Shape.ToArray());
            double offset = scales.Contains(k) ? 1 : 0;   // batch normalization's scale starts around one
            for (int i = 0; i < values.Length; i++)
                weights[k][dense ? i % shapes[k][1] * shapes[k][0] + i / shapes[k][1] : i] = values[i] + offset;
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(weights[k]);
        }

        network.SetTrainingMode(false);
        Same(Values(Get(expected, "output")), network.Predict(input), "output");

        network.SetTrainingMode(true);
        if (scales.Count == 0)   // an extra forward would move batch normalization's running statistics
        {
            using var tape = new GradientTape<double>();
            var loss = ((LossFunctionBase<double>)network.DefaultLossFunction).ComputeTapeLoss(network.ForwardForTraining(input), target);
            Same((double)Get(expected, "losses")[0]!, loss.ToArray()[0], "loss");
            var gradients = tape.ComputeGradients(loss, weights.ToArray());
            SameSums(Get(expected, "gradients"), weights.Select(w => gradients[w]).ToArray(), "gradient");
        }

        var losses = Values(Get(expected, "losses"));
        for (int step = 0; step < losses.Length; step++)
        {
            network.Train(input, target);
            Same(losses[step], network.GetLastLoss(), $"loss of step {step + 1}");
        }

        SameSums(Get(expected, "weights"), weights, "trained weight");
        network.SetTrainingMode(false);
        Same(Values(Get(expected, "after")), network.Predict(input), "output after training");
    }

    [Fact]
    public void VoxelCNN_DefaultOptions_BuildThePapersNetwork()
    {
        using var network = new VoxelCNN<float>(Image32());
        network.Predict(new Tensor<float>(new[] { 1, 1, 32, 32, 32 }));
        Assert.Equal((long)Get(Get(Fixture.Value, "counts"), "voxel-default-10-classes"), network.ParameterCount);
    }

    [Fact]
    public void DenseNetAndGru_TrainWithThePapersDefaults()
    {
        using var dense = Dense(3, 16, 4, 2, 2);
        var nesterov = Assert.IsType<NesterovAcceleratedGradientOptimizer<double, Tensor<double>, Tensor<double>>>(dense.ResolveTrainingOptimizer());
        Assert.Equal(0.1, nesterov.GetCurrentLearningRate(), 12);
        Assert.Equal(0, new DenseNetOptions().MaxGradNorm);

        GRUNeuralNetwork<double> Gru(GRUOptions? options) => new(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional,
            NeuralNetworkTaskType.SequenceClassification, inputHeight: 6, inputWidth: 4, outputSize: 3), options: options);
        using var gru = Gru(null);
        var adadelta = Assert.IsType<AdaDeltaOptimizer<double, Tensor<double>, Tensor<double>>>(gru.ResolveTrainingOptimizer());
        Assert.Equal(1.0, adadelta.GetCurrentLearningRate(), 12);
        Assert.DoesNotContain(gru.Layers, layer => layer is DropoutLayer<double>);
        using var slower = Gru(new GRUOptions { LearningRate = 0.25 });
        Assert.Equal(0.25, ((AdaDeltaOptimizer<double, Tensor<double>, Tensor<double>>)slower.ResolveTrainingOptimizer()!).GetCurrentLearningRate(), 12);
    }

    // Releases up to 0.239 trained both with AMSGrad. A network from their files goes on with it, also after another save.
    [Theory]
    [InlineData("gru", 0.001)]
    [InlineData("densenet", 1e-4)]
    public void FileOfAnOlderRelease_KeepsTrainingWithAdam(string model, double rate)
    {
        using var old = Default(model);
        var x = Shapes(model, 6, 1).X;
        old.Predict(x);
        var options = old.GetOptions();
        options.GetType().GetProperty("TrainsWithOlderOptimizer", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(options, true);
        if (options is GRUOptions gru) gru.LearningRate = rate;

        using var loaded = Default(model);
        loaded.Deserialize(old.Serialize());
        using var again = Default(model);
        again.Deserialize(loaded.Serialize());
        using var copy = (NeuralNetworkBase<double>)loaded.DeepCopy();
        foreach (var network in new[] { loaded, again, copy })
        {
            var adam = Assert.IsType<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(network.ResolveTrainingOptimizer());
            Assert.Equal(rate, adam.GetCurrentLearningRate(), 12);
        }

        using var current = Default(model);
        current.Deserialize(Default(model).Serialize());
        Assert.IsNotType<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(current.ResolveTrainingOptimizer());
    }

    [Fact]
    public void DenseNet121_HasTorchvisionsParameterCount()
    {
        using var network = DenseNetNetwork<float>.DenseNet121();
        network.Predict(new Tensor<float>(new[] { 1, 3, 224, 224 }));
        Assert.Equal((long)Get(Get(Fixture.Value, "counts"), "densenet121"), network.ParameterCount);
    }

    private static NeuralNetworkArchitecture<float> Image32() => new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
        inputDepth: 32, inputHeight: 32, inputWidth: 32, outputSize: 10);

    [Fact]
    public void Conv3D_StartsWithTheVarianceOfKaimingUniform()
    {
        var layer = new Conv3DLayer<double>(32, 5, 1, 0, (IActivationFunction<double>)new ReLUActivation<double>()) { RandomSeed = 3 };
        layer.Forward(new Tensor<double>(new[] { 1, 4, 5, 5, 5 }));
        var kernel = layer.GetTrainableParameters()[0].ToArray();
        // He et al. 2015: 2 / fan_in with fan_in = 4 * 5^3; 16,000 draws put the estimate within 3 %.
        Assert.InRange(kernel.Average(w => w * w) * 500, 1.94, 2.06);
        Assert.InRange(kernel.Max(Math.Abs), 0.99 * Math.Sqrt(6.0 / 500), Math.Sqrt(6.0 / 500));
    }

    // Three shapes at random places, with noise: which one a row shows cannot be read from single values.
    internal static (Tensor<double> X, Tensor<double> Y) Shapes(string model, int rows, int seed)
    {
        var random = new Random(seed);
        int side = model == "voxel" ? 16 : 12, depth = model == "voxel" ? side : 1, size = side * side * depth;
        var x = new double[rows * size];
        var y = new double[rows * 3];
        for (int r = 0; r < rows; r++)
        {
            int kind = r % 3, top = random.Next(1, side - 6), left = random.Next(1, side - 6), front = depth == 1 ? 0 : random.Next(1, side - 6);
            y[r * 3 + kind] = 1;
            for (int i = 0; i < size; i++) x[r * size + i] = 0.2 * (random.NextDouble() - 0.5);
            for (int d = 0; d < (depth == 1 ? 1 : 5); d++)
                for (int a = 0; a < 5; a++)
                    for (int b = 0; b < 5; b++)
                        if (kind == 0 ? a == 2 : kind == 1 ? b == 2 : a == b)
                            x[r * size + (front + d) * side * side + (top + a) * side + left + b] += 1;
        }

        int[] shape = model switch { "voxel" => new[] { rows, 1, side, side, side }, "mlp" => new[] { rows, size }, "gru" => new[] { rows, side, side }, _ => new[] { rows, 1, side, side } };
        return (new Tensor<double>(x, shape), new Tensor<double>(y, new[] { rows, 3 }));
    }

    internal static double Accuracy(Tensor<double> scores, Tensor<double> y)
    {
        int rows = y.Shape[0];
        return Enumerable.Range(0, rows).Count(r => Enumerable.Range(0, 3).OrderByDescending(c => scores[r, c]).First()
            == Enumerable.Range(0, 3).Single(c => y[r, c] == 1)) / (double)rows;
    }

    internal static NeuralNetworkBase<double> Default(string model) => model switch
    {
        "gru" => new GRUNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional,
            NeuralNetworkTaskType.SequenceClassification, inputHeight: 12, inputWidth: 12, outputSize: 3) { RandomSeed = 5 }),
        "densenet" => Dense(1, 12, 8, 2, 2),
        "mlp" => new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: 144, outputSize: 3) { RandomSeed = 5 }),
        "voxel" => new VoxelCNN<double>(Seeded(Image(NeuralNetworkTaskType.MultiClassClassification, 16, 16, 3)),
            options: new VoxelCNNOptions { VoxelResolution = 16, BaseFilters = 6 }),
        _ => new ConvolutionalNeuralNetwork<double>(Seeded(Image(NeuralNetworkTaskType.MultiClassClassification, 1, 12, 3))),
    };

    private static NeuralNetworkArchitecture<double> Seeded(NeuralNetworkArchitecture<double> architecture)
    {
        architecture.RandomSeed = 5;
        return architecture;
    }

    [Theory(Timeout = 600000)]
    [InlineData("mlp", 0.55)]
    [InlineData("cnn", 0.85)]
    [InlineData("voxel", 0.85)]
    [InlineData("gru", 0.55)]
    [InlineData("densenet", 0.55)]
    public async Task Builder_TrainsWithDefaults_AndFileAndCopyTrainOnAlike(string model, double atLeast)
    {
        var (x, y) = Shapes(model, 300, 1);
        var (heldX, heldY) = Shapes(model, 150, 2);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Default(model))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .BuildAsync();
        double accuracy = Accuracy(result.Predict(heldX), heldY);
        _output.WriteLine($"{model}: {accuracy:0.000} right on held-out rows, {Accuracy(result.Predict(x), y):0.000} on training rows");
        Assert.True(accuracy >= atLeast, $"{model} got {accuracy:0.000} of the held-out rows right.");

        var trained = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(result.Model);
        using var restored = Default(model);
        restored.Deserialize(trained.Serialize());
        using var copy = (NeuralNetworkBase<double>)trained.DeepCopy();
        var answers = trained.Predict(heldX).ToArray();
        Assert.Equal(answers, restored.Predict(heldX).ToArray());
        Assert.Equal(answers, copy.Predict(heldX).ToArray());
        var alone = Enumerable.Range(0, 3).SelectMany(r => trained.Predict(heldX.Slice(0, r, r + 1).Contiguous()).ToArray()).ToArray();
        for (int i = 0; i < alone.Length; i++) Assert.Equal(answers[i], alone[i], 10);

        for (int step = 0; step < 3; step++)
        {
            restored.Train(x, y);
            copy.Train(x, y);
        }

        var continued = copy.Predict(heldX).ToArray();
        Assert.NotEqual(answers, continued);
        Assert.Equal(continued, restored.Predict(heldX).ToArray());
    }

    // The kinds of default network, small enough to run quickly, with 3 classes unless the task has one answer.
    private static NeuralNetworkBase<double> Small(string model, NeuralNetworkTaskType task, ILossFunction<double>? loss = null)
    {
        int outputs = task == NeuralNetworkTaskType.BinaryClassification ? 1 : 3;
        return model switch
        {
            "mlp" => new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, task,
                inputSize: 144, outputSize: outputs) { RandomSeed = 5 }, lossFunction: loss),
            "voxel" => new VoxelCNN<double>(Seeded(Image(task, 16, 16, outputs)), lossFunction: loss,
                options: new VoxelCNNOptions { VoxelResolution = 16, BaseFilters = 6 }),
            _ => new ConvolutionalNeuralNetwork<double>(Seeded(Image(task, 1, 12, outputs)), lossFunction: loss),
        };
    }

    // A classifier with a column per group, also for two groups, and the larger one wins.
    private static NeuralNetworkBase<double> Site(string model, int groups)
    {
        var architecture = model == "mlp"
            ? new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 144, outputSize: groups)
            : model == "voxel"
                ? Image(NeuralNetworkTaskType.MultiClassClassification, 16, 16, groups)
                : Image(NeuralNetworkTaskType.ImageClassification, 1, 12, groups);
        architecture.RandomSeed = 401;
        return model switch
        {
            "mlp" => new FeedForwardNeuralNetwork<double>(architecture, options: new FeedForwardNeuralNetworkOptions { Seed = 401 }),
            "voxel" => new VoxelCNN<double>(architecture, options: new VoxelCNNOptions
            {
                Seed = 401, VoxelResolution = 16, NumConvBlocks = 2, BaseFilters = 16,
            }),
            _ => new ConvolutionalNeuralNetwork<double>(architecture, options: new ConvolutionalNeuralNetworkOptions { Seed = 401 }),
        };
    }

    private static void AssertProbabilities(double[] answers, bool sumToOne, int classes = 3)
    {
        Assert.All(answers, p => Assert.InRange(p, 0.0, 1.0));
        if (!sumToOne) return;
        for (int r = 0; r < answers.Length; r += classes) Assert.Equal(1.0, answers.Skip(r).Take(classes).Sum(), 10);
    }

    [Theory]
    [InlineData("mlp", 2)]
    [InlineData("mlp", 3)]
    [InlineData("cnn", 2)]
    [InlineData("cnn", 3)]
    [InlineData("voxel", 2)]
    [InlineData("voxel", 3)]
    public void SiteSettings_PredictSharesThatAddUpToOne_BeforeAndAfterTraining(string model, int groups)
    {
        using var network = Site(model, groups);
        var x = model switch { "mlp" => Data(3, 144), "voxel" => Data(3, 1, 16, 16, 16), _ => Data(3, 1, 12, 12) };
        var before = network.Predict(x).ToArray();
        Assert.Equal(3 * groups, before.Length);
        Assert.Equal(typeof(SoftmaxActivation<double>), Head(network));
        AssertProbabilities(before, sumToOne: true, groups);
        network.Train(x, Targets("class", 3, groups));
        network.SetTrainingMode(false);
        var after = network.Predict(x).ToArray();
        AssertProbabilities(after, sumToOne: true, groups);
        Assert.NotEqual(before, after);
    }

    [Theory]
    [InlineData("mlp", "binary")]
    [InlineData("mlp", "multilabel")]
    [InlineData("cnn", "binary")]
    [InlineData("cnn", "multilabel")]
    [InlineData("voxel", "binary")]
    [InlineData("voxel", "multilabel")]
    public void DefaultLoss_PredictsProbabilities(string model, string kind)
    {
        using var network = Small(model, Task(kind));
        AssertProbabilities(network.Predict(Shapes(model, 6, 1).X).ToArray(), sumToOne: false);
    }

    [Theory]
    [InlineData("mlp", "class")]
    [InlineData("mlp", "binary")]
    [InlineData("cnn", "class")]
    [InlineData("cnn", "binary")]
    [InlineData("voxel", "class")]
    [InlineData("voxel", "binary")]
    public void RawScoreLoss_TrainsLikeTheProbabilityLoss_AndPredictsTheScoresBehindIt(string model, string kind)
    {
        bool binary = kind == "binary";
        var x = Shapes(model, 6, 1).X;
        var y = Targets(kind, 6, binary ? 1 : 3);
        // Activation and loss in one or in two steps are the same function, so the two networks stay equal.
        using var probabilities = Small(model, Task(kind));
        using var scores = Small(model, Task(kind), binary ? new BinaryCrossEntropyWithLogitsLoss<double>() : new CrossEntropyWithLogitsLoss<double>());
        probabilities.Predict(x);
        scores.Predict(x);
        var from = TapeTrainingStep<double>.CollectParameters(probabilities.Layers, structureVersion: -1);
        var to = TapeTrainingStep<double>.CollectParameters(scores.Layers, structureVersion: -1);
        Assert.Equal(from.Count, to.Count);
        for (int k = 0; k < from.Count; k++) Assert.Equal(from[k].ToArray(), to[k].ToArray());

        for (int step = 0; step < 3; step++)
        {
            probabilities.Train(x, y);
            scores.Train(x, y);
            Assert.Equal(probabilities.GetLastLoss(), scores.GetLastLoss(), 6);
        }

        probabilities.SetTrainingMode(false);
        scores.SetTrainingMode(false);
        var p = probabilities.Predict(x).ToArray();
        var z = scores.Predict(x).ToArray();
        int classes = binary ? 1 : 3;
        for (int r = 0; r < z.Length; r += classes)
        {
            double total = z.Skip(r).Take(classes).Sum(Math.Exp);
            for (int c = r; c < r + classes; c++)
                Assert.Equal(p[c], binary ? 1 / (1 + Math.Exp(-z[c])) : Math.Exp(z[c]) / total, 6);
        }
    }

    // Files of older releases hold these heads. A new network of the same settings builds another one.
    [Theory]
    [InlineData("cnn", "binary", false)]
    [InlineData("cnn", "multilabel", false)]
    [InlineData("cnn", "class", true)]
    [InlineData("mlp", "class", true)]
    [InlineData("voxel", "class", true)]
    public void FileOfAnOlderRelease_KeepsItsHead_ItsAnswers_AndTrainsOn(string model, string kind, bool rawScoreLoss)
    {
        ILossFunction<double>? Loss() => rawScoreLoss ? new CrossEntropyWithLogitsLoss<double>() : null;
        var x = Shapes(model, 6, 1).X;
        int outputs = kind == "binary" ? 1 : 3;
        IActivationFunction<double> oldHead = rawScoreLoss || kind == "multilabel" ? new SoftmaxActivation<double>() : Linear;
        using var old = Small(model, Task(kind), Loss());
        old.Layers[old.Layers.Count - 1] = new DenseLayer<double>(outputs, oldHead);
        var answers = old.Predict(x).ToArray();

        using var loaded = Small(model, Task(kind), Loss());
        Assert.NotEqual(oldHead.GetType(), Head(loaded));
        loaded.Deserialize(old.Serialize());
        using var copy = (NeuralNetworkBase<double>)loaded.DeepCopy();
        foreach (var network in new[] { loaded, copy })
        {
            Assert.Equal(oldHead.GetType(), Head(network));
            Assert.Equal(answers, network.Predict(x).ToArray());
        }

        var y = Targets(kind, 6, outputs);
        loaded.Train(x, y);
        copy.Train(x, y);
        Assert.Equal(oldHead.GetType(), Head(loaded));
        Assert.Equal(loaded.Predict(x).ToArray(), copy.Predict(x).ToArray());
    }

    private static Type? Head(NeuralNetworkBase<double> network)
        => ((LayerBase<double>)network.Layers[network.Layers.Count - 1]).ScalarActivation?.GetType()
            ?? ((LayerBase<double>)network.Layers[network.Layers.Count - 1]).VectorActivation?.GetType();

    // Older releases ignored BaseFilters and NumConvBlocks: whatever their files say, they hold 48, 160 and 512 filters.
    [Theory]
    [InlineData(32, 3)]
    [InlineData(16, 2)]
    public void VoxelFileOfAnOlderRelease_KeepsItsThreeBlocks(int recordedFilters, int recordedBlocks)
    {
        VoxelCNN<float> Network(int filters, int blocks) => new(new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputDepth: 16, inputHeight: 16, inputWidth: 16, outputSize: 3),
            options: new VoxelCNNOptions { VoxelResolution = 16, BaseFilters = filters, NumConvBlocks = blocks });
        var x = new Tensor<float>(Data(2, 1, 16, 16, 16).ToArray().Select(v => (float)v).ToArray(), new[] { 2, 1, 16, 16, 16 });
        using var source = Network(48, 3);
        source.Predict(x);
        using var old = Network(recordedFilters, recordedBlocks);
        old.Layers.Clear();
        old.Layers.AddRange(source.Layers);
        var answers = old.Predict(x).ToArray();

        using var loaded = Network(48, 3);
        loaded.Deserialize(old.Serialize());
        using var copy = (VoxelCNN<float>)loaded.DeepCopy();
        foreach (var network in new[] { loaded, copy })
        {
            Assert.Equal(new[] { 48, 160, 512 }, network.Layers.OfType<Conv3DLayer<float>>().Select(layer => layer.GetTrainableParameters()[0].Shape[0]).ToArray());
            Assert.Equal(answers, network.Predict(x).ToArray());
        }
    }
}
