// Writes small trained networks as the referenced AiDotNet release saves them, with that release's outputs.
// Run: dotnet run -c Release -p:ReleasedVersion=0.236.1 -- <output file>, and again with 0.237.1.
// For 0.237.1, use the release-packages-v0.237.1 artifact from ooples/AiDotNet run 51236468219
// as an additional NuGet source. The build completed before publication was cancelled.
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

const int Size = 8, Classes = 2;
var layers = new List<ILayer<float>>
{
    new ConvolutionalLayer<float>(outputDepth: 3, kernelSize: 3, stride: 1, padding: 0, activationFunction: new ReLUActivation<float>()),
    new PrimaryCapsuleLayer<float>(3, 2, 4, 3, 2, (IVectorActivationFunction<float>)new SquashActivation<float>()),
    new DigitCapsuleLayer<float>(2 * 2 * 2, 4, Classes, 4, 3),
    new ReconstructionLayer<float>(Classes * 4, 6, 8, Size * Size, (IActivationFunction<float>)new ReLUActivation<float>(), new SigmoidActivation<float>()),
};
var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
    inputHeight: Size, inputWidth: Size, inputDepth: 1, outputSize: Classes);
// Values that differ from the defaults, so a load that drops them shows.
using var network = new CapsuleNetwork<float>(architecture) { UseAuxiliaryLoss = false, AuxiliaryLossWeight = 0.002f };
// Older releases validate custom layers as a flat classifier. Install the compact encoder and decoder
// after construction so their spatial and capsule axes are preserved.
network.Layers.Clear();
network.Layers.AddRange(layers);

var images = new Tensor<float>(new[] { 2, 1, Size, Size });
for (int i = 0; i < images.Length; i++) images[i] = (i * 37 % 64) / 64f;
var pixels = new Tensor<float>(new[] { 2, Size * Size }, new Vector<float>(images.ToArray()));
for (int step = 0; step < 3; step++) network.Train(images, pixels);
network.SetTrainingMode(false);

var reconstruction = network.Predict(images).ToArray();
Tensor<float> capsules = images;
for (int i = 0; i < 3; i++) capsules = network.Layers[i].Forward(capsules);

var capsuleCase = new JObject
{
    ["images"] = JArray.FromObject(images.ToArray()),
    ["capsules"] = JArray.FromObject(capsules.ToArray()),
    ["reconstruction"] = JArray.FromObject(reconstruction),
    ["useAuxiliaryLoss"] = network.UseAuxiliaryLoss,
    ["auxiliaryLossWeight"] = network.AuxiliaryLossWeight,
    ["saved"] = Convert.ToBase64String(network.Serialize()),
};

// An echo state network that takes one input of two values and gives one value.
using var echo = new EchoStateNetwork<double>(
    new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1),
    reservoirSize: 12, lossFunction: null, reservoirInputScalarActivation: null,
    options: new EchoStateNetworkOptions { Seed = 5, Sparsity = 0.4, LeakingRate = 0.6 });
double[][] inputs = [[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]];
foreach (var row in inputs)
    echo.Train(new Tensor<double>(new[] { 1, 2 }, new Vector<double>(row)), new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { row[0] - row[1] })));
var echoCase = new JObject
{
    ["inputs"] = JArray.FromObject(inputs),
    ["outputs"] = JArray.FromObject(inputs.Select(row => echo.Predict(new Tensor<double>(new[] { 1, 2 }, new Vector<double>(row)))[0]).ToArray()),
    ["saved"] = Convert.ToBase64String(echo.Serialize()),
};

// A residual network with an auxiliary classifier, whose layer the release saves next to the network's own. Its few layers
// keep the file small: the default network saves 3.6 MB.
DenseLayer<double> Relu() => new(4, new ReLUActivation<double>() as IActivationFunction<double>);
var residual = new ResidualNeuralNetwork<double>(
    new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            Relu(),
            new ResidualLayer<double>(Relu()),
            new DenseLayer<double>(1, new IdentityActivation<double>() as IActivationFunction<double>),
        }),
    options: new ResidualNeuralNetworkOptions { Seed = 3 });
residual.AddAuxiliaryClassifier(new DenseLayer<double>(1, new IdentityActivation<double>() as IActivationFunction<double>), 0);
// The trained extreme learning machine keeps the ridge strength of 0.01 that this release always used.
var machine = new ExtremeLearningMachine<double>(
    new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1), 5);
var table = new Tensor<double>(new[] { 3, 2 }, new Vector<double>(inputs.SelectMany(row => row).ToArray()));
machine.Train(table, new Tensor<double>(new[] { 3, 1 }, new Vector<double>(inputs.Select(row => row[0] - row[1]).ToArray())));
JObject Case(NeuralNetworkBase<double> model) => new()
{
    ["inputs"] = JArray.FromObject(table.ToArray()),
    ["outputs"] = JArray.FromObject(model.Predict(table).ToArray()),
    ["saved"] = Convert.ToBase64String(model.Serialize()),
};

File.WriteAllText(args[0], new JObject
{
    // AssemblyVersion can stay fixed across package releases.
    ["release"] = Assembly.GetExecutingAssembly().GetCustomAttributes<AssemblyMetadataAttribute>()
        .Single(attribute => attribute.Key == "AiDotNetPackageVersion").Value,
    ["capsuleNetwork"] = capsuleCase,
    ["echoStateNetwork"] = echoCase,
    ["residualNeuralNetwork"] = Case(residual),
    ["extremeLearningMachine"] = Case(machine),
}.ToString(Formatting.None));
