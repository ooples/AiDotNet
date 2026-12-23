// Writes a small trained CapsuleNetwork as the referenced AiDotNet release saves it, with that release's outputs.
// Run: dotnet run -c Release -p:ReleasedVersion=0.236.1 -- <output file>, and again with 0.237.1.
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

const int Size = 8, Classes = 2;
var layers = new List<ILayer<float>>
{
    new ConvolutionalLayer<float>(outputDepth: 3, kernelSize: 3, stride: 1, padding: 0, activationFunction: new ReLUActivation<float>()),
    new PrimaryCapsuleLayer<float>(3, 2, 4, 3, 2, new SquashActivation<float>()),
    new DigitCapsuleLayer<float>(2 * 2 * 2, 4, Classes, 4, 3),
    new ReconstructionLayer<float>(Classes * 4, 6, 8, Size * Size, new ReLUActivation<float>(), new SigmoidActivation<float>()),
};
var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
    inputHeight: Size, inputWidth: Size, inputDepth: 1, outputSize: Classes, layers: layers);
// Values that differ from the defaults, so a load that drops them shows.
var network = new CapsuleNetwork<float>(architecture) { UseAuxiliaryLoss = false, AuxiliaryLossWeight = 0.002f };

var images = new Tensor<float>(new[] { 2, 1, Size, Size });
for (int i = 0; i < images.Length; i++) images[i] = (i * 37 % 64) / 64f;
var pixels = new Tensor<float>(new[] { 2, Size * Size }, new Vector<float>(images.ToArray()));
for (int step = 0; step < 3; step++) network.Train(images, pixels);
network.SetTrainingMode(false);

var reconstruction = network.Predict(images).ToArray();
Tensor<float> capsules = images;
for (int i = 0; i < 3; i++) capsules = network.Layers[i].Forward(capsules);

File.WriteAllText(args[0], new JObject
{
    ["release"] = typeof(CapsuleNetwork<float>).Assembly.GetName().Version?.ToString(),
    ["images"] = JArray.FromObject(images.ToArray()),
    ["capsules"] = JArray.FromObject(capsules.ToArray()),
    ["reconstruction"] = JArray.FromObject(reconstruction),
    ["useAuxiliaryLoss"] = network.UseAuxiliaryLoss,
    ["auxiliaryLossWeight"] = network.AuxiliaryLossWeight,
    ["saved"] = Convert.ToBase64String(network.Serialize()),
}.ToString(Formatting.None));
