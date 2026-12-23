// AiDotNet — SimCLR Self-Supervised Learning
//
// ConfigureSelfSupervisedLearning pretrains the configured network on the inputs alone, before the supervised training
// that BuildAsync runs with the targets. SimCLR is the default method.

using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

const int Rows = 64;
const int Features = 8;
var random = new Random(42);
var x = new Tensor<double>(new[] { Rows, Features });
var y = new Tensor<double>(new[] { Rows, 1 });
for (int row = 0; row < Rows; row++)
{
    for (int column = 0; column < Features; column++)
    {
        x[row, column] = (random.NextDouble() * 2) - 1;
        y[row, 0] += x[row, column];
    }
}

var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
    InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Features, outputSize: 1));

var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
    .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
    .ConfigureModel(network)
    .ConfigureSelfSupervisedLearning(settings =>
    {
        // Everything that is not set here keeps SimCLR's published value. For another method, set for example
        // settings.Method = new BYOL<double>(network, 1, settings) from AiDotNet.SelfSupervisedLearning.
        settings.PretrainingEpochs = 5;
        settings.BatchSize = 16;
    })
    .BuildAsync();

var report = result.SelfSupervisedLearningPretrainingResult;
Console.WriteLine($"{report?.MethodName}: {report?.StepsRun} steps before the supervised training.");
var predictions = result.Predict(x);
Console.WriteLine($"First predictions: {predictions[0, 0]:F3}, {predictions[1, 0]:F3}, {predictions[2, 0]:F3}");
