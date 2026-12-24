// AiDotNet — QLoRA Fine-Tuning
//
// QLoRA trains small LoRA matrices on top of a frozen base model whose weights
// are rounded to 4 bits. Here it runs through AiModelBuilder.ConfigureLoRA with a
// QLoRAAdapter. The rounded weights are still stored at full precision, so the
// sample shows the effect on accuracy and not a memory saving.
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.LoRA;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.LoRA.Adapters;

Console.WriteLine("=== AiDotNet QLoRA Fine-Tuning ===");
Console.WriteLine("Quantized base model + Low-Rank Adaptation\n");

// Configuration
const int inputSize = 32;
const int outputSize = 4;
const int loraRank = 4;
const double loraAlpha = 4.0;

Console.WriteLine("Configuration:");
Console.WriteLine($"  - Input Size: {inputSize}");
Console.WriteLine($"  - Output Size: {outputSize}");
Console.WriteLine($"  - LoRA Rank: {loraRank}");
Console.WriteLine("  - Base weights: rounded to 16 levels (NF4)\n");

// ── 1. Base model (the architecture builds a small MLP) ────────────────────
var model = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
    inputFeatures: inputSize, numClasses: outputSize, complexity: NetworkComplexity.Simple));

// ── 2. LoRA with a 4-bit base ──────────────────────────────────────────────
// The adapter on this small layer is only an example: every dense layer of the model gets one like it.
var exampleLayer = new DenseLayer<double>(outputSize);
exampleLayer.ResolveFromShape(new[] { inputSize });
var loraConfig = new DefaultLoRAConfiguration<double>(
    rank: loraRank, alpha: loraAlpha, freezeBaseLayer: true,
    loraAdapter: new QLoRAAdapter<double>(exampleLayer, loraRank));

// ── 3. Tiny synthetic memorization task ────────────────────────────────────
var rng = new Random(42);
const int n = 32;
var trainX = new Tensor<double>(new[] { n, inputSize });
var trainY = new Tensor<double>(new[] { n, outputSize });
for (int i = 0; i < n; i++)
{
    for (int j = 0; j < inputSize; j++) trainX[new[] { i, j }] = rng.NextDouble();
    trainY[new[] { i, i % outputSize }] = 1.0;
}

// ── 4. Fine-tune through the facade ────────────────────────────────────────
Console.WriteLine("Fine-tuning through AiModelBuilder (ConfigureLoRA with a QLoRAAdapter) ...");
try
{
    var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
        .ConfigureModel(model)
        .ConfigureDataLoader(DataLoaders.FromTensors(trainX, trainY))
        .ConfigureLoRA(loraConfig)
        .BuildAsync();

    Console.WriteLine("  Fine-tuning complete.");
    if (result.TotalTrainableParameters is long trainable)
        Console.WriteLine($"  Trainable parameters (LoRA only): {trainable:N0}");
    var prediction = result.Predict(trainX);
    Console.WriteLine($"  Prediction shape: [{string.Join(", ", prediction.Shape)}]");
}
catch (Exception ex)
{
    // Surface failures so the samples CI catches broken LoRA wiring.
    Console.Error.WriteLine($"  QLoRA sample failed: {ex.Message}");
    throw;
}

Console.WriteLine("=== Sample Complete ===");
