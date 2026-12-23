using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>CausalVAE from the builder to the result: training, prediction, changed concepts, and saved and cloned results.</summary>
public class CausalVAEFacadeTests
{
    private const int Rows = 64;
    private const int Concepts = 3;

    /// <summary>Images of three bands of two rows each, as bright as their concept; the first two concepts cause the third.</summary>
    private static (Tensor<double> Images, Tensor<double> Labels) Data()
    {
        var random = new Random(4);
        var images = new Tensor<double>(new[] { Rows, 1, 6, 6 });
        var labels = new Tensor<double>(new[] { Rows, Concepts });
        for (int i = 0; i < Rows; i++)
        {
            double first = random.NextDouble(), second = random.NextDouble();
            var brightness = new[] { first, second, (first + second) / 2 };
            for (int k = 0; k < Concepts; k++) labels[i, k] = 5 + (10 * brightness[k]);
            for (int y = 0; y < 6; y++)
                for (int x = 0; x < 6; x++)
                    images[i, 0, y, x] = brightness[y / 2];
        }

        return (images, labels);
    }

    private static CausalVAE<double> Model() => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputDepth: 1, inputHeight: 6, inputWidth: 6, outputSize: Concepts),
        Concepts,
        new CausalVAEOptions
        {
            EncoderUnits = new[] { 24 },
            DecoderUnits = new[] { 24 },
            MaskUnits = 8,
            InitialGraph = new double[,] { { 0, 0, 0.5 }, { 0, 0, 0.5 }, { 0, 0, 0 } },
            Seed = 1,
        });

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(Tensor<double> images, Tensor<double> labels)
    {
        var model = Model();
        return await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.005,
                    BatchSize = 16,
                    MaxIterations = 300,
                    // The authors train a fixed number of epochs, and so few validation rows stop training far too early.
                    UseEarlyStopping = false,
                }))
            .ConfigureDataLoader(DataLoaders.FromTensors(images, labels))
            .BuildAsync();
    }

    [Fact(Timeout = 300000)]
    public async Task BuiltModel_PredictsConcepts_AndCopiesOfTheResultDoTheSame()
    {
        await Task.Yield();
        var (images, labels) = Data();
        var result = await Build(images, labels);

        // The labels have a spread of about 3 units.
        var predicted = result.Predict(images);
        double error = Math.Sqrt(Enumerable.Range(0, labels.Length).Average(k => Math.Pow(predicted[k / 3, k % 3] - labels[k / 3, k % 3], 2)));
        Assert.True(error < 0.5, $"The root mean squared error of the concepts is {error}.");

        // Brightening the first concept brightens its own band.
        var dark = result.InterveneOnConcept(images, 0, 5);
        var bright = result.InterveneOnConcept(images, 0, 15);
        double Band(Tensor<double> drawn) => Enumerable.Range(0, Rows).Average(i => drawn[i, 0, 0, 0]);
        Assert.True(Band(bright) > Band(dark) + 0.2, $"The first band went from {Band(dark)} to {Band(bright)}.");

        var loaded = new AiModelResult<double, Tensor<double>, Tensor<double>>();
        loaded.Deserialize(result.Serialize());
        foreach (var copy in new[] { loaded, (AiModelResult<double, Tensor<double>, Tensor<double>>)result.Clone() })
        {
            Assert.Equal(predicted.ToArray(), copy.Predict(images).ToArray());
            Assert.Equal(result.ReconstructInput(images).ToArray(), copy.ReconstructInput(images).ToArray());
            Assert.Equal(result.EncodeConcepts(images).ToArray(), copy.EncodeConcepts(images).ToArray());
            Assert.Equal(bright.ToArray(), copy.InterveneOnConcept(images, 0, 15).ToArray());
            var expected = result.GetConceptGraph();
            var graph = copy.GetConceptGraph();
            for (int i = 0; i < Concepts; i++)
                for (int j = 0; j < Concepts; j++)
                    Assert.Equal(expected[i, j], graph[i, j]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ConceptMethods_ThrowForOtherModels()
    {
        await Task.Yield();
        var x = new Tensor<double>(Enumerable.Range(0, 32).Select(k => k / 32.0).ToArray(), new[] { 16, 2 });
        var y = new Tensor<double>(Enumerable.Range(0, 16).Select(k => k / 16.0).ToArray(), new[] { 16, 1 });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1)))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        foreach (var call in new Action[]
                 {
                     () => result.GetConceptGraph(),
                     () => result.EncodeConcepts(x),
                     () => result.ReconstructInput(x),
                     () => result.InterveneOnConcept(x, 0, 1),
                 })
        {
            Assert.Contains("labelled concepts", Assert.Throws<NotSupportedException>(call).Message);
        }
    }
}
