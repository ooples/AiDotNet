using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Transforms;
using AiDotNet.Data.Vision;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>A build says so when its images were transformed, because the model does not repeat that on new ones.</summary>
public class TransformedImagesNoticeTests
{
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ATransform_IsNamedInTheResult(bool transformed)
    {
        double[][] images = Enumerable.Range(0, 24)
            .Select(i => new[] { i / 24.0, 1.0 - (i / 24.0), 0.5, 0.25 }).ToArray();
        int[] labels = Enumerable.Range(0, 24).Select(i => i % 2).ToArray();
        ITransform<double[], double[]>? transform = transformed
            ? new LambdaTransform<double[], double[]>(image => image.Select(value => (value - 0.5) * 2.0).ToArray())
            : null;
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            // The loader hands out images with the channel last: [2, 2, 1].
            inputDepth: 2, inputHeight: 2, inputWidth: 1, outputSize: 2,
            layers: new List<ILayer<double>>
            {
                new FlattenLayer<double>(),
                new DenseLayer<double>(2, activationFunction: new IdentityActivation<double>()),
            }));

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(new ImageClassificationDataset<double>(images, labels, 2, 2, 1, transform))
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 1, BatchSize = 8 }))
            .BuildAsync();

        bool noted = result.GetModelMetadata().Properties.TryGetValue("NewInputsNotice", out object? notice);
        Assert.Equal(transformed, noted);
        if (transformed) Assert.Contains("ImageClassificationDataset", Assert.IsType<string>(notice));
    }
}
