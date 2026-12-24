using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A build stops when its loader is a <see cref="TransformedDataLoader{T}"/>. It used to train on the untransformed rows
/// without a word.
/// </summary>
public class TransformedDataLoaderTests
{
    [Fact(Timeout = 120000)]
    public async Task ABuild_StopsBeforeTraining()
    {
        const int rows = 40;
        var x = new Tensor<double>(Enumerable.Range(0, rows).Select(i => i / 100.0).ToArray(), new[] { rows, 1 });
        var source = new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, x);
        var loader = new TransformedDataLoader<double>(
            source, new LambdaTransform<double[], double[]>(row => row.Select(value => value + 1).ToArray()));
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1));
        network.Predict(x);
        double[] before = network.GetParameters().ToArray();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network));

        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => builder.BuildAsync());
        Assert.Contains("ConfigurePreprocessing", refused.Message);
        Assert.Equal(before, network.GetParameters().ToArray());

        // The loader it wraps is fine.
        Assert.NotNull(await builder.ConfigureDataLoader(source).BuildAsync());
    }
}
