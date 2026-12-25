using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Predict answers many rows in batches when the rows can't influence each other, and in one pass otherwise.
/// </summary>
public class PredictInBatchesByDefaultTests
{
    private const int Rows = 70, Side = 8, Classes = 3;

    private static Tensor<float> Values(int seed, params int[] shape)
    {
        var random = new Random(seed);
        var tensor = new Tensor<float>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }

    private static ConvolutionalNeuralNetwork<float> PictureNetwork()
    {
        var layers = new List<ILayer<float>>
        {
            new ConvolutionalLayer<float>(outputDepth: 4, kernelSize: 3, padding: 1,
                activationFunction: new ReLUActivation<float>() as IActivationFunction<float>),
            new MaxPoolingLayer<float>(2, 2),
            new FlattenLayer<float>(),
            new DenseLayer<float>(Classes, new IdentityActivation<float>() as IActivationFunction<float>),
        };
        return new ConvolutionalNeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputDepth: 1, inputHeight: Side, inputWidth: Side, outputSize: Classes, layers: layers) { RandomSeed = 7 });
    }

    private static NeuralNetworkArchitecture<float> Flat(int inputs, params ILayer<float>[] layers)
        => new(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: inputs, outputSize: 2, layers: new List<ILayer<float>>(layers)) { RandomSeed = 5 };

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tolerance)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"value {i}: {expected[i]} and {actual[i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltPictureNetwork_PredictsInBatches_TheSameAsInOnePass()
    {
        var pictures = Values(1, Rows, 1, Side, Side);
        var targets = Values(2, Rows, Classes);
        var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.001,
            MaxIterations = 2,
            BatchSize = 16,
        };
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(PictureNetwork())
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options))
            .ConfigureDataLoader(DataLoaders.FromTensors(pictures, targets))
            .BuildAsync();

        var network = Assert.IsType<ConvolutionalNeuralNetwork<float>>(result.Model);
        Assert.NotNull(network.PredictionBatchRows(pictures));
        var onePass = network.PredictAsOneBatch(pictures).Clone();

        AssertClose(onePass, network.Predict(pictures), 1e-5f);
        AssertClose(onePass, result.Predict(pictures), 1e-5f);
    }

    // Records how many rows reach the forward at once.
    private sealed class RowCountingNetwork : NeuralNetwork<float>
    {
        internal readonly List<int> Batches = new();

        internal RowCountingNetwork(NeuralNetworkArchitecture<float> architecture) : base(architecture) { }

        private protected override bool RowsPredictIndependently(int sampleRank) => LayersKeepRowsApart(sampleRank);

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            Batches.Add(input.Shape[0]);
            return base.PredictCore(input);
        }
    }

    [Fact]
    public void Predict_NeverHandsTheLayersMoreThanOneBatch()
    {
        var network = new RowCountingNetwork(Flat(6,
            new DenseLayer<float>(5, new ReLUActivation<float>() as IActivationFunction<float>),
            new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)));
        var input = Values(3, Rows, 6);
        network.Predict(Values(4, 2, 6)); // the first prediction also validates the layer chain
        network.Batches.Clear();

        var batched = network.Predict(input);
        Assert.Equal(new[] { 32, 32, 6 }, network.Batches);

        network.Batches.Clear();
        var onePass = network.PredictAsOneBatch(input);
        Assert.Equal(new[] { Rows }, network.Batches);
        AssertClose(onePass, batched, 1e-5f);

        // A caller's own batch size is kept.
        network.Batches.Clear();
        network.PredictInBatches(input, 50);
        Assert.Equal(new[] { 50, 20 }, network.Batches);
    }

    [Fact]
    public void RowsThatCanInfluenceEachOther_KeepOnePass()
    {
        var input = Values(6, Rows, 8);

        // Attention over [rows, features] reads the rows as the tokens of one sequence.
        var attention = new NeuralNetwork<float>(Flat(8,
            new MultiHeadAttentionLayer<float>(2, 4),
            new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)));
        Assert.Null(attention.PredictionBatchRows(input));

        // The same dense layers without it are split.
        var dense = new NeuralNetwork<float>(Flat(8,
            new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)));
        Assert.Equal(NeuralNetworkBase<float>.DefaultPredictionBatchSize, dense.PredictionBatchRows(input));
        Assert.Null(dense.PredictionBatchRows(Values(8, 32, 8)));
    }
}
