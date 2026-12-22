using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// An in-memory build trains and cross-validates on the rows that a <see cref="TransformedDataLoader{T}"/> transformed.
/// It used to read the untransformed ones.
/// </summary>
public class TransformedDataLoaderTests
{
    private const int Rows = 40;

    private static Tensor<double> Numbers()
        => new(Enumerable.Range(0, Rows).Select(i => i / 100.0).ToArray(), new[] { Rows, 1 });

    /// <summary>Adds one to every value, so a value shows how often it was transformed.</summary>
    private static TransformedDataLoader<double> PlusOne(Tensor<double> x)
        => new(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, x),
            new LambdaTransform<double[], double[]>(row => row.Select(value => value + 1).ToArray()));

    private static void AssertOnce(Tensor<double> features, Tensor<double> labels)
    {
        Assert.True(features.Shape[0] > 0);
        for (int i = 0; i < features.Shape[0]; i++) Assert.Equal(labels[i, 0] + 1, features[i, 0], 12);
    }

    [Fact(Timeout = 60000)]
    public async Task EveryRow_IsTransformedOnce()
    {
        await Task.Yield();
        var x = Numbers();
        var loader = PlusOne(x);
        AssertOnce(loader.Features, loader.Labels);
        AssertOnce(loader.Features, loader.Labels);
        foreach (var (features, labels) in loader.GetBatches(batchSize: 7, seed: 3)) AssertOnce(features, labels);
        var (train, validation, test) = loader.Split(0.5, 0.25, seed: 3);
        foreach (var part in new[] { train, validation, test }) AssertOnce(part.Features, part.Labels);
        Assert.Equal(0.0, x[0, 0]);
    }

    /// <summary>Records the rows it is trained on.</summary>
    private sealed class RecordingNetwork : FeedForwardNeuralNetwork<double>
    {
        public RecordingNetwork(NeuralNetworkArchitecture<double> architecture)
            : base(architecture)
        {
        }

        public List<(double Feature, double Label)> Trained { get; } = new();

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            for (int i = 0; i < input.Shape[0]; i++) Trained.Add((input[i, 0], expectedOutput[i, 0]));
            base.Train(input, expectedOutput);
        }
    }

    private static NeuralNetworkArchitecture<double> OneByOne()
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);

    private static IAiModelBuilder<double, Tensor<double>, Tensor<double>> Builder(FeedForwardNeuralNetwork<double> network)
        => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(PlusOne(Numbers()))
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 2, BatchSize = 8 }));

    [Fact(Timeout = 120000)]
    public async Task AnInMemoryBuild_TrainsOnTheTransformedRows()
    {
        var network = new RecordingNetwork(OneByOne());
        await Builder(network).BuildAsync();
        Assert.NotEmpty(network.Trained);
        Assert.All(network.Trained, row => Assert.Equal(row.Label + 1, row.Feature, 12));
    }

    [Fact(Timeout = 120000)]
    public async Task CrossValidation_ScoresTheTransformedRows()
    {
        var result = await Builder(new FeedForwardNeuralNetwork<double>(OneByOne()))
            .ConfigureCrossValidation(new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(
                new CrossValidationOptions { NumberOfFolds = 4 }))
            .BuildAsync();

        var folds = result.CrossValidationResult?.FoldResults
            ?? throw new InvalidOperationException("No folds.", result.CrossValidationError);
        Assert.Equal(4, folds.Count);
        foreach (var fold in folds)
        {
            int[] rows = fold.ValidationIndices ?? throw new InvalidOperationException("No held-out rows.");
            var model = fold.Model ?? throw new InvalidOperationException("No model.");
            var transformed = new Tensor<double>(rows.Select(row => (row / 100.0) + 1).ToArray(), new[] { rows.Length, 1 });
            var expected = model.Predict(transformed);
            for (int i = 0; i < rows.Length; i++) Assert.Equal(expected[i, 0], fold.PredictedValues[i], 10);
        }
    }
}
