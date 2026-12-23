using System;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Basic;
using AiDotNet.Preprocessing.DataPreparation.Splitting.CrossValidation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Anything that draws its own random seed must report it, and giving that seed back must repeat the draws.
/// </summary>
[CollectionDefinition(nameof(UsedSeedTests), DisableParallelization = true)]
[Collection(nameof(UsedSeedTests))]
public class UsedSeedTests : IDisposable
{
    // The model-family fixtures set a process-wide seed for unseeded networks; these tests need it off.
    private readonly int? _savedDefault = NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride;
    private readonly int? _savedAmbient = LayerInitializationSeedScope.AmbientFallbackSeed;

    public UsedSeedTests()
    {
        NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = null;
        LayerInitializationSeedScope.AmbientFallbackSeed = null;
    }

    public void Dispose()
    {
        NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = _savedDefault;
        LayerInitializationSeedScope.AmbientFallbackSeed = _savedAmbient;
    }

    private static FeedForwardNeuralNetwork<double> Network(int? architectureSeed = null, int? optionsSeed = null)
        => new(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: 4, outputSize: 2)
            {
                RandomSeed = architectureSeed,
            },
            options: new FeedForwardNeuralNetworkOptions { Seed = optionsSeed });

    private static double[] Weights(FeedForwardNeuralNetwork<double> network)
    {
        network.MaterializeParameters();
        return network.GetParameters().ToArray();
    }

    [Fact]
    public void AnUnseededNetwork_ReportsASeedThatBuildsItAgain()
    {
        using var original = Network();
        double[] weights = Weights(original);
        Assert.NotNull(original.UsedSeed);

        using var repeated = Network(original.UsedSeed);

        Assert.Equal(original.UsedSeed, repeated.UsedSeed);
        Assert.Equal(weights, Weights(repeated));
    }

    [Fact]
    public void TwoUnseededNetworks_StartFromDifferentWeights()
    {
        using var first = Network();
        using var second = Network();

        Assert.NotEqual(first.UsedSeed, second.UsedSeed);
        Assert.NotEqual(Weights(first), Weights(second));
    }

    [Fact]
    public void AConfiguredSeed_IsTheOneReported()
    {
        using var fromOptions = Network(optionsSeed: 5);
        using var fromArchitecture = Network(architectureSeed: 6, optionsSeed: 5);

        Assert.Equal(5, fromOptions.UsedSeed);
        Assert.Equal(6, fromArchitecture.UsedSeed);
    }

    [Fact]
    public void ACopyAndALoadedNetwork_ReportTheOriginalSeed()
    {
        using var original = Network();
        double[] weights = Weights(original);

        var copy = Assert.IsType<FeedForwardNeuralNetwork<double>>(original.Clone());
        using var loaded = Network();
        loaded.Deserialize(original.Serialize());

        Assert.Equal(original.UsedSeed, copy.UsedSeed);
        Assert.Equal(original.UsedSeed, loaded.UsedSeed);
        Assert.Equal(weights, Weights(loaded));
    }

    [Fact]
    public void ARunSeed_RedrawsTheWeightsOfAnUnseededNetwork()
    {
        using var first = Network();
        using var second = Network();
        using var other = Network();

        Assert.True(first.TryAdoptRunSeed(77));
        Assert.True(second.TryAdoptRunSeed(77));
        Assert.True(other.TryAdoptRunSeed(78));

        Assert.Equal(77, first.UsedSeed);
        Assert.Equal(Weights(first), Weights(second));
        Assert.NotEqual(Weights(first), Weights(other));

        using var builtWithTheSeed = Network(architectureSeed: 77);
        Assert.Equal(Weights(builtWithTheSeed), Weights(first));
    }

    [Fact]
    public void ARunSeed_LeavesChangedWeightsAlone()
    {
        using var network = Network();
        double[] weights = Weights(network);
        weights[0] += 1.0;
        network.SetParameters(new Vector<double>(weights));
        int? seed = network.UsedSeed;

        Assert.False(network.TryAdoptRunSeed(77));

        Assert.Equal(seed, network.UsedSeed);
        Assert.Equal(weights, Weights(network));
    }

    [Fact]
    public void ARunSeed_LeavesANetworkWithItsOwnSeedAlone()
    {
        using var fromOptions = Network(optionsSeed: 5);
        using var fromArchitecture = Network(architectureSeed: 6);

        Assert.False(fromOptions.TryAdoptRunSeed(77));
        Assert.False(fromArchitecture.TryAdoptRunSeed(77));
        Assert.Equal(5, fromOptions.UsedSeed);
        Assert.Equal(6, fromArchitecture.UsedSeed);
    }

    [Fact]
    public void ASplitter_ReportsItsSeed()
        => Assert.Equal(9, new TrainTestSplitter<double>(randomSeed: 9).UsedSeed);

    [Fact]
    public void AnUnseededSplitter_ReportsASeedThatRepeatsTheSplit()
    {
        var data = new Matrix<double>(50, 1);
        var original = new TrainTestSplitter<double>();
        var split = original.Split(data);
        Assert.NotNull(original.UsedSeed);

        var repeated = new TrainTestSplitter<double>(randomSeed: original.UsedSeed).Split(data);

        Assert.Equal(split.TestIndices, repeated.TestIndices);
    }

    [Fact]
    public void ASplitterThatDrawsNothing_ReportsNoSeed()
    {
        Assert.Null(new LeaveOneOutSplitter<double>().UsedSeed);
        Assert.Null(new TrainTestSplitter<double>(shuffle: false, randomSeed: 9).UsedSeed);
    }

    [Fact]
    public void BootstrapRejectsDrawsWithNoOutOfBagRows()
    {
        var rows = new Matrix<double>(3, 1);
        for (int seed = 0; seed < 32; seed++)
        {
            var splitter = new AiDotNet.Preprocessing.DataPreparation.Splitting.Bootstrap.BootstrapSplitter<double>(1, seed);
            Assert.NotEmpty(splitter.Split(rows).TestIndices);
        }
    }
}
