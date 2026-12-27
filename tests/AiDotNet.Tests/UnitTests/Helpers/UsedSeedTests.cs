using System;
using System.Linq;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Enums;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Basic;
using AiDotNet.Preprocessing.DataPreparation.Splitting.CrossValidation;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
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

    // The test project switches deterministic mode on, in which a run without a seed always uses seed 0.
    // A thread's own setting, which a model build can leave behind, comes before the process-wide one.
    private readonly bool? _savedThreadDeterministic = AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode();
    private readonly bool _savedDeterministic;

    public UsedSeedTests()
    {
        NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = null;
        LayerInitializationSeedScope.AmbientFallbackSeed = null;
        AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(null);
        _savedDeterministic = AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode;
        AiDotNet.Tensors.Engines.AiDotNetEngine.SetDeterministicMode(false);
    }

    public void Dispose()
    {
        NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = _savedDefault;
        LayerInitializationSeedScope.AmbientFallbackSeed = _savedAmbient;
        AiDotNet.Tensors.Engines.AiDotNetEngine.SetDeterministicMode(_savedDeterministic);
        AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(_savedThreadDeterministic);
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

    [Fact]
    public void ATransformerFile_WithoutASeed_StillLoads()
    {
        var rows = new Matrix<double>(3, 1);
        for (int i = 0; i < 3; i++) rows[i, 0] = i;
        var scaler = new StandardScaler<double>();
        double[] expected = scaler.FitTransform(rows).ToArray();
        var settings = AiDotNet.Preprocessing.PreprocessingPipeline<double, Matrix<double>, Matrix<double>>.PersistenceSettings();
        var file = JObject.Parse(Newtonsoft.Json.JsonConvert.SerializeObject(scaler, settings));

        // The entry has a stable name, and files from before seeds were recorded do not have it.
        Assert.True(file.Remove("UsedSeed"));
        var loaded = Newtonsoft.Json.JsonConvert.DeserializeObject<StandardScaler<double>>(file.ToString(), settings);

        Assert.NotNull(loaded);
        Assert.Null(loaded.UsedSeed);
        Assert.Equal(expected, loaded.Transform(rows).ToArray());
    }

    [Fact]
    public void AVisionLanguageModel_BuildsItsPromptEmbeddingFromItsSeedToo()
    {
        // The prompt embedding is created on first use, after the constructor.
        double[] Parameters(int seed)
        {
            using var model = new AiDotNet.VisionLanguage.Generative.BLIP3<double>(
                new NeuralNetworkArchitecture<double>(
                    inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Generative,
                    inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 32)
                {
                    RandomSeed = seed,
                },
                new AiDotNet.VisionLanguage.Generative.BLIP3Options
                {
                    ImageSize = 28, VisionDim = 32, QFormerDim = 32, DecoderDim = 32, NumVisionLayers = 1, NumQFormerLayers = 1,
                    NumDecoderLayers = 1, NumHeads = 4, NumQFormerHeads = 4, NumQueryTokens = 4, VocabSize = 64,
                    MaxSequenceLength = 8, MaxGenerationLength = 8, DropoutRate = 0.0,
                });
            model.Predict(new Tensor<double>(new[] { 3, 28, 28 }));
            return model.GetParameters().ToArray();
        }

        double[] first = Parameters(5);

        Assert.Equal(first, Parameters(5));
        // The embedding holds the last parameters.
        Assert.NotEqual(first.Skip(first.Length - 32), Parameters(6).Skip(first.Length - 32));
    }

    private static UNetNoisePredictor<double> Predictor() => new(
        inputChannels: 2, outputChannels: 2, baseChannels: 8, channelMultipliers: new[] { 1 }, numResBlocks: 1,
        attentionResolutions: Array.Empty<int>(), contextDim: 0, numHeads: 2, inputHeight: 8);

    [Fact]
    public void ACopyOfANoisePredictor_ReportsTheOriginalSeed()
    {
        var original = Predictor();

        Assert.NotNull(original.UsedSeed);
        Assert.Equal(original.UsedSeed, Assert.IsType<UNetNoisePredictor<double>>(original.DeepCopy()).UsedSeed);
    }

    [Fact]
    public void ACopyOfADiffusionModel_ReportsTheOriginalSeed()
    {
        using var original = new AiDotNet.Diffusion.DDPMModel<double>(unet: Predictor(), channels: 2, imageSize: 8);
        var batch = new Tensor<double>(new[] { 1, 2, 8, 8 });
        original.Train(batch, batch); // Advance the training stream before copying.
        using var copy = Assert.IsType<AiDotNet.Diffusion.DDPMModel<double>>(original.DeepCopy());

        Assert.NotNull(original.UsedSeed);
        Assert.Equal(original.UsedSeed, copy.UsedSeed);
        original.Train(batch, batch);
        copy.Train(batch, batch);
        Assert.True(original.GetLastLoss() > 0);
        Assert.Equal(original.GetLastLoss(), copy.GetLastLoss(), 10);
    }

    private static OptimizerBase<double, Matrix<double>, Vector<double>> Search(string name, int? seed)
    {
        var model = new MultipleRegression<double>();
        return name switch
        {
            "AntColony" => new AntColonyOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxIterations = 3, AntCount = 4, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "Bayesian" => new BayesianOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxIterations = 3, InitialSamples = 3, AcquisitionOptimizationSamples = 20, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "CMAES" => new CMAESOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxGenerations = 3, PopulationSize = 6, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "DifferentialEvolution" => new DifferentialEvolutionOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxGenerations = 3, PopulationSize = 6, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "Genetic" => new GeneticAlgorithmOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxGenerations = 3, PopulationSize = 6, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "Normal" => new NormalOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxIterations = 3, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "ParticleSwarm" => new ParticleSwarmOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxIterations = 3, SwarmSize = 6, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            "SimulatedAnnealing" => new SimulatedAnnealingOptimizer<double, Matrix<double>, Vector<double>>(
                model, new() { MaxIterations = 5, MinimumFeatures = 2, MaximumFeatures = 2, Seed = seed }),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    [Theory]
    [InlineData("AntColony")]
    [InlineData("Bayesian")]
    [InlineData("CMAES")]
    [InlineData("DifferentialEvolution")]
    [InlineData("Genetic")]
    [InlineData("Normal")]
    [InlineData("ParticleSwarm")]
    [InlineData("SimulatedAnnealing")]
    public void EveryUnseededSearch_ReportsASeedThatRepeatsIt(string name)
    {
        var x = new Matrix<double>(20, 2);
        var y = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            x[i, 0] = Math.Sin(i);
            x[i, 1] = Math.Cos(2.0 * i);
            y[i] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        double[] Run(OptimizerBase<double, Matrix<double>, Vector<double>> optimizer)
        {
            var result = optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
            {
                XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
            });
            double[] parameters = result.BestSolution is AiDotNet.Interfaces.IParameterizable<double, Matrix<double>, Vector<double>> best
                ? best.GetParameters().ToArray()
                : Array.Empty<double>();
            Assert.NotEmpty(parameters);
            return parameters.Append(result.BestFitnessScore).ToArray();
        }

        var original = Search(name, null);
        double[] first = Run(original);
        int? firstSeed = original.UsedSeed;
        double[] second = Run(original);
        int? secondSeed = original.UsedSeed;

        // Each run has a seed of its own.
        Assert.NotNull(firstSeed);
        Assert.NotEqual(firstSeed, secondSeed);
        Assert.Equal(first, Run(Search(name, firstSeed)));
        Assert.Equal(second, Run(Search(name, secondSeed)));

        if (name is "ParticleSwarm" or "DifferentialEvolution")
        {
            var repeated = Search(name, firstSeed);
            Assert.Equal(first, Run(repeated));
            Assert.Equal(first, Run(repeated));
        }
    }
}
