using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// <see cref="GraphTrainingOptions.ResumeFromLatestCheckpoint"/>: an interrupted training ends exactly like one that was
/// never interrupted.
/// </summary>
public sealed class GraphBuilderResumeTests : IDisposable
{
    private const int Nodes = 24;
    private const int FeatureCount = 4;
    private const int Classes = 3;
    private const int Epochs = 7;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), $"graph-resume-{Guid.NewGuid():N}");

    private string WholeDirectory => _directory + "-whole";

    public void Dispose()
    {
        foreach (string directory in new[] { _directory, WholeDirectory })
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    private static GraphData<double> Graph(double firstFeature = 0.25)
    {
        var random = new Random(1);
        var features = new Tensor<double>([Nodes, FeatureCount]);
        var adjacency = new Tensor<double>([Nodes, Nodes]);
        var labels = new Tensor<double>([Nodes, Classes]);
        for (int node = 0; node < Nodes; node++)
        {
            for (int j = 0; j < FeatureCount; j++) features[node, j] = random.NextDouble() - 0.5;
            foreach (int step in new[] { 1, 2, 5 })
                adjacency[node, (node + step) % Nodes] = adjacency[(node + step) % Nodes, node] = 1.0;
            labels[node, random.Next(Classes)] = 1.0;
        }

        features[0, 0] = firstFeature;
        return new GraphData<double> { NodeFeatures = features, AdjacencyMatrix = adjacency, NodeLabels = labels };
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: Classes);

    private static NeuralNetworkBase<double> Network(string name, int? seed = 5) => name switch
    {
        "GCN" => new GraphNeuralNetwork<double>(Architecture(), options: new GraphNeuralNetworkOptions { HiddenSize = 6, DropoutRate = 0.5, Seed = seed }),
        "GraphSAGE" => new GraphSAGENetwork<double>(Architecture(), options: new GraphSAGEOptions { HiddenSize = 6, DropoutRate = 0.3, Seed = seed }),
        // With batch normalization, whose running statistics are no weights.
        "GIN" => new GraphIsomorphismNetwork<double>(Architecture(), options: new GraphIsomorphismNetworkOptions { GraphPooling = null, Seed = seed }),
        "GAT" => new GraphAttentionNetwork<double>(Architecture(), options: new GraphAttentionNetworkOptions { Seed = seed }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static GraphTrainingOptions Options(string sampler) => sampler switch
    {
        "WholeGraph" => new GraphTrainingOptions { Seed = 2 },
        "Neighbors" => new GraphTrainingOptions { NodeBatchSize = 6, NeighborSampleSizes = [3, 2], Seed = 2 },
        "Clusters" => new GraphTrainingOptions { Sampler = GraphSamplerType.Clusters, ClusterCount = 4, Seed = 2 },
        "RandomSubgraph" => new GraphTrainingOptions { Sampler = GraphSamplerType.RandomSubgraph, SubgraphSize = 5, SampleCoverage = 5, Seed = 2 },
        _ => throw new ArgumentOutOfRangeException(nameof(sampler)),
    };

    private sealed class Setup
    {
        internal string Network { get; init; } = "GCN";

        internal string Sampler { get; init; } = "WholeGraph";

        internal int? ModelSeed { get; init; } = 5;

        /// <summary>The first weights of a network without a seed.</summary>
        internal Vector<double>? FirstWeights { get; init; }

        internal double Rate { get; init; } = 0.02;

        internal double Feature { get; init; } = 0.25;

        internal int? Patience { get; init; }

        internal bool HasSchedule { get; init; }
    }

    private CheckpointManager<double, Tensor<double>, Tensor<double>> Manager(string? directory = null)
    {
        var manager = new CheckpointManager<double, Tensor<double>, Tensor<double>>(directory ?? _directory);
        manager.ConfigureAutoCheckpointing(1, keepLast: 3, saveOnImprovement: false);
        return manager;
    }

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        Setup setup, int epochs = Epochs, ICheckpointManager<double, Tensor<double>, Tensor<double>>? manager = null, bool resume = false,
        Action<IAiModelBuilder<double, Tensor<double>, Tensor<double>>>? configure = null, GraphTrainingOptions? options = null)
    {
        var network = Network(setup.Network, setup.ModelSeed);
        if (setup.FirstWeights is { } first) network.SetParameters(first);
        options ??= Options(setup.Sampler);
        options.ResumeFromLatestCheckpoint = resume;
        var training = new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = setup.Rate, MaxIterations = epochs };
        if (setup.HasSchedule) training.LearningRateScheduler = new ExponentialLRScheduler(setup.Rate, 0.7);
        if (setup.Patience is int patience) (training.UseEarlyStopping, training.EarlyStoppingPatience) = (true, patience);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network, training))
            .ConfigureDataLoader(new InMemoryGraphDataLoader<double>(Graph(setup.Feature)), options);
        if (manager is not null) builder.ConfigureCheckpointManager(manager);
        configure?.Invoke(builder);
        return await builder.BuildAsync();
    }

    private static double[] Weights(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => (result.OptimizationResult.BestSolution ?? throw new InvalidOperationException("no model")).GetParameters().ToArray();

    // The weights after the last epoch. The returned ones are those of the best epoch, which may precede the interruption.
    private double[] LastWeights(Setup setup, string? directory = null)
    {
        var manager = Manager(directory);
        var network = Network(setup.Network, setup.ModelSeed);
        Assert.True(manager.RestoreModelState(manager.LoadLatestCheckpoint()?.CheckpointId ?? string.Empty, network));
        return network.GetParameters().ToArray();
    }

    // Stops with an error in an epoch, like a program that is killed, and leaves only the folder behind.
    private async Task Interrupt(Setup setup, int afterEpochs)
    {
        int ended = 0;
        await Assert.ThrowsAsync<TimeoutException>(() => Build(setup, manager: Manager(), configure: builder => builder.ConfigureTrainingCallback(
            _ => ended++ < afterEpochs ? true : throw new TimeoutException())));
        Assert.Equal(afterEpochs, Manager().LoadLatestCheckpoint()?.Epoch);
    }

    private async Task AssertContinuesExactly(Setup setup, int interruptedAfter = 3)
    {
        var whole = await Build(setup, manager: Manager(WholeDirectory));
        await Interrupt(setup, interruptedAfter);
        double[] interrupted = LastWeights(setup);
        int epochsRun = 0;
        var continued = await Build(setup, manager: Manager(), resume: true, configure: builder => builder.ConfigureTrainingCallback(_ =>
        {
            epochsRun++;
            return true;
        }));

        Assert.Equal(Epochs - interruptedAfter, epochsRun);
        Assert.NotEqual(interrupted, LastWeights(setup));
        Assert.Equal(LastWeights(setup, WholeDirectory), LastWeights(setup));
        Assert.Equal(Weights(whole), Weights(continued));
        Assert.Equal(whole.ReturnedEpoch, continued.ReturnedEpoch);
        Assert.Equal(whole.Predict(Graph(setup.Feature).NodeFeatures).ToArray(), continued.Predict(Graph(setup.Feature).NodeFeatures).ToArray());
    }

    [Theory]
    [InlineData("GCN", "WholeGraph")]
    [InlineData("GCN", "Neighbors")]
    [InlineData("GCN", "Clusters")]
    [InlineData("GCN", "RandomSubgraph")]
    [InlineData("GraphSAGE", "WholeGraph")]
    [InlineData("GraphSAGE", "Neighbors")]
    [InlineData("GIN", "WholeGraph")]
    [InlineData("GIN", "Clusters")]
    [InlineData("GAT", "WholeGraph")]
    [InlineData("GAT", "Neighbors")]
    public async Task AContinuedTraining_EndsLikeAnUninterruptedOne(string network, string sampler)
        => await AssertContinuesExactly(new Setup { Network = network, Sampler = sampler });

    [Fact]
    public async Task TheSchedule_GoesOnWhereItStopped()
    {
        var scheduled = new Setup { HasSchedule = true };
        await AssertContinuesExactly(scheduled);
        double[] withSchedule = LastWeights(scheduled);
        Directory.Delete(_directory, recursive: true);
        await Build(new Setup(), manager: Manager());
        Assert.NotEqual(LastWeights(new Setup()), withSchedule);
    }

    [Theory]
    [InlineData("GCN")]
    [InlineData("GAT")]
    public async Task WithoutASeed_TheDropoutStillGoesOnWhereItStopped(string network)
    {
        // Two builds without a seed drop other values, so this continues the same training twice instead.
        var setup = new Setup { Network = network, ModelSeed = null, FirstWeights = Network(network).GetParameters() };
        await Interrupt(setup, afterEpochs: 3);
        string copy = _directory + "-copy";
        try
        {
            Directory.CreateDirectory(copy);
            foreach (string file in Directory.GetFiles(_directory)) File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
            var first = await Build(setup, manager: Manager(), resume: true);
            var second = await Build(
                setup, manager: Manager(copy), resume: true);
            Assert.Equal(LastWeights(setup, copy), LastWeights(setup));
            Assert.Equal(Weights(first), Weights(second));
            Assert.DoesNotContain(second.TrainingNotices, notice => notice.Contains("can differ"));
        }
        finally
        {
            Directory.Delete(copy, recursive: true);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public async Task EarlyStopping_CountsTheEpochsBeforeTheInterruption(int interruptedAfter)
    {
        // The rate is so high that the validation loss soon stops falling.
        const int Many = 60;
        var setup = new Setup { Rate = 0.3, Patience = 5 };
        var whole = await Build(setup, Many, Manager(WholeDirectory));
        int stopped = Manager(WholeDirectory).LoadLatestCheckpoint()?.Epoch ?? 0;
        Assert.InRange(stopped, interruptedAfter + 1, Many - 1);

        await Interrupt(setup, interruptedAfter);
        var continued = await Build(setup, Many, Manager(), resume: true);
        Assert.Equal(stopped, Manager().LoadLatestCheckpoint()?.Epoch);
        Assert.Equal(LastWeights(setup, WholeDirectory), LastWeights(setup));
        Assert.Equal(Weights(whole), Weights(continued));
        Assert.Equal(whole.ReturnedEpoch, continued.ReturnedEpoch);

        // The run has ended, so continuing it once more trains nothing.
        Assert.Equal(Weights(whole), Weights(await Build(setup, Many, Manager(), resume: true)));
        Assert.Equal(stopped, Manager().LoadLatestCheckpoint()?.Epoch);
    }

    [Fact]
    public async Task AFinishedTraining_CanBeContinuedForMoreEpochs()
    {
        var setup = new Setup();
        var whole = await Build(setup, manager: Manager(WholeDirectory));
        await Build(setup, epochs: 3, manager: Manager());
        Assert.Equal(Weights(whole), Weights(await Build(setup, manager: Manager(), resume: true)));
        Assert.Equal(LastWeights(setup, WholeDirectory), LastWeights(setup));
        // And once it has all its epochs, there is nothing left to do.
        Assert.Equal(Weights(whole), Weights(await Build(setup, manager: Manager(), resume: true)));
        Assert.Equal(LastWeights(setup, WholeDirectory), LastWeights(setup));
    }

    [Fact]
    public async Task WithoutACheckpoint_TheTrainingStartsFromTheBeginning()
        => Assert.Equal(Weights(await Build(new Setup())), Weights(await Build(new Setup(), manager: Manager(), resume: true)));

    [Fact]
    public async Task WithoutTheOption_TheTrainingStartsFromTheBeginning()
    {
        await Interrupt(new Setup(), afterEpochs: 3);
        Assert.Equal(Weights(await Build(new Setup())), Weights(await Build(new Setup(), manager: Manager())));
    }

    [Theory]
    [InlineData("rate", "InitialLearningRate")]
    [InlineData("data", "graph 0 features")]
    [InlineData("sampler", "graph training options")]
    [InlineData("model", "model options")]
    public async Task OtherSettingsOrData_AreAnErrorThatNamesThem(string changed, string named)
    {
        await Interrupt(new Setup(), afterEpochs: 2);
        var other = new Setup
        {
            Rate = changed == "rate" ? 0.03 : 0.02, Feature = changed == "data" ? 0.5 : 0.25,
            Sampler = changed == "sampler" ? "Neighbors" : "WholeGraph", ModelSeed = changed == "model" ? 6 : 5,
        };
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Build(other, manager: Manager(), resume: true));
        Assert.Contains(named, error.Message);
    }

    [Fact]
    public async Task ASamplerOfTheUsersOwn_IsNamedWhenTheTrainingGoesOn()
    {
        static GraphTrainingOptions Own() => new() { Sampler = GraphSamplerType.Custom, CustomSampler = new EverythingSampler(), Seed = 2 };
        await Build(new Setup(), epochs: 2, manager: Manager(), options: Own());
        var continued = await Build(new Setup(), epochs: 4, manager: Manager(), resume: true, options: Own());
        Assert.Contains(continued.TrainingNotices, notice => notice.Contains(nameof(EverythingSampler)));
        Assert.Equal(Weights(await Build(new Setup(), epochs: 4, options: Own())), Weights(continued));
    }

    [Fact]
    public async Task ItNeedsACheckpointManager()
    {
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Build(new Setup(), resume: true));
        Assert.Contains("ConfigureCheckpointManager", error.Message);
    }

    [Fact]
    public async Task ItDoesNotContinueASearch()
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("learning_rate", 0.001, 0.1);
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => Build(
            new Setup(), manager: Manager(), resume: true, configure: builder => builder.ConfigureHyperparameterOptimizer(
                new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(false, 3), space, 2)));
        Assert.Contains("ConfigureHyperparameterOptimizer", error.Message);
    }

    private sealed class EverythingSampler : IGraphSampler
    {
        public IEnumerable<GraphSample> SampleEpoch(GraphTopology graph, IReadOnlyList<int> trainingNodes, int epoch, Random random)
        {
            yield return new GraphSample([.. Enumerable.Range(0, graph.NodeCount)], trainingNodes);
        }
    }
}
