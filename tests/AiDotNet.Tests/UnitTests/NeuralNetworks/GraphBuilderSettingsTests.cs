using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.ExperimentTracking;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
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
/// The experiment tracker, the checkpoint manager and the hyperparameter search of a build that trains on graphs.
/// </summary>
public sealed class GraphBuilderSettingsTests : IDisposable
{
    private const int Nodes = 15;
    private const int FeatureCount = 4;
    private const int Classes = 3;
    private const int Epochs = 4;
    private const double Rate = 0.02;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), $"graph-settings-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, recursive: true);
    }

    private static GraphSAGENetwork<double> Create() => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: Classes),
        options: new GraphSAGEOptions { HiddenSize = 6, Seed = 5 });

    // Ten nodes to learn from, and three for validation and two for the test when some are held out.
    private static GraphData<double> Graph(bool hasValidation = true, bool otherTestLabels = false)
    {
        var random = new Random(1);
        var features = new Tensor<double>([Nodes, FeatureCount]);
        var adjacency = new Tensor<double>([Nodes, Nodes]);
        var labels = new Tensor<double>([Nodes, Classes]);
        for (int i = 0; i < Nodes; i++)
        {
            for (int j = 0; j < FeatureCount; j++) features[i, j] = random.NextDouble() - 0.5;
            adjacency[i, (i + 1) % Nodes] = 1.0;
            adjacency[i, (i + 2) % Nodes] = 1.0;
            int label = random.Next(Classes);
            labels[i, otherTestLabels && i >= 13 ? (label + 1) % Classes : label] = 1.0;
        }

        Tensor<double> Mask(Func<int, bool> selected)
            => new([Nodes], new Vector<double>(Enumerable.Range(0, Nodes).Select(i => selected(i) ? 1.0 : 0.0).ToArray()));
        return new GraphData<double>
        {
            NodeFeatures = features,
            AdjacencyMatrix = adjacency,
            NodeLabels = labels,
            TrainMask = Mask(i => i < 10),
            ValMask = Mask(i => hasValidation && i is >= 10 and < 13),
            TestMask = Mask(i => i >= 13),
        };
    }

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        Action<IAiModelBuilder<double, Tensor<double>, Tensor<double>>>? configure = null,
        GraphData<double>? graph = null,
        double rate = Rate,
        int epochs = Epochs,
        int? nodeBatchSize = null)
    {
        var network = Create();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = rate, MaxIterations = epochs }))
            .ConfigureDataLoader(
                new InMemoryGraphDataLoader<double>(graph ?? Graph()), new GraphTrainingOptions { NodeBatchSize = nodeBatchSize, Seed = 2 });
        configure?.Invoke(builder);
        return await builder.BuildAsync();
    }

    private static double[] Weights(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => (result.OptimizationResult.BestSolution ?? throw new InvalidOperationException("no model")).GetParameters().ToArray();

    // The loss the network itself gives on the validation nodes.
    private static double ValidationLoss(AiModelResult<double, Tensor<double>, Tensor<double>> result)
    {
        var scores = result.OptimizationResult.ValidationResult;
        return ((IGraphTrainable<double>)Create()).LossOf(scores.Predictions, scores.Y);
    }

    private static Dictionary<string, object> Values(string name, object value) => new() { [name] = value };

    [Theory]
    [InlineData(null)]
    [InlineData(4)]
    public async Task ExperimentTracker_RecordsSettingsLossesAndScores_WithoutChangingTheTraining(int? nodeBatchSize)
    {
        var tracker = new ExperimentTracker<double>(_directory);
        var result = await Build(builder => builder.ConfigureExperimentTracker(tracker), nodeBatchSize: nodeBatchSize);
        Assert.Equal(Weights(await Build(nodeBatchSize: nodeBatchSize)), Weights(result));

        var run = tracker.GetRun(result.ExperimentRunId ?? throw new InvalidOperationException("no run"));
        Assert.Equal("Completed", run.Status);
        var metrics = run.GetMetrics();
        Assert.Equal([1, 2, 3, 4], metrics["loss"].Select(entry => entry.Step));
        Assert.Equal([1, 2, 3, 4], metrics["validation_loss"].Select(entry => entry.Step));
        Assert.InRange(Math.Abs(metrics["validation_loss"].Min(entry => entry.Value) - ValidationLoss(result)), 0.0, 1e-12);
        Assert.Equal(result.OptimizationResult.TestResult.ErrorStats.RMSE, metrics["test_rmse"].Single().Value);

        var parameters = run.GetParameters();
        Assert.Equal("10,3,2", $"{parameters["training_nodes"]},{parameters["validation_nodes"]},{parameters["test_nodes"]}");
        Assert.Equal("2", $"{parameters["seed"]}");
        Assert.Equal(nodeBatchSize is not null, parameters.ContainsKey("node_batch_size"));
    }

    [Fact]
    public async Task ExperimentTracker_MarksAFailedBuild()
    {
        var tracker = new ExperimentTracker<double>(_directory);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Build(
            builder =>
            {
                builder.ConfigureExperimentTracker(tracker);
                builder.ConfigureHyperparameterOptimizer(new GivenTrials(false, Values("learning_rate", 0.1)), Space("learning_rate"));
            },
            Graph(hasValidation: false)));
        var run = tracker.ListExperiments().SelectMany(experiment => tracker.ListRuns(experiment.ExperimentId)).Single();
        Assert.Equal("Failed", run.Status);
    }

    [Theory]
    [InlineData(0, new[] { 4 })]
    [InlineData(1, new[] { 1, 2, 3, 4 })]
    [InlineData(3, new[] { 3, 4 })]
    public async Task CheckpointManager_SavesByItsRules_AndAlwaysTheLastState(int everySteps, int[] savedEpochs)
    {
        var manager = new CheckpointManager<double, Tensor<double>, Tensor<double>>(_directory);
        if (everySteps > 0) manager.ConfigureAutoCheckpointing(everySteps, keepLast: 10, saveOnImprovement: false);

        // Without validation nodes the build returns the last epoch, which is what the last checkpoint holds.
        var graph = Graph(hasValidation: false);
        var result = await Build(builder => builder.ConfigureCheckpointManager(manager), graph);
        Assert.Equal(Weights(await Build(graph: graph)), Weights(result));
        Assert.Equal(savedEpochs, manager.ListCheckpoints().Select(checkpoint => checkpoint.Epoch).OrderBy(epoch => epoch));

        var last = manager.LoadLatestCheckpoint() ?? throw new InvalidOperationException("no checkpoint");
        Assert.Equal(4, last.Epoch);
        var restored = Create();
        Assert.True(manager.RestoreModelState(last.CheckpointId, restored));
        Assert.Equal(Weights(result), restored.GetParameters().ToArray());

        if (everySteps != 1) return;
        var early = manager.ListCheckpoints().Single(checkpoint => checkpoint.Epoch == 2);
        Assert.True(manager.RestoreModelState(early.CheckpointId, restored));
        Assert.Equal(Weights(await Build(graph: graph, epochs: 2)), restored.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(false, null)]
    [InlineData(true, null)]
    [InlineData(false, 4)]
    public async Task HyperparameterSearch_TrainsTheReturnedModelWithTheBestValues(bool maximizes, int? nodeBatchSize)
    {
        double[] rates = [0.0001, 0.05, 0.001];
        var losses = new List<double>();
        foreach (double rate in rates) losses.Add(ValidationLoss(await Build(rate: rate, nodeBatchSize: nodeBatchSize)));
        int best = losses.IndexOf(losses.Min());

        var search = new GivenTrials(maximizes, rates.Select(rate => Values("learning_rate", rate)).ToArray());
        var result = await Build(
            builder => builder.ConfigureHyperparameterOptimizer(search, Space("learning_rate"), rates.Length), nodeBatchSize: nodeBatchSize);

        var found = result.GetHyperparameterOptimizationResult() ?? throw new InvalidOperationException("no search result");
        Assert.Equal(best, found.BestTrial?.TrialNumber);
        for (int i = 0; i < rates.Length; i++)
            Assert.InRange(found.AllTrials[i].ObjectiveValue, losses[i] - 1e-12, losses[i] + 1e-12);
        Assert.Equal(Weights(await Build(rate: rates[best], nodeBatchSize: nodeBatchSize)), Weights(result));
    }

    [Fact]
    public async Task HyperparameterSearch_NeverSeesTheTestNodes()
    {
        Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Search(GraphData<double> graph) => Build(
            builder => builder.ConfigureHyperparameterOptimizer(new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(false, 3), Space("learning_rate"), 3),
            graph);
        Assert.Equal(Weights(await Search(Graph())), Weights(await Search(Graph(otherTestLabels: true))));
    }

    [Fact]
    public async Task HyperparameterSearch_GivesATrialNoMoreEpochsThanItsBudget_ButTrainsTheResultInFull()
    {
        var trial = Values("learning_rate", 0.05);
        trial["resource"] = 1;
        var result = await Build(builder => builder.ConfigureHyperparameterOptimizer(new GivenTrials(false, trial), Space("learning_rate"), 1));
        var found = result.GetHyperparameterOptimizationResult() ?? throw new InvalidOperationException("no search result");
        Assert.InRange(Math.Abs(found.BestObjectiveValue - ValidationLoss(await Build(rate: 0.05, epochs: 1))), 0.0, 1e-12);
        Assert.Equal(Weights(await Build(rate: 0.05)), Weights(result));
    }

    [Theory]
    [InlineData("hidden_size")]
    [InlineData("batch_size")]
    public async Task HyperparameterSearch_RejectsNamesThatWouldChangeNothing(string name)
    {
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => Build(
            builder => builder.ConfigureHyperparameterOptimizer(new GivenTrials(false, Values(name, 4)), Space(name), 1)));
        Assert.Contains(name, error.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task HyperparameterSearch_CountsADivergedTrialAsTheWorst(bool maximizes)
    {
        var search = new GivenTrials(maximizes, Values("learning_rate", double.NaN), Values("learning_rate", 0.01));
        var result = await Build(builder => builder.ConfigureHyperparameterOptimizer(search, Space("learning_rate"), 2));

        var found = result.GetHyperparameterOptimizationResult() ?? throw new InvalidOperationException("no search result");
        Assert.Equal((1, 2, 0), (found.BestTrial?.TrialNumber, found.CompletedTrials, found.FailedTrials));
        Assert.Equal(double.MaxValue, found.AllTrials[0].ObjectiveValue);
        Assert.Equal(Weights(await Build(rate: 0.01)), Weights(result));
    }

    [Fact]
    public async Task HyperparameterSearch_WithoutAUsableTrial_SaysWhy()
    {
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Build(
            builder => builder.ConfigureHyperparameterOptimizer(new GivenTrials(false, Values("learning_rate", double.NaN)), Space("learning_rate"), 1)));
        Assert.Contains("first failed trial", error.Message);
    }

    private static HyperparameterSearchSpace Space(string name)
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous(name, 0.0001, 0.1);
        return space;
    }

    /// <summary>A search that tries exactly the given values.</summary>
    private sealed class GivenTrials(bool maximize, params Dictionary<string, object>[] trials)
        : HyperparameterOptimizerBase<double, Tensor<double>, Tensor<double>>(maximize)
    {
        public override HyperparameterOptimizationResult<double> Optimize(
            Func<Dictionary<string, object>, double> objectiveFunction, HyperparameterSearchSpace searchSpace, int nTrials)
        {
            var start = DateTime.UtcNow;
            for (int i = 0; i < trials.Length; i++)
            {
                var trial = new HyperparameterTrial<double>(i);
                EvaluateTrialSafely(trial, objectiveFunction, trials[i]);
                Trials.Add(trial);
            }

            return CreateOptimizationResult(searchSpace, start, DateTime.UtcNow, trials.Length);
        }

        public override Dictionary<string, object> SuggestNext(HyperparameterTrial<double> trial) => trials[trial.TrialNumber];
    }
}
