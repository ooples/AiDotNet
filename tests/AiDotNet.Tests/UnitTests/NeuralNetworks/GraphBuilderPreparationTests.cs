using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.DataVersionControl;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Enums;
using AiDotNet.Graphs.Extensions;
using AiDotNet.Interfaces;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.ModelCompression;
using AiDotNet.ModelRegistry;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Stratified;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The settings of a build on graphs that prepare its data, and those that measure or change the trained model.
/// </summary>
public sealed class GraphBuilderPreparationTests : IDisposable
{
    private const int Nodes = 20;
    private const int FeatureCount = 3;
    private const int Classes = 2;
    private const int TrainingNodes = 12;
    private const int ValidationEnd = 16;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), $"graph-preparation-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, recursive: true);
    }

    private static Tensor<double> Features()
    {
        var random = new Random(3);
        var features = new Tensor<double>([Nodes, FeatureCount]);
        for (int i = 0; i < Nodes; i++)
        {
            // Every column has a scale of its own, and the held-out nodes lie elsewhere than the training ones.
            for (int j = 0; j < FeatureCount; j++) features[i, j] = ((random.NextDouble() - 0.5) * (j + 1)) + (i >= TrainingNodes ? 2.0 : 0.5);
        }

        return features;
    }

    private static GraphData<double> Graph(
        Tensor<double>? features = null, Tensor<double>? labels = null, bool masks = true, int nodes = Nodes)
    {
        var adjacency = new Tensor<double>([nodes, nodes]);
        var classes = new Tensor<double>([nodes, Classes]);
        for (int i = 0; i < nodes; i++)
        {
            foreach (int step in new[] { 1, 3 }) adjacency[i, (i + step) % nodes] = adjacency[(i + step) % nodes, i] = 1.0;
            classes[i, i % 3 == 0 ? 1 : 0] = 1.0;
        }

        Tensor<double>? Mask(int from, int to) => masks
            ? new([nodes], new Vector<double>(Enumerable.Range(0, nodes).Select(i => i >= from && i < to ? 1.0 : 0.0).ToArray()))
            : null;
        return new GraphData<double>
        {
            NodeFeatures = features ?? Features(), AdjacencyMatrix = adjacency, NodeLabels = labels ?? classes,
            TrainMask = Mask(0, TrainingNodes), ValMask = Mask(TrainingNodes, ValidationEnd), TestMask = Mask(ValidationEnd, nodes),
        };
    }

    private static Tensor<double> Targets()
    {
        var random = new Random(4);
        return new Tensor<double>([Nodes, 1], new Vector<double>(Enumerable.Range(0, Nodes).Select(_ => 100.0 + (random.NextDouble() * 30.0)).ToArray()));
    }

    private static GraphNeuralNetwork<double> Network(bool regression = false) => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, regression ? NeuralNetworkTaskType.Regression : NeuralNetworkTaskType.MultiClassClassification,
            inputSize: FeatureCount, outputSize: regression ? 1 : Classes),
        options: new GraphNeuralNetworkOptions { HiddenSize = 5, DropoutRate = 0.3, Seed = 5 });

    private static async Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        IReadOnlyList<GraphData<double>> graphs, Action<IAiModelBuilder<double, Tensor<double>, Tensor<double>>>? configure = null,
        bool regression = false, int epochs = 5)
    {
        var network = Network(regression);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, MaxIterations = epochs }))
            .ConfigureDataLoader(new InMemoryGraphDataLoader<double>(graphs), new GraphTrainingOptions { Seed = 2 });
        configure?.Invoke(builder);
        return await builder.BuildAsync();
    }

    private static Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(
        GraphData<double>? graph = null, Action<IAiModelBuilder<double, Tensor<double>, Tensor<double>>>? configure = null,
        bool regression = false, int epochs = 5)
        => Build([graph ?? Graph()], configure, regression, epochs);

    private static IFullModel<double, Tensor<double>, Tensor<double>> Model(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => result.OptimizationResult.BestSolution ?? throw new InvalidOperationException("no model");

    private static double[] Weights(AiModelResult<double, Tensor<double>, Tensor<double>> result) => Model(result).GetParameters().ToArray();

    // Mean and population deviation of each column over the training nodes.
    private static (double Mean, double Deviation)[] Scales(Tensor<double> values, int rows = TrainingNodes)
        => Enumerable.Range(0, values.Shape[1]).Select(column =>
        {
            double[] items = Enumerable.Range(0, rows).Select(row => values[row, column]).ToArray();
            double mean = items.Average();
            return (mean, Math.Sqrt(items.Sum(item => (item - mean) * (item - mean)) / rows));
        }).ToArray();

    private static Tensor<double> Scaled(Tensor<double> values)
    {
        var scales = Scales(values);
        var scaled = new Tensor<double>(values.Shape.ToArray());
        for (int i = 0; i < values.Shape[0]; i++)
        {
            for (int j = 0; j < values.Shape[1]; j++) scaled[i, j] = (values[i, j] - scales[j].Mean) / scales[j].Deviation;
        }

        return scaled;
    }

    private static void AssertClose(IEnumerable<double> expected, IEnumerable<double> actual, double tolerance = 1e-9)
    {
        var (first, second) = (expected.ToArray(), actual.ToArray());
        Assert.Equal(first.Length, second.Length);
        for (int i = 0; i < first.Length; i++) Assert.InRange(Math.Abs(first[i] - second[i]), 0.0, tolerance * Math.Max(1.0, Math.Abs(first[i])));
    }

    private static PreprocessingPipeline<double, Tensor<double>, Tensor<double>> Standard()
        => new PreprocessingPipeline<double, Tensor<double>, Tensor<double>>().Add(new TargetStandardScaler<double, Tensor<double>>());

    [Fact]
    public async Task Preprocessing_IsFittedOnTheTrainingNodes_AndAppliedToEveryPrediction()
    {
        var byHand = await Build(Graph(Scaled(Features())));
        var result = await Build(configure: builder => builder.ConfigurePreprocessing(Standard()));
        AssertClose(Weights(byHand), Weights(result));

        double[] expected = byHand.Predict(Scaled(Features())).ToArray();
        AssertClose(expected, result.Predict(Features()).ToArray());
        var graph = Graph().AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        AssertClose(expected, result.PredictOnGraph(graph, Features()).ToArray());
        AssertClose(expected, (await result.PredictOnGraphAsync(graph, Features())).ToArray());
        AssertClose(expected, result.PredictOnGraphBatch([(graph, Features())]).Single().ToArray());
        AssertClose([byHand.PredictLink(graph, Scaled(Features()), 1, 2)], [result.PredictLink(graph, Features(), 1, 2)]);
    }

    [Fact]
    public async Task TargetScaling_TrainsOnScaledLabels_AndPredictsInTheirUnits()
    {
        var byHand = await Build(Graph(labels: Scaled(Targets())), regression: true);
        var result = await Build(Graph(labels: Targets()), builder => builder.ConfigureTargetScaling(), regression: true);
        AssertClose(Weights(byHand), Weights(result));

        var (mean, deviation) = Scales(Targets()).Single();
        double[] expected = byHand.Predict(Features()).ToArray().Select(value => (value * deviation) + mean).ToArray();
        AssertClose(expected, result.Predict(Features()).ToArray());
        AssertClose(expected, result.PredictOnGraph(Graph().AdjacencyMatrix ?? throw new InvalidOperationException("no graph"), Features()).ToArray());
    }

    [Fact]
    public async Task Postprocessing_IsFittedOnPredictionsForTheTrainingNodes_InTheirOwnUnits()
    {
        var plain = await Build(Graph(labels: Targets()), builder => builder.ConfigureTargetScaling(), regression: true);
        var shift = new SubtractMean();
        var result = await Build(
            Graph(labels: Targets()), builder => builder.ConfigureTargetScaling().ConfigurePostprocessing(shift), regression: true);
        double[] predictions = plain.Predict(Features()).ToArray();
        double mean = predictions.Take(TrainingNodes).Average();
        AssertClose([mean], [shift.Mean]);
        AssertClose(predictions.Select(value => value - mean), result.Predict(Features()).ToArray());
    }

    [Fact]
    public async Task DataSplitter_ChoosesTheNodes()
    {
        var masked = await Build();
        var split = await Build(Graph(masks: false), builder => builder.ConfigureDataSplitter(new GivenSplitter(
            [.. Enumerable.Range(0, TrainingNodes)], [.. Enumerable.Range(TrainingNodes, ValidationEnd - TrainingNodes)],
            [.. Enumerable.Range(ValidationEnd, Nodes - ValidationEnd)])));
        Assert.Equal(Weights(masked), Weights(split));
        Assert.Equal(
            masked.OptimizationResult.TestResult.Predictions.ToArray(), split.OptimizationResult.TestResult.Predictions.ToArray());
    }

    [Fact]
    public async Task DataSplitter_GetsTheClassesOfTheNodes()
    {
        var result = await Build(Graph(masks: false), builder => builder.ConfigureDataSplitter(new StratifiedTrainValTestSplitter<double>()));
        var labels = result.OptimizationResult.TestResult.Y;
        // Seven of twenty nodes have the second class, so every part gets both.
        Assert.Equal(2, Enumerable.Range(0, labels.Shape[0]).Select(row => labels[row, 1]).Distinct().Count());
    }

    [Fact]
    public async Task DataSplitter_WithoutAValidationPart_SplitsItsTrainingPartOnceMore()
    {
        var splitter = new HalvesSplitter();
        var result = await Build(Graph(masks: false), builder => builder.ConfigureDataSplitter(splitter));
        Assert.Equal([Nodes, Nodes / 2], splitter.Sizes);
        Assert.Equal(Nodes / 4, result.OptimizationResult.TrainingResult.Y.Shape[0]);
        Assert.Equal(Nodes / 4, result.OptimizationResult.ValidationResult.Y.Shape[0]);
        Assert.Equal(Nodes / 2, result.OptimizationResult.TestResult.Y.Shape[0]);
    }

    [Fact]
    public async Task DataSplitter_ThatCannotBeUsed_IsAnError()
    {
        var masks = await Assert.ThrowsAsync<InvalidOperationException>(() => Build(
            configure: builder => builder.ConfigureDataSplitter(new HalvesSplitter())));
        Assert.Contains("masks", masks.Message);
        var repeats = await Assert.ThrowsAsync<NotSupportedException>(() => Build(
            Graph(masks: false), builder => builder.ConfigureDataSplitter(new GivenSplitter([1, 1, 2], [3], [4]))));
        Assert.Contains("more than once", repeats.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CrossValidation_HoldsOutEveryNodeOnce_AndChangesNothingElse(bool stratified)
    {
        void Prepare(IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder) => builder.ConfigurePreprocessing(Standard());
        var plain = await Build(configure: Prepare);
        var options = new CrossValidationOptions { NumberOfFolds = 4, Seed = 1 };
        var result = await Build(configure: builder =>
        {
            Prepare(builder);
            builder.ConfigureCrossValidation(stratified
                ? new StratifiedKFoldCrossValidator<double, Tensor<double>, Tensor<double>, double>(options)
                : new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(options));
        });

        var folds = (result.CrossValidationResult ?? throw new InvalidOperationException("no folds")).FoldResults;
        Assert.Equal(4, folds.Count);
        // The test nodes of the masks stay out of every fold.
        Assert.Equal(Enumerable.Range(0, ValidationEnd), folds.SelectMany(fold => fold.ValidationIndices ?? []).OrderBy(node => node));
        Assert.All(folds, fold =>
        {
            Assert.Empty((fold.TrainingIndices ?? []).Intersect(fold.ValidationIndices ?? []));
            Assert.Equal((fold.ValidationIndices ?? []).Length * Classes, fold.PredictedValues.Length);
            Assert.NotEqual(Weights(plain), (fold.Model ?? throw new InvalidOperationException("no model")).GetParameters().ToArray());
        });
        Assert.Equal(Weights(plain), Weights(result));
        Assert.Equal(plain.Predict(Features()).ToArray(), result.Predict(Features()).ToArray());
    }

    [Fact]
    public async Task CrossValidation_ScoresAFoldLikeABuildThatHoldsItOut()
    {
        var result = await Build(configure: builder => builder.ConfigureCrossValidation(
            new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(new CrossValidationOptions { NumberOfFolds = 4, Seed = 1 })));
        var fold = (result.CrossValidationResult ?? throw new InvalidOperationException("no folds")).FoldResults[2];
        int[] heldOut = fold.ValidationIndices ?? [];
        var network = (IGraphTrainable<double>)(fold.Model ?? throw new InvalidOperationException("no model"));
        network.UseGraph(Graph().AdjacencyMatrix);
        var predictions = network.Predict(Features());
        AssertClose(
            heldOut.SelectMany(node => Enumerable.Range(0, Classes).Select(output => predictions[node, output])), fold.PredictedValues.ToArray());
    }

    [Fact]
    public async Task CrossValidation_HoldsOutWholeGraphs_WhenThereAreSeveral()
    {
        var graphs = Enumerable.Range(0, 8).Select(_ => Graph(masks: false)).ToList();
        var options = new CrossValidationOptions { NumberOfFolds = 3, Seed = 1 };
        var result = await Build(graphs, builder => builder.ConfigureCrossValidation(
            new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(options)), epochs: 2);
        var folds = (result.CrossValidationResult ?? throw new InvalidOperationException("no folds")).FoldResults;
        Assert.All(folds, fold => Assert.Equal((fold.ValidationIndices ?? []).Length * Nodes * Classes, fold.PredictedValues.Length));

        await Assert.ThrowsAsync<NotSupportedException>(() => Build(graphs, builder => builder.ConfigureCrossValidation(
            new StratifiedKFoldCrossValidator<double, Tensor<double>, Tensor<double>, double>(options))));
    }

    [Fact]
    public async Task ModelRegistry_KeepsTheTrainedModel()
    {
        var registry = new ModelRegistry<double, Tensor<double>, Tensor<double>>(_directory);
        var result = await Build(configure: builder => builder.ConfigureModelRegistry(registry));
        Assert.Equal(result.RegisteredModelName, Assert.Single(registry.ListModels()));
        Assert.Equal(result.ModelVersion, registry.GetLatestModel(result.RegisteredModelName ?? string.Empty).Version);
    }

    [Fact]
    public async Task DataVersionControl_NamesTheData()
    {
        var versions = new DataVersionControl<double>(_directory);
        async Task<string?> Version(GraphData<double> graph)
            => (await Build(graph, builder => builder.ConfigureDataVersionControl(versions), epochs: 1)).DataVersionHash;
        string? first = await Version(Graph());
        Assert.Equal(64, first?.Length);
        Assert.Equal(first, await Version(Graph()));
        var changed = Features();
        changed[7, 1] += 1e-9;
        Assert.NotEqual(first, await Version(Graph(changed)));
    }

    [Fact]
    public async Task LoRA_TrainsTheAdaptersOnly()
    {
        var before = Network().Layers.OfType<IGraphConvolutionLayer<double>>().Select(layer => ((ILayer<double>)layer).GetParameters().ToArray()).ToArray();
        var result = await Build(configure: builder => builder.ConfigureLoRA(new DefaultLoRAConfiguration<double>(2)));
        var adapters = ((NeuralNetworkBase<double>)Model(result)).Layers.OfType<GraphConvolutionalLoRAAdapter<double>>().ToArray();
        Assert.Equal(before.Length, adapters.Length);
        for (int i = 0; i < before.Length; i++) Assert.Equal(before[i], adapters[i].BaseLayer.GetParameters().ToArray());
        Assert.Contains(adapters, adapter => adapter.LoRALayer.MergeWeights().ToArray().Any(value => value != 0.0));
        Assert.NotEqual((await Build(epochs: 1)).Predict(Features()).ToArray(), result.Predict(Features()).ToArray());
    }

    [Fact]
    public async Task MixedPrecision_TrainsCloseToFullPrecision()
    {
        static Tensor<float> Single(Tensor<double>? values)
        {
            var source = values ?? throw new InvalidOperationException("no values");
            return new Tensor<float>(source.Shape.ToArray(), new Vector<float>(source.ToArray().Select(value => (float)value).ToArray()));
        }

        async Task<AiModelResult<float, Tensor<float>, Tensor<float>>> BuildSingle(bool mixed)
        {
            var graph = Graph();
            var network = new GraphNeuralNetwork<float>(
                new NeuralNetworkArchitecture<float>(
                    InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: FeatureCount, outputSize: Classes),
                options: new GraphNeuralNetworkOptions { HiddenSize = 5, DropoutRate = 0.0, Seed = 5 });
            var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(network)
                .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
                    network, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01, MaxIterations = 5 }))
                .ConfigureDataLoader(new InMemoryGraphDataLoader<float>(new GraphData<float>
                {
                    NodeFeatures = Single(graph.NodeFeatures), AdjacencyMatrix = Single(graph.AdjacencyMatrix), NodeLabels = Single(graph.NodeLabels),
                    TrainMask = Single(graph.TrainMask), ValMask = Single(graph.ValMask), TestMask = Single(graph.TestMask),
                }));
            if (mixed) builder.ConfigureMixedPrecision();
            return await builder.BuildAsync();
        }

        var full = await BuildSingle(mixed: false);
        var half = await BuildSingle(mixed: true);
        Assert.False(full.MixedPrecisionEngaged);
        Assert.True(half.MixedPrecisionEngaged);
        AssertClose(
            full.Predict(Single(Features())).ToArray().Select(value => (double)value),
            half.Predict(Single(Features())).ToArray().Select(value => (double)value), tolerance: 0.05);
    }

    [Fact]
    public async Task CompressionStrategy_ReportsSizeAndError()
    {
        var report = (await Build(configure: builder => builder.ConfigureModelCompressionStrategy(
            new WeightClusteringCompression<double>(numClusters: 4, randomSeed: 1)))).ModelCompression;
        Assert.NotNull(report);
        Assert.Equal(5, report.Frontier.Count);
        Assert.InRange(report.BaselineLoss, 1e-6, 10.0);
    }

    [Fact]
    public async Task PostTrainingQuantization_ReplacesTheModel_WhichStillPredictsOnGraphs()
    {
        var plain = await Build();
        var result = await Build(configure: builder => builder.ConfigureQuantization(
            new Int8Quantizer<double, Tensor<double>, Tensor<double>>()));
        Assert.NotNull(result.QuantizationInfo);
        Assert.NotEqual(Weights(plain), Weights(result));
        double[] expected = plain.Predict(Features()).ToArray();
        AssertClose(expected, result.Predict(Features()).ToArray(), tolerance: 0.2);
        AssertClose(
            expected, result.PredictOnGraph(Graph().AdjacencyMatrix ?? throw new InvalidOperationException("no graph"), Features()).ToArray(), tolerance: 0.2);
    }

    [Fact]
    public async Task ClusterMetrics_ScoreThePredictedClassesOfTheTestNodes()
    {
        var result = await Build(configure: builder => builder
            .ConfigureClusterMetric(new SilhouetteScore<double>())
            .ConfigureExternalClusterMetric(new Purity<double>()));
        var test = result.OptimizationResult.TestResult;
        static int Class(Tensor<double> rows, int row) => rows[row, 0] >= rows[row, 1] ? 0 : 1;
        double purity = Enumerable.Range(0, test.Y.Shape[0]).GroupBy(row => Class(test.Predictions, row))
            .Sum(cluster => cluster.GroupBy(row => Class(test.Y, row)).Max(classes => classes.Count())) / (double)test.Y.Shape[0];
        var evaluation = result.ClusteringEvaluation ?? throw new InvalidOperationException("no evaluation");
        AssertClose([purity], [evaluation.ExternalMetrics.Single(metric => metric.Key.Contains("Purity")).Value]);
        Assert.Contains(new SilhouetteScore<double>().Name, evaluation.InternalMetrics.Keys);

        await Assert.ThrowsAsync<NotSupportedException>(() => Build(
            Graph(labels: Targets()), builder => builder.ConfigureClusterMetric(new SilhouetteScore<double>()), regression: true));
    }

    [Fact]
    public async Task ModelExplainer_ComesWithTheResult()
    {
        var explainer = new NamedExplainer();
        Assert.Same(explainer, (await Build(configure: builder => builder.ConfigureModelExplainer(explainer))).ModelExplainer);
    }

    [Fact]
    public async Task Profiling_MeasuresTheEntropyOfTheWeights_AndRefusesWhatNeedsSingleRows()
    {
        var result = await Build(configure: builder => builder.ConfigureProfiling(
            new ProfilingConfig { Enabled = true, EnableWeightEntropyCalorimeter = true }));
        Assert.NotEmpty((result.LossAttributionReport ?? throw new InvalidOperationException("no report")).WeightEntropies);
        await Assert.ThrowsAsync<NotSupportedException>(() => Build(configure: builder => builder.ConfigureProfiling(
            new ProfilingConfig { Enabled = true, EnableLossAttribution = true })));
    }

    [Fact]
    public async Task ASavedResult_KeepsThePreparation()
    {
        var result = await Build(Graph(labels: Targets()), builder => builder.ConfigurePreprocessing(Standard()).ConfigureTargetScaling(), regression: true);
        Directory.CreateDirectory(_directory);
        string file = Path.Combine(_directory, "model.bin");
        result.SaveModel(file);
        var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(file, _ => Network(regression: true));
        var graph = Graph().AdjacencyMatrix ?? throw new InvalidOperationException("no graph");
        Assert.Equal(result.PredictOnGraph(graph, Features()).ToArray(), loaded.PredictOnGraph(graph, Features()).ToArray());
    }

    private sealed class NamedExplainer : IModelExplainer<double>
    {
        public string MethodName => "none";

        public bool SupportsLocalExplanations => false;

        public bool SupportsGlobalExplanations => false;
    }

    private sealed class SubtractMean : IDataTransformer<double, Tensor<double>, Tensor<double>>
    {
        internal double Mean { get; private set; }

        public bool IsFitted { get; private set; }

        public int[]? ColumnIndices => null;

        public bool SupportsInverseTransform => false;

        public void Fit(Tensor<double> data) => (Mean, IsFitted) = (data.ToArray().Average(), true);

        public Tensor<double> Transform(Tensor<double> data)
            => new(data.Shape.ToArray(), new Vector<double>(data.ToArray().Select(value => value - Mean).ToArray()));

        public Tensor<double> FitTransform(Tensor<double> data)
        {
            Fit(data);
            return Transform(data);
        }

        public Tensor<double> InverseTransform(Tensor<double> data) => throw new NotSupportedException();

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => inputFeatureNames ?? [];
    }

    private sealed class GivenSplitter(int[] training, int[] validation, int[] test) : DataSplitterBase<double>
    {
        public override string Description => "given rows";

        public override bool SupportsValidation => true;

        public override DataSplitResult<double> Split(Matrix<double> X, Vector<double>? y = null) => BuildResult(X, y, training, test, validation);
    }

    private sealed class HalvesSplitter : DataSplitterBase<double>
    {
        internal List<int> Sizes { get; } = [];

        public override string Description => "halves";

        public override DataSplitResult<double> Split(Matrix<double> X, Vector<double>? y = null)
        {
            Sizes.Add(X.Rows);
            return BuildResult(X, y, [.. Enumerable.Range(0, X.Rows / 2)], [.. Enumerable.Range(X.Rows / 2, X.Rows - (X.Rows / 2))]);
        }
    }
}
