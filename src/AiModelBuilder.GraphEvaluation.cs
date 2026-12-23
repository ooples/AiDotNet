using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.CrossValidators;
using AiDotNet.Data;
using AiDotNet.Data.Structures;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Preprocessing;

namespace AiDotNet;

/// <content>What a build on graphs prepares before the training, and measures on the trained model.</content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    // The builder's own pipelines, which are fitted on the training nodes and then travel with the result.
    private GraphDataPreparation<T>? CreateGraphPreparation()
    {
        if (_preprocessingPipeline is null && _targetPipeline is null && _configuredDataSplitter is null) return null;
        if (_configuredDataSplitter is not null) WarnIfOnlyTheFirstFoldIsUsed(_configuredDataSplitter);
        return new GraphDataPreparation<T>(
            OfTensors(_preprocessingPipeline, nameof(ConfigurePreprocessing)), OfTensors(_targetPipeline, nameof(ConfigureTargetScaling)),
            _configuredDataSplitter);

        static PreprocessingPipeline<T, Tensor<T>, Tensor<T>>? OfTensors(object? pipeline, string setting) => pipeline switch
        {
            null => null,
            PreprocessingPipeline<T, Tensor<T>, Tensor<T>> tensors => tensors,
            _ => throw new NotSupportedException($"{setting} needs a pipeline of tensors to train on graphs."),
        };
    }

    private PreprocessingInfo<T, TInput, TOutput>? GraphPreprocessingInfo()
        => _preprocessingPipeline is not null
            ? new PreprocessingInfo<T, TInput, TOutput>(_preprocessingPipeline, _targetPipeline)
            : _targetPipeline is not null ? new PreprocessingInfo<T, TInput, TOutput> { TargetPipeline = _targetPipeline } : null;

    /// <summary>
    /// Remembers the model and its random numbers as they are now. The returned action puts them back and resets the
    /// optimizer, so that every training that starts with it starts equal.
    /// </summary>
    private Action RememberStart(GraphTraining training)
    {
        // One prediction creates whatever the network only creates when it first sees data.
        var (features, graph) = training.Data.SampleInput;
        training.Predict(features, graph);
        byte[] firstWeights = SnapshotModelState(training.Model);
        byte[] firstRandomState;
        using (var state = new MemoryStream())
        {
            using var writer = new BinaryWriter(state);
            TrainingState<T>.Save(writer, training.Model, training.Optimizer);
            writer.Flush();
            firstRandomState = state.ToArray();
        }

        return () =>
        {
            RestoreModelState(training.Model, firstWeights);
            using (var reader = new BinaryReader(new MemoryStream(firstRandomState))) TrainingState<T>.Load(reader, training.Model);
            training.Optimizer.Reset();
            if (training.Network is not NeuralNetworkBase<T> network) return;
            network.InvalidateLayerWeightCaches();
            InstallTrainingOptimizer(network, training.GradientOptimizer);
        };
    }

    /// <summary>
    /// Cross-validates on graphs: the configured validator chooses which nodes, or which graphs of several, each fold holds
    /// out. Every fold trains from the same first weights and fits the preprocessing on its own training part. The test
    /// nodes or graphs of the build take part in no fold.
    /// </summary>
    /// <param name="training">The build's training, which finds its model at the first weights again.</param>
    /// <param name="createData">Creates the data of a fold from its split.</param>
    private CrossValidationResult<T, TInput, TOutput>? CrossValidateOnGraphs(
        GraphTraining training, Func<GraphSplitRows, GraphTrainingSet<T>> createData)
    {
        if (_crossValidator is not { } validator) return null;
        var data = training.Data;
        bool wholeGraphs = training.Network.PredictsWholeGraphs;
        bool stratifies = validator.GetType() is { IsGenericType: true } type
            && type.GetGenericTypeDefinition() == typeof(StratifiedKFoldCrossValidator<,,,>);
        if (data.HasSeveralGraphs && !wholeGraphs && stratifies)
        {
            throw new NotSupportedException(
                $"{ModelName(validator)} needs one class for each graph, but these graphs have labels for their nodes. Use "
                + $"{nameof(KFoldCrossValidator<T, TInput, TOutput>)} to hold out whole graphs.");
        }

        int[] rows = data.RowsForFolds;
        var (features, labels) = data.ForChoosingFolds(rows, wholeGraphs);
        if (features is not TInput x || labels is not TOutput y)
            throw new NotSupportedException($"{nameof(ConfigureCrossValidation)} needs a builder of tensors to train on graphs.");

        var startAgain = RememberStart(training);
        int notices = _trainingNotices.Count;
        var result = CrossValidatorBase<T, TInput, TOutput>.ValidateWithFolds(validator, training.Model, x, y, training.Optimizer, folds =>
        {
            var results = new List<FoldResult<T, TInput, TOutput>>();
            var total = Stopwatch.StartNew();
            foreach (var (trainingRows, heldOutRows) in folds)
            {
                training.CancellationToken.ThrowIfCancellationRequested();
                int[] trained = trainingRows.Select(row => rows[row]).ToArray();
                int[] heldOut = heldOutRows.Select(row => rows[row]).ToArray();
                startAgain();
                results.Add(TrainFold(training, createData(data.ForFold(trained, heldOut, results.Count)), results.Count, trained, heldOut));
            }

            return new CrossValidationResult<T, TInput, TOutput>(results, total.Elapsed);
        });

        // What the folds reported about their own length and epoch says nothing about the model that is returned.
        _trainingNotices.RemoveRange(notices, _trainingNotices.Count - notices);
        _returnedEpoch = null;
        data.FitPreparationAgain();
        startAgain();
        return result;
    }

    private FoldResult<T, TInput, TOutput> TrainFold(GraphTraining training, GraphTrainingSet<T> data, int number, int[] trained, int[] heldOut)
    {
        var fold = training.On(data);
        var timer = Stopwatch.StartNew();
        RunGraphEpochs(fold, fold.Epochs(GraphBatchSize), bridge: null, record: null);
        var trainingTime = timer.Elapsed;
        timer.Restart();
        var (_, trainingLabels, trainingPredictions) = data.Evaluate(GraphSplit.Training, fold.Predict);
        var (_, heldOutLabels, heldOutPredictions) = data.Evaluate(GraphSplit.Test, fold.Predict);
        var evaluationTime = timer.Elapsed;
        Vector<T> Scored(Tensor<T> values) => data.InOwnUnits(values).ToVector();
        return new FoldResult<T, TInput, TOutput>(
            number, Scored(trainingLabels), Scored(trainingPredictions), Scored(heldOutLabels), Scored(heldOutPredictions),
            trainingTime: trainingTime, evaluationTime: evaluationTime, featureCount: data.FeatureCount, model: training.Model.DeepCopy(),
            trainingIndices: trained, validationIndices: heldOut);
    }

    private static Tensor<T> PredictOnGraph(IFullModel<T, TInput, TOutput> model, Tensor<T> features, Tensor<T> graph)
    {
        if (model is not IGraphTrainable<T> network) throw new NotSupportedException($"{ModelName(model)} does not predict on graphs.");
        network.UseGraph(graph);
        return network.Predict(features);
    }

    /// <summary>Fits the postprocessing on the predictions for the training nodes, in the units it gets after the training too.</summary>
    private void FitPostprocessingOnGraphs(IFullModel<T, TInput, TOutput> model, GraphTrainingSet<T> data)
    {
        if (_postprocessingPipeline is not { Count: > 0, IsFitted: false } pipeline) return;
        var predictions = data.InOwnUnits(data.Evaluate(GraphSplit.Training, (features, graph) => PredictOnGraph(model, features, graph)).Predictions);
        if (_postprocessingFitMaxRows is int most && most < predictions.Shape[0])
            predictions = BatchGather.Rows(predictions, Enumerable.Range(0, most).ToArray());
        if (predictions is not TOutput output)
            throw new NotSupportedException($"{nameof(ConfigurePostprocessing)} needs a builder of tensors to train on graphs.");
        pipeline.Fit(output);
    }

    /// <summary>The RMSE of a model on the training nodes or graphs, or NaN when it cannot predict them.</summary>
    private static double TrainingRmse(IFullModel<T, TInput, TOutput> model, GraphTrainingSet<T> data)
    {
        try
        {
            var (_, labels, predictions) = data.Evaluate(GraphSplit.Training, (features, graph) => PredictOnGraph(model, features, graph));
            return MathHelper.GetNumericOperations<T>().ToDouble(StatisticsHelper<T>.CalculateRootMeanSquaredError(labels.ToVector(), predictions.ToVector()));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            return double.NaN;
        }
    }

    /// <summary>
    /// Scores the predicted classes as clusters of nodes or graphs, on the test part or else on the next one that has any:
    /// the network's outputs are the positions, and the labels are the known classes.
    /// </summary>
    private void ComputeGraphClusterEvaluation(AiModelResult<T, TInput, TOutput> result, OptimizationResult<T, TInput, TOutput> training)
    {
        if (_configuredClusterMetric is null && _configuredExternalClusterMetric is null) return;
        var scored = new[] { training.TestResult, training.ValidationResult, training.TrainingResult }.First(split => split.Predictions is not null);
        if (scored.Predictions is not Tensor<T> { Rank: 2 } outputs || scored.Y is not Tensor<T> labels || outputs.Shape[1] < 2)
            throw new NotSupportedException("Cluster metrics on graphs score predicted classes, so the model needs one output for each class.");

        var evaluator = new Clustering.Evaluation.ClusteringEvaluator<T>();
        if (_configuredClusterMetric is not null) evaluator.AddInternalMetric(_configuredClusterMetric);
        if (_configuredExternalClusterMetric is not null) evaluator.AddExternalMetric(_configuredExternalClusterMetric);
        var evaluation = evaluator.EvaluateAll(
            outputs.ToMatrix(), GraphDataPreparation<T>.ClassNumbers(outputs), GraphDataPreparation<T>.ClassNumbers(labels));
        var numOps = MathHelper.GetNumericOperations<T>();
        foreach (var metric in evaluation.InternalMetrics.Concat(evaluation.ExternalMetrics))
            result.SetConfiguredMetric(metric.Key, numOps.FromDouble(metric.Value));
        result.SetClusteringEvaluation(evaluation);
    }

    /// <summary>A hash of everything in the graphs, and its link to the tracked run when there is one.</summary>
    private string? TrackGraphDataVersion(IReadOnlyList<GraphData<T>> graphs, Tensor<T>? graphLabels, string? runId)
    {
        if (_dataVersionControl is not { } versions || _model is null) return null;
        var content = new SettingsDescription<T>();
        content.Add("graph labels", graphLabels);
        for (int i = 0; i < graphs.Count; i++)
        {
            var graph = graphs[i];
            foreach (var (name, values) in new (string, object?)[]
            {
                ("features", graph.NodeFeatures), ("adjacency", graph.AdjacencyMatrix), ("edges", graph.EdgeIndex),
                ("node labels", graph.NodeLabels), ("graph label", graph.GraphLabel), ("training mask", graph.TrainMask),
                ("validation mask", graph.ValMask), ("test mask", graph.TestMask),
            })
            {
                content.Add($"graph {i} {name}", values);
            }
        }

        using var hash = SHA256.Create();
        byte[] text = Encoding.UTF8.GetBytes(string.Join("\n", content.Values.Select(value => $"{value.Key}={value.Value}")));
        string version = BitConverter.ToString(hash.ComputeHash(text)).Replace("-", string.Empty).ToLowerInvariant();
        if (runId is null) return version;
        try
        {
            versions.LinkDatasetToRun($"training-data-{ModelName(_model)}", version, runId, modelId: null);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            // The hash is in the result and the run either way, so a store that does not know the data ends no build.
            Trace.TraceWarning($"[AiDotNet] The data version could not be linked to the run: {ex.Message}");
        }

        return version;
    }
}
