using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Statistics;

namespace AiDotNet;

/// <content>
/// Builds a graph network from a graph data loader, or from node features when the network already has its graph.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private GraphTrainingOptions? _graphTrainingOptions;

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(
        IGraphDataLoader<T> dataLoader, GraphTrainingOptions? trainingOptions = null)
    {
        if (dataLoader is null) throw new ArgumentNullException(nameof(dataLoader));
        // A validated copy, so a later change to the caller's object cannot reach the build unchecked.
        GraphTrainingOptions? snapshot = null;
        if (trainingOptions is not null)
        {
            snapshot = new GraphTrainingOptions(trainingOptions);
            snapshot.Validate();
        }

        ConfigureDataLoader((IDataLoader<T>)dataLoader);
        _graphTrainingOptions = snapshot;
        return this;
    }

    // Node features with one row per node of the graph the network holds are one graph, not independent rows.
    private GraphData<T>? NodesOfTheModelsGraph(TInput features, TOutput labels)
    {
        if (_model is not IGraphTrainable<T> { ConfiguredTrainingGraph: { Rank: 2 } graph }
            || features is not Tensor<T> { Rank: 2 } nodeFeatures
            || labels is not Tensor<T> nodeLabels)
        {
            return null;
        }

        if (((IGraphTrainable<T>)_model).PredictsWholeGraphs)
        {
            throw new NotSupportedException(
                "The model predicts whole graphs, but one table of node features is one graph with one label. Pass a graph data "
                + "loader with several graphs to ConfigureDataLoader, or make the model predict nodes.");
        }

        GraphModelGraph<T>.RequireNodeCount(graph, nodeFeatures.Shape[0]);
        return new GraphData<T> { NodeFeatures = nodeFeatures, AdjacencyMatrix = graph, NodeLabels = nodeLabels };
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildGraphLoaderAsync(
        IGraphDataLoader<T> loader, CancellationToken cancellationToken)
    {
        if (!loader.IsLoaded) await loader.LoadAsync(cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        return await BuildGraphInternalAsync(loader.GetBatches(batchSize: 1, shuffle: false).ToList(), cancellationToken, (loader as GraphDataLoaderBase<T>)?.GraphLabels)
            .ConfigureAwait(false);
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildGraphInternalAsync(
        IReadOnlyList<GraphData<T>> graphs, CancellationToken cancellationToken, Tensor<T>? graphLabels = null)
    {
        if (_model is not IGraphTrainable<T> network || _model is not { } model)
        {
            throw new NotSupportedException(
                $"A graph data loader needs a model that trains on graphs, but the configured model is "
                + $"{(_model is null ? "missing" : ModelName(_model))}. GraphNeuralNetwork, GraphSAGENetwork, GraphIsomorphismNetwork and "
                + "GraphAttentionNetwork support it.");
        }

        _stoppingLossHistory.Clear();
        ResetTrainingReport();
        RejectConfigurationUnsupportedOnGraphs();
        var profilerSession = CreateProfilerSession();
        using var _ = profilerSession?.Scope("BuildGraphInternal");
        ApplyGpuConfiguration();
        AdoptModelOptimizer();
        ApplyConfiguredLossFunction();
        ApplyConfiguredLearningRateScheduler();
        ApplyConfiguredCreditRule();

        if (_optimizer is not { } optimizer || _optimizer is not IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> gradientOptimizer)
        {
            throw new NotSupportedException(
                $"Training on graphs needs a gradient-based tensor optimizer, but {(_optimizer is null ? "none" : ModelName(_optimizer))} is configured.");
        }

        if (_regularization is not null)
        {
            if (optimizer is not Optimizers.GradientBasedOptimizerBase<T, TInput, TOutput> regularized)
                throw new NotSupportedException($"{ModelName(optimizer)} cannot apply the regularization of {nameof(ConfigureRegularization)}.");
            regularized.SetRegularization(_regularization);
        }

        var started = DateTime.UtcNow;
        ValidateLossAttributionConfiguration();
        if (network is NeuralNetworkBase<T> networkBase) InstallTrainingOptimizer(networkBase, gradientOptimizer);
        var (mixedPrecisionEngaged, mixedPrecisionStatus) = EnableConfiguredMixedPrecision(optimizer);

        var options = _graphTrainingOptions ?? new GraphTrainingOptions();
        var saved = FindSavedGraphRun(options);
        var preparation = CreateGraphPreparation();
        GraphTrainingSet<T> CreateData(GraphDataPreparation<T>? prepared, GraphSplitRows? split) => new(
            graphs, options, saved?.DataSeed ?? network.ModelSeed, options.HideHeldOutNodes ?? network.HidesHeldOutNodes,
            network.PredictsWholeGraphs, graphLabels, network.GetNetworkLayers(), prepared, split);
        var data = CreateData(preparation, null);
        await ApplyConfiguredLoRAAdaptersAsync(
            () =>
            {
                network.UseGraph(data.SampleInput.Graph);
                return Task.FromResult((TInput)(object)data.SampleInput.Features);
            },
            sampleIsModelInput: true).ConfigureAwait(false);
        long? maxSteps = ApplyTrainingLength(
            optimizer.GetOptions(), data.StepsPerEpoch(GraphBatchSize), lengthSetElsewhere: SearchesTrainingLength);
        var neighborsPerHop = GraphNeighborSampler<T>.PerHop(
            options.NeighborSampleSizes ?? network.DefaultNeighborSampleSizes ?? [-1], GraphModelGraph<T>.GraphLayerCount(network.GetNetworkLayers()));
        // A layer without a seed of its own gets one here, so that its dropout can be repeated too.
        ConfigureStochasticStreams(distBackend: null, data.Seed);

        var training = new GraphTraining(model, network, data, optimizer, gradientOptimizer, neighborsPerHop, maxSteps, cancellationToken);
        var record = new GraphTrainingRecord(_experimentTracker, training, options);
        OptimizationResult<T, TInput, TOutput> optimizationResult;
        HyperparameterOptimizationResult<T>? search;
        CrossValidationResult<T, TInput, TOutput>? crossValidation;
        string? dataVersion;
        try
        {
            dataVersion = TrackGraphDataVersion(graphs, graphLabels, record.RunId);
            if (dataVersion is not null) record.LogDataVersion(dataVersion);
            search = SearchGraphHyperparameters(training, record);
            crossValidation = CrossValidateOnGraphs(training, split => CreateData(preparation?.ForFold(), split));
            if (_checkpointManager is CheckpointManagement.CheckpointManager<T, TInput, TOutput>) training.Settings = DescribeGraphRun(training, options);
            optimizationResult = TrainOnGraphs(training, record, saved);
            record.Complete(optimizationResult);
        }
        catch (Exception ex)
        {
            record.Fail(ex);
            throw;
        }

        // The calibration predicts on the graph the network holds.
        network.UseGraph(data.SampleInput.Graph);
        var (quantizationInfo, quantizationReport) = QuantizeTrainedModel(optimizationResult, (TInput)(object)data.SampleInput.Features);
        model = optimizationResult.BestSolution ?? model;
        if (model is IGraphTrainable<T> returned) network = returned;
        FitPostprocessingOnGraphs(model, data);
        network.UseGraph(data.SingleGraph);
        var (registeredName, registeredVersion) = RegisterTrainedModel(
            model, ModelName(model), data.FeatureCount, FinalMetrics(optimizationResult), record.RunId, DateTime.UtcNow - started,
            ModelName(optimizer), started);

        var result = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
            PreprocessingInfo = GraphPreprocessingInfo(),
            PostprocessingPipeline = _postprocessingPipeline,
            CrossValidationResult = crossValidation,
            LoRAConfiguration = _loraConfiguration,
            MixedPrecisionEngaged = mixedPrecisionEngaged,
            MixedPrecisionStatus = mixedPrecisionStatus,
            QuantizationInfo = quantizationInfo,
            ModelRegistry = _modelRegistry,
            RegisteredModelName = registeredName,
            ModelVersion = registeredVersion,
            DataVersionHash = dataVersion,
            Tokenizer = _tokenizer,
            TokenizationConfig = _tokenizationConfig,
            InferenceOptimizationConfig = _inferenceOptimizationConfig,
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            ReasoningConfig = _reasoningConfig,
            DeploymentConfiguration = DeploymentConfiguration.Create(
                _quantizer?.Configuration, _cacheConfig, _versioningConfig, _abTestingConfig, _telemetryConfig,
                _exportConfig, _gpuAccelerationConfig, _compressionConfig, _profilingConfig),
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            MemoryConfig = _memoryConfig,
            TrainingMonitor = _trainingMonitor,
            EarlyStopTriggered = record.StoppedEarly,
            StopReason = record.StopReason,
            ExperimentId = record.ExperimentId,
            ExperimentRunId = record.RunId,
            CheckpointManager = _checkpointManager,
            CheckpointPath = record.CheckpointId,
            TrainingMetricsHistory = record.History,
            HyperparameterOptimizationResult = search,
            HyperparameterTrialId = search?.BestTrial?.TrialNumber,
            Hyperparameters = search?.BestParameters,
            WeightStreamingReport = BuildWeightStreamingReport(),
            ProfilingReport = profilerSession?.GetReport(),
        }));
        result.QuantizationRetentionReport = quantizationReport;
        ComputeConfiguredMetrics(result, optimizationResult.TestResult);
        ComputeGraphClusterEvaluation(result, optimizationResult);
        ComputeModelCompression(result, optimizationResult, scored => TrainingRmse(scored, data));
        network.UseGraph(data.SingleGraph);
        if (_configuredModelExplainer is not null) result.SetExplainability(_configuredModelExplainer, null);
        ProcessKnowledgeGraphOptions(result);
        AttachSafetyPipeline(result);
        AttachAdversarialRobustness(result);
        return result;
    }

    // Graphs per step when there are several. Read again for every run, because a search can change it.
    private int GraphBatchSize => ResolveConfiguredDirectBatchSize(defaultBatchSize: 32);

    private OptimizationResult<T, TInput, TOutput> TrainOnGraphs(GraphTraining training, GraphTrainingRecord record, SavedGraphRun? saved)
    {
        var data = training.Data;
        int epochs = training.Epochs(GraphBatchSize);
        string? monitorSession = null;
        EpochProgressBridge? bridge = null;
        int steps;
        try
        {
            if (_trainingCallbacks.Count > 0 || _trainingMonitor is not null || _configuredStoppingCriterion is not null)
            {
                monitorSession = _trainingMonitor?.StartSession($"{ModelName(training.Model)}-graph-training");
                bridge = new EpochProgressBridge(
                    this, monitorSession, training.CancellationToken, epochs, MathHelper.GetNumericOperations<T>().Zero);
                InvokeTrainingCallbacksBegin(epochs);
            }

            record.LogOptimizer(training.Optimizer.GetOptions(), epochs);
            steps = RunGraphEpochs(training, epochs, bridge, record, saved);
        }
        finally
        {
            try
            {
                if (bridge is not null) InvokeTrainingCallbacksEnd(bridge.LastEpoch, epochs, bridge.LastLoss, bridge.Elapsed);
            }
            finally
            {
                if (monitorSession is not null) _trainingMonitor?.EndSession(monitorSession);
            }
        }

        record.StoppedEarly = bridge?.EarlyStopTriggered ?? false;
        record.StopReason = bridge?.StopReason;

        var result = new OptimizationResult<T, TInput, TOutput> { BestSolution = training.Model, Iterations = steps };
        result.TrainingResult = ScoreSplit(data.Evaluate(GraphSplit.Training, training.Predict));
        if (data.HasValidation) result.ValidationResult = ScoreSplit(data.Evaluate(GraphSplit.Validation, training.Predict));
        if (data.HasTest) result.TestResult = ScoreSplit(data.Evaluate(GraphSplit.Test, training.Predict));

        // Predictions continue on the training graph. After several graphs there is none to continue on.
        training.Network.UseGraph(data.SingleGraph);
        return result;
    }

    /// <summary>Trains for up to <paramref name="epochs"/> epochs and leaves the model at the epoch the build returns.</summary>
    /// <param name="training">What to train.</param>
    /// <param name="epochs">The most epochs to train for.</param>
    /// <param name="bridge">Reports epochs to the callbacks and the monitor, or null without any.</param>
    /// <param name="record">Tracks the run and its checkpoints, or null for a trial of a search.</param>
    /// <param name="saved">The interrupted run to continue, or null to start anew.</param>
    /// <returns>The number of optimizer steps.</returns>
    private int RunGraphEpochs(GraphTraining training, int epochs, EpochProgressBridge? bridge, GraphTrainingRecord? record, SavedGraphRun? saved = null)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var network = training.Network;
        int graphBatchSize = GraphBatchSize;
        int steps = 0;
        int savedAtStep = -1;

        // The run's scoring, the tracker and the checkpoints share one validation pass per epoch.
        T validationLoss = numOps.Zero;
        bool validated = false;
        T ValidationLoss()
        {
            if (!validated) validationLoss = training.ValidationLoss();
            validated = true;
            return validationLoss;
        }

        var run = new DirectTrainingRun(
            this, training.Model, network, training.Optimizer, evaluationData: null, bridge,
            training.Data.HasValidation ? ValidationLoss : null);
        bool records = record is not null && (record.IsTracked || _checkpointManager is not null);
        int epoch = 0;
        if (saved is not null && record is not null)
        {
            ContinueGraphRun(saved, training, record, run);
            epoch = saved.EpochsDone;
            steps = savedAtStep = saved.StepsDone;
        }

        // The manager counts steps since its last save, which may have been in an earlier build.
        if (record is not null) _checkpointManager?.UpdateAutoSaveState(steps);
        var metrics = new Dictionary<string, T>();
        for (bool goesOn = !run.StoppedEarly; goesOn && epoch < epochs && !(steps >= training.MaxSteps); epoch++)
        {
            T lossSum = numOps.Zero;
            int batches = 0;
            foreach (var batch in training.Data.Batches(epoch, graphBatchSize, training.NeighborsPerHop))
            {
                training.CancellationToken.ThrowIfCancellationRequested();
                network.TrainOnGraphStep(batch);
                lossSum = numOps.Add(lossSum, network.GetLastLoss());
                batches++;
                if (++steps >= training.MaxSteps) break;
            }

            T meanLoss = numOps.Divide(lossSum, numOps.FromDouble(Math.Max(1, batches)));
            validated = false;
            goesOn = run.EndEpoch(epoch, meanLoss, () => meanLoss);
            if (!records || record is null) continue;

            metrics = StreamingCheckpointMetrics(
                meanLoss, training.Data.HasValidation, training.Data.HasValidation ? ValidationLoss() : default);
            record.LogEpoch(epoch, metrics);
            if (SaveGraphCheckpoint(training, record, run, epoch + 1, steps, metrics, always: false) is { } checkpoint)
            {
                record.CheckpointId = checkpoint;
                savedAtStep = steps;
            }
        }

        // The last state, before the best epoch's weights come back, so that the weights and the optimizer's state match.
        if (record is not null && savedAtStep != steps)
            record.CheckpointId = SaveGraphCheckpoint(training, record, run, epoch, steps, metrics, always: true) ?? record.CheckpointId;
        run.Finish();
        return steps;
    }

    /// <summary>
    /// Saves the state after an epoch when the checkpoint manager's own rules ask for it, or always.
    /// </summary>
    /// <returns>The checkpoint's id, or null when nothing was saved.</returns>
    private string? SaveGraphCheckpoint(
        GraphTraining training, GraphTrainingRecord record, DirectTrainingRun run, int epochsDone, int steps,
        Dictionary<string, T> metrics, bool always)
    {
        if (_checkpointManager is not { } manager) return null;
        var (metricValue, minimizeMetric) = ResolveAutoCheckpointMetric(metrics);
        if (!always && !manager.ShouldAutoSaveCheckpoint(steps, metricValue, minimizeMetric)) return null;

        var metadata = new Dictionary<string, object>
        {
            ["graph_epochs_done"] = epochsDone,
            ["graph_steps_done"] = steps,
            ["graph_data_seed"] = training.Data.Seed,
        };
        AddStochasticCheckpointState(metadata, distBackend: null);
        var stateManager = manager as CheckpointManagement.CheckpointManager<T, TInput, TOutput>;
        string id;
        try
        {
            if (stateManager is not null) stateManager.TrainingStateWriter = file => WriteGraphRun(file, training, record, run, epochsDone, steps);
            id = manager.SaveCheckpoint(training.Model, training.Optimizer, epochsDone, steps, metrics, metadata);
        }
        finally
        {
            if (stateManager is not null) stateManager.TrainingStateWriter = null;
        }

        manager.UpdateAutoSaveState(steps, metricValue, minimizeMetric);
        return id;
    }

    /// <summary>What a run on graphs trains, with which data and optimizer.</summary>
    private sealed class GraphTraining(
        IFullModel<T, TInput, TOutput> model,
        IGraphTrainable<T> network,
        GraphTrainingSet<T> data,
        IOptimizer<T, TInput, TOutput> optimizer,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> gradientOptimizer,
        int[] neighborsPerHop,
        long? maxSteps,
        CancellationToken cancellationToken)
    {
        internal IFullModel<T, TInput, TOutput> Model { get; } = model;

        /// <summary>The same model, as its steps are called.</summary>
        internal IGraphTrainable<T> Network { get; } = network;

        internal GraphTrainingSet<T> Data { get; } = data;

        internal IOptimizer<T, TInput, TOutput> Optimizer { get; } = optimizer;

        /// <summary>The same optimizer, as the network takes it.</summary>
        internal IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GradientOptimizer { get; } = gradientOptimizer;

        internal int[] NeighborsPerHop { get; } = neighborsPerHop;

        /// <summary>What decides how the run goes, written into its checkpoints; empty when nothing saves them.</summary>
        internal SortedDictionary<string, string> Settings { get; set; } = new(StringComparer.Ordinal);

        /// <summary>The same training on other data, such as those of a fold.</summary>
        internal GraphTraining On(GraphTrainingSet<T> other) => new(Model, Network, other, Optimizer, GradientOptimizer, NeighborsPerHop, MaxSteps, CancellationToken);

        /// <summary>The steps the model's paper trains for, or null when epochs decide.</summary>
        internal long? MaxSteps { get; } = maxSteps;

        internal CancellationToken CancellationToken { get; } = cancellationToken;

        /// <summary>The epochs of a run: the optimizer's, or enough for the steps of the paper.</summary>
        internal int Epochs(int graphBatchSize)
        {
            if (MaxSteps is not long steps) return Optimizer.GetOptions().MaxIterations;
            long perEpoch = Math.Max(1, Data.StepsPerEpoch(graphBatchSize));
            return (int)Math.Min(int.MaxValue, (steps + perEpoch - 1) / perEpoch);
        }

        internal Tensor<T> Predict(Tensor<T> features, Tensor<T> graph)
        {
            Network.UseGraph(graph);
            return Network.Predict(features);
        }

        internal T ValidationLoss()
        {
            var (_, labels, predictions) = Data.Evaluate(GraphSplit.Validation, Predict);
            return Network.LossOf(predictions, labels);
        }
    }

    /// <summary>What a build reports about a run on graphs, and the tracked experiment it logs to when there is a tracker.</summary>
    private sealed class GraphTrainingRecord
    {
        private readonly IExperimentRun<T>? _run;

        internal GraphTrainingRecord(IExperimentTracker<T>? tracker, GraphTraining training, GraphTrainingOptions options)
        {
            if (tracker is null) return;
            string model = ModelName(training.Model);
            string optimizer = ModelName(training.Optimizer);
            var started = DateTime.UtcNow;
            ExperimentId = tracker.CreateExperiment(
                name: "graph-training",
                description: $"Training {model} on graphs",
                tags: new Dictionary<string, string>
                {
                    ["model_type"] = model, ["optimizer_type"] = optimizer, ["framework"] = "AiDotNet",
                });
            _run = tracker.StartRun(
                experimentId: ExperimentId,
                runName: $"run-{started:yyyyMMdd-HHmmss}",
                tags: new Dictionary<string, string> { ["start_time"] = started.ToString("O") });
            RunId = _run.RunId;

            var data = training.Data;
            var (trainingSize, validationSize, testSize) = data.SplitSizes;
            string items = data.HasSeveralGraphs ? "graphs" : "nodes";
            _run.LogParameters(new Dictionary<string, object>
            {
                ["model_type"] = model,
                ["optimizer_type"] = optimizer,
                [$"training_{items}"] = trainingSize,
                [$"validation_{items}"] = validationSize,
                [$"test_{items}"] = testSize,
                ["feature_count"] = data.FeatureCount,
                ["output_count"] = data.OutputCount,
                ["seed"] = data.Seed,
                ["shuffle"] = options.Shuffle != false,
                ["hide_held_out_nodes"] = options.HideHeldOutNodes ?? training.Network.HidesHeldOutNodes,
            });
            _run.LogParameter("sampler", options.SamplerInUse.ToString());
            if (options.NodeBatchSize is not null)
                _run.LogParameter("neighbor_sample_sizes", string.Join(",", training.NeighborsPerHop));
            foreach (var (name, value) in new (string, object?)[]
            {
                ("node_batch_size", options.NodeBatchSize),
                ("max_neighbors_kept", options.MaxNeighborsKept),
                ("cluster_count", options.ClusterCount),
                ("clusters_per_batch", options.ClustersPerBatch),
                ("clusterer", options.Clusterer is null ? null : ModelName(options.Clusterer)),
                ("subgraph_method", options.SubgraphMethod?.ToString()),
                ("subgraph_size", options.SubgraphSize),
                ("walk_length", options.WalkLength),
                ("frontier_size", options.FrontierSize),
                ("max_frontier_degree", options.MaxFrontierDegree),
                ("sample_coverage", options.SampleCoverage),
                ("steps_per_epoch", options.StepsPerEpoch),
                ("custom_sampler", options.CustomSampler is null ? null : ModelName(options.CustomSampler)),
            })
            {
                if (value is not null) _run.LogParameter(name, value);
            }
        }

        internal bool IsTracked => _run is not null;

        internal string? ExperimentId { get; }

        internal string? RunId { get; }

        internal string? CheckpointId { get; set; }

        internal bool StoppedEarly { get; set; }

        internal string? StopReason { get; set; }

        /// <summary>The losses of each epoch, or null when nothing asked for them.</summary>
        internal Dictionary<string, List<double>>? History { get; private set; }

        internal void LogEpoch(int epoch, Dictionary<string, T> metrics)
        {
            _run?.LogMetrics(metrics, step: epoch + 1);
            History ??= metrics.Keys.ToDictionary(name => name, _ => new List<double>());
            var numOps = MathHelper.GetNumericOperations<T>();
            foreach (var metric in metrics) History[metric.Key].Add(numOps.ToDouble(metric.Value));
        }

        internal void SaveHistory(BinaryWriter writer)
        {
            writer.Write(History?.Count ?? -1);
            if (History is null) return;
            foreach (var metric in History)
            {
                writer.Write(metric.Key);
                writer.Write(metric.Value.Count);
                foreach (double value in metric.Value) writer.Write(value);
            }
        }

        internal void LoadHistory(BinaryReader reader)
        {
            int metrics = reader.ReadInt32();
            if (metrics < 0) return;
            History = new Dictionary<string, List<double>>();
            for (; metrics > 0; metrics--)
            {
                var values = new List<double>();
                History[reader.ReadString()] = values;
                for (int count = reader.ReadInt32(); count > 0; count--) values.Add(reader.ReadDouble());
            }
        }

        internal void LogDataVersion(string version) => _run?.LogParameter("data_version_hash", version);

        internal void LogTrial(int trial, Dictionary<string, object> values, T validationLoss)
        {
            if (_run is null) return;
            foreach (var value in values) _run.LogParameter($"hpo_trial_{trial}_{value.Key}", value.Value);
            _run.LogMetric("hpo_validation_loss", validationLoss, step: trial);
        }

        internal void LogBest(int trial, Dictionary<string, object> values)
        {
            if (_run is null) return;
            _run.LogParameter("best_trial", trial);
            foreach (var value in values) _run.LogParameter($"best_{value.Key}", value.Value);
        }

        internal void LogOptimizer(OptimizationAlgorithmOptions<T, TInput, TOutput> options, int epochs)
            => _run?.LogParameters(new Dictionary<string, object>
            {
                ["max_iterations"] = epochs,
                ["initial_learning_rate"] = options.InitialLearningRate,
                ["use_early_stopping"] = options.UseEarlyStopping,
                ["early_stopping_patience"] = options.EarlyStoppingPatience,
            });

        internal void Complete(OptimizationResult<T, TInput, TOutput> result)
        {
            if (_run is null) return;
            _run.LogMetrics(FinalMetrics(result), step: result.Iterations);
            _run.Complete();
        }

        internal void Fail(Exception error) => _run?.Fail(error.Message);
    }

    private static OptimizationResult<T, TInput, TOutput>.DatasetResult ScoreSplit(
        (Tensor<T> Features, Tensor<T> Labels, Tensor<T> Predictions) split)
    {
        var actual = split.Labels.ToVector();
        var predicted = split.Predictions.ToVector();
        int featureCount = split.Features.Shape[1];
        var result = new OptimizationResult<T, TInput, TOutput>.DatasetResult
        {
            ErrorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
            {
                Actual = actual, Predicted = predicted, FeatureCount = featureCount,
            }),
            PredictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
            {
                Actual = actual, Predicted = predicted, NumberOfParameters = featureCount,
            }),
        };
        if (split.Features is TInput x) result.X = x;
        if (split.Labels is TOutput y) result.Y = y;
        if (split.Predictions is TOutput output) result.Predictions = output;
        return result;
    }

    /// <summary>
    /// Refuses the settings that this path does not apply, all in one error, instead of dropping them.
    /// </summary>
    private void RejectConfigurationUnsupportedOnGraphs()
    {
        var refused = new List<string>();
        void Refuse(bool configured, string name)
        {
            if (configured) refused.Add(name);
        }

        // These treat the data as independent rows, which the nodes of a graph are not.
        Refuse(_dataPreparationPipeline is { Count: > 0 }, nameof(ConfigureDataPreparation));
        Refuse(_trainingGroups is not null, nameof(ConfigureTrainingGroups));
        Refuse(_federatedLearningOptions is not null, nameof(ConfigureFederatedLearning));
        Refuse(_continualLearningEnabled, nameof(ConfigureContinualLearning));
        Refuse(_configuredActiveLearningStrategy is not null, nameof(ConfigureActiveLearning));
        Refuse(_configuredQueryStrategy is not null, nameof(ConfigureQueryStrategy));
        Refuse(_autoMLModel is not null || _autoMLOptions is not null, nameof(ConfigureAutoML));

        Refuse(_augmentationConfig is not null, nameof(ConfigureAugmentation));
        Refuse(_selfSupervisedLearningConfig is not null, nameof(ConfigureSelfSupervisedLearning));
        Refuse(_knowledgeDistillationOptions is not null, nameof(ConfigureKnowledgeDistillation));
        Refuse(_configuredDistillationStrategy is not null, nameof(ConfigureDistillationStrategy));
        Refuse(_distributedBackend is not null || _distributedConfiguration is not null, nameof(ConfigureDistributedTraining));
        Refuse(_fineTuningConfiguration is { Enabled: true }, nameof(ConfigureFineTuning));
        Refuse(_trainingPipelineConfiguration?.Stages is { Count: > 0 }, nameof(ConfigureTrainingPipeline));
        Refuse(_curriculumLearningOptions is not null, nameof(ConfigureCurriculumLearning));
        Refuse(_configuredCurriculumScheduler is not null, nameof(ConfigureCurriculumScheduler));
        Refuse(ActiveRobustnessConfiguration is { Options.EnableAdversarialTraining: true }, nameof(ConfigureAdversarialRobustness) + " with EnableAdversarialTraining");
        Refuse(_configuredAdversarialDefense is not null, nameof(ConfigureAdversarialDefense));
        Refuse(_configuredAdversarialAttack is not null, nameof(ConfigureAdversarialAttack));
        Refuse(_configuredCertifiedDefense is not null, nameof(ConfigureCertifiedDefense));

        // These two need held-out rows that the network can read one by one; the entropy of the weights needs none.
        Refuse(
            _profilingConfig is { EnableLossAttribution: true } or { EnableBitPlaneSensitivity: true },
            nameof(ConfigureProfiling) + " with EnableLossAttribution or EnableBitPlaneSensitivity");
        Refuse(
            _configuredModelCompressionStrategy is ModelCompression.PruningCompressionStrategy<T>,
            nameof(ConfigureModelCompressionStrategy) + " with pruning during training");
        Refuse(_uncertaintyQuantificationOptions is not null, nameof(ConfigureUncertaintyQuantification));
        Refuse(_causalDiscoveryOptions is not null, nameof(ConfigureCausalDiscovery));
        Refuse(_configuredFinancialMetric is not null, nameof(ConfigureFinancialMetric));
        Refuse(_configuredDriftDetector is not null, nameof(ConfigureDriftDetection));
        Refuse(_configuredTimeSeriesDecomposition is not null, nameof(ConfigureTimeSeriesDecomposition));

        if (refused.Count == 0) return;
        throw new NotSupportedException(
            "Training on graphs does not apply these settings, so it would ignore them. Remove the call(s):"
            + Environment.NewLine + string.Join(Environment.NewLine, refused.Select(name => " - " + name)));
    }
}
