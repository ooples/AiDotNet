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
        return BuildGraphInternal(loader.GetBatches(batchSize: 1, shuffle: false).ToList(), cancellationToken, (loader as GraphDataLoaderBase<T>)?.GraphLabels);
    }

    private AiModelResult<T, TInput, TOutput> BuildGraphInternal(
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
        using var _ = profilerSession?.Scope(nameof(BuildGraphInternal));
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

        if (network is NeuralNetworkBase<T> networkBase) InstallTrainingOptimizer(networkBase, gradientOptimizer);

        var options = _graphTrainingOptions ?? new GraphTrainingOptions();
        var data = new GraphTrainingSet<T>(
            graphs, options, network.ModelSeed, options.HideHeldOutNodes ?? network.HidesHeldOutNodes,
            network.PredictsWholeGraphs, graphLabels, network.GraphForSampling);
        int graphBatchSize = ResolveConfiguredDirectBatchSize(defaultBatchSize: 32);
        long? maxSteps = ApplyTrainingLength(optimizer.GetOptions(), data.StepsPerEpoch(graphBatchSize), lengthSetElsewhere: false);
        var neighborsPerHop = GraphNeighborSampler<T>.PerHop(
            options.NeighborSampleSizes ?? network.DefaultNeighborSampleSizes ?? [-1], network.GraphLayerCount);

        var optimizationResult = TrainOnGraphs(
            model, network, data, optimizer, graphBatchSize, neighborsPerHop, maxSteps, cancellationToken,
            out bool stoppedEarly, out string? stopReason);

        var result = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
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
            EarlyStopTriggered = stoppedEarly,
            StopReason = stopReason,
            WeightStreamingReport = BuildWeightStreamingReport(),
            ProfilingReport = profilerSession?.GetReport(),
        }));
        ComputeConfiguredMetrics(result, optimizationResult.TestResult);
        ProcessKnowledgeGraphOptions(result);
        AttachSafetyPipeline(result);
        AttachAdversarialRobustness(result);
        return result;
    }

    private OptimizationResult<T, TInput, TOutput> TrainOnGraphs(
        IFullModel<T, TInput, TOutput> model,
        IGraphTrainable<T> network,
        GraphTrainingSet<T> data,
        IOptimizer<T, TInput, TOutput> optimizer,
        int graphBatchSize,
        int[] neighborsPerHop,
        long? maxSteps,
        CancellationToken cancellationToken,
        out bool stoppedEarly,
        out string? stopReason)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int epochs = optimizer.GetOptions().MaxIterations;

        Tensor<T> Predict(Tensor<T> features, Tensor<T> graph)
        {
            network.UseGraph(graph);
            return network.Predict(features);
        }

        T ValidationLoss()
        {
            var (_, labels, predictions) = data.Evaluate(GraphSplit.Validation, Predict);
            return network.LossOf(predictions, labels);
        }

        string? monitorSession = null;
        EpochProgressBridge? bridge = null;
        int steps = 0;
        try
        {
            if (_trainingCallbacks.Count > 0 || _trainingMonitor is not null || _configuredStoppingCriterion is not null)
            {
                monitorSession = _trainingMonitor?.StartSession($"{ModelName(model)}-graph-training");
                bridge = new EpochProgressBridge(this, monitorSession, cancellationToken, epochs, numOps.Zero);
                InvokeTrainingCallbacksBegin(epochs);
            }

            var run = new DirectTrainingRun(
                this, model, network, optimizer, evaluationData: null, bridge, data.HasValidation ? ValidationLoss : null);
            for (int epoch = 0; epoch < epochs && !(steps >= maxSteps); epoch++)
            {
                T lossSum = numOps.Zero;
                int batches = 0;
                foreach (var batch in data.Batches(graphBatchSize, neighborsPerHop))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    network.TrainOnGraphStep(batch.Features, batch.Graph, batch.Labels, batch.LabelledRows, batch.Sizes, batch.IsSampled);
                    lossSum = numOps.Add(lossSum, network.GetLastLoss());
                    batches++;
                    if (++steps >= maxSteps) break;
                }

                T meanLoss = numOps.Divide(lossSum, numOps.FromDouble(Math.Max(1, batches)));
                if (!run.EndEpoch(epoch, meanLoss, () => meanLoss)) break;
            }

            run.Finish();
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

        stoppedEarly = bridge?.EarlyStopTriggered ?? false;
        stopReason = bridge?.StopReason;

        var result = new OptimizationResult<T, TInput, TOutput> { BestSolution = model, Iterations = steps };
        result.TrainingResult = ScoreSplit(data.Evaluate(GraphSplit.Training, Predict));
        if (data.HasValidation) result.ValidationResult = ScoreSplit(data.Evaluate(GraphSplit.Validation, Predict));
        if (data.HasTest) result.TestResult = ScoreSplit(data.Evaluate(GraphSplit.Test, Predict));

        // Predictions continue on the training graph. After several graphs there is none to continue on.
        network.UseGraph(data.SingleGraph);
        return result;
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

        // These cut the data into independent rows, which the nodes of a graph are not.
        Refuse(_crossValidator is not null, nameof(ConfigureCrossValidation));
        Refuse(_configuredDataSplitter is not null, nameof(ConfigureDataSplitter) + " (set the graph's masks instead)");
        Refuse(_dataPreparationPipeline is { Count: > 0 }, nameof(ConfigureDataPreparation));
        Refuse(_trainingGroups is not null, nameof(ConfigureTrainingGroups));
        Refuse(_federatedLearningOptions is not null, nameof(ConfigureFederatedLearning));
        Refuse(_continualLearningEnabled, nameof(ConfigureContinualLearning));
        Refuse(_configuredActiveLearningStrategy is not null, nameof(ConfigureActiveLearning));
        Refuse(_configuredQueryStrategy is not null, nameof(ConfigureQueryStrategy));
        Refuse(_hyperparameterOptimizer is not null, nameof(ConfigureHyperparameterOptimizer));
        Refuse(_autoMLModel is not null || _autoMLOptions is not null, nameof(ConfigureAutoML));

        Refuse(_preprocessingPipeline is not null, nameof(ConfigurePreprocessing) + " (transform the node features before creating the loader)");
        Refuse(_targetPipeline is not null, nameof(ConfigureTargetScaling));
        Refuse(_postprocessingPipeline is not null, nameof(ConfigurePostprocessing));
        Refuse(_augmentationConfig is not null, nameof(ConfigureAugmentation));
        Refuse(_selfSupervisedLearningConfig is not null, nameof(ConfigureSelfSupervisedLearning));
        Refuse(_knowledgeDistillationOptions is not null, nameof(ConfigureKnowledgeDistillation));
        Refuse(_configuredDistillationStrategy is not null, nameof(ConfigureDistillationStrategy));
        Refuse(_distributedBackend is not null || _distributedConfiguration is not null, nameof(ConfigureDistributedTraining));
        Refuse(_loraConfiguration is not null, nameof(ConfigureLoRA) + " (call EnableLoRAFineTuning on the network instead)");
        Refuse(_mixedPrecisionConfig is not null, nameof(ConfigureMixedPrecision));
        Refuse(_quantizer is not null, nameof(ConfigureQuantization));
        Refuse(_configuredModelCompressionStrategy is not null, nameof(ConfigureModelCompressionStrategy));
        Refuse(_fineTuningConfiguration is { Enabled: true }, nameof(ConfigureFineTuning));
        Refuse(_trainingPipelineConfiguration?.Stages is { Count: > 0 }, nameof(ConfigureTrainingPipeline));
        Refuse(_curriculumLearningOptions is not null, nameof(ConfigureCurriculumLearning));
        Refuse(_configuredCurriculumScheduler is not null, nameof(ConfigureCurriculumScheduler));
        Refuse(ActiveRobustnessConfiguration is { Options.EnableAdversarialTraining: true }, nameof(ConfigureAdversarialRobustness) + " with EnableAdversarialTraining");
        Refuse(_configuredAdversarialDefense is not null, nameof(ConfigureAdversarialDefense));
        Refuse(_configuredAdversarialAttack is not null, nameof(ConfigureAdversarialAttack));
        Refuse(_configuredCertifiedDefense is not null, nameof(ConfigureCertifiedDefense));

        Refuse(_checkpointManager is not null, nameof(ConfigureCheckpointManager));
        Refuse(_experimentTracker is not null, nameof(ConfigureExperimentTracker));
        Refuse(_modelRegistry is not null, nameof(ConfigureModelRegistry));
        Refuse(_dataVersionControl is not null, nameof(ConfigureDataVersionControl));
        Refuse(IsLossAttributionRequested, nameof(ConfigureProfiling) + " with loss attribution");
        Refuse(_uncertaintyQuantificationOptions is not null, nameof(ConfigureUncertaintyQuantification));
        Refuse(_causalDiscoveryOptions is not null, nameof(ConfigureCausalDiscovery));
        Refuse(_configuredClusterMetric is not null, nameof(ConfigureClusterMetric));
        Refuse(_configuredExternalClusterMetric is not null, nameof(ConfigureExternalClusterMetric));
        Refuse(_configuredFinancialMetric is not null, nameof(ConfigureFinancialMetric));
        Refuse(_configuredDriftDetector is not null, nameof(ConfigureDriftDetection));
        Refuse(_configuredModelExplainer is not null, nameof(ConfigureModelExplainer));
        Refuse(_configuredTimeSeriesDecomposition is not null, nameof(ConfigureTimeSeriesDecomposition));

        if (refused.Count == 0) return;
        throw new NotSupportedException(
            "Training on graphs does not apply these settings, so it would ignore them. Remove the call(s):"
            + Environment.NewLine + string.Join(Environment.NewLine, refused.Select(name => " - " + name)));
    }
}
