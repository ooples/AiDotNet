using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LoRA.Adapters;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a GraphSAGE (Graph Sample and Aggregate) Network for inductive learning on graphs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// GraphSAGE, introduced by Hamilton et al. (2017), is designed for inductive learning on graphs.
/// Unlike transductive methods that require all nodes during training, GraphSAGE learns aggregator
/// functions that can generalize to completely unseen nodes and even new graphs.
/// </para>
/// <para><b>For Beginners:</b> GraphSAGE learns how to combine neighbor information.
///
/// **How it works:**
/// - For each node, sample its neighbors
/// - Aggregate neighbor features using a learnable function
/// - Combine with node's own features
/// - Result: new representation that captures local structure
///
/// **Example - Social Network Recommendations:**
/// - New user joins the platform (unseen during training)
/// - GraphSAGE can still make recommendations by:
///   1. Looking at the new user's connections
///   2. Aggregating features from those connections
///   3. Generating a representation for the new user
///
/// **Key Features:**
/// - **Inductive**: Can generalize to new, unseen nodes
/// - **Scalable**: Uses sampling, not full neighborhoods
/// - **Flexible aggregators**: Mean, MaxPool, or Sum
/// - **L2 normalization**: Optional for stable training
///
/// **Aggregator Types:**
/// - **Mean**: Average of neighbor features (most common)
/// - **MaxPool**: Element-wise max (captures salient features)
/// - **Sum**: Sum of neighbor features (preserves structure)
///
/// **Architecture:**
/// 1. Multiple GraphSAGE layers with different aggregators
/// 2. Optional L2 normalization between layers
/// 3. Final classification or regression head
///
/// **When to use GraphSAGE:**
/// - When new nodes appear frequently (evolving graphs)
/// - When you need to generalize to new graphs
/// - For large-scale graphs where full-batch training is infeasible
/// - Social networks, recommendation systems, dynamic graphs
/// </para>
/// <para>
/// A build from a graph data loader hides the validation and test nodes with their connections during training, as the
/// authors do, and uses the full graph for validation and prediction. Set <c>GraphTrainingOptions.HideHeldOutNodes</c> to
/// false to train on the full graph.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var nodeFeatures = Tensor&lt;float&gt;.CreateRandom(new[] { 50, 16 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new GraphSAGENetwork&lt;float&gt;())
///     .Build(trainX, trainY);
/// var output = result.Predict(nodeFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Inductive Representation Learning on Large Graphs", "https://arxiv.org/abs/1706.02216", Year = 2017, Authors = "William L. Hamilton, Rex Ying, Jure Leskovec")]
[PaperOptimizer(OptimizerKind.Adam, SearchedValues = [0.01, 0.001, 0.0001],
                Provenance = RecipeProvenance.Searched,
                Source = "Hamilton et al. 2017, Sec. 4: all models use the Adam optimizer, with the "
                        + "learning rate selected from {0.01, 0.001, 0.0001}. No single rate is declared "
                        + "because the paper states a search space; the candidates are recorded instead. "
                        + "DeepWalk, which the paper notes performed better with vanilla gradient "
                        + "descent, is a baseline rather than this model.")]
public partial class GraphSAGENetwork<T> : GraphModelLayoutBase<T>, IGraphInferenceModel<T>, IGraphTrainable<T>
{
    private readonly GraphSAGEOptions _options;

    /// <summary>
    /// The optimization algorithm used to update the network's parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Gets the aggregator type used in GraphSAGE layers.
    /// </summary>
    public SAGEAggregatorType AggregatorType { get; }

    /// <summary>
    /// Gets whether L2 normalization is applied after each layer.
    /// </summary>
    public bool Normalize { get; }

    /// <summary>
    /// Gets the hidden dimension size for each layer.
    /// </summary>
    public int HiddenDim { get; }

    /// <summary>
    /// Gets the number of GraphSAGE layers in the network.
    /// </summary>
    public int NumLayers { get; }

    /// <summary>
    /// Gets the dropout rate applied during training.
    /// </summary>
    public double DropoutRate { get; }

    /// <summary>
    /// Cached adjacency matrix for forward/backward passes.
    /// </summary>
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;

    /// <summary>
    /// Initializes a new instance of the <see cref="GraphSAGENetwork{T}"/> class with specified architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining the structure of the network.</param>
    /// <param name="aggregatorType">Type of aggregation function (default: Mean). Used only when creating default layers.</param>
    /// <param name="numLayers">Number of GraphSAGE layers (default: 2). Used only when creating default layers.</param>
    /// <param name="normalize">Whether to apply L2 normalization (default: true). Used only when creating default layers.</param>
    /// <param name="dropoutRate">Dropout rate applied during training (default: 0.0).</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping (default: 1.0).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creating a GraphSAGE network:
    ///
    /// ```csharp
    /// // Create architecture for node classification
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     InputType.OneDimensional,
    ///     NeuralNetworkTaskType.MultiClassClassification,
    ///     NetworkComplexity.Simple,
    ///     inputSize: 128,     // User profile features
    ///     outputSize: 5);     // 5 user categories
    ///
    /// // Create GraphSAGE with default layers
    /// var sage = new GraphSAGENetwork&lt;double&gt;(architecture);
    ///
    /// // Or create with custom layers by adding them to architecture:
    /// architecture.Layers.Add(new GraphSAGELayer&lt;double&gt;(...));
    /// var sageCustom = new GraphSAGENetwork&lt;double&gt;(architecture);
    ///
    /// // Train on graph data
    /// sage.TrainOnGraph(nodeFeatures, adjacencyMatrix, labels, epochs: 200);
    /// ```
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public GraphSAGENetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 128,
            outputSize: 7))
    {
    }

    public GraphSAGENetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ILearningRateScheduler? learningRateScheduler = null,
        GraphSAGEOptions? options = null)
        : this(options ?? new GraphSAGEOptions(), architecture, optimizer, lossFunction, learningRateScheduler)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base initializer needs MaxGradNorm and runs before the body, so the options must
    /// be resolved first. Chaining avoids constructing a throwaway options object just to
    /// read one value off it. Options come first because a nullable and a non-nullable
    /// reference type are the same type to the compiler, so ordering is what keeps this from
    /// being a duplicate signature.
    /// </para>
    /// </remarks>
    private GraphSAGENetwork(
        GraphSAGEOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        ILearningRateScheduler? learningRateScheduler)
        : base(architecture,
               lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLogitsLossFunction(architecture.TaskType),
               options.MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        AggregatorType = _options.AggregatorType;
        Normalize = _options.Normalize;
        HiddenDim = _options.HiddenSize;
        NumLayers = _options.NumLayers;
        DropoutRate = _options.DropoutRate;

        // supervised_models.py: Adam, with every gradient value clipped to [-5, 5] and an L2 term over DecayedWeights.
        var adamOpts = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            LearningRateScheduler = learningRateScheduler,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            EnableGradientClipping = _options.GradientClipValue > 0.0,
            GradientClippingMethod = GradientClippingMethod.ByValue,
        };
        if (_options.GradientClipValue > 0.0)
            adamOpts.MaxGradientValue = _options.GradientClipValue;
        if (_options.WeightDecay > 0.0)
        {
            adamOpts.Regularization = new AiDotNet.Regularization.SelectedWeightsL2Regularization<T>(
                _options.WeightDecay, () => Layers, DecayedWeights);
        }
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, adamOpts));

        InitializeLayers();
    }

    // The authors' penalty covers aggregator.vars and the class head. The dense layer of the pooling aggregators and
    // the LSTM cell are layers of their own there, which the penalty reaches only with DecayInnerAggregatorWeights.
    private IEnumerable<Tensor<T>> DecayedWeights(IReadOnlyList<ILayer<T>> layers)
    {
        foreach (var layer in layers)
        {
            var graphLayer = (layer is GraphConvolutionalLoRAAdapter<T> adapter ? adapter.BaseLayer : layer) as GraphSAGELayer<T>;
            foreach (var tensor in AiDotNet.Regularization.SelectedWeightsL2Regularization<T>.WeightsOf(layer))
            {
                if (_options.DecayInnerAggregatorWeights || graphLayer is null || !graphLayer.IsInnerAggregatorWeight(tensor))
                    yield return tensor;
            }
        }
    }

    /// <summary>
    /// Initializes the layers of the neural network based on the provided architecture.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraphSAGELayers(Architecture, _options));
        }
    }

    /// <summary>
    /// Performs a forward pass through the network with node features and adjacency matrix.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor of shape [batchSize, numNodes, inputFeatures] or [numNodes, inputFeatures].</param>
    /// <param name="adjacencyMatrix">Adjacency matrix of shape [batchSize, numNodes, numNodes] or [numNodes, numNodes].</param>
    /// <returns>The output tensor after processing through all layers.</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        GraphModelGraph<T>.RequireNodeCount(adjacencyMatrix, NodeCount(nodeFeatures));

        return RunOnGraph(adjacencyMatrix, () => RunLayers(nodeFeatures, Layers.Count));
    }

    private Tensor<T> RunLayers(Tensor<T> nodeFeatures, int layerCount)
    {
        Tensor<T> output = nodeFeatures;
        for (int i = 0; i < layerCount; i++)
            output = Layers[i].Forward(output);
        return output;
    }

    // Runs on another graph without changing the graph that Predict and Train use.
    private Tensor<T> RunOnGraph(Tensor<T> graph, Func<Tensor<T>> run)
    {
        var configured = ConfiguredGraph();
        GraphModelGraph<T>.Install(Layers, graph);
        try
        {
            return run();
        }
        finally
        {
            GraphModelGraph<T>.Install(Layers, configured ?? AutomaticGraph(graph.Shape[graph.Rank - 1]));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>Trains on the whole graph at once, one optimizer step per epoch.</summary>
    /// <param name="nodeFeatures">Node features of shape [nodes, features].</param>
    /// <param name="adjacencyMatrix">
    /// The graph, [nodes, nodes]: a non-zero entry [i, j] makes node i aggregate node j. It stays installed afterwards.
    /// </param>
    /// <param name="labels">Labels of shape [nodes, outputs].</param>
    /// <param name="trainMask">Which nodes are scored; null scores all. The others still take part in the aggregation.</param>
    /// <param name="epochs">The number of steps.</param>
    public void TrainOnGraph(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        bool[]? trainMask = null,
        int epochs = 200)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (epochs <= 0) throw new ArgumentOutOfRangeException(nameof(epochs));
        var rows = GraphModelGraph<T>.LabelledRows(trainMask, labels);
        SetAdjacencyMatrix(adjacencyMatrix);
        for (int epoch = 0; epoch < epochs; epoch++)
            TrainRows(nodeFeatures, labels, rows);
    }

    /// <summary>Predicts every node on the graph set through <see cref="SetAdjacencyMatrix"/>.</summary>
    /// <param name="nodeFeatures">The node features, [nodes, features].</param>
    /// <returns>One row of outputs per node.</returns>
    public Tensor<T> ForwardOnGraph(Tensor<T> nodeFeatures)
        => Predict(nodeFeatures ?? throw new ArgumentNullException(nameof(nodeFeatures)));

    bool IGraphTrainable<T>.PredictsWholeGraphs => false;

    Tensor<T>? IGraphTrainable<T>.ConfiguredTrainingGraph => ConfiguredGraph();

    int IGraphTrainable<T>.GraphLayerCount => Layers.Count(layer => layer is IGraphConvolutionLayer<T>);

    int[]? IGraphTrainable<T>.DefaultNeighborSampleSizes => _options.NeighborSampleSizes;

    // minibatch.py, construct_adj: held-out nodes and every edge that touches one are left out of the training graph.
    bool IGraphTrainable<T>.HidesHeldOutNodes => true;

    int? IGraphTrainable<T>.ModelSeed => _options.Seed;

    void IGraphTrainable<T>.TrainOnGraphStep(Tensor<T> nodeFeatures, Tensor<T> graph, Tensor<T> labels, int[]? labelledRows, int[] graphSizes,
        bool graphIsDirected)
    {
        _cachedAdjacencyMatrix = graph;
        _graphIsDirected = graphIsDirected;
        try
        {
            TrainRows(nodeFeatures, labels, labelledRows);
        }
        finally
        {
            _graphIsDirected = false;
        }
    }

    Tensor<T> IGraphTrainable<T>.GraphForSampling(Tensor<T> graph) => GraphModelGraph<T>.ForSampling(Layers, graph);

    T IGraphTrainable<T>.LossOf(Tensor<T> predictions, Tensor<T> labels)
        => GraphModelGraph<T>.LossOf(LossFunction, predictions, labels);

    void IGraphTrainable<T>.UseGraph(Tensor<T>? graph)
    {
        if (graph is not null)
        {
            SetAdjacencyMatrix(graph);
            return;
        }

        _cachedAdjacencyMatrix = null;
        GraphModelGraph<T>.Install(Layers, AutomaticGraph(1));
    }

    // The rows of the target that the current step scores; null for all.
    private int[]? _labelledRows;

    // Whether the rows of the current step's graph already list the nodes each node collects from.
    private bool _graphIsDirected;

    private void TrainRows(Tensor<T> nodeFeatures, Tensor<T> labels, int[]? rows)
    {
        if (rows is not null && LossFunction is not LossFunctionBase<T>)
        {
            throw new InvalidOperationException(
                "Training on a subset of the nodes needs a loss derived from LossFunctionBase<T>; "
                + $"'{LossFunction.GetType().Name}' does not derive from it.");
        }

        _labelledRows = rows;
        try
        {
            Train(nodeFeatures, labels);
        }
        finally
        {
            _labelledRows = null;
            SetTrainingMode(false);
        }
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (LossFunction is not LossFunctionBase<T> loss) return null;
        var nodes = input.Rank == 1 ? input.Reshape([1, input.Shape[0]]) : input;
        return
        [
            GraphModelGraph<T>.Objective(
                Layers,
                () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                nodes, EnsureAdjacencyMatrix(nodes), target, _labelledRows,
                features => RunLayers(features, Layers.Count), loss, _graphIsDirected),
        ];
    }

    /// <summary>
    /// Trains on batches of nodes, each with a sampled neighbourhood, so that a step does not need the whole graph.
    /// </summary>
    /// <param name="nodeFeatures">Features of all nodes, [nodes, features].</param>
    /// <param name="adjacencyMatrix">The whole graph, [nodes, nodes]. It stays installed afterwards.</param>
    /// <param name="labels">Labels of all nodes, [nodes, outputs]. Only those of <paramref name="trainIndices"/> are read.</param>
    /// <param name="trainIndices">The nodes to train on.</param>
    /// <param name="batchSize">The number of nodes scored per step.</param>
    /// <param name="epochs">The number of passes over <paramref name="trainIndices"/>.</param>
    /// <remarks>
    /// <see cref="GraphSAGEOptions.NeighborSampleSizes"/> limits the neighbours drawn per node: a batch node draws the
    /// last layer's number, its neighbours the number of the layer before, and so on.
    /// </remarks>
    public void TrainMiniBatch(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        int[] trainIndices,
        int batchSize = 512,
        int epochs = 10)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (trainIndices is null) throw new ArgumentNullException(nameof(trainIndices));
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        if (adjacencyMatrix.Rank != 2)
            throw new ArgumentException("Neighbour sampling needs one [nodes, nodes] graph.", nameof(adjacencyMatrix));
        GraphModelGraph<T>.RequireNodeCount(adjacencyMatrix, NodeCount(nodeFeatures));
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        if (epochs <= 0) throw new ArgumentOutOfRangeException(nameof(epochs));
        if (trainIndices.Length == 0 || trainIndices.Any(node => node < 0 || node >= adjacencyMatrix.Shape[0]))
            throw new ArgumentException("The training nodes must be a non-empty list of node indices.", nameof(trainIndices));

        var random = _options.Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        var sampler = new GraphNeighborSampler<T>(GraphModelGraph<T>.ForSampling(Layers, adjacencyMatrix));
        var trainable = (IGraphTrainable<T>)this;
        var neighborsPerHop = GraphNeighborSampler<T>.PerHop(_options.NeighborSampleSizes, trainable.GraphLayerCount);
        var order = trainIndices.Distinct().ToArray();

        _graphIsDirected = true;
        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                for (int i = order.Length - 1; i > 0; i--)
                {
                    int swap = random.Next(i + 1);
                    (order[i], order[swap]) = (order[swap], order[i]);
                }

                for (int start = 0; start < order.Length; start += batchSize)
                {
                    var targets = order.Skip(start).Take(batchSize).ToArray();
                    var (nodes, sampledGraph) = sampler.Sample(targets, neighborsPerHop, random);
                    var rows = new Tensor<int>(nodes, [nodes.Length]);
                    _cachedAdjacencyMatrix = sampledGraph;
                    // The batch's own nodes come first. A sampled neighbour is only aggregated: its label is not used.
                    TrainRows(
                        Engine.TensorIndexSelect(nodeFeatures, rows, 0),
                        Engine.TensorIndexSelect(labels, rows, 0),
                        Enumerable.Range(0, targets.Length).ToArray());
                }
            }
        }
        finally
        {
            _graphIsDirected = false;
            SetAdjacencyMatrix(adjacencyMatrix);
        }
    }

    /// <summary>
    /// Evaluates the model on test data and returns accuracy.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor.</param>
    /// <param name="adjacencyMatrix">Adjacency matrix.</param>
    /// <param name="labels">Ground truth labels.</param>
    /// <param name="testMask">Boolean mask for test nodes.</param>
    /// <returns>Classification accuracy on test nodes.</returns>
    public double Evaluate(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        bool[] testMask)
    {
        // Set to inference mode
        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        var predictions = Forward(nodeFeatures, adjacencyMatrix);
        int correct = 0;
        int total = 0;

        int numNodes = predictions.Shape[0];
        int numClasses = predictions.Shape[1];

        // Predicted class: the first strictly largest prediction. True class: the first positive label (0 if none).
        var predictedClasses = numNodes == 0 ? Array.Empty<int>()
            : Engine.TensorArgMax(Engine.TensorSlice(predictions, [0, 0], [numNodes, numClasses]), 1).ToVector().ToArray();
        var trueClasses = numNodes == 0 ? Array.Empty<int>()
            : Engine.TensorArgMax(
                Engine.TensorGreaterThan(Engine.TensorSlice(labels, [0, 0], [numNodes, numClasses]), NumOps.Zero), 1)
                .ToVector().ToArray();

        for (int i = 0; i < numNodes; i++)
        {
            if (!testMask[i]) continue;

            int predClass = predictedClasses[i];
            int trueClass = trueClasses[i];

            if (predClass == trueClass) correct++;
            total++;
        }

        return total > 0 ? (double)correct / total : 0.0;
    }

    /// <summary>
    /// Generates node embeddings using the trained network.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor.</param>
    /// <param name="adjacencyMatrix">Adjacency matrix.</param>
    /// <returns>Node embedding tensor from the second-to-last layer.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Node embeddings are useful for:
    ///
    /// - **Clustering**: Group similar nodes together
    /// - **Visualization**: Plot nodes in 2D/3D using t-SNE or UMAP
    /// - **Transfer learning**: Use embeddings as features for other tasks
    /// - **Similarity search**: Find similar nodes efficiently
    /// </para>
    /// </remarks>
    public Tensor<T> GetNodeEmbeddings(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        // Set to inference mode
        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        return RunOnGraph(adjacencyMatrix, () => RunLayers(nodeFeatures, Layers.Count - 1));
    }

    #region LoRA Fine-Tuning Support

    /// <summary>
    /// Gets whether LoRA fine-tuning is currently enabled.
    /// </summary>
    public bool IsLoRAEnabled { get; private set; }

    /// <summary>
    /// Gets the LoRA rank when LoRA is enabled.
    /// </summary>
    public int LoRARank { get; private set; }

    /// <summary>
    /// Enables LoRA fine-tuning for parameter-efficient training.
    /// </summary>
    public void EnableLoRAFineTuning(int rank = 8, double alpha = -1, bool freezeBaseLayers = true)
    {
        if (IsLoRAEnabled)
        {
            throw new InvalidOperationException("LoRA is already enabled. Call DisableLoRA() first to reconfigure.");
        }

        LoRARank = rank;
        var newLayers = new List<ILayer<T>>();

        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
            {
                var loraAdapter = new GraphConvolutionalLoRAAdapter<T>(
                    layer, GraphConvolutionalLoRAAdapter<T>.RankFor(graphLayer, rank), alpha, freezeBaseLayers);
                newLayers.Add(loraAdapter);
            }
            else
            {
                newLayers.Add(layer);
            }
        }

        Layers.Clear();
        Layers.AddRange(newLayers);
        IsLoRAEnabled = true;
    }

    /// <summary>
    /// Disables LoRA fine-tuning and restores original layers.
    /// </summary>
    public void DisableLoRA()
    {
        if (!IsLoRAEnabled) return;

        var newLayers = new List<ILayer<T>>();
        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLoRAAdapter<T> loraAdapter)
                newLayers.Add(loraAdapter.BaseLayer);
            else
                newLayers.Add(layer);
        }

        Layers.Clear();
        Layers.AddRange(newLayers);
        IsLoRAEnabled = false;
        LoRARank = 0;
    }

    /// <summary>
    /// Merges LoRA weights into the base layers and disables LoRA mode.
    /// </summary>
    public void MergeLoRAWeights()
    {
        if (!IsLoRAEnabled)
            throw new InvalidOperationException("LoRA is not enabled. Nothing to merge.");

        var newLayers = new List<ILayer<T>>();
        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLoRAAdapter<T> loraAdapter)
                newLayers.Add(loraAdapter.MergeToOriginalLayer());
            else
                newLayers.Add(layer);
        }

        Layers.Clear();
        Layers.AddRange(newLayers);
        IsLoRAEnabled = false;
        LoRARank = 0;
    }

    /// <summary>
    /// Gets the number of trainable LoRA parameters.
    /// </summary>
    public int GetLoRAParameterCount()
    {
        if (!IsLoRAEnabled) return 0;

        int count = 0;
        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLoRAAdapter<T> loraAdapter)
                count += (int)(loraAdapter.LoRALayer.ParameterCount);
        }
        return count;
    }

    #endregion

    #region Abstract Method Implementations

    /// <summary>
    /// Makes a prediction using the trained network.
    /// </summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        // Ensure 2D input [numNodes, features]
        if (input.Rank == 1)
            input = input.Reshape([1, input.Shape[0]]);

        var adjacencyMatrix = EnsureAdjacencyMatrix(input);

        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        GraphModelGraph<T>.Install(Layers, adjacencyMatrix);
        return RunLayers(input, Layers.Count);
    }

    /// <inheritdoc/>
    /// <remarks>A compiled prediction runs the same steps as an eager one: it installs the graph and then runs the layers.</remarks>
    protected override Tensor<T> PredictEager(Tensor<T> input) => PredictCore(input);

    [Scratch]
    private Tensor<T>? _automaticGraph;

    private static int NodeCount(Tensor<T> nodeFeatures)
        => nodeFeatures.Rank < 2 ? 1 : nodeFeatures.Shape[nodeFeatures.Rank - 2];

    // The caller's graph, or the one a clone or a loaded copy finds in its layers. Null when none was set.
    private Tensor<T>? ConfiguredGraph()
        => _cachedAdjacencyMatrix ??= GraphModelGraph<T>.HeldByLayers(Layers, _automaticGraph);

    // With no graph set, every node aggregates every node.
    private Tensor<T> AutomaticGraph(int numNodes)
    {
        if (_automaticGraph is null || _automaticGraph.Shape[0] != numNodes)
            _automaticGraph = GraphModelGraph<T>.FullyConnected(numNodes);
        return _automaticGraph;
    }

    private Tensor<T> EnsureAdjacencyMatrix(Tensor<T> input)
    {
        int numNodes = NodeCount(input);
        var configured = ConfiguredGraph();
        if (configured is null) return AutomaticGraph(numNodes);

        GraphModelGraph<T>.RequireNodeCount(configured, numNodes);
        return configured;
    }

    /// <summary>
    /// Sets the adjacency matrix for graph operations.
    /// </summary>
    /// <remarks>
    /// Predict and Train use this graph until another one is set. A clone and a saved and loaded copy keep it. Without
    /// one, every node aggregates every node. A graph that does not cover the input's nodes is an error.
    /// </remarks>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        _cachedAdjacencyMatrix = adjacencyMatrix;
        GraphModelGraph<T>.Install(Layers, adjacencyMatrix);
    }

    /// <inheritdoc/>
    /// <remarks>A single feature vector is read as a one-node graph.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (input.Rank == 1 ? input.Reshape([1, input.Shape[0]]) : input, target);

    /// <inheritdoc/>
    /// <remarks>The graph layers aggregate over the step's adjacency (Hamilton et al. 2017).</remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        var nodes = input.Rank == 1 ? input.Reshape([1, input.Shape[0]]) : input;
        GraphModelGraph<T>.Install(Layers, EnsureAdjacencyMatrix(nodes));
    }

    /// <summary>
    /// Gets the intermediate activations from each layer, ensuring adjacency is set for graph layers.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input.Rank == 1)
            input = input.Reshape([1, input.Shape[0]]);

        var adjacencyMatrix = EnsureAdjacencyMatrix(input);

        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
        }

        var activations = new Dictionary<string, Tensor<T>>();
        var current = input;
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    /// <summary>
    /// Gets metadata about this model.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["NetworkType"] = "GraphSAGENetwork",
                ["HiddenDim"] = HiddenDim,
                ["NumLayers"] = NumLayers,
                ["AggregatorType"] = AggregatorType.ToString(),
                ["ConcatenateNeighbors"] = _options.ConcatenateNeighbors,
                ["DropoutRate"] = DropoutRate,
                ["IsLoRAEnabled"] = IsLoRAEnabled,
                ["LoRARank"] = LoRARank
            }
        };
    }

    /// <summary>
    /// Serializes network-specific data to a binary writer.
    /// </summary>


    /// <summary>
    /// Deserializes network-specific data from a binary reader.
    /// </summary>


    #endregion
}
