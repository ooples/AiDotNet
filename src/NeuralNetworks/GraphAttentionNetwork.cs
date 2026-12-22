using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.LoRA.Adapters;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The graph attention network of Velickovic et al. (2018), as in the authors' program (PetarV-/GAT).
/// </summary>
/// <remarks>
/// <para>
/// Each head of a layer projects the node features and computes from the two ends of every edge how much a node takes from
/// each neighbour. Hidden layers join their heads and apply ELU; the last layer averages its heads. The outputs are scores
/// before the softmax, one row per node.
/// </para>
/// <para>
/// A build from a graph data loader trains on the whole graph and scores the training nodes only, as in the paper: training
/// sees the features and connections of the held-out nodes but not their labels. Set
/// <c>GraphTrainingOptions.HideHeldOutNodes</c> to true to leave those nodes out.
/// </para>
/// <para><b>For Beginners:</b> A graph is a set of things (nodes) and the connections between them, such as people and their
/// friendships. This network labels nodes by looking at their neighbours, and learns which neighbours matter most.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 16, outputSize: 3);
/// var network = new GraphAttentionNetwork&lt;float&gt;(architecture);
/// var features = Tensor&lt;float&gt;.CreateRandom(new[] { 4, 16 });
/// var graph = new Tensor&lt;float&gt;(new[] { 4, 4 });
/// graph[0, 1] = 1f;
/// graph[1, 2] = 1f;
/// network.SetAdjacencyMatrix(graph);
/// var scores = network.Predict(features);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Graph Attention Networks", "https://arxiv.org/abs/1710.10903", Year = 2018, Authors = "Petar Velickovic, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, Yoshua Bengio")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.005, WeightDecay = 0.0005,
                Provenance = RecipeProvenance.PerDataset,
                Source = "PetarV-/GAT execute_cora.py: lr = 0.005, l2_coef = 0.0005. The paper uses 0.01 and 0.001 on Pubmed.")]
public partial class GraphAttentionNetwork<T> : GraphModelLayoutBase<T>, IGraphInferenceModel<T>, IGraphTrainable<T>
{
    private readonly GraphAttentionNetworkOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>Gets the number of attention heads of every layer but the last.</summary>
    public int NumHeads { get; }

    /// <summary>Gets the dropout on the attention coefficients.</summary>
    public double DropoutRate { get; }

    /// <summary>Gets the width of each hidden layer after its heads are joined.</summary>
    public int HiddenDim { get; }

    /// <summary>Gets the number of attention layers.</summary>
    public int NumLayers { get; }

    // The graph set by the caller; null when none was set or a copied network has not looked at its layers yet.
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;

    [Scratch]
    private Tensor<T>? _automaticGraph;

    // The features of the last prediction, for GetAttentionWeights.
    [Scratch]
    private Tensor<T>? _lastPredicted;

    // The rows of the target that the current step scores; null for all.
    private int[]? _labelledRows;

    // Whether the rows of the current step's graph already list the nodes each node collects from.
    private bool _graphIsDirected;

    /// <summary>Creates a network for 128 features and 7 classes.</summary>
    public GraphAttentionNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 128,
            outputSize: 7))
    {
    }

    /// <summary>Creates the network.</summary>
    /// <param name="architecture">The numbers of features and classes, and optionally layers that replace the default ones.</param>
    /// <param name="optimizer">The optimizer; null for the authors' Adam.</param>
    /// <param name="lossFunction">The loss; null for the default of the task, applied to scores.</param>
    /// <param name="learningRateScheduler">A schedule for the default optimizer; null keeps the learning rate constant.</param>
    /// <param name="options">The settings; null for the authors' defaults.</param>
    public GraphAttentionNetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ILearningRateScheduler? learningRateScheduler = null,
        GraphAttentionNetworkOptions? options = null)
        : this(options ?? new GraphAttentionNetworkOptions(), architecture, optimizer, lossFunction, learningRateScheduler)
    {
    }

    // The options come first so that the signature differs from the public constructor's; the base needs MaxGradNorm.
    private GraphAttentionNetwork(
        GraphAttentionNetworkOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        ILearningRateScheduler? learningRateScheduler)
        : base(architecture,
               lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLogitsLossFunction(architecture.TaskType),
               options.MaxGradNorm)
    {
        options.Validate();
        if (optimizer is not null && learningRateScheduler is not null)
        {
            throw new ArgumentException(
                "The schedule belongs to the default optimizer. Give your own optimizer its schedule in its options.",
                nameof(learningRateScheduler));
        }

        _options = options;
        Options = _options;
        NumHeads = _options.NumHeads;
        DropoutRate = _options.DropoutRate;
        HiddenDim = _options.HiddenSize;
        NumLayers = _options.NumLayers;

        // base_gattn.py: Adam without clipping. Its list of names to leave out of the L2 penalty matches none of the
        // variables, so the penalty covers the biases too.
        var adamOptions = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            EnableGradientClipping = false,
            LearningRateScheduler = learningRateScheduler,
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        };
        if (_options.WeightDecay > 0.0)
        {
            adamOptions.Regularization = new AiDotNet.Regularization.SelectedWeightsL2Regularization<T>(
                _options.WeightDecay, () => Layers, layers => layers.SelectMany(AiDotNet.Regularization.SelectedWeightsL2Regularization<T>.WeightsOf));
        }

        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, adamOptions));

        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraphAttentionLayers(Architecture, _options));
        }
    }

    /// <summary>
    /// Sets the graph that Predict and Train use.
    /// </summary>
    /// <param name="adjacencyMatrix">
    /// The connection weights, [nodes, nodes], or [batch, nodes, nodes] with one graph per batch item: entry [i, j] is the edge
    /// from node i to node j. Any value but 0 is a connection; attention does not read its size. The network adds
    /// the self-loops.
    /// </param>
    /// <remarks>
    /// A clone and a saved and loaded copy keep the graph. Without one, no node has neighbours. A graph that does not cover the
    /// input's nodes is an error.
    /// </remarks>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        _cachedAdjacencyMatrix = adjacencyMatrix;
        GraphModelGraph<T>.Install(Layers, adjacencyMatrix);
    }

    /// <summary>Predicts on another graph, without changing the one that Predict and Train use.</summary>
    /// <param name="nodeFeatures">The node features, [nodes, features] or [batch, nodes, features].</param>
    /// <param name="adjacencyMatrix">The connections, as for <see cref="SetAdjacencyMatrix"/>.</param>
    /// <returns>One row of outputs per node.</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        GraphModelGraph<T>.RequireNodeCount(adjacencyMatrix, NodeCount(nodeFeatures));

        var configured = ConfiguredGraph();
        _cachedAdjacencyMatrix = adjacencyMatrix;
        try
        {
            return Predict(nodeFeatures);
        }
        finally
        {
            _cachedAdjacencyMatrix = configured;
            GraphModelGraph<T>.Install(Layers, configured ?? AutomaticGraph(NodeCount(nodeFeatures)));
        }
    }

    /// <summary>Trains on the whole graph at once, one optimizer step per epoch.</summary>
    /// <param name="nodeFeatures">Node features of shape [nodes, features].</param>
    /// <param name="adjacencyMatrix">The connections, as for <see cref="SetAdjacencyMatrix"/>. They stay set afterwards.</param>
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
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        SetAdjacencyMatrix(adjacencyMatrix);
        for (int epoch = 0; epoch < epochs; epoch++)
            TrainRows(nodeFeatures, labels, rows);
    }

    Tensor<T> IGraphInferenceModel<T>.ForwardOnGraph(Tensor<T> nodeFeatures)
        => Predict(nodeFeatures ?? throw new ArgumentNullException(nameof(nodeFeatures)));

    bool IGraphTrainable<T>.PredictsWholeGraphs => false;

    Tensor<T>? IGraphTrainable<T>.ConfiguredTrainingGraph => ConfiguredGraph();

    int IGraphTrainable<T>.GraphLayerCount => Layers.Count(layer => layer is IGraphConvolutionLayer<T>);

    int[]? IGraphTrainable<T>.DefaultNeighborSampleSizes => null;

    // execute_cora.py trains on the whole graph and masks the labels.
    bool IGraphTrainable<T>.HidesHeldOutNodes => false;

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
        var nodes = AsNodes(input);
        return
        [
            GraphModelGraph<T>.Objective(
                Layers,
                () => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                nodes, GraphFor(nodes), target, _labelledRows, RunLayers, loss, _graphIsDirected),
        ];
    }

    private Tensor<T> RunLayers(Tensor<T> nodeFeatures)
    {
        var output = nodeFeatures;
        foreach (var layer in Layers) output = layer.Forward(output);
        return output;
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        var nodes = AsNodes(input);
        foreach (var layer in Layers) layer.SetTrainingMode(false);
        GraphModelGraph<T>.Install(Layers, GraphFor(nodes));
        _lastPredicted = nodes;
        return RunLayers(nodes);
    }

    /// <inheritdoc/>
    /// <remarks>A compiled prediction runs the same steps as an eager one: it installs the graph and then runs the layers.</remarks>
    protected override Tensor<T> PredictEager(Tensor<T> input) => PredictCore(input);

    // A single feature vector is a graph of one node.
    private static Tensor<T> AsNodes(Tensor<T> input) => input.Rank == 1 ? input.Reshape([1, input.Shape[0]]) : input;

    private static int NodeCount(Tensor<T> nodeFeatures)
        => nodeFeatures.Rank < 2 ? 1 : nodeFeatures.Shape[nodeFeatures.Rank - 2];

    // The caller's graph, or the one a clone or a loaded copy finds in its layers. Null when none was set.
    private Tensor<T>? ConfiguredGraph()
        => _cachedAdjacencyMatrix ??= GraphModelGraph<T>.HeldByLayers(
            Layers, _automaticGraph, graph => GraphModelGraph<T>.IsUnconnected(graph, SelfLoopsAreAdded));

    // Without a graph, every node sees itself only: no edges when the layers add self-loops, and the identity otherwise.
    private Tensor<T> AutomaticGraph(int numNodes)
    {
        if (_automaticGraph is null || _automaticGraph.Shape[0] != numNodes)
            _automaticGraph = GraphModelGraph<T>.Unconnected(numNodes, SelfLoopsAreAdded);
        return _automaticGraph;
    }

    private bool SelfLoopsAreAdded
    {
        get
        {
            var first = Layers.FirstOrDefault(layer => layer is IGraphConvolutionLayer<T>);
            if (first is GraphConvolutionalLoRAAdapter<T> adapter) first = adapter.BaseLayer;
            return first is GraphAttentionLayer<T> { AddsSelfLoops: true };
        }
    }

    private Tensor<T> GraphFor(Tensor<T> nodes)
    {
        int numNodes = NodeCount(nodes);
        if (ConfiguredGraph() is not { } configured) return AutomaticGraph(numNodes);

        GraphModelGraph<T>.RequireNodeCount(configured, numNodes);
        return configured;
    }

    /// <inheritdoc/>
    /// <remarks>A single feature vector is read as a one-node graph.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (AsNodes(input), target);

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        GraphModelGraph<T>.Install(Layers, GraphFor(AsNodes(input)));
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input.Rank == 1) input = Engine.Reshape(input, [1, input.Shape[0]]);
        GraphModelGraph<T>.Install(Layers, GraphFor(input));
        return base.ForwardForTraining(input);
    }

    /// <summary>Gets every layer's output for the graph that Predict uses.</summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var current = AsNodes(input);
        GraphModelGraph<T>.Install(Layers, GraphFor(current));
        var activations = new Dictionary<string, Tensor<T>>();
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    /// <summary>
    /// Gets how much each node took from each other node in the last prediction, one tensor per attention layer.
    /// </summary>
    /// <returns>
    /// [heads, nodes, nodes] per layer, or [batch, heads, nodes, nodes] for a batch. Row i holds node i's weights, which add up
    /// to 1 when the node has a neighbour or a self-loop.
    /// </returns>
    /// <remarks>
    /// The weights are computed by this call, for the features of the last prediction, the current graph and the current
    /// parameters.
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown before the first prediction.</exception>
    public List<Tensor<T>> GetAttentionWeights()
    {
        var current = _lastPredicted
            ?? throw new InvalidOperationException("Call Predict first: the attention weights belong to a prediction.");
        foreach (var layer in Layers) layer.SetTrainingMode(false);
        GraphModelGraph<T>.Install(Layers, GraphFor(current));
        var weights = new List<Tensor<T>>();
        foreach (var layer in Layers)
        {
            var attention = layer is GraphConvolutionalLoRAAdapter<T> adapter ? adapter.BaseLayer : layer;
            if (attention is GraphAttentionLayer<T> graphLayer)
            {
                weights.Add(layer is GraphConvolutionalLoRAAdapter<T> adapted
                    ? adapted.AttentionCoefficients(current)
                    : graphLayer.AttentionCoefficients(current));
            }

            current = layer.Forward(current);
        }

        return weights;
    }

    /// <summary>Gets the share of the chosen nodes whose highest score is on the labelled class.</summary>
    /// <param name="nodeFeatures">Node features of shape [nodes, features].</param>
    /// <param name="adjacencyMatrix">The connections, as for <see cref="SetAdjacencyMatrix"/>. They do not stay set.</param>
    /// <param name="labels">One-hot labels of shape [nodes, outputs].</param>
    /// <param name="testMask">Which nodes count.</param>
    public double Evaluate(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        bool[] testMask)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (testMask is null) throw new ArgumentNullException(nameof(testMask));
        return GraphModelGraph<T>.Accuracy(Forward(nodeFeatures, adjacencyMatrix), labels, testMask);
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
    /// Enables LoRA (Low-Rank Adaptation) fine-tuning for parameter-efficient training.
    /// </summary>
    /// <param name="rank">The rank of the LoRA decomposition (default: 8).</param>
    /// <param name="alpha">The LoRA scaling factor (default: same as rank).</param>
    /// <param name="freezeBaseLayers">Whether to freeze base layer parameters (default: true).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> LoRA allows you to fine-tune the GAT network with far fewer
    /// trainable parameters:
    ///
    /// ```csharp
    /// // Create and pre-train a GAT network
    /// var gat = new GraphAttentionNetwork&lt;double&gt;(architecture);
    /// gat.TrainOnGraph(features, adjacency, labels, epochs: 200);
    ///
    /// // Enable LoRA for efficient fine-tuning on new task
    /// gat.EnableLoRAFineTuning(rank: 8, alpha: 16);
    ///
    /// // Now only the small adapters are trainable
    ///
    /// // Fine-tune on new data
    /// gat.TrainOnGraph(newFeatures, newAdjacency, newLabels, epochs: 50);
    ///
    /// // Optionally merge LoRA weights for deployment
    /// gat.MergeLoRAWeights();
    /// ```
    /// </para>
    /// </remarks>
    public void EnableLoRAFineTuning(int rank = 8, double alpha = -1, bool freezeBaseLayers = true)
    {
        if (IsLoRAEnabled)
        {
            throw new InvalidOperationException(
                "LoRA is already enabled. Call DisableLoRA() first to reconfigure.");
        }

        LoRARank = rank;
        var newLayers = new List<ILayer<T>>();

        for (int i = 0; i < Layers.Count; i++)
        {
            var layer = Layers[i];

            // Wrap graph layers with LoRA adapters
            if (layer is IGraphConvolutionLayer<T> graphLayer)
            {
                var loraAdapter = new GraphConvolutionalLoRAAdapter<T>(
                    layer, GraphConvolutionalLoRAAdapter<T>.RankFor(graphLayer, rank), alpha, freezeBaseLayers);
                newLayers.Add(loraAdapter);
            }
            else
            {
                // Keep non-graph layers as-is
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
    /// <remarks>
    /// <para>
    /// This removes the LoRA adapters and restores the original base layers.
    /// Any LoRA adaptations that were not merged will be lost.
    /// </para>
    /// </remarks>
    public void DisableLoRA()
    {
        if (!IsLoRAEnabled)
        {
            return;
        }

        var newLayers = new List<ILayer<T>>();

        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLoRAAdapter<T> loraAdapter)
            {
                newLayers.Add(loraAdapter.BaseLayer);
            }
            else
            {
                newLayers.Add(layer);
            }
        }

        Layers.Clear();
        Layers.AddRange(newLayers);
        IsLoRAEnabled = false;
        LoRARank = 0;
    }

    /// <summary>
    /// Merges LoRA weights into the base layers and disables LoRA mode.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> After fine-tuning with LoRA, you can "bake in" the learned
    /// adaptations to create a standard network for deployment:
    ///
    /// - Before merge: Forward pass requires computing both base and LoRA outputs
    /// - After merge: Single forward pass through merged layers (faster)
    ///
    /// This is useful when deploying the fine-tuned model to production where you want
    /// maximum inference speed and don't need to track LoRA parameters separately.
    /// </para>
    /// </remarks>
    public void MergeLoRAWeights()
    {
        if (!IsLoRAEnabled)
        {
            throw new InvalidOperationException(
                "LoRA is not enabled. Nothing to merge.");
        }

        var newLayers = new List<ILayer<T>>();

        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLoRAAdapter<T> loraAdapter)
            {
                var mergedLayer = loraAdapter.MergeToOriginalLayer();
                newLayers.Add(mergedLayer);
            }
            else
            {
                newLayers.Add(layer);
            }
        }

        Layers.Clear();
        Layers.AddRange(newLayers);
        IsLoRAEnabled = false;
        LoRARank = 0;
    }

    /// <summary>
    /// Gets the number of trainable LoRA parameters when LoRA is enabled.
    /// </summary>
    /// <returns>The count of LoRA parameters, or 0 if LoRA is not enabled.</returns>
    public int GetLoRAParameterCount()
    {
        if (!IsLoRAEnabled)
        {
            return 0;
        }

        int count = 0;
        foreach (var layer in Layers)
        {
            if (layer is GraphConvolutionalLoRAAdapter<T> loraAdapter)
            {
                count += (int)(loraAdapter.LoRALayer.ParameterCount);
            }
        }
        return count;
    }

    /// <summary>
    /// Gets the percentage of parameters that are trainable when using LoRA.
    /// </summary>
    /// <returns>The percentage of trainable parameters (0-100).</returns>
    public double GetLoRATrainablePercentage()
    {
        if (!IsLoRAEnabled)
        {
            return 100.0;
        }

        int loraParams = GetLoRAParameterCount();
        int totalParams = (int)GetParameterCount();

        return totalParams > 0 ? (100.0 * loraParams / totalParams) : 0.0;
    }

    #endregion

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["NetworkType"] = "GraphAttentionNetwork",
                ["NumHeads"] = NumHeads,
                ["NumOutputHeads"] = _options.NumOutputHeads,
                ["HiddenDim"] = HiddenDim,
                ["NumLayers"] = NumLayers,
                ["DropoutRate"] = DropoutRate,
                ["IsLoRAEnabled"] = IsLoRAEnabled,
                ["LoRARank"] = LoRARank,
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
