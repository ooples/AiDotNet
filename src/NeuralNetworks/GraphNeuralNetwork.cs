using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.LoRA.Adapters;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The graph convolutional network of Kipf and Welling (2017), as in the authors' program (tkipf/gcn).
/// </summary>
/// <remarks>
/// <para>
/// Each layer drops part of its input, multiplies it by a weight matrix and averages over each node's neighbours with the
/// graph scaled as D^-1/2 (A + I) D^-1/2. The network does that scaling itself: set the plain connections with
/// <see cref="SetAdjacencyMatrix"/>. The outputs are scores before the softmax, one row per node.
/// </para>
/// <para>
/// A build from a graph data loader trains on the whole graph and scores the training nodes only: training sees the features
/// and connections of the held-out nodes but not their labels, as in the paper. Set
/// <c>GraphTrainingOptions.HideHeldOutNodes</c> to true to leave those nodes out.
/// </para>
/// <para>
/// Activation functions and a graph normalization of your own are part of the network, but a saved file holds only their
/// class names. After loading, Predict and Train throw until <see cref="SetCustomActivations"/> or
/// <see cref="CustomNormalization"/> supplies them again. A clone shares them.
/// </para>
/// <para><b>For Beginners:</b> A graph is a set of things (nodes) and the connections between them, such as papers and their
/// citations. This network labels nodes by looking at each node together with its neighbours. Two layers mean that a node
/// also sees its neighbours' neighbours.</para>
/// </remarks>
/// <example>
/// <code>
/// var options = new GraphNeuralNetworkOptions { NodeFeatureSize = 16, NumClasses = 3 };
/// var network = new GraphNeuralNetwork&lt;float&gt;(options);
/// var features = Tensor&lt;float&gt;.CreateRandom(new[] { 4, 16 });
/// var sources = new Tensor&lt;int&gt;(new[] { 0, 1, 2 }, new[] { 3 });
/// var targets = new Tensor&lt;int&gt;(new[] { 1, 2, 3 }, new[] { 3 });
/// network.SetEdges(sources, targets, numNodes: 4);
/// var scores = network.Predict(features);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Semi-Supervised Classification with Graph Convolutional Networks", "https://arxiv.org/abs/1609.02907", Year = 2017, Authors = "Thomas N. Kipf, Max Welling")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.01, EarlyStoppingPatience = 10,
                Source = "Kipf and Welling 2017, Sec. 5: all models trained for a maximum of 200 epochs "
                        + "using Adam with a learning rate of 0.01 and early stopping with a window size "
                        + "of 10.")]
public partial class GraphNeuralNetwork<T> : GraphModelLayoutBase<T>, IGraphInferenceModel<T>, IGraphTrainable<T>
{
    private readonly GraphNeuralNetworkOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // The constructor's arguments, which a clone shares.
    private IActivationFunction<T>? _hiddenActivation;
    private IActivationFunction<T>? _outputActivation;
    private IGraphNormalization<T>? _normalization;

    // Saved with the network, to name what is missing after loading.
    private string? _normalizationClass;

    // The graph set by the caller; null when none was set or a copied network has not looked at its layers yet.
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;

    [Scratch]
    private Tensor<T>? _automaticGraph;

    // The rows of the target that the current step scores; null for all.
    private int[]? _labelledRows;

    // Whether the rows of the current step's graph already list the nodes each node collects from.
    private bool _graphIsDirected;

    /// <summary>Creates the network with the sizes of the paper's Cora experiment.</summary>
    public GraphNeuralNetwork()
        : this((GraphNeuralNetworkOptions?)null)
    {
    }

    /// <summary>Creates the network from its options, which also give the numbers of features and classes.</summary>
    /// <param name="options">The settings; null for the authors' defaults.</param>
    public GraphNeuralNetwork(GraphNeuralNetworkOptions? options)
        : this(CreateDefaultArchitecture(options), options: options)
    {
    }

    /// <summary>Creates the network.</summary>
    /// <param name="architecture">The numbers of features and classes, and optionally layers that replace the default ones.</param>
    /// <param name="optimizer">The optimizer; null for the authors' Adam.</param>
    /// <param name="lossFunction">
    /// The loss; null for the default of the task, applied to scores while the output activation is Identity.
    /// </param>
    /// <param name="options">The settings; null for the authors' defaults.</param>
    /// <param name="hiddenActivation">
    /// A function to use instead of <see cref="GraphNeuralNetworkOptions.HiddenActivation"/>, which must then be left alone.
    /// </param>
    /// <param name="outputActivation">
    /// A function to use instead of <see cref="GraphNeuralNetworkOptions.OutputActivation"/>, which must then be left alone.
    /// </param>
    /// <param name="normalization">
    /// The object that <see cref="GraphNormalization.Custom"/> uses; see <see cref="CustomNormalization"/>.
    /// </param>
    /// <exception cref="ArgumentException">Thrown when settings are invalid or contradict each other.</exception>
    public GraphNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        GraphNeuralNetworkOptions? options = null,
        IActivationFunction<T>? hiddenActivation = null,
        IActivationFunction<T>? outputActivation = null,
        IGraphNormalization<T>? normalization = null)
        : this(options ?? new GraphNeuralNetworkOptions(), architecture, optimizer, lossFunction, hiddenActivation, outputActivation,
            normalization)
    {
    }

    // The options come first so that the signature differs from the public constructor's; the base needs MaxGradNorm.
    private GraphNeuralNetwork(
        GraphNeuralNetworkOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction,
        IActivationFunction<T>? hiddenActivation,
        IActivationFunction<T>? outputActivation,
        IGraphNormalization<T>? normalization)
        : base(architecture, lossFunction ?? DefaultLoss(architecture, options, outputActivation), options.MaxGradNorm)
    {
        options.RequireValid();
        RequireOneSource(hiddenActivation, options.HiddenActivation == ActivationFunction.ReLU, nameof(options.HiddenActivation));
        RequireOneSource(outputActivation, options.OutputActivation == ActivationFunction.Identity, nameof(options.OutputActivation));
        if (architecture.Layers is { Count: > 0 } && (hiddenActivation ?? outputActivation) is not null)
        {
            throw new ArgumentException(
                "The architecture brings its own layers, so an activation function given to the constructor would have no effect.",
                hiddenActivation is not null ? nameof(hiddenActivation) : nameof(outputActivation));
        }

        _options = options;
        Options = _options;
        _hiddenActivation = hiddenActivation;
        _outputActivation = outputActivation;
        RequireCustomNormalization(normalization);
        _normalization = normalization;
        _normalizationClass = normalization is null ? null : SuppliedParts.NameOf(normalization);

        // train.py: Adam without clipping. models.py adds weight_decay * l2_loss of layers[0]'s variables, half their
        // squared sum, so each gradient gains weight_decay times the variable.
        var adamOptions = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            EnableGradientClipping = false,
        };
        if (_options.L2Regularization > 0.0)
        {
            adamOptions.Regularization = new AiDotNet.Regularization.SelectedWeightsL2Regularization<T>(
                _options.L2Regularization, () => Layers, FirstGraphLayerWeights);
        }

        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, adamOptions));

        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> CreateDefaultArchitecture(GraphNeuralNetworkOptions? options)
    {
        var resolvedOptions = options ?? new GraphNeuralNetworkOptions();
        return new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputSize: resolvedOptions.NodeFeatureSize,
            outputSize: resolvedOptions.NumClasses);
    }

    private static ILossFunction<T> DefaultLoss(
        NeuralNetworkArchitecture<T> architecture, GraphNeuralNetworkOptions options, IActivationFunction<T>? outputActivation)
        => outputActivation is null or IdentityActivation<T>
            && options.OutputActivation is ActivationFunction.Identity or ActivationFunction.Linear
                ? NeuralNetworkHelper<T>.GetDefaultLossForGeneratedLogitsHead(architecture)
                : NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);

    private static void RequireOneSource(IActivationFunction<T>? argument, bool optionIsDefault, string option)
    {
        if (argument is not null && !optionIsDefault)
        {
            throw new ArgumentException(
                $"Give an activation function to the constructor or set {nameof(GraphNeuralNetworkOptions)}.{option}, not both.",
                nameof(argument));
        }
    }

    private void RequireCustomNormalization(IGraphNormalization<T>? normalization)
    {
        if (normalization is not null && _options.AdjacencyNormalization != GraphNormalization.Custom)
        {
            throw new ArgumentException(
                $"A normalization object is used only when {nameof(GraphNeuralNetworkOptions)}."
                + $"{nameof(GraphNeuralNetworkOptions.AdjacencyNormalization)} is {nameof(GraphNormalization.Custom)}.",
                nameof(normalization));
        }
    }

    private static IEnumerable<Tensor<T>> FirstGraphLayerWeights(IReadOnlyList<ILayer<T>> layers)
        => layers.Where(layer => layer is IGraphConvolutionLayer<T>).Take(1).SelectMany(AiDotNet.Regularization.SelectedWeightsL2Regularization<T>.WeightsOf);

    /// <summary>
    /// Gets or sets the object that scales the graph when
    /// <see cref="GraphNeuralNetworkOptions.AdjacencyNormalization"/> is <see cref="GraphNormalization.Custom"/>.
    /// </summary>
    /// <remarks>
    /// Predict and Train throw while the setting is Custom and no object is set, which is the case after loading a saved
    /// network.
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when the setting is not Custom.</exception>
    public IGraphNormalization<T>? CustomNormalization
    {
        get => _normalization;
        set
        {
            RequireCustomNormalization(value);
            _normalization = value;
            if (value is not null) _normalizationClass = SuppliedParts.NameOf(value);
        }
    }

    /// <summary>Supplies the user's activation functions again after loading a saved network, or replaces them.</summary>
    /// <param name="hiddenActivation">The function after every graph layer but the last; null keeps the current one.</param>
    /// <param name="outputActivation">The function after the last graph layer; null keeps the current one.</param>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the network was not built with a function of the user's own at that place.
    /// </exception>
    public void SetCustomActivations(IActivationFunction<T>? hiddenActivation, IActivationFunction<T>? outputActivation)
    {
        var hidden = SuppliedLayers(isOutput: false, hiddenActivation, nameof(hiddenActivation));
        var output = SuppliedLayers(isOutput: true, outputActivation, nameof(outputActivation));
        if (hiddenActivation is not null)
        {
            _hiddenActivation = hiddenActivation;
            foreach (var layer in hidden) layer.Use(hiddenActivation);
        }

        if (outputActivation is not null)
        {
            _outputActivation = outputActivation;
            foreach (var layer in output) layer.Use(outputActivation);
        }
    }

    private List<SuppliedActivationLayer<T>> SuppliedLayers(bool isOutput, IActivationFunction<T>? function, string argument)
    {
        var layers = Layers.OfType<SuppliedActivationLayer<T>>().Where(layer => layer.IsOutput == isOutput).ToList();
        if (function is not null && layers.Count == 0)
        {
            throw new InvalidOperationException(
                $"The network was not built with an activation function of your own here. Pass {argument} to the constructor.");
        }

        return layers;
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultGNNLayers(Architecture, _options, _hiddenActivation, _outputActivation));
        }
    }

    // Hands the user's objects to the layers, which a copied or loaded network has built anew, and names a missing one.
    private void UseSuppliedParts()
    {
        foreach (var layer in Layers)
        {
            if (layer is SuppliedActivationLayer<T> { HasFunction: false } activation)
            {
                var function = activation.IsOutput ? _outputActivation : _hiddenActivation;
                if (function is null || SuppliedParts.NameOf(function) != activation.ClassName)
                    throw new InvalidOperationException(SuppliedParts.MissingMessage("activation function", activation.ClassName));
                activation.Use(function);
            }

            var graphLayer = layer is GraphConvolutionalLoRAAdapter<T> adapter ? adapter.BaseLayer : layer;
            if (graphLayer is not GraphConvolutionalLayer<T> { Normalization: GraphNormalization.Custom } convolution) continue;
            if (_normalization is null || SuppliedParts.NameOf(_normalization) != _normalizationClass)
            {
                throw new InvalidOperationException(_normalizationClass is null
                    ? $"The graph normalization is {nameof(GraphNormalization.Custom)}, but {nameof(CustomNormalization)} is not set."
                    : SuppliedParts.MissingMessage("graph normalization", _normalizationClass));
            }

            convolution.UseNormalization(_normalization);
        }
    }

    /// <summary>
    /// Sets the graph that Predict and Train use, or removes it.
    /// </summary>
    /// <param name="adjacencyMatrix">
    /// The connection weights, [nodes, nodes], or [batch, nodes, nodes] with one graph per batch item: entry [i, j] is the edge
    /// from node i to node j. Give the plain connections; self-loops and scaling are added by the network. Null removes the
    /// graph.
    /// </param>
    /// <remarks>
    /// A clone and a saved and loaded copy keep the graph. Without one, no node has neighbours. A graph that does not cover the
    /// input's nodes is an error.
    /// </remarks>
    public void SetAdjacencyMatrix(Tensor<T>? adjacencyMatrix)
    {
        if (adjacencyMatrix is null)
        {
            var current = ConfiguredGraph();
            _cachedAdjacencyMatrix = null;
            GraphModelGraph<T>.Install(Layers, AutomaticGraph(current?.Shape[current.Rank - 1] ?? 1));
            return;
        }

        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        _cachedAdjacencyMatrix = adjacencyMatrix;
        GraphModelGraph<T>.Install(Layers, adjacencyMatrix);
    }

    /// <summary>Sets the graph from a list of edges with weight 1.</summary>
    /// <param name="sourceIndices">The node each edge starts from.</param>
    /// <param name="targetIndices">The node each edge points to, in the same order.</param>
    /// <param name="numNodes">The number of nodes; nodes without edges count too.</param>
    /// <remarks>
    /// Listing an edge twice makes no difference. The graph is stored as a [nodes, nodes] matrix, so its memory grows with the
    /// square of the number of nodes.
    /// </remarks>
    public void SetEdges(Tensor<int> sourceIndices, Tensor<int> targetIndices, int numNodes)
    {
        if (sourceIndices is null) throw new ArgumentNullException(nameof(sourceIndices));
        if (targetIndices is null) throw new ArgumentNullException(nameof(targetIndices));
        if (numNodes <= 0) throw new ArgumentOutOfRangeException(nameof(numNodes));
        if (sourceIndices.Length != targetIndices.Length)
        {
            throw new ArgumentException(
                $"There are {sourceIndices.Length} source nodes but {targetIndices.Length} target nodes.", nameof(targetIndices));
        }

        var sources = sourceIndices.ToVector().ToArray();
        var targets = targetIndices.ToVector().ToArray();
        if (sources.Concat(targets).Any(node => node < 0 || node >= numNodes))
            throw new ArgumentException($"Every node index must be from 0 to {numNodes - 1}.", nameof(sourceIndices));

        var weights = new T[checked(numNodes * numNodes)];
        T none = NumOps.Zero, connected = NumOps.One;
        for (int i = 0; i < weights.Length; i++) weights[i] = none;
        for (int i = 0; i < sources.Length; i++) weights[(sources[i] * numNodes) + targets[i]] = connected;
        SetAdjacencyMatrix(new Tensor<T>([numNodes, numNodes], new Vector<T>(weights)));
    }

    /// <summary>Predicts on another graph, without changing the one that Predict and Train use.</summary>
    /// <param name="nodeFeatures">The node features, [nodes, features] or [batch, nodes, features].</param>
    /// <param name="adjacencyMatrix">The connections, as for <see cref="SetAdjacencyMatrix"/>.</param>
    /// <returns>One row of outputs per node.</returns>
    public Tensor<T> PredictGraph(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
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

    // train.py trains on the whole graph and masks the labels.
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

    void IGraphTrainable<T>.UseGraph(Tensor<T>? graph) => SetAdjacencyMatrix(graph);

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
        UseSuppliedParts();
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
        UseSuppliedParts();
        foreach (var layer in Layers) layer.SetTrainingMode(false);
        GraphModelGraph<T>.Install(Layers, GraphFor(nodes));
        return RunLayers(nodes);
    }

    /// <inheritdoc/>
    /// <remarks>A compiled prediction runs the same steps as an eager one: it installs the graph and hands over the objects of the user.</remarks>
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
            return first is GraphConvolutionalLayer<T> { AddsSelfLoops: true };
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
        UseSuppliedParts();
        GraphModelGraph<T>.Install(Layers, GraphFor(AsNodes(input)));
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (input.Rank == 1) input = Engine.Reshape(input, [1, input.Shape[0]]);
        UseSuppliedParts();
        GraphModelGraph<T>.Install(Layers, GraphFor(input));
        return base.ForwardForTraining(input);
    }

    /// <summary>Gets every layer's output for the graph that Predict uses.</summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var current = AsNodes(input);
        UseSuppliedParts();
        GraphModelGraph<T>.Install(Layers, GraphFor(current));
        var activations = new Dictionary<string, Tensor<T>>();
        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "LayerCount", Layers.Count },
                { "GraphLayerCount", Layers.Count(l => l is IGraphConvolutionLayer<T>) },
                { "StandardLayerCount", Layers.Count(l => !(l is IGraphConvolutionLayer<T>)) },
                { "ParameterCount", GetParameterCount() },
                { "HiddenActivation", _hiddenActivation?.GetType().Name ?? _options.HiddenActivation.ToString() },
                { "OutputActivation", _outputActivation?.GetType().Name ?? _options.OutputActivation.ToString() },
                { "AdjacencyNormalization", _options.AdjacencyNormalization.ToString() },
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
