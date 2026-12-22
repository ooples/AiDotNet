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

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Represents a Graph Isomorphism Network (GIN) for powerful graph representation learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Graph Isomorphism Networks (GIN), introduced by Xu et al. (2019), are provably as powerful as
/// the Weisfeiler-Lehman (WL) graph isomorphism test for distinguishing graph structures. GIN uses
/// sum aggregation with a learnable epsilon parameter and applies a multi-layer perceptron (MLP)
/// for powerful feature transformation.
/// </para>
/// <para>
/// By default the network predicts one row per graph, as the authors' program does. Set
/// <see cref="GraphIsomorphismNetworkOptions.GraphPooling"/> to null to predict one row per node. The outputs are scores
/// before the softmax. A build from a graph data loader holds out whole graphs, so no part of them is seen in training; when
/// it predicts the nodes of one graph, training sees the features and connections of the held-out nodes but not their
/// labels, unless <c>GraphTrainingOptions.HideHeldOutNodes</c> is true.
/// </para>
/// <para>
/// A node without neighbours gets zero when neighbours are reduced to their maximum with a trained epsilon. The authors'
/// program takes the smallest value of the batch there, which depends on the other graphs in the batch.
/// </para>
/// <para><b>For Beginners:</b> GIN is optimal for structural graph understanding.
///
/// **How it works:**
/// - Sum neighbor features (preserves multiset information)
/// - Combine with self features using learnable weighting (1 + epsilon)
/// - Transform through a 2-layer MLP
/// - Result: maximally expressive graph representation
///
/// **Example - Chemical Structure Analysis:**
/// - Distinguishing molecules with subtle structural differences
/// - GIN can tell apart molecules that simpler GNNs confuse
/// - Critical for drug discovery where small differences matter
///
/// **Key Features:**
/// - **Provably powerful**: As expressive as WL test
/// - **Learnable epsilon**: Optimizes self vs neighbor weighting
/// - **Two-layer MLP**: Provides non-linear transformation capacity
/// - **Sum aggregation**: Preserves structural information
///
/// **Why GIN is powerful:**
/// - Mean/max pooling loses information (e.g., can't distinguish {1,1,1} from {1})
/// - Sum aggregation preserves multiset: {1,1,1} != {1}
/// - MLP can approximate complex functions
/// - Learnable epsilon finds optimal self-weighting
///
/// **Architecture:**
/// 1. Multiple GIN layers with sum aggregation
/// 2. Each layer has learnable epsilon and 2-layer MLP
/// 3. Optional graph-level readout for classification
///
/// **When to use GIN:**
/// - When structural differentiation is critical
/// - Molecular property prediction
/// - Chemical compound classification
/// - Any task where graph structure similarity matters
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Two small graphs with four features per node, and one of two classes for each graph.
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 4, outputSize: 2);
/// var network = new GraphIsomorphismNetwork&lt;float&gt;(architecture);
/// var graphs = new List&lt;Tensor&lt;float&gt;&gt; { Tensor&lt;float&gt;.CreateRandom(5, 4), Tensor&lt;float&gt;.CreateRandom(7, 4) };
/// var connections = new List&lt;Tensor&lt;float&gt;&gt; { new([5, 5]), new([7, 7]) };
/// connections[0][0, 1] = connections[0][1, 0] = 1f;
/// connections[1][2, 3] = connections[1][3, 2] = 1f;
/// var labels = new Tensor&lt;float&gt;([2, 2]);
/// labels[0, 0] = 1f;
/// labels[1, 1] = 1f;
/// network.TrainOnGraphs(graphs, connections, labels, epochs: 10);
/// var scores = network.Forward(graphs[0], connections[0]);
/// </code>
/// </example>
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("How Powerful are Graph Neural Networks?", "https://arxiv.org/abs/1810.00826", Year = 2019, Authors = "Keyulu Xu, Weihua Hu, Jure Leskovec, Stefanie Jegelka")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.01, DecayRate = 0.5, StepSize = 50, Epochs = 350,
                Schedule = LearningRateSchedulerType.Step,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Xu et al. 2019, Sec. 6: the Adam optimizer with an initial learning rate of "
                        + "0.01, decayed by 0.5 every 50 epochs; the authors' main.py trains 350 epochs. No reference batch size is declared "
                        + "because the paper tunes the batch over {32, 128} per dataset rather than "
                        + "fixing one.")]
public partial class GraphIsomorphismNetwork<T> : GraphModelLayoutBase<T>, IGraphInferenceModel<T>, IGraphTrainable<T>
{
    private readonly GraphIsomorphismNetworkOptions _options;

    /// <summary>
    /// The optimization algorithm used to update the network's parameters during training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// Gets whether epsilon is learnable in GIN layers.
    /// </summary>
    public bool LearnEpsilon { get; }

    /// <summary>
    /// Gets the initial epsilon value for GIN layers.
    /// </summary>
    public double InitialEpsilon { get; }

    /// <summary>
    /// Gets the hidden width inside each layer's small network that is in use.
    /// </summary>
    public int MlpHiddenDim { get; }

    /// <summary>
    /// Gets the number of layers including the input, so one more than there are GIN layers.
    /// </summary>
    public int NumLayers { get; }

    /// <summary>
    /// Cached adjacency matrix for forward/backward passes.
    /// </summary>
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public GraphIsomorphismNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 128,
            outputSize: 7))
    {
    }

    /// <summary>
    /// Initializes a new instance with the given architecture.
    /// </summary>
    /// <param name="architecture">
    /// The number of node features and outputs, and the task, which selects the default loss. Layers it brings are run one
    /// after the other instead of the layers the options describe, and their last output is pooled.
    /// </param>
    /// <param name="optimizer">The optimizer; null for Adam with the settings of <paramref name="options"/>.</param>
    /// <param name="lossFunction">The loss; null for the one of the architecture's task, on scores before the softmax.</param>
    /// <param name="learningRateScheduler">
    /// The schedule of the default optimizer, stepped once per epoch; null to follow the options.
    /// </param>
    /// <param name="options">The settings; null for the authors' defaults.</param>
    public GraphIsomorphismNetwork(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ILearningRateScheduler? learningRateScheduler = null,
        GraphIsomorphismNetworkOptions? options = null)
        : this(options ?? new GraphIsomorphismNetworkOptions(), architecture, optimizer, lossFunction, learningRateScheduler)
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
    private GraphIsomorphismNetwork(
        GraphIsomorphismNetworkOptions options,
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
        LearnEpsilon = _options.LearnEpsilon;
        InitialEpsilon = _options.InitialEpsilon;
        MlpHiddenDim = _options.MlpWidth;
        NumLayers = _options.NumLayers;

        // main.py: Adam with StepLR(step_size=50, gamma=0.5), stepped once per epoch, and no clipping.
        var adamOpts = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            LearningRateScheduler = learningRateScheduler ?? new StepLRScheduler(
                _options.LearningRate, _options.LearningRateDecaySteps, _options.LearningRateDecayFactor),
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
            EnableGradientClipping = false,
            BatchSize = _options.BatchSize,
        };
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, adamOpts));

        InitializeLayers();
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraphIsomorphismLayers(Architecture, _options));
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The default layers are sized when they are created. They are not a chain, because every score layer reads the output of
    /// another graph layer, so sizing them one after the other would give the score layers wrong widths.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (HasCustomLayers) base.ResolveLazyLayerShapes();
    }

    /// <summary>
    /// Predicts one graph without changing the graph that <c>Predict</c> and training use.
    /// </summary>
    /// <param name="nodeFeatures">The node features, [nodes, features].</param>
    /// <param name="adjacencyMatrix">The graph, [nodes, nodes].</param>
    /// <returns>[1, outputs] for the whole graph, or [nodes, outputs] when no graph pooling is set.</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        return RunOnGraph(adjacencyMatrix, () => RunInput(nodeFeatures));
    }

    Tensor<T> IGraphInferenceModel<T>.ForwardOnGraph(Tensor<T> nodeFeatures)
        => Predict(nodeFeatures ?? throw new ArgumentNullException(nameof(nodeFeatures)));

    // True when the architecture brings its own layers. They run one after the other, and their last output is pooled.
    // A loaded copy has them in its architecture too.
    private bool HasCustomLayers => Architecture.Layers is { Count: > 0 };

    private int HiddenLayers => NumLayers - 1;

    // A GIN layer, batch normalization if any, and ReLU.
    private int LayersPerBlock => _options.UseBatchNormalization ? 3 : 2;

    // Between layers the nodes of all graphs are rows of one matrix, which is what batch normalization needs. Equal-sized
    // graphs given as [graphs, nodes, features] go to a graph layer in that shape, so it reads the caller's own graph.
    private Tensor<T> Apply(int index, Tensor<T> input, int? equalGraphs, Action<int, Tensor<T>>? observe)
    {
        var layer = Layers[index];
        Tensor<T> output;
        if (equalGraphs is int graphs && layer is IGraphConvolutionLayer<T>)
        {
            int rows = input.Shape[0];
            output = layer.Forward(Engine.Reshape(input, [graphs, rows / graphs, input.Shape[1]]));
            output = Engine.Reshape(output, [rows, output.Shape[2]]);
        }
        else
        {
            output = layer.Forward(input);
        }

        observe?.Invoke(index, output);
        return output;
    }

    /// <summary>The input and the output of every hidden layer, as the authors' hidden_rep.</summary>
    private IEnumerable<Tensor<T>> Representations(Tensor<T> nodes, int? equalGraphs, Action<int, Tensor<T>>? observe)
    {
        var current = nodes;
        yield return current;
        if (HasCustomLayers)
        {
            for (int layer = 0; layer < Layers.Count; layer++)
            {
                current = Apply(layer, current, equalGraphs, observe);
                yield return current;
            }

            yield break;
        }

        for (int layer = 0; layer < HiddenLayers * LayersPerBlock; layer++)
        {
            current = Apply(layer, current, equalGraphs, observe);
            if ((layer + 1) % LayersPerBlock == 0) yield return current;
        }
    }

    /// <summary>Runs the network on [nodes, features].</summary>
    /// <param name="nodes">The features of all nodes of the step.</param>
    /// <param name="membership">[graphs, nodes], which node counts how much for which graph; null for one row per node.</param>
    /// <param name="equalGraphs">How many equal-sized graphs the rows are; null when the graph covers all rows.</param>
    /// <param name="observe">Receives each layer's index and output.</param>
    private Tensor<T> Run(Tensor<T> nodes, Tensor<T>? membership, int? equalGraphs, Action<int, Tensor<T>>? observe = null)
    {
        if (HasCustomLayers) return Pool(Representations(nodes, equalGraphs, observe).Last(), membership);

        int firstHead = HiddenLayers * LayersPerBlock;
        int head = 0;
        Tensor<T>? total = null;
        foreach (var representation in Representations(nodes, equalGraphs, observe))
        {
            var scores = Apply(firstHead + head, Pool(representation, membership), equalGraphs, observe);
            if (_options.FinalDropoutRate > 0.0) scores = Apply(firstHead + NumLayers + head, scores, equalGraphs, observe);
            total = total is null ? scores : Engine.TensorAdd(total, scores);
            head++;
        }

        return total ?? throw new InvalidOperationException("The network has no layers.");
    }

    private Tensor<T> Pool(Tensor<T> nodes, Tensor<T>? membership)
    {
        if (membership is null) return nodes;
        if (_options.GraphPooling != GraphPooling.Max) return Engine.TensorMatMul(membership, nodes);

        var largest = GraphNeighborhood<T>.Max(
            Engine.Reshape(nodes, [1, nodes.Shape[0], nodes.Shape[1]]),
            Engine.Reshape(membership, [1, membership.Shape[0], membership.Shape[1]]));
        return Engine.Reshape(largest, [membership.Shape[0], nodes.Shape[1]]);
    }

    // [graphs, nodes]: a node's weight in its own graph, 1 or for the mean 1 / nodes. Null when nothing is pooled.
    private Tensor<T>? Membership(int[] graphSizes)
    {
        if (_options.GraphPooling is not { } pooling) return null;
        int nodes = graphSizes.Sum();
        var weights = new double[checked(graphSizes.Length * nodes)];
        int start = 0;
        for (int graph = 0; graph < graphSizes.Length; graph++)
        {
            double weight = pooling == GraphPooling.Mean ? 1.0 / graphSizes[graph] : 1.0;
            for (int node = 0; node < graphSizes[graph]; node++) weights[(graph * nodes) + start + node] = weight;
            start += graphSizes[graph];
        }

        return new Tensor<T>([graphSizes.Length, nodes], new Vector<T>(ConversionsHelper.FromDoubles<T>(weights)));
    }

    // Runs on another graph without changing the graph that Predict and Train use.
    private Tensor<T> RunOnGraph(Tensor<T> graph, Func<Tensor<T>> run)
    {
        var configured = ConfiguredGraph();
        _cachedAdjacencyMatrix = graph;
        try
        {
            SetLayersTraining(false);
            return run();
        }
        finally
        {
            _cachedAdjacencyMatrix = configured;
            GraphModelGraph<T>.Install(Layers, configured ?? AutomaticGraph(graph.Shape[graph.Rank - 1]));
        }
    }

    private void SetLayersTraining(bool training)
    {
        foreach (var layer in Layers) layer.SetTrainingMode(training);
    }

    /// <summary>Trains on one graph: on its nodes when no graph pooling is set, else on its single label.</summary>
    /// <param name="nodeFeatures">The node features, [nodes, features].</param>
    /// <param name="adjacencyMatrix">The graph, [nodes, nodes].</param>
    /// <param name="labels">[nodes, outputs], or [1, outputs] with graph pooling.</param>
    /// <param name="trainMask">The nodes whose labels count; null for all. Not available with graph pooling.</param>
    /// <param name="epochs">How often the step is repeated.</param>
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
        if (trainMask is not null && _options.GraphPooling is not null)
        {
            throw new InvalidOperationException(
                "A training mask selects nodes, but this network predicts whole graphs. Set GraphPooling to null in its options "
                + "to predict nodes.");
        }

        var rows = GraphModelGraph<T>.LabelledRows(trainMask, labels);
        SetAdjacencyMatrix(adjacencyMatrix);
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            TrainStep(nodeFeatures, labels, rows, graphSizes: null);
            EndTrainingEpoch(GetLastLoss());
        }
    }

    /// <summary>
    /// Trains on several graphs of any size, in batches of <see cref="GraphIsomorphismNetworkOptions.BatchSize"/> graphs in
    /// a new order each epoch.
    /// </summary>
    /// <param name="graphs">The node features of each graph, [nodes, features].</param>
    /// <param name="adjacencyMatrices">The connections of each graph, [nodes, nodes].</param>
    /// <param name="graphLabels">One row per graph, [graphs, outputs].</param>
    /// <param name="epochs">How often all graphs are used.</param>
    /// <remarks>
    /// The graphs of a batch are joined into one graph without connections between them, so batch normalization sees all
    /// their nodes. Memory grows with the square of a batch's nodes.
    /// </remarks>
    public void TrainOnGraphs(
        List<Tensor<T>> graphs,
        List<Tensor<T>> adjacencyMatrices,
        Tensor<T> graphLabels,
        int epochs = 100)
    {
        RequireGraphs(graphs, adjacencyMatrices, graphLabels);
        if (epochs <= 0) throw new ArgumentOutOfRangeException(nameof(epochs));

        var random = _options.Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        var order = Enumerable.Range(0, graphs.Count).ToArray();
        var configured = ConfiguredGraph();
        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                for (int i = order.Length - 1; i > 0; i--)
                {
                    int swap = random.Next(i + 1);
                    (order[i], order[swap]) = (order[swap], order[i]);
                }

                T lossSum = NumOps.Zero;
                int batches = 0;
                for (int start = 0; start < order.Length; start += _options.BatchSize)
                {
                    var batch = order.Skip(start).Take(_options.BatchSize).ToArray();
                    _cachedAdjacencyMatrix = GraphModelGraph<T>.JoinBlocks(batch.Select(index => adjacencyMatrices[index]).ToList());
                    TrainStep(
                        batch.Length == 1 ? graphs[batch[0]] : Engine.TensorConcatenate(batch.Select(index => graphs[index]).ToArray(), 0),
                        AiDotNet.Data.BatchGather.Rows(graphLabels, batch),
                        rows: null,
                        batch.Select(index => graphs[index].Shape[0]).ToArray());
                    lossSum = NumOps.Add(lossSum, GetLastLoss());
                    batches++;
                }

                EndTrainingEpoch(NumOps.Divide(lossSum, NumOps.FromDouble(batches)));
            }
        }
        finally
        {
            ((IGraphTrainable<T>)this).UseGraph(configured);
        }
    }

    private void RequireGraphs(List<Tensor<T>> graphs, List<Tensor<T>> adjacencyMatrices, Tensor<T> graphLabels)
    {
        if (graphs is null) throw new ArgumentNullException(nameof(graphs));
        if (adjacencyMatrices is null) throw new ArgumentNullException(nameof(adjacencyMatrices));
        if (graphLabels is null) throw new ArgumentNullException(nameof(graphLabels));
        if (_options.GraphPooling is null)
        {
            throw new InvalidOperationException(
                "This network predicts nodes, because GraphPooling is null in its options. Set it to Sum, Mean or Max to predict graphs.");
        }

        if (graphs.Count == 0) throw new ArgumentException("The list of graphs must not be empty.", nameof(graphs));
        if (adjacencyMatrices.Count != graphs.Count)
            throw new ArgumentException("There must be one adjacency matrix per graph.", nameof(adjacencyMatrices));
        if (graphLabels.Rank != 2 || graphLabels.Shape[0] != graphs.Count)
            throw new ArgumentException("The labels must have the shape [graphs, outputs], one row per graph.", nameof(graphLabels));
        for (int i = 0; i < graphs.Count; i++)
        {
            if (graphs[i].Rank != 2)
                throw new ArgumentException($"Graph {i} needs node features of shape [nodes, features].", nameof(graphs));
            GraphModelGraph<T>.RequireSquare(adjacencyMatrices[i], nameof(adjacencyMatrices));
            if (adjacencyMatrices[i].Rank != 2 || adjacencyMatrices[i].Shape[0] != graphs[i].Shape[0])
                throw new ArgumentException($"The adjacency matrix of graph {i} must have one row per node.", nameof(adjacencyMatrices));
        }
    }

    // What the current step scores: the labelled rows (null for all), and the sizes of the graphs joined into its graph
    // (null when the input is one graph, or equal graphs along its first axis).
    private int[]? _labelledRows;
    private int[]? _stepGraphSizes;

    // Whether the rows of the current step's graph already list the nodes each node collects from.
    private bool _graphIsDirected;

    private void TrainStep(Tensor<T> nodeFeatures, Tensor<T> labels, int[]? rows, int[]? graphSizes)
    {
        if (LossFunction is not LossFunctionBase<T> && (rows is not null || graphSizes is not null))
        {
            throw new InvalidOperationException(
                "Training on some of the nodes or on several graphs needs a loss derived from LossFunctionBase<T>; "
                + $"'{LossFunction.GetType().Name}' does not derive from it.");
        }

        _labelledRows = rows;
        _stepGraphSizes = graphSizes;
        try
        {
            Train(nodeFeatures, labels);
        }
        finally
        {
            _labelledRows = null;
            _stepGraphSizes = null;
            SetTrainingMode(false);
        }
    }

    /// <summary>
    /// The loss of a step, with the graph and the graph sizes as step data so that a compiled step reads each step's own.
    /// </summary>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (LossFunction is not LossFunctionBase<T> loss) return null;
        var (nodes, graph, sizes, equalGraphs) = Prepare(input);
        IReadOnlyList<Tensor<T>> Parameters() => AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion);

        if (Membership(sizes) is not { } membership)
        {
            var nodeLabels = target.Rank == 3 ? target.Reshape([nodes.Shape[0], target.Shape[2]]) : target;
            return
            [
                GraphModelGraph<T>.Objective(
                    Layers, Parameters, nodes, graph, nodeLabels, _labelledRows, features => Run(features, null, equalGraphs), loss,
                    _graphIsDirected),
            ];
        }

        var labels = target.Rank == 1 && target.Length % sizes.Length == 0
            ? target.Reshape([sizes.Length, target.Length / sizes.Length])
            : target;
        var data = new List<Tensor<T>> { nodes, labels, membership };
        var graphs = new GraphStepGraphs<T>(Layers, graph, _graphIsDirected, data);
        return
        [
            new AiDotNet.Training.TrainingObjective<T>(
                data,
                step =>
                {
                    using var stepGraphs = graphs.Install(step);
                    return loss.ComputeTapeLoss(Run(step[0], step[2], equalGraphs), step[1]);
                })
            {
                Parameters = Parameters,
                AfterStep = () => GraphModelGraph<T>.Install(Layers, graph),
            },
        ];
    }

    /// <summary>The share of the chosen nodes whose highest score is on the labelled class.</summary>
    /// <param name="nodeFeatures">The node features, [nodes, features].</param>
    /// <param name="adjacencyMatrix">The graph, [nodes, nodes].</param>
    /// <param name="labels">One-hot labels, [nodes, outputs].</param>
    /// <param name="testMask">The nodes to score.</param>
    /// <returns>A share between 0 and 1; 0 when no node is chosen.</returns>
    public double Evaluate(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        bool[] testMask)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (testMask is null) throw new ArgumentNullException(nameof(testMask));
        if (_options.GraphPooling is not null)
        {
            throw new InvalidOperationException(
                "Evaluate scores nodes, but this network predicts whole graphs. Use EvaluateGraphs, or set GraphPooling to null in its options.");
        }

        return GraphModelGraph<T>.Accuracy(Forward(nodeFeatures, adjacencyMatrix), labels, testMask);
    }

    /// <summary>The share of the graphs whose highest score is on the labelled class.</summary>
    /// <param name="graphs">The node features of each graph, [nodes, features].</param>
    /// <param name="adjacencyMatrices">The connections of each graph, [nodes, nodes].</param>
    /// <param name="graphLabels">One-hot labels, [graphs, outputs].</param>
    /// <returns>A share between 0 and 1.</returns>
    public double EvaluateGraphs(
        List<Tensor<T>> graphs,
        List<Tensor<T>> adjacencyMatrices,
        Tensor<T> graphLabels)
    {
        RequireGraphs(graphs, adjacencyMatrices, graphLabels);
        var scores = graphs.Select((graph, index) => Forward(graph, adjacencyMatrices[index])).ToArray();
        return GraphModelGraph<T>.Accuracy(
            scores.Length == 1 ? scores[0] : Engine.TensorConcatenate(scores, 0), graphLabels, rows: null);
    }

    /// <summary>
    /// The graph's representation in the paper's Eq. 4.2: the pooled input and the pooled output of every hidden layer,
    /// next to each other.
    /// </summary>
    /// <param name="nodeFeatures">The node features, [nodes, features].</param>
    /// <param name="adjacencyMatrix">The graph, [nodes, nodes].</param>
    /// <returns>One row. The nodes are summed when no graph pooling is set.</returns>
    public Tensor<T> GetGraphRepresentation(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        return RunOnGraph(adjacencyMatrix, () =>
        {
            var (nodes, graph, sizes, equalGraphs) = Prepare(nodeFeatures);
            if (sizes.Length != 1) throw new ArgumentException("The representation is that of one graph, [nodes, features].", nameof(nodeFeatures));
            GraphModelGraph<T>.Install(Layers, graph);
            var membership = Membership(sizes) ?? Tensor<T>.CreateDefault([1, sizes[0]], NumOps.One);
            return Engine.TensorConcatenate(
                Representations(nodes, equalGraphs, null).Select(representation => Pool(representation, membership)).ToArray(), 1);
        });
    }

    bool IGraphTrainable<T>.PredictsWholeGraphs => _options.GraphPooling is not null;

    Tensor<T>? IGraphTrainable<T>.ConfiguredTrainingGraph => ConfiguredGraph();

    int IGraphTrainable<T>.GraphLayerCount => Layers.Count(layer => layer is IGraphConvolutionLayer<T>);

    int[]? IGraphTrainable<T>.DefaultNeighborSampleSizes => null;

    // The paper classifies whole graphs, and on nodes it trains on the full graph.
    bool IGraphTrainable<T>.HidesHeldOutNodes => false;

    int? IGraphTrainable<T>.ModelSeed => _options.Seed;

    void IGraphTrainable<T>.TrainOnGraphStep(
        Tensor<T> nodeFeatures, Tensor<T> graph, Tensor<T> labels, int[]? labelledRows, int[] graphSizes, bool graphIsDirected)
    {
        _cachedAdjacencyMatrix = graph;
        _graphIsDirected = graphIsDirected;
        try
        {
            TrainStep(nodeFeatures, labels, labelledRows, graphSizes);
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

    /// <summary>Predicts one graph, [nodes, features], or equal-sized graphs, [graphs, nodes, features].</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        SetLayersTraining(false);
        return RunInput(input);
    }

    /// <inheritdoc/>
    /// <remarks>A compiled prediction runs the same steps as an eager one: it installs the graph and adds up the scores of every layer.</remarks>
    protected override Tensor<T> PredictEager(Tensor<T> input) => PredictCore(input);

    /// <summary>The forward pass that a recorded training step runs when the loss brings no objective of its own.</summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => RunInput(input);

    private Tensor<T> RunInput(Tensor<T> input, Action<int, Tensor<T>>? observe = null)
    {
        var (nodes, graph, sizes, equalGraphs) = Prepare(input);
        GraphModelGraph<T>.Install(Layers, graph);
        var output = Run(nodes, Membership(sizes), equalGraphs, observe);
        // One row per node of equal-sized graphs goes back to [graphs, nodes, outputs].
        return input.Rank == 3 && _options.GraphPooling is null
            ? Engine.Reshape(output, [input.Shape[0], input.Shape[1], output.Shape[1]])
            : output;
    }

    // The features as [nodes, features], the graph for the layers, the number of nodes of each graph, and for an input of
    // [graphs, nodes, features] the number of graphs.
    private (Tensor<T> Nodes, Tensor<T> Graph, int[] Sizes, int? EqualGraphs) Prepare(Tensor<T> input)
    {
        if (input.Rank == 1) input = Engine.Reshape(input, [1, input.Shape[0]]);
        if (input.Rank == 2)
        {
            int count = input.Shape[0];
            return (input, GraphFor(count, 1), _stepGraphSizes ?? [count], null);
        }

        if (input.Rank != 3)
            throw new ArgumentException("The input must be [nodes, features] or [graphs, nodes, features].", nameof(input));
        int graphs = input.Shape[0];
        int nodes = input.Shape[1];
        return (
            Engine.Reshape(input, [checked(graphs * nodes), input.Shape[2]]),
            GraphFor(nodes, graphs),
            Enumerable.Repeat(nodes, graphs).ToArray(),
            graphs);
    }

    private Tensor<T> GraphFor(int numNodes, int graphs)
    {
        var graph = EnsureAdjacencyMatrix(numNodes);
        if (graph.Rank == 3 && graph.Shape[0] != graphs)
        {
            throw new InvalidOperationException(
                $"The adjacency matrix set through {nameof(SetAdjacencyMatrix)} holds {graph.Shape[0]} graphs but the input has {graphs}.");
        }

        return graph;
    }

    [Scratch]
    private Tensor<T>? _automaticGraph;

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

    private Tensor<T> EnsureAdjacencyMatrix(int numNodes)
    {
        if (ConfiguredGraph() is not { } configured) return AutomaticGraph(numNodes);
        GraphModelGraph<T>.RequireNodeCount(configured, numNodes);
        return configured;
    }

    /// <summary>Sets the graph that <c>Predict</c> and <c>Train</c> use.</summary>
    /// <param name="adjacencyMatrix">[nodes, nodes], or [graphs, nodes, nodes] for one graph per entry of a batch.</param>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        GraphModelGraph<T>.RequireSquare(adjacencyMatrix, nameof(adjacencyMatrix));
        _cachedAdjacencyMatrix = adjacencyMatrix;
        GraphModelGraph<T>.Install(Layers, adjacencyMatrix);
    }

    /// <inheritdoc/>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (input.Rank == 1 ? input.Reshape([1, input.Shape[0]]) : input, target);

    /// <summary>The output of every layer for one input, in the order of the layers.</summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        SetLayersTraining(false);
        var outputs = new SortedDictionary<int, Tensor<T>>();
        RunInput(input, (index, output) => outputs[index] = output.Clone());
        return outputs.ToDictionary(entry => $"Layer_{entry.Key}_{Layers[entry.Key].GetType().Name}", entry => entry.Value);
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
                ["NetworkType"] = "GraphIsomorphismNetwork",
                ["HiddenSize"] = _options.HiddenSize,
                ["MlpHiddenDim"] = MlpHiddenDim,
                ["GraphPooling"] = _options.GraphPooling?.ToString() ?? "None",
                ["NeighborPooling"] = _options.NeighborPooling.ToString(),
                ["NumLayers"] = NumLayers,
                ["InitialEpsilon"] = InitialEpsilon,
                ["LearnEpsilon"] = LearnEpsilon,
                ["IsLoRAEnabled"] = IsLoRAEnabled,
                ["LoRARank"] = LoRARank
            }
        };
    }

    #endregion
}
