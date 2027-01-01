using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tasks.Graph;

/// <summary>
/// Implements a complete neural network model for node classification tasks on graphs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Node classification predicts labels for individual nodes in a graph using:
/// - Node features
/// - Graph structure (adjacency information)
/// - Semi-supervised learning (only some nodes have labels)
/// </para>
/// <para><b>For Beginners:</b> This model classifies nodes in a graph.
///
/// **How it works:**
///
/// 1. **Input**: Graph with node features and structure
/// 2. **Processing**: Stack of graph convolutional layers
///    - Each layer aggregates information from neighbors
///    - Features become more "context-aware" at each layer
///    - After k layers, each node knows about its k-hop neighborhood
/// 3. **Output**: Class predictions for each node
///
/// **Example architecture:**
/// ```
/// Input: [num_nodes, input_features]
///   |
/// GCN Layer 1: [num_nodes, hidden_dim]
///   |
/// Activation (ReLU)
///   |
/// Dropout
///   |
/// GCN Layer 2: [num_nodes, num_classes]
///   |
/// Softmax: [num_nodes, num_classes] (probabilities)
/// ```
///
/// **Training:**
/// - Use labeled nodes for computing loss
/// - Unlabeled nodes still participate in message passing
/// - Graph structure helps propagate label information
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a node classification model for semi-supervised learning on graphs
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
///     inputSize: 16,   // node feature dimension
///     outputSize: 2);  // number of classes (e.g. toxic / non-toxic)
///
/// // Prepare graph data (adjacency + node features as tensors)
/// var adjacency = new Tensor&lt;float&gt;(new[] { 100, 100 }); // 100-node graph
/// var nodeFeatures = new Tensor&lt;float&gt;(new[] { 100, 16 });
///
/// // Classify each node using GCN with neighborhood aggregation
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new NodeClassificationModel&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var predictions = result.Predict(nodeFeatures);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Semi-Supervised Classification with Graph Convolutional Networks",
    "https://arxiv.org/abs/1609.02907",
    Year = 2017,
    Authors = "Thomas N. Kipf, Max Welling")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.01, WeightDecay = 5e-4,
                Source = "Kipf and Welling 2017, Sec. 5.2 (Experimental Set-Up): Adam, lr 0.01, L2 regularization 5e-4 for the citation networks. Verified against the paper.")]
public partial class NodeClassificationModel<T> : GraphModelLayoutBase<T>, AiDotNet.Interfaces.IGraphInferenceModel<T>
{
    private readonly ILossFunction<T> _lossFunction;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;
    // Opt-in (EnableImplicitIdentityAdjacency): mirrors the GraphConvolutionalLayer
    // implicitIdentityWhenUnset ctor flag at the model level. Default is strict (throw on a
    // missing graph); when enabled, Predict/Train build an identity sized to the input.
    private bool _implicitIdentityWhenUnset;
    // Tracks whether _cachedAdjacencyMatrix came from EnsureDefaultAdjacencyForInput
    // (auto-inferred identity) vs an explicit SetAdjacencyMatrix call. Explicit
    // matrices are sticky — caller knows the graph; auto-inferred ones must be
    // regenerated whenever the input node count changes so a later Predict /
    // Train on a different-sized graph doesn't run against a stale identity.
    private bool _usesFallbackAdjacency;

    private readonly NodeClassificationOptions _options;

    // The nodes whose labels the running TrainOnTask step may use; null outside it.
    [Scratch]
    private int[]? _labelledRows;

    /// <summary>
    /// Gets the number of input features per node.
    /// </summary>
    public int InputFeatures { get; }

    /// <summary>
    /// Gets the number of output classes.
    /// </summary>
    public int NumClasses { get; }

    /// <summary>
    /// Gets the hidden dimension size.
    /// </summary>
    public int HiddenDim { get; }

    /// <summary>
    /// Gets the number of graph layers.
    /// </summary>
    public int NumLayers { get; }

    /// <summary>
    /// Gets the dropout rate for regularization.
    /// </summary>
    public double DropoutRate { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="NodeClassificationModel{T}"/> class.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output sizes and layers.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <param name="options">Model hyperparameters. Defaults to the published values.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creating a node classification model:
    ///
    /// ```csharp
    /// // Create architecture for Cora citation network
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     InputType.OneDimensional,
    ///     NeuralNetworkTaskType.MultiClassClassification,
    ///     NetworkComplexity.Simple,
    ///     // Cora has 1433 word features
    ///     outputSize: 7);     // 7 paper categories
    ///
    /// // Create model with default layers
    /// var model = new NodeClassificationModel&lt;double&gt;(architecture);
    ///
    /// // Train on node classification task
    /// var history = model.TrainOnTask(task, epochs: 200, learningRate: 0.01);
    /// ```
    /// </para>
    /// </remarks>
    public NodeClassificationModel()
        : this(new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 16, outputSize: 7))
    {
    }

    public NodeClassificationModel(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        NodeClassificationOptions? options = null)
        : this(options ?? new NodeClassificationOptions(), architecture, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base initializer needs MaxGradNorm and runs before the body, so the options have to
    /// exist before it. Options come first in the parameter list because a nullable and a
    /// non-nullable reference type are the same type to the compiler — the ordering is what keeps
    /// this from being a duplicate signature.
    /// </para>
    /// </remarks>
    private NodeClassificationModel(
        NodeClassificationOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), options.MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        InputFeatures = architecture.InputSize;
        NumClasses = architecture.OutputSize;
        HiddenDim = options.HiddenDim;
        NumLayers = options.NumLayers;
        DropoutRate = options.DropoutRate;

        _lossFunction = lossFunction ?? new CrossEntropyWithLogitsLoss<T>();
        // Sec. 5.2 regularizes the first layer only ("L2 regularization factor for the first GCN layer").
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.01,
                Regularization = new FirstLayerWeightsL2Regularization<T>(5e-4),
            }));

        InitializeLayers();
    }

    /// <summary>
    /// Initializes the layers of the neural network based on the provided architecture.
    /// </summary>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Create default node classification layers using LayerHelper
            Layers.AddRange(LayerHelper<T>.CreateDefaultNodeClassificationLayers(
                Architecture, HiddenDim, NumLayers, DropoutRate));
        }
    }

    /// <summary>
    /// Sets the adjacency matrix for all graph layers in the model.
    /// </summary>
    /// <param name="adjacencyMatrix">The graph adjacency matrix.</param>
    /// <remarks>
    /// <para>
    /// Call this before training or inference to provide the graph structure.
    /// All graph convolutional layers in the model will use this adjacency matrix.
    /// </para>
    /// </remarks>
    // Points every graph layer at an adjacency without changing the model's own: a training step's packed copy, then
    // the model's again.
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        _cachedAdjacencyMatrix = adjacencyMatrix;
        _usesFallbackAdjacency = false;

        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
            {
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
            }
        }
    }

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor.</param>
    /// <returns>Output predictions for all nodes.</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures)
    {
        if (_cachedAdjacencyMatrix is null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set before forward pass. Call SetAdjacencyMatrix() first.");
        }

        var current = nodeFeatures;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        return current;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Adapter for <see cref="AiDotNet.Interfaces.IGraphInferenceModel{T}"/>. Delegates to
    /// <see cref="Forward"/> so <c>AiModelResultGraphExtensions</c> can gate on the interface
    /// (custom GNN subclasses plug in without deriving from this class).
    /// </remarks>
    public Tensor<T> ForwardOnGraph(Tensor<T> nodeFeatures) => Forward(nodeFeatures);

    /// <summary>
    /// Tape-recorded training forward pass. Wires the graph structure into every
    /// graph-convolutional layer BEFORE the base forward runs, so the autodiff
    /// tape records the message-passing path and gradients can flow back to the
    /// layer weights. Without this the default base forward could run against a
    /// stale/absent adjacency and sever the gradient path.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        EnsureDefaultAdjacencyForInput(input);
        return base.ForwardForTraining(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Trains over the input's graph (a default adjacency when none was set) with the configured tape loss. A loss that
    /// is not tape-differentiable falls back to the standard step.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        EnsureDefaultAdjacencyForInput(input);
        if (_lossFunction is not LossFunctionBase<T> tapeLoss || _cachedAdjacencyMatrix is not { } adjacency) return null;
        return _labelledRows is null
            ? GraphTrainingObjective(input, adjacency, target, Forward, tapeLoss)
            : new[]
            {
                GraphModelGraph<T>.Objective(Layers,
                    () => Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                    input, adjacency, target, _labelledRows, Forward, tapeLoss),
            };
    }
    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Trains the model on a node classification task.
    /// </summary>
    /// <param name="task">The node classification task with graph data and labels.</param>
    /// <param name="epochs">Number of training epochs.</param>
    /// <param name="learningRate">Learning rate for optimization.</param>
    /// <returns>Training history with loss and accuracy per epoch.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Semi-supervised training is special:
    ///
    /// - **All nodes participate in message passing**
    ///   Even unlabeled test nodes help propagate information
    ///
    /// - **Loss computed only on labeled training nodes**
    ///   We only update weights based on nodes where we know the answer
    ///
    /// - **Test nodes benefit from training nodes**
    ///   Graph structure lets label information flow through the network
    /// </para>
    /// </remarks>
    public Dictionary<string, List<double>> TrainOnTask(
        NodeClassificationTask<T> task,
        int epochs,
        double learningRate = 0.01)
    {
        if (task.Graph.AdjacencyMatrix is null)
        {
            throw new ArgumentException("Task graph must have an adjacency matrix.");
        }

        // Only a tape loss can be restricted to the labelled rows; the standard step a custom loss falls back to would
        // train on the validation and test labels too.
        if (_lossFunction is not LossFunctionBase<T>)
        {
            throw new InvalidOperationException(
                "Semi-supervised node classification needs a loss derived from LossFunctionBase<T> so the validation and " +
                $"test nodes can be kept out of the loss; '{_lossFunction.GetType().Name}' does not derive from it.");
        }

        SetAdjacencyMatrix(task.Graph.AdjacencyMatrix);

        // Only the labelled training nodes enter the loss; every node still takes part in message passing.
        int numNodes = task.Graph.NodeFeatures.Shape[0];
        var labels = Engine.TensorNarrow(Engine.TensorNarrow(task.Labels, 0, 0, numNodes), 1, 0, task.NumClasses);
        var trainMask = new bool[numNodes];
        foreach (int node in task.TrainIndices) trainMask[node] = true;

        var history = new Dictionary<string, List<double>>
        {
            ["train_loss"] = new List<double>(),
            ["train_accuracy"] = new List<double>(),
            ["val_accuracy"] = new List<double>()
        };

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            BuildCancellation.ThrowIfRequested();
            // One gradient-descent step over all nodes via the GradientTape
            // autodiff path and the model's own optimizer. (learningRate is
            // retained for API compatibility; the configured optimizer governs
            // the actual step size.)
            _labelledRows = GraphModelGraph<T>.LabelledRows(trainMask, labels);
            try { Train(task.Graph.NodeFeatures, labels); }
            finally { _labelledRows = null; }

            // Record metrics from a clean inference-mode forward pass.
            SetTrainingMode(false);
            var logits = Forward(task.Graph.NodeFeatures);
            var (loss, trainAcc) = ComputeLossAndAccuracy(logits, task.Labels, task.TrainIndices, task.NumClasses);
            double valAcc = EvaluateAccuracy(logits, task.Labels, task.ValIndices, task.NumClasses);

            history["train_loss"].Add(loss);
            history["train_accuracy"].Add(trainAcc);
            history["val_accuracy"].Add(valAcc);
        }

        SetTrainingMode(false);
        return history;
    }

    /// <summary>
    /// Evaluates the model on test nodes.
    /// </summary>
    /// <param name="task">The node classification task.</param>
    /// <returns>Test accuracy.</returns>
    public double EvaluateOnTask(NodeClassificationTask<T> task)
    {
        if (task.Graph.AdjacencyMatrix is not null)
        {
            SetAdjacencyMatrix(task.Graph.AdjacencyMatrix);
        }

        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        var logits = Forward(task.Graph.NodeFeatures);
        return EvaluateAccuracy(logits, task.Labels, task.TestIndices, task.NumClasses);
    }

    private (double loss, double accuracy) ComputeLossAndAccuracy(
        Tensor<T> logits, Tensor<T> labels, int[] indices, int numClasses)
    {
        if (indices.Length == 0)
        {
            return (0.0, 0.0);
        }

        // Gather logits and labels for the subset of nodes
        var nodes = new Tensor<int>(indices, new[] { indices.Length });
        var subsetLogits = GatherRows(logits, nodes, numClasses);
        var subsetLabels = GatherRows(labels, nodes, numClasses);

        double avgLoss = MeanLogitCrossEntropy(subsetLogits, subsetLabels);

        // Compute accuracy: compare argmax of logits vs argmax of labels
        double accuracy = (double)CountCorrect(subsetLogits, subsetLabels) / indices.Length;

        return (avgLoss, accuracy);
    }

    /// <summary>
    /// Mean over the rows of <c>-sum_c labels[c] * logSoftmax(logits)[c]</c>, classes with a zero label skipped.
    /// </summary>
    internal static double MeanLogitCrossEntropy(Tensor<T> subsetLogits, Tensor<T> subsetLabels)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int rows = subsetLogits.Shape[0];

        // Cross-entropy on the raw logits via numerically-stable log-softmax:
        //   CE = -Σ labels · logSoftmax(logits),  logSoftmax = z - max - log Σ exp(z - max).
        // The final GCN layer emits RAW logits (no softmax activation), so the metric
        // must apply the softmax itself — matching the CrossEntropyWithLogitsLoss used
        // for the actual training gradient. (The previous version treated the logits as
        // if they were already probabilities, which made this reported loss meaningless.)
        // Classes with a zero label are skipped, so a -inf logit there contributes nothing.
        var max = engine.ReduceMax(subsetLogits, [1], keepDims: true, out _);
        var sumExp = engine.ReduceSum(engine.TensorExp(engine.TensorSubtract(subsetLogits, max)), [1], keepDims: true);
        var logSumExp = engine.TensorAdd(engine.TensorLog(sumExp), max);
        var terms = engine.TensorNegate(
            engine.TensorMultiply(subsetLabels, engine.TensorSubtract(subsetLogits, logSumExp)));
        var labelled = engine.TensorNotEquals(subsetLabels, ops.Zero);
        // Mean over nodes, dividing before the sum so a Half total cannot overflow
        var nodeShares = engine.TensorDivideScalar(
            engine.TensorWhere(labelled, terms, engine.TensorZerosLike(terms)), ops.FromDouble(rows));
        return ops.ToDouble(engine.TensorSum(nodeShares));
    }

    /// <summary>
    /// Rows <paramref name="nodes"/> of <paramref name="values"/>, first <paramref name="numClasses"/> columns.
    /// </summary>
    private Tensor<T> GatherRows(Tensor<T> values, Tensor<int> nodes, int numClasses)
        => Engine.TensorNarrow(Engine.TensorIndexSelect(values, nodes, 0), 1, 0, numClasses);

    /// <summary>
    /// Number of rows whose predicted class (first strictly greatest logit, scanning from class 0)
    /// equals the true class (first non-zero label entry, NaN counting as non-zero, or 0 when none).
    /// </summary>
    private int CountCorrect(Tensor<T> logits, Tensor<T> labels)
    {
        var predicted = TieBreakArgMax.FirstMaxIndexPerRow(logits, ArgMaxScan.GreaterThanFromFirst);
        var actual = TieBreakArgMax.FirstMaxIndexPerRow(Engine.TensorNotEquals(labels, NumOps.Zero));
        return Engine.TensorCountNonzero(Engine.TensorEquals(predicted, actual));
    }

    private double EvaluateAccuracy(Tensor<T> logits, Tensor<T> labels, int[] indices, int numClasses)
    {
        if (indices.Length == 0) return 0.0;

        var nodes = new Tensor<int>(indices, new[] { indices.Length });
        int correct = CountCorrect(GatherRows(logits, nodes, numClasses), GatherRows(labels, nodes, numClasses));
        return (double)correct / indices.Length;
    }

    #region Abstract Method Implementations

    /// <summary>
    /// Makes a prediction using the trained network.
    /// </summary>
    /// <param name="input">The input tensor containing node features.</param>
    /// <returns>The prediction tensor with class probabilities for each node.</returns>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        EnsureDefaultAdjacencyForInput(input);

        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        return Forward(input);
    }
    /// <summary>
    /// Enables implicit self-loops-only (identity) tolerance for this model and its graph layers —
    /// the model-level analogue of GraphConvolutionalLayer's implicitIdentityWhenUnset ctor flag.
    /// Default is strict (Predict/Train throw on a missing graph); this is an explicit opt-in for
    /// scaffold / clone / deserialize paths, propagated to the GCN layers so direct-layer paths
    /// (e.g. GetNamedLayerActivations) tolerate too.
    /// </summary>
    public void EnableImplicitIdentityAdjacency()
    {
        _implicitIdentityWhenUnset = true;
        foreach (var layer in Layers)
        {
            if (layer is NeuralNetworks.Layers.GraphConvolutionalLayer<T> gcn)
            {
                gcn.EnableImplicitIdentityAdjacency();
            }
        }
    }


    /// <summary>
    /// Auto-creates an identity adjacency matrix when none has been set —
    /// see <see cref="GraphClassificationModel{T}"/> for rationale (test-
    /// scaffold convenience, paper-faithful degenerate case where the GCN
    /// degrades to a per-node dense transform under Kipf &amp; Welling 2017
    /// §2 with <c>A = I</c>). Production callers should still call
    /// <see cref="SetAdjacencyMatrix"/> explicitly with the real structure.
    /// </summary>
    private void EnsureDefaultAdjacencyForInput(Tensor<T> input)
    {
        if (_cachedAdjacencyMatrix is null && !_implicitIdentityWhenUnset)
        {
            // PyTorch-Geometric contract: the graph is REQUIRED — call SetAdjacencyMatrix() with
            // the real structure before Predict/Train. Implicit-identity tolerance is opt-in
            // (EnableImplicitIdentityAdjacency / the layer's implicitIdentityWhenUnset), never a
            // silent default that would let a GCN ignore all graph structure unnoticed.
            throw new InvalidOperationException(
                "Adjacency matrix must be set before Predict/Train: call SetAdjacencyMatrix() with " +
                "the graph structure. Graph neural networks have no meaningful default graph.");
        }

        if (input.Rank < 1) return;
        int numNodes = input.Shape[0];

        // Explicit matrices (from SetAdjacencyMatrix / FitFromGraph) are sticky.
        // Auto-inferred ones must be regenerated when the input node count changes
        // — otherwise the first inferred identity becomes stuck model state and
        // a later differently-sized input runs against the wrong graph structure.
        if (_cachedAdjacencyMatrix is not null
            && (!_usesFallbackAdjacency || _cachedAdjacencyMatrix.Shape[0] == numNodes))
        {
            return;
        }

        SetAdjacencyMatrix(Engine.TensorEye<T>(numNodes));
        _usesFallbackAdjacency = true;
    }

    /// <summary>
    /// Gets metadata about this model for serialization and identification.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["NetworkType"] = "NodeClassificationModel",
                ["InputFeatures"] = InputFeatures,
                ["NumClasses"] = NumClasses,
                ["HiddenDim"] = HiddenDim,
                ["NumLayers"] = NumLayers,
                ["DropoutRate"] = DropoutRate
            }
        };
    }

    #endregion
}
