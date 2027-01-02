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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tasks.Graph;

/// <summary>
/// Implements a complete neural network model for graph classification tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Graph classification assigns labels to entire graphs based on their structure and features.
/// The model consists of:
/// 1. Node-level processing (GNN layers)
/// 2. Graph-level pooling (aggregate node embeddings)
/// 3. Classification head (fully connected layers)
/// </para>
/// <para><b>For Beginners:</b> This model classifies whole graphs.
///
/// **Architecture pipeline:**
///
/// ```
/// Step 1: Node Encoding
/// Input: Graph with node features
/// Process: Stack of GNN layers
/// Output: Node embeddings [num_nodes, hidden_dim]
///
/// Step 2: Graph Pooling (KEY STEP!)
/// Input: Node embeddings from variable-sized graph
/// Process: Aggregate to fixed-size representation
/// Output: Graph embedding [hidden_dim]
///
/// Step 3: Classification
/// Input: Graph embedding [hidden_dim]
/// Process: Fully connected layers
/// Output: Class probabilities [num_classes]
/// ```
///
/// **Why pooling is crucial:**
/// - Graphs have variable sizes (10 nodes vs 100 nodes)
/// - Need fixed-size representation for classification
/// - Like summarizing a book (any length) into a fixed review (200 words)
///
/// **Example: Molecular toxicity prediction**
/// ```
/// Molecule (graph) -> GNN layers -> Molecule embedding -> Classifier -> Toxic? (Yes/No)
///
/// Small molecule (10 atoms):
///   10 nodes -> GNN -> 10 embeddings -> Pool -> 1 graph embedding -> Classify
///
/// Large molecule (50 atoms):
///   50 nodes -> GNN -> 50 embeddings -> Pool -> 1 graph embedding -> Classify
///
/// Both produce same-sized graph embedding despite different input sizes!
/// ```
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a graph classification model for molecular property prediction
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
///     inputSize: 16,   // node feature dimension
///     outputSize: 2);  // number of classes (e.g. toxic / non-toxic)
///
/// // Prepare graph data (adjacency + node features as tensors)
/// var adjacency = new Tensor&lt;float&gt;(new[] { 10, 10 }); // 10-node graph
/// var nodeFeatures = new Tensor&lt;float&gt;(new[] { 10, 16 });
///
/// // Classify the entire graph
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new GraphClassificationModel&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var prediction = result.Predict(nodeFeatures);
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
public partial class GraphClassificationModel<T> : GraphModelLayoutBase<T>
{
    private readonly ILossFunction<T> _lossFunction;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly GraphClassificationOptions _options;

    private readonly GraphPooling _poolingType;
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
    // Layers[0, _nodeLayerCount) are the node-level GNN stack. With attention pooling, Layers[_nodeLayerCount] is the
    // gate network (node embedding -> 1 score); the layers after it are the graph-level readout head applied to the
    // pooled embedding (PyG global_*_pool followed by Linear(embeddingDim, numClasses)).
    private int _nodeLayerCount;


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
    /// Gets the graph embedding dimension after pooling.
    /// </summary>
    public int EmbeddingDim { get; }

    /// <summary>
    /// Gets the number of GNN layers.
    /// </summary>
    public int NumGnnLayers { get; }

    /// <summary>
    /// Gets the dropout rate for regularization.
    /// </summary>
    public double DropoutRate { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="GraphClassificationModel{T}"/> class.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output sizes and layers.</param>
    /// <param name="hiddenDim">Hidden dimension for intermediate layers (default: 64).</param>
    /// <param name="embeddingDim">Dimension of graph embedding after pooling (default: 128).</param>
    /// <param name="numGnnLayers">Number of graph convolutional layers (default: 3).</param>
    /// <param name="dropoutRate">Dropout rate for regularization (default: 0.5).</param>
    /// <param name="poolingType">Method for pooling node embeddings to graph embedding.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping (default: 1.0).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creating a graph classification model:
    ///
    /// ```csharp
    /// // Create architecture for molecular property prediction
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     InputType.OneDimensional,
    ///     NeuralNetworkTaskType.MultiClassClassification,
    ///     NetworkComplexity.Simple,
    ///     // Atom features
    ///     outputSize: 2);    // Binary classification (toxic/not toxic)
    ///
    /// // Create model with default layers
    /// var model = new GraphClassificationModel&lt;double&gt;(architecture);
    ///
    /// // Train on graph classification task
    /// var history = model.TrainOnTask(task, epochs: 100, learningRate: 0.001);
    /// ```
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public GraphClassificationModel()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 128,
            outputSize: 7))
    {
    }

    public GraphClassificationModel(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        GraphClassificationOptions? options = null)
        : this(options ?? new GraphClassificationOptions(), architecture, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    private GraphClassificationModel(
        GraphClassificationOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        // The classification head emits RAW LOGITS (PredictCore returns Forward(input) with no
        // Softmax), so the numerically-stable, industry-standard pairing is CrossEntropyWithLogitsLoss
        // — it applies LogSoftmax internally (matching PyTorch nn.CrossEntropyLoss, which also takes
        // logits). Train feeds raw logits straight to the loss with NO explicit Softmax (a separate
        // Softmax would double-apply the activation and produce wrong gradients). Exposing it as the
        // model's loss also lets the test harness's MeasureLoss measure the model's own cross-entropy
        // objective (which DECREASES as training sharpens the correct-class logits) instead of
        // MSE-against-a-random-target (which GROWS as logits sharpen, mis-reading healthy training as
        // "loss increased"). This is the logits variant the prior comment said callers should adopt.
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), options.MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        InputFeatures = architecture.InputSize;
        NumClasses = architecture.OutputSize;
        HiddenDim = options.HiddenDim;
        EmbeddingDim = options.EmbeddingDim;
        NumGnnLayers = options.NumGnnLayers;
        DropoutRate = options.DropoutRate;
        _poolingType = options.PoolingType;

        _lossFunction = lossFunction ?? new CrossEntropyWithLogitsLoss<T>();
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    /// <summary>
    /// Initializes the layers of the neural network based on the provided architecture.
    /// </summary>
    protected override void InitializeLayers()
    {
        bool customLayers = Architecture.Layers is not null && Architecture.Layers.Count > 0;
        if (customLayers && Architecture.Layers is not null)
        {
            // Custom layers are the node-level stack; their last layer's output is pooled and returned as is.
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Default node-level GNN stack (GCN layers ending at EmbeddingDim).
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraphClassificationLayers(
                Architecture, HiddenDim, EmbeddingDim, NumGnnLayers, DropoutRate));
        }

        _nodeLayerCount = Layers.Count;

        if (_poolingType == GraphPooling.Attention)
        {
            // Gate network of the attentional readout (Li et al. 2016, "Gated Graph Sequence Neural Networks", eq. 7;
            // PyG AttentionalAggregation): one score per node, softmax-normalized over the graph's nodes.
            Layers.Add(new DenseLayer<T>(1, (IActivationFunction<T>)new IdentityActivation<T>()));
        }

        if (!customLayers)
        {
            // Graph-level classification head: pooled embedding -> NumClasses raw logits (PyG global_mean_pool +
            // Linear). CrossEntropyWithLogitsLoss applies the softmax.
            Layers.Add(new DenseLayer<T>(NumClasses, (IActivationFunction<T>)new IdentityActivation<T>()));
        }
    }

    /// <summary>
    /// Sets the adjacency matrix for all graph layers in the model.
    /// </summary>
    /// <param name="adjacencyMatrix">The graph adjacency matrix.</param>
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
    /// <param name="nodeFeatures">Node feature tensor [num_nodes, input_features].</param>
    /// <returns>Raw class logits [1, num_classes] (with custom layers: the pooled output of the last layer).</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures)
    {
        if (_cachedAdjacencyMatrix is null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set before forward pass. Call SetAdjacencyMatrix() first.");
        }

        // Step 1: Node-level processing through the GNN layers
        var current = nodeFeatures;
        for (int i = 0; i < _nodeLayerCount; i++)
        {
            current = Layers[i].Forward(current);
        }

        // Step 2: Pool the node embeddings to one graph embedding [1, embeddingDim].
        var graphEmbedding = PoolGraph(current);

        // Step 3: Graph-level readout head -> class logits. The softmax is done in the loss.
        int readoutStart = _poolingType == GraphPooling.Attention ? _nodeLayerCount + 1 : _nodeLayerCount;
        for (int i = readoutStart; i < Layers.Count; i++)
        {
            graphEmbedding = Layers[i].Forward(graphEmbedding);
        }

        return graphEmbedding;
    }

    /// <summary>
    /// Pools node embeddings into a single graph-level embedding.
    /// </summary>
    /// <param name="nodeEmbeddings">Node embeddings of shape [num_nodes, embedding_dim].</param>
    /// <returns>Graph embedding of shape [1, embedding_dim].</returns>
    private Tensor<T> PoolGraph(Tensor<T> nodeEmbeddings)
    {
        int numNodes = nodeEmbeddings.Shape[0];

        // Every readout is an Engine op over the node axis, so the autodiff tape carries its gradient.
        switch (_poolingType)
        {
            case GraphPooling.Max:
                return Engine.ReduceMax(nodeEmbeddings, [0], keepDims: true, out _);

            case GraphPooling.Sum:
                return Engine.ReduceSum(nodeEmbeddings, [0], keepDims: true);

            case GraphPooling.Attention:
            {
                // Attentional readout r = sum_i softmax_i(gate(h_i)) * h_i (Li et al. 2016 eq. 7; PyG
                // AttentionalAggregation with gate_nn = Linear(embeddingDim, 1) and nn = identity).
                var scores = Layers[_nodeLayerCount].Forward(nodeEmbeddings);   // [numNodes, 1]
                var weights = Engine.Softmax(scores, 0);                          // over the nodes
                return Engine.ReduceSum(Engine.TensorMultiply(nodeEmbeddings, weights), [0], keepDims: true);
            }

            case GraphPooling.Mean:
            default:
                return Engine.TensorDivideScalar(
                    Engine.ReduceSum(nodeEmbeddings, [0], keepDims: true), NumOps.FromDouble(numNodes));
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Trains the model on a graph classification task.
    /// </summary>
    /// <param name="task">The graph classification task with training/validation/test graphs.</param>
    /// <param name="epochs">Number of training epochs.</param>
    /// <param name="learningRate">Retained for API compatibility; the model's configured optimizer governs the step
    /// size (as in <c>NodeClassificationModel.TrainOnTask</c>).</param>
    /// <returns>Training history with loss and accuracy per epoch.</returns>
    public Dictionary<string, List<double>> TrainOnTask(
        GraphClassificationTask<T> task,
        int epochs,
        double learningRate = 0.001)
    {
        var history = new Dictionary<string, List<double>>
        {
            ["train_loss"] = new List<double>(),
            ["train_accuracy"] = new List<double>(),
            ["val_accuracy"] = new List<double>()
        };

        var trainGraphCount = NumOps.FromDouble(Math.Max(task.TrainGraphs.Count, 1));
        int epochCount = Math.Max(epochs, 0);
        var epochMeanLogLikelihoods = new T[epochCount];

        for (int epoch = 0; epoch < epochCount; epoch++)
        {
            BuildCancellation.ThrowIfRequested();
            // Sum of label * log(prob) per graph; the cross-entropy is its negation
            var graphLogLikelihoods = new T[task.TrainGraphs.Count];
            int correctTrain = 0;

            // One optimizer step per training graph (a graph is one example of graph classification).
            // Train runs the tape backward through the head, the readout and the GNN layers and steps the
            // model's configured optimizer - the same path as Train(input, target). (learningRate is retained
            // for API compatibility, as in NodeClassificationModel.TrainOnTask; the configured optimizer
            // governs the step size.)
            for (int i = 0; i < task.TrainGraphs.Count; i++)
            {
                var graph = task.TrainGraphs[i];
                if (graph.AdjacencyMatrix is null)
                {
                    throw new ArgumentException($"Training graph {i} must have an adjacency matrix.");
                }

                SetAdjacencyMatrix(graph.AdjacencyMatrix);
                Train(graph.NodeFeatures, LabelRow(task.TrainLabels, i));
            }

            // Loss and accuracy from clean inference-mode forwards with the updated parameters.
            SetTrainingMode(false);
            for (int i = 0; i < task.TrainGraphs.Count; i++)
            {
                var graph = task.TrainGraphs[i];
                SetAdjacencyMatrix(graph.AdjacencyMatrix ?? throw new ArgumentException($"Training graph {i} must have an adjacency matrix."));
                var logits = Forward(graph.NodeFeatures);
                graphLogLikelihoods[i] = LabelLogLikelihood(
                    Engine.TensorNarrow(Softmax(logits), 1, 0, NumClasses), LabelRow(task.TrainLabels, i));
                if (GetPredictedClass(logits) == GetTrueClass(task.TrainLabels, i)) correctTrain++;
            }

            // Mean over graphs, dividing before the sum so a Half total cannot overflow
            if (task.TrainGraphs.Count > 0)
            {
                epochMeanLogLikelihoods[epoch] = Engine.TensorSum(Engine.TensorDivideScalar(
                    new Tensor<T>(graphLogLikelihoods, new[] { graphLogLikelihoods.Length }),
                    trainGraphCount));
            }
            double trainAcc = task.TrainGraphs.Count > 0 ? (double)correctTrain / task.TrainGraphs.Count : 0.0;

            // Validation accuracy
            double valAcc = EvaluateGraphs(task.ValGraphs, task.ValLabels);

            history["train_accuracy"].Add(trainAcc);
            history["val_accuracy"].Add(valAcc);
        }

        double[] meanLogLikelihoods = ConversionsHelper.ToDoubles<T>(new ReadOnlySpan<T>(epochMeanLogLikelihoods));
        for (int epoch = 0; epoch < epochCount; epoch++)
        {
            history["train_loss"].Add(task.TrainGraphs.Count > 0 ? -meanLogLikelihoods[epoch] : 0.0);
        }

        // Set layers back to inference mode
        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        return history;
    }

    /// <summary>
    /// Evaluates the model on test graphs.
    /// </summary>
    public double EvaluateOnTask(GraphClassificationTask<T> task)
    {
        return EvaluateGraphs(task.TestGraphs, task.TestLabels);
    }

    private double EvaluateGraphs(List<GraphData<T>> graphs, Tensor<T> labels)
    {
        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        if (graphs.Count == 0)
        {
            return 0.0;
        }

        int correct = 0;

        for (int i = 0; i < graphs.Count; i++)
        {
            var graph = graphs[i];
            if (graph.AdjacencyMatrix is null) continue;

            SetAdjacencyMatrix(graph.AdjacencyMatrix);
            var logits = Forward(graph.NodeFeatures);
            int predictedClass = GetPredictedClass(logits);
            int trueClass = GetTrueClass(labels, i);

            if (predictedClass == trueClass) correct++;
        }

        return (double)correct / graphs.Count;
    }

    private int GetPredictedClass(Tensor<T> logits)
    {
        // First class with the strictly greatest logit, scanning from class 0
        var row = Engine.TensorNarrow(Engine.TensorNarrow(logits, 0, 0, 1), 1, 0, NumClasses);
        return TieBreakArgMax.FirstMaxIndex(row, ArgMaxScan.GreaterThanFromFirst);
    }

    private int GetTrueClass(Tensor<T> labels, int graphIdx)
    {
        // First non-zero label entry (NaN counts as non-zero), or 0 when the row is all zero
        var nonZero = Engine.TensorNotEquals(LabelRow(labels, graphIdx), NumOps.Zero);
        return TieBreakArgMax.FirstMaxIndex(nonZero);
    }

    /// <summary>
    /// <c>sum_c label[c] * log(max(prob[c], 1e-10))</c> for one graph, NaN probabilities passed through; the
    /// cross-entropy is its negation.
    /// </summary>
    /// <remarks>
    /// 1e-10 rounds to 0 in Half, where log(0) would make the loss infinite and 0 * log(0) NaN for the zero
    /// labels, so a type that cannot hold 1e-10 floors at the smallest normal Half (2^-14) instead.
    /// </remarks>
    internal static T LabelLogLikelihood(Tensor<T> probRow, Tensor<T> labelRow)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var floor = ops.FromDouble(1e-10);
        if (!ops.GreaterThan(floor, ops.Zero))
        {
            floor = ops.FromDouble(6.103515625e-05);
        }

        var floored = engine.TensorWhere(engine.TensorIsNan(probRow), probRow, engine.TensorMax(probRow, floor));
        return engine.TensorSum(engine.TensorMultiply(labelRow, engine.TensorLog(floored)));
    }

    private Tensor<T> LabelRow(Tensor<T> labels, int graphIdx)
        => Engine.TensorNarrow(Engine.TensorNarrow(labels, 0, graphIdx, 1), 1, 0, NumClasses);

    private Tensor<T> Softmax(Tensor<T> logits)
    {
        // Vectorized softmax using Engine operations
        // softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
        //
        // Both the max-subtraction and the sum-normalisation involve a
        // reduce-with-keepDims → broadcast back to logits shape. Strict
        // TensorSubtract / TensorDivide reject shape mismatch, so use the
        // broadcast-aware variants — the reduced tensors are [..., 1] and
        // need to broadcast across the last dim.

        // Find max for numerical stability
        var maxLogit = Engine.ReduceMax(logits, [1], keepDims: true, out _);

        // Subtract max for stability: logits - max
        var shifted = Engine.TensorSubtract<T>(logits, maxLogit);

        // Compute exp(shifted)
        var expValues = Engine.TensorExp(shifted);

        // Sum the exp values
        var sumExp = Engine.ReduceSum(expValues, [1], keepDims: true);

        // Normalize: exp / sum using element-wise division with broadcast
        return Engine.TensorDivide<T>(expValues, sumExp);
    }

    #region Abstract Method Implementations

    /// <summary>
    /// Makes a prediction using the trained network.
    /// </summary>
    /// <param name="input">The input tensor containing node features.</param>
    /// <returns>The prediction tensor with class probabilities.</returns>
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
    /// Auto-creates an identity adjacency matrix when none has been set,
    /// sized to the input's first dimension. Lets the test scaffold's
    /// generic <c>Predict</c> / <c>Train</c> invariant tests run on graph
    /// models without each scaffold knowing to call <see cref="SetAdjacencyMatrix"/>
    /// first — every invariant the scaffold checks (gradient flow, loss
    /// reduction, determinism, etc.) is well-defined on an isolated-nodes
    /// graph (Kipf &amp; Welling 2017 §2: with <c>A = I</c>, the GCN layer
    /// degenerates to a per-node dense transform). Production callers
    /// SHOULD still call <see cref="SetAdjacencyMatrix"/> explicitly with
    /// the real graph structure; this is a default-of-last-resort, not a
    /// recommended training mode.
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

        if (input.Rank < 1) return; // can't infer; let Forward throw with a clear shape error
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
    /// Tape-recorded training forward over the model's real topology: the node-level layers, the graph readout
    /// (including the attentional gate, which scores nodes and is not a predecessor of the head), then the head.
    /// </summary>
    /// <remarks>
    /// The inherited training forward chains every layer in order. Here that would feed node embeddings straight
    /// into the head without pooling, and with attention pooling hand the gate's one-column output to the head,
    /// whose lazily sized weights would then be resized to the wrong input width.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        MarkTrainingForwardOutsideOwnStep();
        EnsureLayerRandomSeedsWired();
        EnsureDefaultAdjacencyForInput(input);
        return Forward(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Trains over the input's graph with the configured tape loss. It needs a tape-differentiable loss: substituting one
    /// would train a different objective than the caller configured.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        EnsureDefaultAdjacencyForInput(input);
        if (_lossFunction is not LossFunctionBase<T> tapeLoss)
            throw new InvalidOperationException(
                $"GraphClassificationModel tape-based training requires a LossFunctionBase<T> (one that "
                + $"implements ComputeTapeLoss); the configured loss '{_lossFunction.GetType().Name}' is "
                + "not tape-differentiable. Supply a LossFunctionBase<T>-derived loss such as CrossEntropyWithLogitsLoss.");
        var adjacency = _cachedAdjacencyMatrix ?? throw new InvalidOperationException(
            "Adjacency matrix must be set before training. Call SetAdjacencyMatrix() first.");
        return GraphTrainingObjective(input, adjacency, target, Forward, tapeLoss);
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
                ["NetworkType"] = "GraphClassificationModel",
                ["InputFeatures"] = InputFeatures,
                ["NumClasses"] = NumClasses,
                ["HiddenDim"] = HiddenDim,
                ["EmbeddingDim"] = EmbeddingDim,
                ["NumGnnLayers"] = NumGnnLayers,
                ["DropoutRate"] = DropoutRate,
                ["PoolingType"] = _poolingType.ToString()
            }
        };
    }

    #endregion
}
