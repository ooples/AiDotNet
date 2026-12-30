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
/// Implements a complete neural network model for link prediction tasks on graphs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// Link prediction predicts whether edges should exist between node pairs using:
/// - Node features
/// - Graph structure
/// - Learned node embeddings
/// </para>
/// <para><b>For Beginners:</b> This model predicts connections between nodes.
///
/// **How it works:**
///
/// 1. **Encode**: Learn embeddings for all nodes using GNN layers
///    ```
///    Input: Node features + Graph structure
///    Process: Stack of graph conv layers
///    Output: Node embeddings [num_nodes, embedding_dim]
///    ```
///
/// 2. **Decode**: Score node pairs to predict edges
///    ```
///    Input: Node pair (i, j)
///    Compute: score = f(embedding[i], embedding[j])
///    Common functions:
///    - Dot product: z_i * z_j
///    - Concatenation + MLP: MLP([z_i || z_j])
///    - Distance-based: -||z_i - z_j||^2
///    ```
///
/// 3. **Train**: Learn to score existing edges high, non-existing edges low
///
/// **Example:**
/// ```
/// Friend recommendation:
/// - Encode users as embeddings using friend network
/// - For user pair (Alice, Bob):
///   * Compute score from their embeddings
///   * High score -> Likely to be friends
///   * Low score -> Unlikely to be friends
/// ```
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a link prediction model for graph edge prediction
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
///     inputSize: 16,   // node feature dimension
///     outputSize: 2);  // number of classes (e.g. toxic / non-toxic)
///
/// // Prepare graph data
/// var adjacency = new Tensor&lt;float&gt;(new[] { 100, 100 }); // 100-node graph
/// var nodeFeatures = new Tensor&lt;float&gt;(new[] { 100, 16 });
///
/// // Predict edge likelihood between node pairs
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new LinkPredictionModel&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var scores = result.Predict(nodeFeatures);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
// LinkPredictionModel IS a graph neural network (it requires an adjacency matrix), so it must carry the
// GraphNetwork category like its siblings GraphClassificationModel / NodeClassificationModel. Without it the
// test scaffold classified it as a generic NN and exercised it through the non-graph test base, which never
// enables the implicit-identity adjacency — so every Predict/Train threw "Adjacency matrix must be set".
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Variational Graph Auto-Encoders",
    "https://arxiv.org/abs/1611.07308",
    Year = 2016,
    Authors = "Thomas N. Kipf, Max Welling")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.01,
                Source = "Kipf and Welling 2016 (VGAE), Sec. 2 (Experiments on link prediction): Adam, lr 0.01, 200 iterations. Verified against the paper.")]
public partial class LinkPredictionModel<T> : GraphModelLayoutBase<T>
{
    private readonly LinkPredictionOptions _options;

    private readonly ILossFunction<T> _lossFunction;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly LinkPredictionDecoder _decoderType;
    // [Scratch], matching GraphClassificationModel and NodeClassificationModel, which hold the
    // identically named field for the identical purpose. As [Buffer] it was nullable with no
    // initializer, which the generator reads as fit-produced and gives ParameterAvailability.Fit --
    // so the registry refused to report parameters at all until the model was "fit", and the graph's
    // own [numNodes, numNodes] width landed in GetParameters() while ParameterCount omitted it.
    // Neither is true of this member: it caches the adjacency the CALLER supplied, and #1593 made
    // supplying it the model's contract (the strict PyTorch-Geometric behaviour), so there is
    // nothing here for a checkpoint to carry.
    [Scratch]
    private Tensor<T>? _cachedAdjacencyMatrix;
    // Opt-in (EnableImplicitIdentityAdjacency): mirrors the GraphConvolutionalLayer
    // implicitIdentityWhenUnset ctor flag at the model level. Default is strict (throw on a
    // missing graph); when enabled, Predict/Train build an identity sized to the input.
    private bool _implicitIdentityWhenUnset;
    // Tracks whether _cachedAdjacencyMatrix came from EnsureDefaultAdjacencyForInput
    // (auto-inferred identity) vs an explicit SetAdjacencyMatrix call. Explicit
    // matrices are sticky — caller knows the graph; auto-inferred ones must be
    // regenerated whenever the input node count changes (same contract as
    // GraphClassificationModel / NodeClassificationModel).
    private bool _usesFallbackAdjacency;
    [Scratch]
    [KeepsActivation("Cached node embeddings from Forward used by PredictLink")]
    private Tensor<T>? _nodeEmbeddings;


    /// <summary>
    /// Gets the number of input features per node.
    /// </summary>
    public int InputFeatures { get; }

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    public int EmbeddingDim { get; }

    /// <summary>
    /// Gets the hidden dimension size.
    /// </summary>
    public int HiddenDim { get; }

    /// <summary>
    /// Gets the number of GNN layers.
    /// </summary>
    public int NumLayers { get; }

    /// <summary>
    /// Gets the dropout rate for regularization.
    /// </summary>
    public double DropoutRate { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="LinkPredictionModel{T}"/> class.
    /// </summary>
    /// <param name="architecture">The neural network architecture defining input/output sizes and layers.</param>
    /// <param name="hiddenDim">Hidden dimension for intermediate layers (default: 64).</param>
    /// <param name="embeddingDim">Dimension of node embeddings (default: 32).</param>
    /// <param name="numLayers">Number of graph convolutional layers (default: 2).</param>
    /// <param name="dropoutRate">Dropout rate for regularization (default: 0.5).</param>
    /// <param name="decoderType">Method for combining node embeddings into edge scores.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping (default: 1.0).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creating a link prediction model:
    ///
    /// ```csharp
    /// // Create architecture for friend prediction
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     InputType.OneDimensional,
    ///     NeuralNetworkTaskType.BinaryClassification,
    ///     NetworkComplexity.Simple,
    ///     // User features
    ///     outputSize: 1);    // Edge score
    ///
    /// // Create model with default layers
    /// var model = new LinkPredictionModel&lt;double&gt;(architecture);
    ///
    /// // Train on link prediction task
    /// var history = model.TrainOnTask(task, epochs: 100, learningRate: 0.01);
    /// ```
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public LinkPredictionModel()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.BinaryClassification,
            inputSize: 128,
            outputSize: 1))
    {
    }

    public LinkPredictionModel(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        LinkPredictionOptions? options = null)
        : this(options ?? new LinkPredictionOptions(), architecture, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    private LinkPredictionModel(
        LinkPredictionOptions options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, lossFunction ?? new BinaryCrossEntropyWithLogitsLoss<T>(), options.MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        InputFeatures = architecture.InputSize;
        EmbeddingDim = options.EmbeddingDim;
        HiddenDim = options.HiddenDim;
        NumLayers = options.NumLayers;
        DropoutRate = options.DropoutRate;
        _decoderType = options.DecoderType;

        // The outputs are raw scores (the graph autoencoder scores an edge as sigmoid(z_i . z_j)), so the default
        // takes logits. Probability-space BinaryCrossEntropyLoss clamps its input to [eps, 1 - eps]: whenever every
        // output fell outside (0, 1), as one random initialisation in about twelve did, its gradient was exactly zero
        // and training never moved the weights.
        _lossFunction = lossFunction ?? new BinaryCrossEntropyWithLogitsLoss<T>();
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
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            // Create default link prediction encoder layers using LayerHelper
            Layers.AddRange(LayerHelper<T>.CreateDefaultLinkPredictionLayers(
                Architecture, HiddenDim, EmbeddingDim, NumLayers, DropoutRate));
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
    /// Default-of-last-resort adjacency: when no explicit matrix was set, fall back to the
    /// IDENTITY graph so scaffold invariants stay well-defined — per Kipf &amp; Welling 2017 §2,
    /// with <c>A = I</c> the GCN encoder degenerates to a per-node dense transform. Production
    /// callers SHOULD still call <see cref="SetAdjacencyMatrix"/> with the real graph structure.
    /// Brings this model in line with the documented contract its siblings
    /// (GraphClassificationModel / NodeClassificationModel) already implement.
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
        int numNodes = input.Rank >= 2 ? input.Shape[input.Rank - 2] : input.Shape[0];

        // Explicit matrices (from SetAdjacencyMatrix) are sticky. Auto-inferred ones must be
        // regenerated when the input node count changes — otherwise the first inferred identity
        // becomes stuck model state for a later differently-sized graph.
        if (_cachedAdjacencyMatrix is not null
            && (!_usesFallbackAdjacency || _cachedAdjacencyMatrix.Shape[0] == numNodes))
        {
            return;
        }

        SetAdjacencyMatrix(Engine.TensorEye<T>(numNodes));
        _usesFallbackAdjacency = true;
    }

    /// <summary>
    /// Performs a forward pass through the encoder network.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor [num_nodes, input_features].</param>
    /// <returns>Node embeddings [num_nodes, embedding_dim].</returns>
    public Tensor<T> Forward(Tensor<T> nodeFeatures)
    {
        if (_cachedAdjacencyMatrix is null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set before forward pass. Call SetAdjacencyMatrix() first.");
        }

        // Encode: Pass through GNN layers to get node embeddings
        var current = nodeFeatures;
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        _nodeEmbeddings = current;
        return current;
    }

    /// <summary>
    /// Computes edge scores for given node pairs.
    /// </summary>
    /// <param name="edges">Edge tensor of shape [num_edges, 2] where each row is [source, target].</param>
    /// <returns>Edge scores of shape [num_edges].</returns>
    public Tensor<T> PredictEdges(Tensor<T> edges)
    {
        if (_nodeEmbeddings is null)
        {
            throw new InvalidOperationException(
                "Must call Forward() to compute node embeddings before predicting edges.");
        }

        int numEdges = edges.Shape[0];
        if (numEdges == 0)
        {
            return new Tensor<T>([0]);
        }

        var sourceEmb = GatherEmbeddings(EdgeEndpoints(edges, 0));
        var targetEmb = GatherEmbeddings(EdgeEndpoints(edges, 1));

        return ScoreRows(sourceEmb, targetEmb);
    }

    private Tensor<T> ScoreRows(Tensor<T> sourceEmb, Tensor<T> targetEmb)
        => _decoderType switch
        {
            LinkPredictionDecoder.CosineSimilarity => CosineSimilarityRows(sourceEmb, targetEmb),
            LinkPredictionDecoder.Distance => Engine.TensorNegate(
                Engine.TensorSqrt(Engine.TensorAddScalar(RowSums(SquaredDifference(sourceEmb, targetEmb)), NumOps.FromDouble(1e-12)))),
            // Hadamard decoding sums the element-wise product, which is the dot product
            _ => RowSums(Engine.TensorMultiply(sourceEmb, targetEmb))
        };

    /// <summary>
    /// Node indices in one column of an edge tensor, rounded to the nearest integer.
    /// </summary>
    private Tensor<int> EdgeEndpoints(Tensor<T> edges, int column)
    {
        int numEdges = edges.Shape[0];
        return Engine.TensorRound(Engine.TensorNarrow(edges, 1, column, 1)).Reshape(numEdges).Cast<int>();
    }

    /// <summary>
    /// Embedding rows [count, EmbeddingDim] of the given nodes.
    /// </summary>
    private Tensor<T> GatherEmbeddings(Tensor<int> nodes)
    {
        if (_nodeEmbeddings is null) throw new InvalidOperationException("Embeddings not computed.");

        var table = Engine.TensorNarrow(_nodeEmbeddings, 1, 0, EmbeddingDim);
        return Engine.TensorIndexSelect(table, nodes, 0);
    }

    private Tensor<T> RowSums(Tensor<T> rows) => Engine.ReduceSum(rows, [1], keepDims: false);

    private Tensor<T> SquaredDifference(Tensor<T> a, Tensor<T> b)
    {
        var diff = Engine.TensorSubtract(a, b);
        return Engine.TensorMultiply(diff, diff);
    }

    /// <summary>
    /// Row-wise cosine similarity clamped to [-1, 1], or 0 where ||a|| * ||b|| is not above 1e-10.
    /// </summary>
    private Tensor<T> CosineSimilarityRows(Tensor<T> a, Tensor<T> b)
    {
        var dot = RowSums(Engine.TensorMultiply(a, b));
        var denom = Engine.TensorMultiply(
            SafeLength(RowSums(Engine.TensorMultiply(a, a))),
            SafeLength(RowSums(Engine.TensorMultiply(b, b))));
        return CosineScore(dot, denom);
    }

    // Mask before taking the square root so the zero-vector gradient never divides by zero.
    private Tensor<T> SafeLength(Tensor<T> squares)
    {
        var positive = Engine.TensorGreaterThan(squares, NumOps.Zero);
        var safe = Engine.TensorWhere(positive, squares, Engine.TensorFullLike(squares, NumOps.One));
        return Engine.TensorWhere(positive, Engine.TensorSqrt(safe), Engine.TensorZerosLike(squares));
    }

    // Keep the historical product threshold for inference, sampled pairs and the complete graph.
    private Tensor<T> CosineScore(Tensor<T> dot, Tensor<T> denom)
    {
        var valid = Engine.TensorGreaterThan(denom, NumOps.FromDouble(1e-10));
        var safe = Engine.TensorWhere(valid, denom, Engine.TensorFullLike(denom, NumOps.One));
        var cosine = Engine.TensorClamp(Engine.TensorDivide(dot, safe), NumOps.FromDouble(-1.0), NumOps.One);
        return Engine.TensorWhere(valid, cosine, Engine.TensorZerosLike(dot));
    }

    /// <summary>Trains on the supplied pairs with the configured optimizer and its schedule.</summary>
    public Dictionary<string, List<double>> TrainOnTask(LinkPredictionTask<T> task, int epochs)
        => TrainPairs(task, epochs);

    /// <summary>Trains on the supplied pairs at a fixed rate for this call, preserving optimizer state.</summary>
    public Dictionary<string, List<double>> TrainOnTask(
        LinkPredictionTask<T> task,
        int epochs,
        double learningRate = 0.01)
    {
        if (!(learningRate > 0) || double.IsInfinity(learningRate))
            throw new ArgumentOutOfRangeException(nameof(learningRate), "The learning rate must be finite and positive.");
        if (_optimizer is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer)
            throw new NotSupportedException("This optimizer cannot override its schedule. Omit the learning rate to use its configured rate.");
        var restore = optimizer.UseConstantLearningRate(learningRate);
        try
        {
            return TrainPairs(task, epochs);
        }
        finally
        {
            restore();
        }
    }

    private Dictionary<string, List<double>> TrainPairs(LinkPredictionTask<T> task, int epochs)
    {
        if (task.Graph.AdjacencyMatrix is null)
        {
            throw new ArgumentException("Task graph must have an adjacency matrix.");
        }

        SetAdjacencyMatrix(task.Graph.AdjacencyMatrix);

        var history = new Dictionary<string, List<double>>
        {
            ["train_loss"] = new List<double>(),
            ["val_auc"] = new List<double>()
        };

        // Positive edges carry the label 1 and negative ones 0.
        int positives = task.TrainPosEdges.Shape[0], negatives = task.TrainNegEdges.Shape[0];
        var labelParts = new List<Tensor<T>>(2);
        var edgeParts = new List<Tensor<T>>(2);
        if (positives > 0)
        {
            labelParts.Add(Tensor<T>.CreateDefault(new[] { positives }, NumOps.One));
            edgeParts.Add(task.TrainPosEdges);
        }

        if (negatives > 0)
        {
            labelParts.Add(new Tensor<T>(new[] { negatives }));
            edgeParts.Add(task.TrainNegEdges);
        }

        if (edgeParts.Count == 0)
            throw new ArgumentException("The task has no training edges, so there is nothing to learn from.", nameof(task));
        var labels = Engine.TensorConcatenate(labelParts.ToArray(), 0);
        var trainEdges = Engine.TensorConcatenate(edgeParts.ToArray(), 0);
        var pairs = new ScoredPairs(EdgeEndpoints(trainEdges, 0), EdgeEndpoints(trainEdges, 1));

        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                BuildCancellation.ThrowIfRequested();
                // One step of the model's own optimizer on the loss of the scored pairs, whose gradient reaches the encoder
                // through the embeddings.
                _taskPairs = pairs;
                try
                {
                    Train(task.Graph.NodeFeatures, labels);
                }
                finally
                {
                    _taskPairs = null;
                }

                // Record metrics from a clean inference-mode forward pass.
                SetTrainingMode(false);
                Forward(task.Graph.NodeFeatures);
                history["train_loss"].Add(ComputeBCELoss(PredictEdges(task.TrainPosEdges), PredictEdges(task.TrainNegEdges)));
                if (task.ValPosEdges.Shape[0] > 0)
                {
                    history["val_auc"].Add(ComputeAUC(PredictEdges(task.ValPosEdges), PredictEdges(task.ValNegEdges)));
                }
            }
        }
        finally
        {
            SetTrainingMode(false);
        }
        return history;
    }

    /// <summary>
    /// Evaluates the model on test edges.
    /// </summary>
    public double EvaluateOnTask(LinkPredictionTask<T> task)
    {
        if (task.Graph.AdjacencyMatrix is not null)
        {
            SetAdjacencyMatrix(task.Graph.AdjacencyMatrix);
        }

        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        Forward(task.Graph.NodeFeatures);

        var testPosScores = PredictEdges(task.TestPosEdges);
        var testNegScores = PredictEdges(task.TestNegEdges);

        return ComputeAUC(testPosScores, testNegScores);
    }

    /// <summary>The node pairs <see cref="TrainOnTask"/> scores, numbered so that every set gets a compiled step of its own.</summary>
    private sealed class ScoredPairs
    {
        private static int _created;

        public ScoredPairs(Tensor<int> sources, Tensor<int> targets)
        {
            Sources = sources;
            Targets = targets;
            Number = System.Threading.Interlocked.Increment(ref _created);
        }

        public Tensor<int> Sources { get; }
        public Tensor<int> Targets { get; }
        public int Number { get; }
    }

    // The pairs of the current TrainOnTask step; null outside it.
    private ScoredPairs? _taskPairs;

    /// <summary>Whether the target labels every pair of nodes: <c>[nodes, nodes]</c> for each graph of the input.</summary>
    private static bool LabelsEveryPair(Tensor<T> input, Tensor<T> target)
    {
        if (input.Rank is not (2 or 3) || target.Rank < 2) return false;
        int nodes = input.Shape[input.Rank - 2];
        long graphs = input.Rank == 3 ? input.Shape[0] : 1;
        return target.Shape[target.Rank - 1] == nodes && target.Shape[target.Rank - 2] == nodes
            && target.Length == graphs * nodes * nodes;
    }

    /// <summary>
    /// The decoder's scores of all pairs of nodes, <c>[..., nodes, nodes]</c>, from the embeddings <c>[..., nodes, dim]</c>.
    /// Entry (i, j) is what <see cref="PredictEdges"/> gives for the edge (i, j).
    /// </summary>
    private Tensor<T> ScoreEveryPair(Tensor<T> embeddings)
    {
        bool oneGraph = embeddings.Rank == 2;
        var z = DecoderInput(embeddings);
        int nodes = z.Shape[z.Rank - 2], graphs = oneGraph ? 1 : z.Shape[0];
        z = Engine.Reshape(z, new[] { graphs, nodes, z.Shape[z.Rank - 1] });
        Tensor<T> scores;
        if (_decoderType == LinkPredictionDecoder.Distance)
        {
            // Subtract before squaring. The Gram identity loses the small residual of nearby
            // embeddings. Accumulate one feature at a time to avoid a [graphs,nodes,nodes,dim] tensor.
            Tensor<T> PerFeature(int feature)
            {
                var column = Engine.TensorNarrow(z, 2, feature, 1).Contiguous();
                return SquaredDifference(column, Engine.TensorPermute(column, new[] { 0, 2, 1 }));
            }

            var distSq = PerFeature(0);
            for (int d = 1; d < z.Shape[2]; d++)
                distSq = Engine.TensorAdd(distSq, PerFeature(d));
            scores = Engine.TensorNegate(Engine.TensorSqrt(Engine.TensorAddScalar(distSq, NumOps.FromDouble(1e-12))));
        }
        else
        {
            scores = Engine.BatchMatMul(z, Engine.TensorPermute(z, new[] { 0, 2, 1 }));
            if (_decoderType == LinkPredictionDecoder.CosineSimilarity)
            {
                var squares = Engine.ReduceSum(Engine.TensorMultiply(z, z), new[] { 2 }, keepDims: true);
                var lengths = SafeLength(squares);
                var products = Engine.BatchMatMul(lengths, Engine.TensorPermute(lengths, new[] { 0, 2, 1 }));
                scores = CosineScore(scores, products);
            }
        }

        return oneGraph ? Engine.Reshape(scores, new[] { nodes, nodes }) : scores;
    }

    /// <summary>The decoder's score of each given pair, <c>[pairs]</c>, from the embeddings <c>[nodes, dim]</c>.</summary>
    private Tensor<T> ScorePairs(Tensor<T> embeddings, ScoredPairs pairs)
    {
        var z = DecoderInput(embeddings);
        var sources = Engine.TensorIndexSelect(z, pairs.Sources, 0);
        var targets = Engine.TensorIndexSelect(z, pairs.Targets, 0);
        return ScoreRows(sources, targets);
    }

    private Tensor<T> DecoderInput(Tensor<T> embeddings)
    {
        // PredictEdges reads the first EmbeddingDim columns, which matters for wider custom layers.
        int last = embeddings.Rank - 1;
        return embeddings.Shape[last] > EmbeddingDim
            ? Engine.TensorNarrow(embeddings, last, 0, EmbeddingDim)
            : embeddings;
    }

    private double ComputeBCELoss(Tensor<T> posScores, Tensor<T> negScores)
    {
        int numPos = posScores.Shape[0];
        int numNeg = negScores.Shape[0];
        double loss = 0.0;
        T one = NumOps.One;
        T epsilon = NumOps.FromDouble(1e-10);

        // Vectorized computation for positive scores: loss = -log(sigmoid(score))
        if (numPos > 0)
        {
            // sigmoid(x) = 1 / (1 + exp(-x))
            // -log(sigmoid(x)) = log(1 + exp(-x))
            var negPosScores = Engine.TensorMultiplyScalar(posScores, NumOps.FromDouble(-1.0));
            var expNegPos = Engine.TensorExp(negPosScores);
            var onePlusExp = Engine.TensorAddScalar(expNegPos, one);
            var clamped = Engine.TensorClamp(onePlusExp, epsilon, NumOps.FromDouble(1e10));
            var logValues = Engine.TensorLog(clamped);
            T posLoss = Engine.TensorSum(logValues);
            loss += NumOps.ToDouble(posLoss);
        }

        // Vectorized computation for negative scores: loss = -log(1 - sigmoid(score))
        if (numNeg > 0)
        {
            // 1 - sigmoid(x) = exp(-x) / (1 + exp(-x)) = 1 / (1 + exp(x))
            // -log(1 - sigmoid(x)) = log(1 + exp(x))
            var expNeg = Engine.TensorExp(negScores);
            var onePlusExp = Engine.TensorAddScalar(expNeg, one);
            var clamped = Engine.TensorClamp(onePlusExp, epsilon, NumOps.FromDouble(1e10));
            var logValues = Engine.TensorLog(clamped);
            T negLoss = Engine.TensorSum(logValues);
            loss += NumOps.ToDouble(negLoss);
        }

        return (numPos + numNeg) > 0 ? loss / (numPos + numNeg) : 0.0;
    }

    private double ComputeAUC(Tensor<T> posScores, Tensor<T> negScores)
    {
        int numPos = posScores.Shape[0];
        int numNeg = negScores.Shape[0];
        if (numPos == 0 || numNeg == 0)
        {
            return 0.5;
        }

        long correctRankings = CountCorrectRankings(posScores, negScores, MaxAucPairsPerBlock);
        return (double)correctRankings / ((long)numPos * numNeg);
    }

    /// <summary>
    /// Largest [positives, negatives] comparison block <see cref="ComputeAUC"/> materialises at once.
    /// </summary>
    private const int MaxAucPairsPerBlock = 1 << 20;

    /// <summary>
    /// Number of (positive, negative) pairs where the positive edge scores strictly higher.
    /// </summary>
    /// <remarks>
    /// The positives are compared in blocks of at most <paramref name="maxPairsPerBlock"/> pairs, so the
    /// comparison never allocates the whole [numPos, numNeg] grid: a few thousand validation edges on each
    /// side would otherwise cost gigabytes per epoch where the pairwise loop it replaced allocated nothing,
    /// and the pair count is kept in a long because numPos * numNeg passes int.MaxValue at 46341 edges a side.
    /// </remarks>
    internal static long CountCorrectRankings(Tensor<T> posScores, Tensor<T> negScores, int maxPairsPerBlock)
    {
        if (maxPairsPerBlock < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxPairsPerBlock));
        }

        var engine = AiDotNetEngine.Current;
        int numPos = posScores.Shape[0];
        int numNeg = negScores.Shape[0];
        if (numPos == 0 || numNeg == 0)
        {
            return 0;
        }

        int blockRows = Math.Max(1, maxPairsPerBlock / numNeg);
        var negRow = negScores.Contiguous().Reshape(1, numNeg);
        long correct = 0;
        for (int start = 0; start < numPos; start += blockRows)
        {
            int rows = Math.Min(blockRows, numPos - start);
            var pairShape = new[] { rows, numNeg };
            var pos = engine.TensorBroadcastTo(
                engine.TensorNarrow(posScores, 0, start, rows).Contiguous().Reshape(rows, 1), pairShape);
            var neg = engine.TensorBroadcastTo(negRow, pairShape);
            correct += engine.TensorCountNonzero(engine.TensorGreaterThan(pos, neg));
        }

        return correct;
    }

    #region Abstract Method Implementations

    /// <summary>
    /// Makes a prediction using the trained network.
    /// </summary>
    /// <param name="input">The input tensor containing node features.</param>
    /// <returns>The node embeddings tensor.</returns>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        EnsureDefaultAdjacencyForInput(input);

        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }

        return Forward(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Link prediction trains on scored pairs of nodes. The target holds one label per pair, 1 for a link and 0 for none:
    /// <c>[nodes, nodes]</c> for features <c>[nodes, features]</c>, and <c>[graphs, nodes, nodes]</c> for
    /// <c>[graphs, nodes, features]</c>, the form the model builder needs because it splits and batches along the first
    /// axis. The decoder scores every pair (the reconstruction term of Kipf and Welling 2016), and the loss of the scores
    /// trains the encoder. <see cref="TrainOnTask"/> scores the task's own pairs instead.
    /// </para>
    /// <para>
    /// A target with the shape of the embeddings that <c>Predict</c> returns is fitted by the embeddings themselves. Any
    /// other target is refused. The loss must be tape-differentiable: substituting one would train a different objective
    /// than the caller configured.
    /// </para>
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        EnsureDefaultAdjacencyForInput(input);
        if (_lossFunction is not LossFunctionBase<T> tapeLoss)
            throw new InvalidOperationException(
                $"LinkPredictionModel tape-based training requires a LossFunctionBase<T> (one that "
                + $"implements ComputeTapeLoss); the configured loss '{_lossFunction.GetType().Name}' is "
                + "not tape-differentiable. Supply a LossFunctionBase<T>-derived loss such as BinaryCrossEntropyWithLogitsLoss.");
        var adjacency = _cachedAdjacencyMatrix ?? throw new InvalidOperationException(
            "Adjacency matrix must be set before training. Call SetAdjacencyMatrix() first.");
        if (_taskPairs is { } pairs)
        {
            return new[]
            {
                new Training.TrainingObjective<T>(
                    new[] { input, adjacency, target },
                    data =>
                    {
                        using var stepGraph = NeuralNetworks.Layers.GraphStepAdjacency<T>.Enter(data[1]);
                        SetGraphLayerAdjacency(data[1]);
                        return tapeLoss.ComputeTapeLoss(ScorePairs(Forward(data[0]), pairs), data[2]);
                    })
                {
                    Settings = $"pairs {pairs.Number}",
                    Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                    AfterStep = () => SetGraphLayerAdjacency(adjacency),
                },
            };
        }

        if (LabelsEveryPair(input, target))
        {
            return GraphTrainingObjective(
                input, adjacency, PairLabels(input, target), features => ScoreEveryPair(Forward(features)), tapeLoss);
        }

        return GraphTrainingObjective(input, adjacency, target, features =>
        {
            var embeddings = Forward(features);
            if (embeddings.Length != target.Length)
                throw new ArgumentException(
                    $"LinkPredictionModel trains on one label per pair of nodes, [nodes, nodes] or [graphs, nodes, nodes]; got a target of "
                    + $"[{string.Join(", ", target.Shape.ToArray())}] for features of [{string.Join(", ", input.Shape.ToArray())}].",
                    nameof(target));
            return embeddings;
        }, tapeLoss);
    }

    // The labels in the shape of the scores.
    private Tensor<T> PairLabels(Tensor<T> input, Tensor<T> target)
    {
        int nodes = input.Shape[input.Rank - 2];
        return target.Rank == input.Rank
            ? target
            : Engine.Reshape(target, input.Rank == 2 ? new[] { nodes, nodes } : new[] { input.Shape[0], nodes, nodes });
    }

    /// <inheritdoc/>
    private protected override T HeldOutObjective(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss)
    {
        EnsureDefaultAdjacencyForInput(input);
        return LabelsEveryPair(input, target) && loss is LossFunctionBase<T> tapeLoss
            ? EvaluateOnTrainingForward(input, embeddings =>
                tapeLoss.ComputeTapeLoss(ScoreEveryPair(embeddings), PairLabels(input, target)))
            : base.HeldOutObjective(input, target, loss);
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
                ["NetworkType"] = "LinkPredictionModel",
                ["InputFeatures"] = InputFeatures,
                ["EmbeddingDim"] = EmbeddingDim,
                ["HiddenDim"] = HiddenDim,
                ["NumLayers"] = NumLayers,
                ["DropoutRate"] = DropoutRate,
                ["DecoderType"] = _decoderType.ToString()
            }
        };
    }

    #endregion
}
