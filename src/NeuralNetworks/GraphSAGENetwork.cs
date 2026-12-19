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
public partial class GraphSAGENetwork<T> : GraphModelLayoutBase<T>
{
    private readonly GraphSAGEOptions _options;

    /// <summary>
    /// The loss function used to calculate the error between predicted and expected outputs.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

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
               lossFunction ?? new MeanSquaredErrorLoss<T>(),
               options.MaxGradNorm)
    {
        options.Validate();
        _options = options;
        Options = _options;
        AggregatorType = _options.AggregatorType;
        Normalize = _options.Normalize;
        HiddenDim = 64; // Default hidden dimension
        NumLayers = _options.NumLayers;
        DropoutRate = _options.DropoutRate;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        var adamOpts = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = 0.001,
            LearningRateScheduler = learningRateScheduler ?? new ExponentialLRScheduler(
                baseLearningRate: 0.001, gamma: 0.99),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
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
            // Graph networks need per-node activation, not global softmax.
            // Filter out trailing SoftmaxActivation.
            foreach (var layer in LayerHelper<T>.CreateDefaultGraphSAGELayers(
                Architecture, AggregatorType, NumLayers, Normalize))
            {
                if (layer is ActivationLayer<T>)
                    continue;
                Layers.Add(layer);
            }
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
        _cachedAdjacencyMatrix = adjacencyMatrix;

        // Set adjacency matrix on all graph layers
        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
            {
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
            }
        }

        // Forward through all layers
        Tensor<T> output = nodeFeatures;
        foreach (var layer in Layers)
        {
            output = layer.Forward(output);
        }

        return output;
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Trains the GraphSAGE network on graph-structured data.
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor of shape [numNodes, inputFeatures].</param>
    /// <param name="adjacencyMatrix">Adjacency matrix of shape [numNodes, numNodes].</param>
    /// <param name="labels">Label tensor for supervised learning.</param>
    /// <param name="trainMask">Optional boolean mask indicating which nodes to train on.</param>
    /// <param name="epochs">Number of training epochs (default: 200).</param>
    /// <param name="learningRate">
    /// The default (0.01) trains with the model's configured optimizer as it stands: the one passed to the
    /// constructor, or the paper's Adam at 0.001 with its exponential schedule. Any other value trains this call with
    /// a fresh Adam at exactly that rate and no schedule (the GraphAttentionNetwork convention).
    /// </param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Training GraphSAGE on graph data:
    ///
    /// GraphSAGE learns to aggregate neighbor information through training.
    /// The aggregation functions become better at combining relevant features
    /// to produce informative node representations.
    ///
    /// **Training tips:**
    /// - Use Mean aggregator for most tasks (stable, effective)
    /// - Use MaxPool for graphs where individual features are important
    /// - L2 normalization helps with training stability
    /// - Higher learning rates (0.01) often work well for GraphSAGE
    /// </para>
    /// </remarks>
    public void TrainOnGraph(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        bool[]? trainMask = null,
        int epochs = 200,
        double learningRate = 0.01)
    {
        if (nodeFeatures is null) throw new ArgumentNullException(nameof(nodeFeatures));
        if (adjacencyMatrix is null) throw new ArgumentNullException(nameof(adjacencyMatrix));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (learningRate <= 0 || double.IsNaN(learningRate) || double.IsInfinity(learningRate))
            throw new ArgumentOutOfRangeException(nameof(learningRate));

        // The full-batch step goes through the tape (forward, loss, backward, configured optimizer), as
        // GraphAttentionNetwork.TrainOnGraph does. It used to run the forward and the loss gradient and then call
        // UpdateParameters with no backward pass, which threw on every GraphSAGE layer (#3091).
        SetAdjacencyMatrix(adjacencyMatrix);

        // The mask selects the loss rows (MaskedRowLoss), so a held-out node is not on the tape at all; the forward
        // still runs over the whole graph, which is how the training nodes aggregate from it.
        LossFunctionBase<T>? maskedLoss = null;
        if (trainMask is not null)
        {
            if (labels.Rank < 2 || trainMask.Length != labels.Shape[0])
                throw new ArgumentException("The training mask must contain one entry per labeled node.", nameof(trainMask));
            // The active loss (LossFunction), not the constructor's: SetLossFunction may have replaced it, and
            // wrapping the constructor's loss would train a different objective even under an all-true mask.
            maskedLoss = MaskRows(LossFunction, trainMask);
        }

        var trainingOptimizer = ResolveGraphTrainingOptimizer(learningRate);
        var originalLoss = LossFunction;
        if (maskedLoss is not null)
            LossFunction = maskedLoss;

        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                SetTrainingMode(true);
                try
                {
                    TrainWithTape(nodeFeatures, labels, trainingOptimizer);
                }
                finally
                {
                    SetTrainingMode(false);
                }
            }
        }
        finally
        {
            LossFunction = originalLoss;
        }
    }

    /// <summary>
    /// Wraps <paramref name="loss"/> so only the rows <paramref name="mask"/> selects reach the tape.
    /// </summary>
    private static LossFunctionBase<T> MaskRows(ILossFunction<T> loss, bool[] mask)
    {
        if (loss is not LossFunctionBase<T> maskableLoss)
        {
            throw new InvalidOperationException(
                "Masked graph training needs a loss derived from LossFunctionBase<T> so the held-out rows can be " +
                $"excluded from the tape; '{loss.GetType().Name}' does not derive from it.");
        }

        return new MaskedRowLoss<T>(maskableLoss, mask);
    }

    /// <summary>
    /// The optimizer a graph training call steps with: the configured optimizer at the methods' default learning
    /// rate, otherwise Adam at the requested rate (the GraphAttentionNetwork convention).
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> ResolveGraphTrainingOptimizer(double learningRate)
        => Math.Abs(learningRate - 0.01) < 1e-15
            ? _optimizer
            : new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = learningRate, UseAMSGrad = false });

    /// <summary>
    /// Performs mini-batch training using neighbor sampling for scalability.
    /// </summary>
    /// <param name="nodeFeatures">Full node feature tensor.</param>
    /// <param name="adjacencyMatrix">Full adjacency matrix.</param>
    /// <param name="labels">Label tensor for supervised learning.</param>
    /// <param name="trainIndices">Indices of training nodes.</param>
    /// <param name="batchSize">Number of nodes per batch (default: 512).</param>
    /// <param name="epochs">Number of training epochs (default: 200).</param>
    /// <param name="learningRate">
    /// The default (0.01) trains with the model's configured optimizer as it stands: the one passed to the
    /// constructor, or the paper's Adam at 0.001 with its exponential schedule. Any other value trains this call with
    /// a fresh Adam at exactly that rate and no schedule (the GraphAttentionNetwork convention).
    /// </param>
    /// <param name="numSamples">Number of neighbors to sample per layer (default: 25).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Mini-batch training for large graphs:
    ///
    /// For very large graphs, training on all nodes at once is infeasible.
    /// Mini-batch training with neighbor sampling makes GraphSAGE scalable:
    ///
    /// **How it works:**
    /// 1. Sample a batch of target nodes
    /// 2. For each target, sample a subset of neighbors
    /// 3. Compute representations only for sampled subgraph
    /// 4. Update model parameters
    ///
    /// **Benefits:**
    /// - Constant memory usage regardless of graph size
    /// - Can train on graphs with millions of nodes
    /// - Provides regularization through random sampling
    /// </para>
    /// </remarks>
    public void TrainMiniBatch(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        int[] trainIndices,
        int batchSize = 512,
        int epochs = 200,
        double learningRate = 0.01,
        int numSamples = 25)
    {
        if (learningRate <= 0 || double.IsNaN(learningRate) || double.IsInfinity(learningRate))
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        var trainingOptimizer = ResolveGraphTrainingOptimizer(learningRate);
        var random = RandomHelper.CreateSeededRandom(42);

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            // Shuffle training indices
            var shuffled = trainIndices.OrderBy(_ => random.Next()).ToArray();

            for (int batchStart = 0; batchStart < shuffled.Length; batchStart += batchSize)
            {
                int actualBatchSize = Math.Min(batchSize, shuffled.Length - batchStart);
                var batchIndices = shuffled.Skip(batchStart).Take(actualBatchSize).ToArray();

                // Sample subgraph for this batch
                var (sampledFeatures, sampledAdj, sampledLabels, targetRows) = SampleSubgraph(
                    nodeFeatures, adjacencyMatrix, labels, batchIndices, numSamples, random);

                // One tape step on the sampled subgraph (forward, loss, backward, optimizer); it had no backward pass.
                // The forward predicts every sampled node, targets and their neighbours, so the loss is masked to the
                // target rows: the sampled neighbours carry no label of their own here.
                SetAdjacencyMatrix(sampledAdj);
                var originalLoss = LossFunction;
                LossFunction = MaskRows(originalLoss, targetRows);
                SetTrainingMode(true);
                try
                {
                    TrainWithTape(sampledFeatures, sampledLabels, trainingOptimizer);
                }
                finally
                {
                    SetTrainingMode(false);
                    LossFunction = originalLoss;
                }
            }
        }

        // Set layers back to inference mode
        foreach (var layer in Layers)
        {
            layer.SetTrainingMode(false);
        }
    }

    /// <summary>
    /// Samples a subgraph around target nodes for mini-batch training.
    /// </summary>
    private (Tensor<T> features, Tensor<T> adj, Tensor<T> labels, bool[] targetRows) SampleSubgraph(
        Tensor<T> nodeFeatures,
        Tensor<T> adjacencyMatrix,
        Tensor<T> labels,
        int[] targetIndices,
        int numSamples,
        Random random)
    {
        int numFeatures = nodeFeatures.Shape[1];
        int numClasses = labels.Shape[1];
        int numNodes = nodeFeatures.Shape[0];

        // Collect all nodes needed (targets + sampled neighbors)
        var nodesNeeded = new HashSet<int>(targetIndices);

        // Sample neighbors for each layer
        foreach (var target in targetIndices)
        {
            var neighbors = new List<int>();
            for (int j = 0; j < numNodes; j++)
            {
                if (NumOps.GreaterThan(adjacencyMatrix[target, j], NumOps.Zero))
                {
                    neighbors.Add(j);
                }
            }

            // Random sample of neighbors
            var sampled = neighbors.OrderBy(_ => random.Next()).Take(numSamples);
            foreach (var n in sampled)
            {
                nodesNeeded.Add(n);
            }
        }

        var nodeList = nodesNeeded.ToList();
        var nodeMap = new Dictionary<int, int>();
        for (int i = 0; i < nodeList.Count; i++)
        {
            nodeMap[nodeList[i]] = i;
        }

        int subgraphSize = nodeList.Count;

        // Extract features for subgraph
        var sampledFeatures = new Tensor<T>([subgraphSize, numFeatures]);
        for (int i = 0; i < subgraphSize; i++)
        {
            int originalIdx = nodeList[i];
            for (int f = 0; f < numFeatures; f++)
            {
                sampledFeatures[i, f] = nodeFeatures[originalIdx, f];
            }
        }

        // Extract adjacency for subgraph
        var sampledAdj = new Tensor<T>([subgraphSize, subgraphSize]);
        for (int i = 0; i < subgraphSize; i++)
        {
            for (int j = 0; j < subgraphSize; j++)
            {
                int origI = nodeList[i];
                int origJ = nodeList[j];
                sampledAdj[i, j] = adjacencyMatrix[origI, origJ];
            }
        }

        // One label row per sampled node, in the subgraph's row order, so row i of the forward's predictions is
        // compared with node i's label. Only the target rows are marked for the loss; a neighbour's row stays zero.
        var sampledLabels = new Tensor<T>([subgraphSize, numClasses]);
        var targetRows = new bool[subgraphSize];
        foreach (int target in targetIndices)
        {
            int mappedIdx = nodeMap[target];
            targetRows[mappedIdx] = true;
            for (int c = 0; c < numClasses; c++)
            {
                sampledLabels[mappedIdx, c] = labels[target, c];
            }
        }

        return (sampledFeatures, sampledAdj, sampledLabels, targetRows);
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

        // Set adjacency matrix on all graph layers
        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
            {
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
            }
        }

        // Forward through all but the last layer to get embeddings
        Tensor<T> output = nodeFeatures;
        for (int i = 0; i < Layers.Count - 1; i++)
        {
            output = Layers[i].Forward(output);
        }

        return output;
    }

    /// <summary>
    /// Gets the total number of trainable parameters in the network.
    /// </summary>
    public new long GetParameterCount()
    {
        int count = 0;
        foreach (var layer in Layers)
        {
            count += (int)layer.ParameterCount;
        }
        return count;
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

        return Forward(input, adjacencyMatrix);
    }

    private Tensor<T> EnsureAdjacencyMatrix(Tensor<T> input)
    {
        int numNodes = input.Shape[0];

        if (_cachedAdjacencyMatrix != null &&
            _cachedAdjacencyMatrix.Shape[0] == numNodes &&
            _cachedAdjacencyMatrix.Shape[1] == numNodes)
        {
            return _cachedAdjacencyMatrix;
        }

        // Generate fully-connected adjacency matrix
        var adj = new Tensor<T>([numNodes, numNodes]);
        for (int i = 0; i < numNodes; i++)
            for (int j = 0; j < numNodes; j++)
                adj[i, j] = NumOps.One;

        _cachedAdjacencyMatrix = adj;
        return adj;
    }

    /// <summary>
    /// Sets the adjacency matrix for graph operations.
    /// </summary>
    /// <remarks>
    /// The graph layers get it too: <see cref="TrainOnGraph"/> and <see cref="TrainMiniBatch"/> step through
    /// <c>TrainWithTape</c>, whose forward reaches the layers without the <c>Train</c> step hook that installs it.
    /// </remarks>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        _cachedAdjacencyMatrix = adjacencyMatrix;
        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
        }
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
        var adjacencyMatrix = EnsureAdjacencyMatrix(nodes);
        _cachedAdjacencyMatrix = adjacencyMatrix;
        foreach (var layer in Layers)
        {
            if (layer is IGraphConvolutionLayer<T> graphLayer)
                graphLayer.SetAdjacencyMatrix(adjacencyMatrix);
        }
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
