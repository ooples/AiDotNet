using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.LoRA.Adapters;

/// <summary>
/// LoRA adapter for Graph Convolutional layers, enabling parameter-efficient fine-tuning of GNN models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// This adapter enables LoRA (Low-Rank Adaptation) for graph neural network layers.
/// It wraps a graph convolutional layer (GCN, GAT, GraphSAGE, GIN) and adds a low-rank
/// adaptation that can be efficiently trained while keeping the base layer frozen.
/// </para>
/// <para><b>For Beginners:</b> LoRA for GNNs allows you to fine-tune large pre-trained
/// graph neural networks with a fraction of the trainable parameters.
///
/// **Why LoRA for GNNs?**
/// - Pre-trained GNN models can be huge (millions of parameters)
/// - Fine-tuning all parameters requires lots of memory
/// - LoRA learns small "correction" matrices instead
/// - Result: 10-100x fewer trainable parameters
///
/// **How it works:**
/// - Original GNN layer stays frozen (no updates)
/// - LoRA adds two small matrices (A and B) that learn adaptations
/// - Output = original_output + LoRA_correction
/// - Only A and B are trained, saving memory and time
///
/// **Example - Fine-tuning a GNN for drug discovery:**
/// ```csharp
/// // Wrap existing GAT layer with LoRA
/// var gatLayer = new GraphAttentionLayer&lt;double&gt;(128, 64, numHeads: 8);
/// var loraGat = new GraphConvolutionalLoRAAdapter&lt;double&gt;(
///     gatLayer, rank: 8, alpha: 16);
///
/// // Now train only the LoRA parameters
/// var learningRate = 0.001;
/// loraGat.UpdateParameters(learningRate);
///
/// // After training, merge LoRA into original layer
/// var mergedLayer = loraGat.MergeToOriginalLayer();
/// ```
///
/// **Supported base layers:**
/// - GraphConvolutionalLayer (GCN)
/// - GraphAttentionLayer (GAT)
/// - GraphSAGELayer
/// - GraphIsomorphismLayer (GIN)
/// - Any layer implementing IGraphConvolutionLayer
/// </para>
/// </remarks>
[AutoParameters]
public partial class GraphConvolutionalLoRAAdapter<T> : LoRAAdapterBase<T>, IGraphConvolutionLayer<T>, ICompiledBindingSource, IGraphPreparingLayer<T>
{
    /// <summary>
    /// The graph-aware base layer being adapted.
    /// </summary>
    private readonly IGraphConvolutionLayer<T> _graphBaseLayer;

    /// <summary>
    /// Cached adjacency matrix for graph operations.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Tensor<T>? _adjacencyMatrix;

    /// <summary>
    /// Gets the number of input features for this graph layer.
    /// </summary>
    public int InputFeatures => _graphBaseLayer.InputFeatures;

    /// <summary>
    /// Gets the number of output features for this graph layer.
    /// </summary>
    public int OutputFeatures => _graphBaseLayer.OutputFeatures;

    /// <summary>
    /// Initializes a new GraphConvolutionalLoRAAdapter.
    /// </summary>
    /// <param name="baseLayer">The graph layer to adapt (must implement IGraphConvolutionLayer).</param>
    /// <param name="rank">The rank of the LoRA decomposition (default: 8).</param>
    /// <param name="alpha">The LoRA scaling factor (default: same as rank).</param>
    /// <param name="freezeBaseLayer">Whether to freeze the base layer during training (default: true).</param>
    /// <exception cref="ArgumentException">Thrown when baseLayer doesn't implement IGraphConvolutionLayer.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creating a LoRA adapter for a graph layer:
    ///
    /// ```csharp
    /// // Create base GAT layer
    /// var gat = new GraphAttentionLayer&lt;double&gt;(
    ///     inputFeatures: 128,
    ///     outputFeatures: 64,
    ///     numHeads: 8);
    ///
    /// // Wrap with LoRA for efficient fine-tuning
    /// var loraGat = new GraphConvolutionalLoRAAdapter&lt;double&gt;(
    ///     gat,
    ///     rank: 8,      // Low rank for efficiency
    ///     alpha: 16,    // Scaling factor
    ///     freezeBaseLayer: true);  // Freeze original weights
    ///
    /// // Parameter count comparison:
    /// // Original GAT: ~50,000 parameters
    /// // LoRA adapter: ~2,000 parameters (only 4%!)
    /// ```
    /// </para>
    /// </remarks>
    public GraphConvolutionalLoRAAdapter(
        ILayer<T> baseLayer,
        int rank = 8,
        double alpha = -1,
        bool freezeBaseLayer = true)
        : base(baseLayer, rank, alpha, freezeBaseLayer)
    {
        if (baseLayer is not IGraphConvolutionLayer<T> graphLayer)
        {
            throw new ArgumentException(
                $"Base layer must implement IGraphConvolutionLayer<{typeof(T).Name}>. " +
                $"Got {baseLayer.GetType().Name} instead.",
                nameof(baseLayer));
        }

        _graphBaseLayer = graphLayer;
    }

    /// <summary>
    /// Sets the adjacency matrix for graph convolution operations.
    /// </summary>
    /// <param name="adjacencyMatrix">The adjacency matrix defining graph structure.</param>
    /// <remarks>
    /// <para>
    /// This must be called before Forward() to define the graph structure.
    /// The adjacency matrix is passed to the underlying graph layer.
    /// </para>
    /// <para><b>For Beginners:</b> The adjacency matrix tells the layer which nodes are connected.
    /// This is essential for graph convolution operations that aggregate neighbor information.
    /// </para>
    /// </remarks>
    public void SetAdjacencyMatrix(Tensor<T> adjacencyMatrix)
    {
        _adjacencyMatrix = adjacencyMatrix;
        _graphBaseLayer.SetAdjacencyMatrix(adjacencyMatrix);
    }

    AiDotNet.Enums.GraphAggregationDirection IDirectedGraphLayer.AggregationDirection
        => _graphBaseLayer is IDirectedGraphLayer directed
            ? directed.AggregationDirection
            : AiDotNet.Enums.GraphAggregationDirection.EdgeTargets;

    /// <inheritdoc/>
    bool IDirectedGraphLayer.CountsWeights => _graphBaseLayer is IDirectedGraphLayer { CountsWeights: true };

    object IGraphPreparingLayer<T>.PreparationKey => GraphNeighborhood<T>.PreparationKey(_graphBaseLayer);

    Tensor<T> IGraphPreparingLayer<T>.PrepareGraph(Tensor<T> graph, bool isDirected)
        => GraphNeighborhood<T>.Prepare(_graphBaseLayer, graph, isDirected);

    /// <summary>The attention of an adapted attention layer, with the low-rank update of its weights.</summary>
    internal Tensor<T> AttentionCoefficients(Tensor<T> input)
        => _baseLayer is GraphAttentionLayer<T> attention
            ? attention.AttentionCoefficients(input, _loraLayer.WeightDeltaTensor())
            : throw new InvalidOperationException($"A {_baseLayer.GetType().Name} has no attention.");

    /// <inheritdoc/>
    int ICompiledBindingSource.CompiledBindingVersion
        => _graphBaseLayer is ICompiledBindingSource source ? source.CompiledBindingVersion : 0;

    /// <summary>
    /// Gets the current adjacency matrix.
    /// </summary>
    /// <returns>The adjacency matrix, or null if not set.</returns>
    public Tensor<T>? GetAdjacencyMatrix()
    {
        return _adjacencyMatrix;
    }

    /// <summary>
    /// Performs the forward pass of the graph layer with its primary weight adapted by the LoRA update.
    /// </summary>
    /// <param name="input">Input node features tensor.</param>
    /// <returns>The adapted graph layer's output.</returns>
    /// <exception cref="InvalidOperationException">Thrown when adjacency matrix is not set.</exception>
    /// <remarks>
    /// <para>
    /// For GraphConvolutionalLayer, GraphSAGELayer, GraphAttentionLayer and GraphIsomorphismLayer the low-rank
    /// update is applied inside the graph operator: the layer runs with its primary weight W replaced by
    /// W + A·B·scaling, so a GCN computes Â X (W + ΔW) + b, GraphSAGE adds ΔW to its self-weight, a GAT adds ΔW to
    /// every head's weight (it feeds the attention scores as well), and GIN adds it to its first MLP weight. <see cref="MergeToOriginalLayer"/> folds the same ΔW into the same weight, so the
    /// merged layer reproduces this forward exactly. Other graph layers keep the feature-space form
    /// graph_layer(input) + lora_layer(input).
    /// </para>
    /// <para><b>For Beginners:</b> The adapter learns a small correction to the graph layer's weight matrix and
    /// runs the graph layer with the corrected weight, so neighbour aggregation sees the correction too.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (_adjacencyMatrix == null)
        {
            throw new InvalidOperationException(
                "Adjacency matrix must be set using SetAdjacencyMatrix before calling Forward.");
        }

        if (_baseLayer is IPrimaryWeightDeltaGraphLayer<T> weightDeltaLayer)
            return weightDeltaLayer.ForwardWithPrimaryWeightDelta(input, _loraLayer.WeightDeltaTensor());

        // Feature-space adaptation for a graph layer without a primary-weight hook.
        Tensor<T> baseOutput = _baseLayer.Forward(input);
        Tensor<T> loraOutput = _loraLayer.Forward(input);
        return Engine.TensorAdd(baseOutput, loraOutput);
    }

    /// <summary>
    /// Merges the LoRA adaptation into the base graph layer.
    /// </summary>
    /// <returns>A new graph layer with LoRA weights merged into its parameters.</returns>
    /// <remarks>
    /// <para>
    /// This creates a standalone copy of the graph layer (same configuration: activation, aggregator, heads,
    /// normalization) whose primary weight is W + ΔW. For GraphConvolutionalLayer, GraphSAGELayer,
    /// GraphAttentionLayer and GraphIsomorphismLayer (first MLP weight) it behaves identically to the adapter.
    /// </para>
    /// <para><b>For Beginners:</b> After training with LoRA, you can "bake in" the adaptation
    /// to create a single layer for deployment. This is faster for inference since it doesn't
    /// need to compute the LoRA correction separately.
    /// </para>
    /// </remarks>
    public override ILayer<T> MergeToOriginalLayer()
    {
        // The LoRA delta, [inputFeatures, outputFeatures] row-major: the layout of a graph layer's primary weight.
        Matrix<T> loraWeights = _loraLayer.MergeWeights();
        Vector<T> baseParams = _baseLayer.GetParameters();

        // The delta's [rows, columns] is the primary weight's: [in, out] for GCN / SAGE / GAT, [in, mlpHidden] for GIN.
        int inputSize = loraWeights.Rows;
        int outputSize = loraWeights.Columns;

        Vector<T> mergedParams;
        if (_baseLayer is GraphAttentionLayer<T> gat)
        {
            // The weight block is [numHeads, inputFeatures, outputFeatures]; the forward adds ΔW to every head.
            int heads = gat.NumHeads;
            var perHead = Engine.TensorTile(
                Engine.Reshape(Tensor<T>.FromMatrix(loraWeights), [1, inputSize, outputSize]), [heads, 1, 1]);
            mergedParams = AddFlatWeightsToParameters(
                baseParams, Engine.Reshape(perHead, [heads * inputSize, outputSize]).ToMatrix(), heads * inputSize * outputSize);
        }
        else
        {
            // GCN: _weights; GraphSAGE: _selfWeights; GIN: _mlpWeights1 - the leading block of the parameters.
            mergedParams = AddFlatWeightsToParameters(baseParams, loraWeights, inputSize * outputSize);
        }

        return CloneGraphLayerWithParameters(mergedParams);
    }

    /// <summary>
    /// The rank a network-wide LoRA request can use on <paramref name="layer"/>: a rank-r factorization of an
    /// [inputFeatures, outputFeatures] weight needs r &lt;= min(inputFeatures, outputFeatures), so a narrow layer
    /// (for example a 3-class output layer under the default rank 8) gets its full rank instead of throwing.
    /// </summary>
    internal static int RankFor(IGraphConvolutionLayer<T> layer, int requestedRank)
    {
        int maxRank = layer is IPrimaryWeightDeltaGraphLayer<T> deltaLayer
            ? Math.Min(deltaLayer.PrimaryWeightShape.Rows, deltaLayer.PrimaryWeightShape.Columns)
            : Math.Min(layer.InputFeatures, layer.OutputFeatures);
        return maxRank > 0 ? Math.Min(requestedRank, maxRank) : requestedRank;
    }

    /// <summary>
    /// A copy of the base graph layer, with its full configuration, carrying <paramref name="parameters"/>.
    /// </summary>
    private ILayer<T> CloneGraphLayerWithParameters(Vector<T> parameters)
    {
        if (_baseLayer is not LayerBase<T> baseLayer)
        {
            throw new InvalidOperationException(
                $"Graph layer type {_baseLayer.GetType().Name} is not supported for merging: it is not a LayerBase<{typeof(T).Name}>.");
        }

        ILayer<T> merged = baseLayer.Clone();
        merged.SetParameters(parameters);
        return merged;
    }

    /// <summary>
    /// Resets the internal state of both graph layer and LoRA layer.
    /// </summary>
    public override void ResetState()
    {
        base.ResetState();
        _adjacencyMatrix = null;
    }
}
