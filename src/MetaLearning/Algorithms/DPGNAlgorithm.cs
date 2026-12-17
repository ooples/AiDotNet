using AiDotNet.Tensors.Engines.Autodiff;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of DPGN (Distribution Propagation Graph Network) (Yang et al., CVPR 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// DPGN constructs dual graphs over support and query examples: a point graph for feature
/// propagation and a distribution graph for uncertainty propagation. Both graphs are refined
/// through multiple layers of message passing.
/// </para>
/// <para><b>For Beginners:</b> DPGN uses TWO graphs working together:
///
/// **Graph 1 - Point Graph:**
/// - Nodes = examples (support + query)
/// - Edges = feature similarity
/// - Message passing: Share feature information between similar examples
/// - Result: Refined, context-aware features
///
/// **Graph 2 - Distribution Graph:**
/// - Same nodes but edges = distribution similarity
/// - Passes uncertainty/confidence information
/// - Result: Each node knows how certain it is
///
/// **Why two graphs?**
/// Knowing features isn't enough. You also need to know CONFIDENCE.
/// Two examples might have similar features but very different confidences.
/// The distribution graph captures this distinction.
///
/// **How they interact:**
/// After each propagation layer:
/// 1. Point graph updates features (making them more discriminative)
/// 2. Distribution graph updates confidences (making uncertainty estimates better)
/// 3. Both use each other's output as input for the next layer
/// </para>
/// <para><b>Algorithm - DPGN:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor         # Backbone
/// G_point = point_graph               # Feature propagation
/// G_dist = distribution_graph         # Uncertainty propagation
///
/// # Meta-training
/// for each task T_i:
///     # 1. Extract features for ALL examples (support + query)
///     z = f_theta(all_examples)
///
///     # 2. Initialize graphs
///     node_features = z
///     node_distributions = initialize_uniform()
///
///     # 3. Multi-layer dual propagation
///     for layer in range(num_layers):
///         # Point graph: propagate features
///         edge_weights_point = compute_similarity(node_features)
///         node_features = propagate(node_features, edge_weights_point)
///
///         # Distribution graph: propagate distributions
///         edge_weights_dist = compute_dist_similarity(node_distributions)
///         node_distributions = propagate(node_distributions, edge_weights_dist)
///
///     # 4. Final classification from refined distributions
///     logits = node_distributions[query_indices]
///     loss = cross_entropy(logits, query_labels)
/// </code>
/// </para>
/// <para>
/// Reference: Yang, L., Li, L., Zhang, Z., Zhou, X., Zhou, E., &amp; Liu, Y. (2020).
/// DPGN: Distribution Propagation Graph Network for Few-Shot Learning. CVPR 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DPGN: Distribution Propagation Graph Network for Few-Shot Learning",
    "https://arxiv.org/abs/2003.14247",
    Year = 2020,
    Authors = "Ling Yang, Liangliang Li, Zilun Zhang, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class DPGNAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly DPGNOptions<T, TInput, TOutput> _dpgnOptions;

    /// <summary>Parameters for the point graph propagation layers.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _pointGraphParams = new Vector<T>(0);

    /// <summary>Parameters for the distribution graph propagation layers.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _distGraphParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.DPGN;

    /// <summary>Initializes a new DPGN meta-learner.</summary>
    /// <param name="options">Configuration options for DPGN.</param>
    public DPGNAlgorithm(DPGNOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _dpgnOptions = options;
    }

    /// <summary>The point-graph and distribution-graph layouts for the current embedding width, and the layer count.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _pointLayout;

    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _distLayout;

    [AiDotNet.Attributes.Scratch]
    private int _layers;

    /// <summary>
    /// Builds the dual graph for embedding width <c>d</c>, node width <c>Nd = NodeFeatureDim</c> and edge width
    /// <c>Ed = EdgeFeatureDim</c>. Point graph: an input map <c>d -> Nd</c>, then per layer a point-edge MLP
    /// <c>Nd -> Ed -> 1</c> on <c>(v_i - v_j)^2</c> and a distribution-to-point update <c>[E^d V, V] -> Nd</c>.
    /// Distribution graph: per layer a point-to-distribution MLP <c>2 -> Ed -> 1</c> on each <c>(e^p_ij, d_ij)</c> and a
    /// distribution-edge MLP <c>1 -> Ed -> 1</c> on <c>||d_i - d_j||^2</c>.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0];
        int nodeDim = Math.Max(1, _dpgnOptions.NodeFeatureDim);
        int edgeDim = Math.Max(1, _dpgnOptions.EdgeFeatureDim);
        _layers = Math.Max(1, _dpgnOptions.NumPropagationLayers);
        var point = new HeadLayout();
        point.Linear(width, nodeDim);
        var dist = new HeadLayout();
        for (int l = 0; l < _layers; l++)
        {
            HeadOps<T>.AddMlp(point, nodeDim, edgeDim, 1, hiddenLayers: 1);
            point.Linear(2 * nodeDim, nodeDim);
            HeadOps<T>.AddMlp(dist, 2, edgeDim, 1, hiddenLayers: 1);
            HeadOps<T>.AddMlp(dist, 1, edgeDim, 1, hiddenLayers: 1);
        }

        _pointLayout = point;
        _distLayout = dist;
        _pointGraphParams = point.Initialize<T>(RandomGenerator);
        _distGraphParams = dist.Initialize<T>(RandomGenerator);
    }

    /// <summary>
    /// Meta-trains the embedding network and both graphs together: every episode's support and query examples form one
    /// transductive graph, and the query loss on the final point-edge class scores reaches all three.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var point = _pointLayout ?? throw new InvalidOperationException("The point graph was not allocated.");
        var dist = _distLayout ?? throw new InvalidOperationException("The distribution graph was not allocated.");
        int layers = _layers;
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _dpgnOptions.OuterLearningRate, new[] { _pointGraphParams, _distGraphParams },
            p => (support, query) => Head(support, query, point.Split(p[0]), dist.Split(p[1]), layers));
        _pointGraphParams = head[0];
        _distGraphParams = head[1];
        return loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings with copies of both trained graphs; the adapted model propagates the
    /// support and query examples through them, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var point = (_pointLayout ?? throw new InvalidOperationException("The point graph was not allocated."))
            .Split(Tensor<T>.FromVector(_pointGraphParams.Clone()));
        var dist = (_distLayout ?? throw new InvalidOperationException("The distribution graph was not allocated."))
            .Split(Tensor<T>.FromVector(_distGraphParams.Clone()));
        int layers = _layers;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, point, dist, layers));
    }

    /// <summary>
    /// Distribution propagation (Yang et al. 2020) over the <c>n = s + m</c> support and query nodes. Point nodes start
    /// at the mapped embeddings; distribution nodes <c>[n, s]</c> start at the support label agreement (support rows) or
    /// uniform (query rows). Each layer: point edges <c>e^p_ij = sigmoid(MLP((v_i - v_j)^2))</c>; distribution nodes
    /// <c>d_ij = sigmoid(MLP(e^p_ij, d_ij))</c> over the support columns, row-normalized (P2D); distribution edges
    /// <c>e^d_ij = sigmoid(MLP(||d_i - d_j||^2))</c>, row-normalized; point nodes <c>ReLU([E^d V, V] W + b)</c> (D2P).
    /// A query's class score is its share of final point-edge mass on that class's support nodes; the logits are its log.
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] point, Tensor<T>[] dist, int layers)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int s = support.Embeddings.Shape[0];
        int m = query.Shape[0];
        int n = s + m;
        var oneHot = support.OneHot;
        var nodes = HeadOps<T>.Linear(engine.TensorConcatenate(new[] { support.Embeddings, query }, 0), point[0], point[1]);
        var agreement = engine.TensorMatMul(oneHot, engine.TensorTranspose(oneHot));
        var uniform = new Tensor<double>(System.Linq.Enumerable.Repeat(1.0 / s, m * s).ToArray(), new[] { m, s }).Cast<T>();
        var distribution = RowNormalize(engine.TensorConcatenate(new[] { engine.StopGradient(agreement), engine.StopGradient(uniform) }, 0));
        Tensor<T> pointEdges = agreement;
        for (int l = 0; l < layers; l++)
        {
            int pi = 2 + l * 6, di = l * 8;
            pointEdges = HeadOps<T>.Sigmoid(PairMlp(Pairwise(nodes), point, pi, n));
            var pointToSupport = engine.TensorSlice(pointEdges, new[] { 0, 0 }, new[] { n, s });
            var pairs = engine.TensorConcatenate(new[]
            {
                engine.Reshape(pointToSupport, new[] { n * s, 1 }),
                engine.Reshape(distribution, new[] { n * s, 1 })
            }, 1);
            distribution = RowNormalize(engine.Reshape(HeadOps<T>.Sigmoid(HeadOps<T>.Mlp(pairs, dist, di, 1)), new[] { n, s }));
            var gaps = engine.ReduceSum(Pairwise(distribution), new[] { 1 }, keepDims: true);
            var distEdges = RowNormalize(HeadOps<T>.Sigmoid(PairMlp(gaps, dist, di + 4, n)));
            nodes = HeadOps<T>.Relu(HeadOps<T>.Linear(
                engine.TensorConcatenate(new[] { engine.TensorMatMul(distEdges, nodes), nodes }, 1), point[pi + 4], point[pi + 5]));
        }

        var queryToSupport = engine.TensorSlice(pointEdges, new[] { s, 0 }, new[] { m, s });
        var classMass = engine.TensorMatMul(RowNormalize(queryToSupport), oneHot);
        return engine.TensorLog(engine.TensorClampMin(classMass, ops.FromDouble(1e-12)));
    }

    /// <summary>The elementwise squared differences of every row pair of <paramref name="x"/> <c>[n, w]</c>: <c>[n * n, w]</c>.</summary>
    private static Tensor<T> Pairwise(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0], w = x.Shape[1];
        var shape = new[] { n, n, w };
        var left = engine.TensorBroadcastTo(engine.Reshape(x, new[] { n, 1, w }), shape);
        var right = engine.TensorBroadcastTo(engine.Reshape(x, new[] { 1, n, w }), shape);
        var gap = engine.TensorSubtract(left, right);
        return engine.Reshape(engine.TensorMultiply(gap, gap), new[] { n * n, w });
    }

    /// <summary>An edge MLP over <c>[n * n, w]</c> pair features, reshaped to the <c>[n, n]</c> edge matrix.</summary>
    private static Tensor<T> PairMlp(Tensor<T> pairs, Tensor<T>[] p, int first, int n)
        => AiDotNetEngine.Current.Reshape(HeadOps<T>.Mlp(pairs, p, first, 1), new[] { n, n });

    /// <summary>Each row of a positive matrix divided by its sum.</summary>
    private static Tensor<T> RowNormalize(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var sums = engine.TensorClampMin(engine.ReduceSum(x, new[] { 1 }, keepDims: true), MathHelper.GetNumericOperations<T>().FromDouble(1e-12));
        return engine.TensorDivide(x, engine.TensorBroadcastTo(sums, x._shape));
    }
}
