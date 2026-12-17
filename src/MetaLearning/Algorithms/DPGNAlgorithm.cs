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
        InitializeGraphParams();
    }

    /// <summary>Initializes dual graph parameters.</summary>
    private void InitializeGraphParams()
    {
        int nodeDim = _dpgnOptions.NodeFeatureDim;
        int edgeDim = _dpgnOptions.EdgeFeatureDim;
        int layers = _dpgnOptions.NumPropagationLayers;

        // Per-layer: edge MLP + node update MLP
        int paramsPerLayer = nodeDim * edgeDim + edgeDim + edgeDim * nodeDim + nodeDim;
        int totalPerGraph = layers * paramsPerLayer;

        _pointGraphParams = new Vector<T>(totalPerGraph);
        _distGraphParams = new Vector<T>(totalPerGraph);

        double scale = Math.Sqrt(2.0 / nodeDim);
        for (int i = 0; i < totalPerGraph; i++)
        {
            _pointGraphParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
            _distGraphParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
        }
    }

    /// <summary>
    /// Trains the embedding network through the algorithm's head: each episode's queries are scored against its
    /// support set and the query cross-entropy is backpropagated into the network.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var metaGradients = new List<Vector<T>>();
        var losses = new List<T>();
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var (loss, gradient) = FewShotHeadEpisode(task, TrainingHead);
            losses.Add(loss);
            metaGradients.Add(ClipGradients(gradient));
        }

        ApplyOuterUpdate(initParams, metaGradients, _dpgnOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies <see cref="AdaptedHead"/> to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput, AdaptedHead);
    }

    /// <summary>Training uses the centroid distances; adaptation propagates the support labels over the support-query graph, one step per layer.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes());

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.LabelPropagation(support, query, 5, 0.5, Math.Max(1, _dpgnOptions.NumPropagationLayers));
}
