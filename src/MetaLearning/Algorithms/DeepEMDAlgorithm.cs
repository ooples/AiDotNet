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
/// Implementation of DeepEMD (Earth Mover's Distance for Few-Shot Learning).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// DeepEMD computes optimal transport distances between sets of local features
/// from support and query examples. This captures fine-grained structural similarity
/// that simpler metrics (cosine, Euclidean) cannot represent.
/// </para>
/// <para><b>For Beginners:</b> DeepEMD measures similarity like a puzzle matching game:
///
/// **How it works:**
/// 1. Break each example into local "parts" (features at different spatial positions)
/// 2. For each query-support pair, find the optimal matching of parts
/// 3. The Earth Mover's Distance = minimum total cost to match all parts
/// 4. Classify by finding the support class with smallest EMD
///
/// **Analogy: Moving dirt piles**
/// Imagine two arrangements of dirt piles. EMD measures the minimum amount of
/// work (weight x distance) needed to reshape one arrangement into the other.
/// Small EMD = similar arrangements = similar examples.
///
/// **Why optimal transport?**
/// - Handles part-to-part correspondences (left wing of bird A matches right wing of bird B)
/// - Robust to spatial misalignment
/// - Captures structural similarity that global features miss
///
/// **The Sinkhorn algorithm:**
/// Computing exact EMD is expensive. Sinkhorn approximation adds entropy
/// regularization, making it fast and differentiable for gradient-based training.
/// </para>
/// <para><b>Algorithm - DeepEMD:</b>
/// <code>
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract local feature sets
///         F_s = f_theta(support_x)    # [N*K, num_nodes, d]
///         F_q = f_theta(query_x)      # [N*Q, num_nodes, d]
///
///         # 2. Compute EMD between each query and each class prototype
///         for each query q:
///             for each class k:
///                 # Cost matrix: pairwise distances between nodes
///                 C = cost_matrix(F_q[q], F_s[class_k])
///                 # Sinkhorn optimal transport
///                 emd_score = sinkhorn(C, num_iter=10)
///                 logit[q, k] = -temperature * emd_score
///
///         # 3. Standard cross-entropy loss on logits
///         meta_loss = cross_entropy(logits, query_labels)
///
///     # Update feature extractor
///     theta = theta - beta * grad(meta_loss, theta)
/// </code>
/// </para>
/// <para>
/// Reference: Zhang, C., Cai, Y., Lin, G., &amp; Shen, C. (2020).
/// DeepEMD: Few-Shot Image Classification with Differentiable Earth Mover's Distance
/// and Structured Classifiers. CVPR 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DeepEMD: Few-Shot Image Classification with Differentiable Earth Mover's Distance and Structured Classifiers",
    "https://arxiv.org/abs/2003.06777",
    Year = 2020,
    Authors = "Chi Zhang, Yujun Cai, Guosheng Lin, Chunhua Shen")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class DeepEMDAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{


    private readonly DeepEMDOptions<T, TInput, TOutput> _deepEmdOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.DeepEMD;

    /// <summary>
    /// Initializes a new DeepEMD meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for DeepEMD.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a DeepEMD instance that uses optimal transport
    /// (Earth Mover's Distance) to compare examples at a fine-grained, part-by-part level.
    /// The feature extractor is trained to produce local features suitable for EMD comparison.
    /// </para>
    /// </remarks>
    public DeepEMDAlgorithm(DeepEMDOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _deepEmdOptions = options;
    }

    /// <summary>
    /// Trains the embedding network through the EMD head: each episode's queries are scored by their optimal-transport
    /// similarity to the class prototypes over local features, and the query loss is backpropagated into the network
    /// through the unrolled Sinkhorn flow.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        double temperature = _deepEmdOptions.Temperature;
        double epsilon = _deepEmdOptions.SinkhornRegularization;
        int iterations = _deepEmdOptions.SinkhornIterations;
        return MetaTrainThroughHead(
            taskBatch, _deepEmdOptions.OuterLearningRate, Array.Empty<Vector<T>>(),
            _ => (support, query) => Head(support, query, temperature, epsilon, iterations)).Loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings (with their local features); the adapted model scores each query by its
    /// EMD similarity to every class prototype, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        double temperature = _deepEmdOptions.Temperature;
        double epsilon = _deepEmdOptions.SinkhornRegularization;
        int iterations = _deepEmdOptions.SinkhornIterations;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, temperature, epsilon, iterations));
    }

    /// <summary>
    /// The EMD similarity (Zhang et al. 2020) when the network emits several local features per example - a
    /// <c>[C, H, W]</c> feature map ("fcn" mode: one node per location) or <c>[L, D]</c> local descriptors - and the
    /// cosine similarity it reduces to when every example has a single feature (one node of unit mass).
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, double temperature, double epsilon, int iterations)
        => support.LocationsPerExample == 1
            ? FewShotHeads<T>.Cosine(query, support.Prototypes(), temperature)
            : FewShotHeads<T>.EarthMoversSimilarity(support, query, temperature, epsilon, iterations);
}
