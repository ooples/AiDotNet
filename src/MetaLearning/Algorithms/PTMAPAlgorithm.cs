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
/// Implementation of PT+MAP (Power Transform + Maximum A Posteriori) (Hu et al., ICLR 2021).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// PT+MAP applies a power transform to normalize feature distributions, then uses
/// MAP estimation for transductive few-shot classification. The power transform makes
/// features more Gaussian, enabling a simple Bayesian classifier to work well.
/// </para>
/// <para><b>For Beginners:</b> PT+MAP is elegantly simple:
///
/// **Step 1 - Power Transform:**
/// Raw features from neural networks often have skewed distributions.
/// The power transform x_new = sign(x) * |x|^beta makes them more bell-shaped (Gaussian).
/// With beta=0.5, this is essentially a square root transform.
///
/// **Step 2 - Center and Normalize:**
/// After the transform, center features (subtract mean) and L2 normalize.
///
/// **Step 3 - MAP Estimation (transductive):**
/// Given the Gaussian assumption, compute the optimal (MAP) class assignments
/// for ALL query examples simultaneously. This iterates between:
/// - Assign queries to nearest class (E-step)
/// - Update class means using assigned queries (M-step)
///
/// **Why it works so well:**
/// The power transform fixes the main problem: features aren't Gaussian.
/// Once they ARE Gaussian, the simple MAP classifier is provably optimal.
/// Sometimes the simplest math wins.
/// </para>
/// <para><b>Algorithm - PT+MAP:</b>
/// <code>
/// # At test time (no meta-training needed, just backbone training)
/// def predict(support, query):
///     # 1. Extract features
///     z_s = f_theta(support_x)
///     z_q = f_theta(query_x)
///     z = concat(z_s, z_q)
///
///     # 2. Power transform
///     z = sign(z) * |z|^beta       # Element-wise power transform
///
///     # 3. Center (subtract global mean)
///     z = z - mean(z)
///
///     # 4. L2 normalize
///     z = z / ||z||_2
///
///     # 5. MAP estimation (iterative)
///     # Initialize: assign queries to nearest support centroid
///     for iter in range(map_iterations):
///         # E-step: compute soft assignments for queries
///         centroids = compute_class_centroids(z_s, soft_labels_q)
///         logits = -distance(z_q, centroids) / temperature
///         soft_labels_q = softmax(logits)
///
///         # M-step: update centroids using soft assignments
///         centroids = weighted_mean(z_all, soft_labels)
///
///     return argmax(soft_labels_q)
/// </code>
/// </para>
/// <para>
/// Reference: Hu, Y., Gripon, V., &amp; Pateux, S. (2021).
/// Leveraging the Feature Distribution in Transfer-based Few-Shot Learning. ICLR 2021.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Leveraging the Feature Distribution in Transfer-based Few-Shot Learning",
    "https://arxiv.org/abs/2006.03806",
    Year = 2021,
    Authors = "Yuqing Hu, Vincent Gripon, Stephane Pateux")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class PTMAPAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly PTMAPOptions<T, TInput, TOutput> _ptmapOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.PTMAP;

    /// <summary>Initializes a new PT+MAP meta-learner.</summary>
    /// <param name="options">Configuration options for PT+MAP.</param>
    public PTMAPAlgorithm(PTMAPOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _ptmapOptions = options;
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

        ApplyOuterUpdate(initParams, metaGradients, _ptmapOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies the head, with the settings captured now, to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        double beta = _ptmapOptions.PowerTransformBeta;
        double lambda = 10.0 / Math.Max(_ptmapOptions.Temperature, 1e-8);
        int iterations = _ptmapOptions.MAPIterations;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => FewShotHeads<T>.PowerTransformMap(support, query, beta, lambda, 0.2, iterations, 10));
    }

    /// <summary>Training scores the queries by negative squared distance to the class centroids.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes());

    /// <summary>
    /// PT-MAP (Hu et al. 2021): power transform, then alternating Sinkhorn-balanced query assignments and centroid
    /// updates (step 0.2, Sinkhorn regularization 10 / Temperature).
    /// </summary>
}
