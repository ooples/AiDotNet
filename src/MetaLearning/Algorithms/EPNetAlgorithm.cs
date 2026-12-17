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
/// Implementation of EPNet (Embedding Propagation Network) (Rodriguez et al., CVPR 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// EPNet refines embeddings through label propagation on a nearest-neighbor graph.
/// By propagating feature information between similar examples, embeddings become
/// smoother and more discriminative for few-shot classification.
/// </para>
/// <para><b>For Beginners:</b> EPNet makes features better by sharing information:
///
/// **The insight:**
/// Features extracted by a neural network are good but noisy. If two examples are
/// similar, they should have similar features. EPNet enforces this by propagating
/// features through a similarity graph.
///
/// **How it works:**
/// 1. Extract features for all examples (support + query)
/// 2. Build a k-nearest-neighbor graph based on feature similarity
/// 3. Propagate features through the graph (like heat diffusion)
///    - Each node averages its neighbors' features (weighted by similarity)
///    - Repeat for several iterations
/// 4. The propagated features are smoother and more consistent
/// 5. Classify using the refined features
///
/// **Why propagation helps:**
/// - Noisy features get smoothed out (noise reduction)
/// - Cluster structure becomes clearer (better separation)
/// - Query examples near support clusters get pulled toward them
/// - Works transductively: ALL queries benefit from each other
/// </para>
/// <para><b>Algorithm - EPNet:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor
///
/// # Embedding Propagation
/// for each task:
///     z = f_theta(all_examples)                 # Extract features
///
///     # Build kNN graph
///     W = knn_graph(z, k=num_neighbors)         # Adjacency matrix
///     D = diag(sum(W, axis=1))                  # Degree matrix
///     S = D^(-1/2) @ W @ D^(-1/2)              # Normalized graph
///
///     # Propagate embeddings
///     z_prop = z
///     for iter in range(propagation_iterations):
///         z_prop = alpha * S @ z_prop + (1-alpha) * z    # Diffusion + anchor
///
///     # Classify with propagated features
///     prototypes = mean(z_prop[support], per_class)
///     logits = -distance(z_prop[query], prototypes)
///     loss = cross_entropy(logits, query_labels)
/// </code>
/// </para>
/// <para>
/// Reference: Rodriguez, P., Laradji, I., Drouin, A., &amp; Lacoste, A. (2020).
/// Embedding Propagation: Smoother Manifold for Few-Shot Classification. CVPR 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation URL corrected: the correct arXiv id for this title is 2003.04151 (ECCV 2020). The recorded
// 2003.04557 is "Spin detection via parametric frequency conversion in a membrane resonator", an
// unrelated physics paper. Title, authors and year were already right.
[ResearchPaper("Embedding Propagation: Smoother Manifold for Few-Shot Classification",
    "https://arxiv.org/abs/2003.04151",
    Year = 2020,
    Authors = "Pau Rodriguez, Issam Laradji, Alexandre Drouin, Alexandre Lacoste")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class EPNetAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly EPNetOptions<T, TInput, TOutput> _epnetOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.EPNet;

    /// <summary>Initializes a new EPNet meta-learner.</summary>
    /// <param name="options">Configuration options for EPNet.</param>
    public EPNetAlgorithm(EPNetOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _epnetOptions = options;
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

        ApplyOuterUpdate(initParams, metaGradients, _epnetOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies the head, with the settings captured now, to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        int neighbours = _epnetOptions.NumNeighbors;
        double alpha = _epnetOptions.PropagationAlpha;
        int iterations = Math.Max(1, _epnetOptions.PropagationIterations);
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => FewShotHeads<T>.LabelPropagation(support, query, neighbours, alpha, iterations));
    }

    /// <summary>Training uses the centroid distances; adaptation propagates the support labels over the k-NN graph (Rodriguez et al. 2020).</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes());

}
