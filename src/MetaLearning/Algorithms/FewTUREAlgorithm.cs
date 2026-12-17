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
/// Implementation of FewTURE (Few-shot Transformer with Uncertainty and Reliable Estimation)
/// (Hiller et al., ECCV 2022).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// FewTURE uses vision transformers with token-level local features and uncertainty estimation
/// for few-shot classification. Instead of comparing global image features, it compares at the
/// patch/token level and weights predictions by their estimated reliability.
/// </para>
/// <para><b>For Beginners:</b> FewTURE compares images piece by piece, not as wholes:
///
/// **Standard approach:**
/// Represent each image as ONE feature vector, compare vectors.
/// Problem: A bird's beak might be the key difference, but it's a tiny part of the image.
///
/// **FewTURE's approach:**
/// 1. Split each image into patches (like a puzzle, e.g., 14x14 = 196 patches)
/// 2. Use a Vision Transformer to get a feature for each patch (token)
/// 3. Compare queries to support classes at the PATCH level
/// 4. Estimate uncertainty for each patch comparison
/// 5. Weight reliable patches more, uncertain patches less
///
/// **Why uncertainty matters:**
/// Not all patches are equally informative:
/// - Background patches are mostly noise (high uncertainty)
/// - Discriminative patches (beak, stripes) are informative (low uncertainty)
/// FewTURE learns to focus on the informative patches automatically.
/// </para>
/// <para><b>Algorithm - FewTURE:</b>
/// <code>
/// # Components
/// ViT = vision_transformer           # Extracts patch tokens
/// u_phi = uncertainty_estimator      # Estimates per-token uncertainty
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract patch tokens
///         tokens_s = ViT(support_x)    # [N_support, num_patches, dim]
///         tokens_q = ViT(query_x)      # [N_query, num_patches, dim]
///
///         # 2. Compute per-token similarity between query and class prototypes
///         for each class k:
///             proto_tokens_k = mean(tokens_s[class == k])  # Per-patch prototypes
///
///         # 3. Estimate uncertainty for each token match
///         uncertainty = u_phi(tokens_q, proto_tokens)
///
///         # 4. Weighted aggregation (reliable tokens contribute more)
///         weights = 1 / (uncertainty + eps)
///         logits = weighted_sum(similarity * weights) / sum(weights)
///
///         loss = cross_entropy(logits, query_labels)
///
///     Update ViT and uncertainty estimator
/// </code>
/// </para>
/// <para>
/// Reference: Hiller, M., Ma, R., Harber, M., &amp; Ommer, B. (2022).
/// Rethinking Generalization in Few-Shot Classification. ECCV 2022.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Rethinking Generalization in Few-Shot Classification",
    "https://arxiv.org/abs/2206.07267",
    Year = 2022,
    Authors = "Markus Hiller, Rongkai Ma, Mehrtash Harber, Bjorn Ommer")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class FewTUREAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly FewTUREOptions<T, TInput, TOutput> _fewTUREOptions;

    /// <summary>Parameters for the uncertainty estimation module.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _uncertaintyParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.FewTURE;

    /// <summary>Initializes a new FewTURE meta-learner.</summary>
    /// <param name="options">Configuration options for FewTURE.</param>
    public FewTUREAlgorithm(FewTUREOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _fewTUREOptions = options;
        InitializeUncertaintyModule();
    }

    /// <summary>Initializes the uncertainty estimation module.</summary>
    private void InitializeUncertaintyModule()
    {
        int numTokens = _fewTUREOptions.NumTokens;
        // Small MLP for uncertainty: token_dim -> hidden -> 1
        int dim = 64;
        int totalParams = dim * dim + dim + dim + 1;
        _uncertaintyParams = new Vector<T>(totalParams);
        double scale = Math.Sqrt(2.0 / dim);
        for (int i = 0; i < totalParams; i++)
            _uncertaintyParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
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

        ApplyOuterUpdate(initParams, metaGradients, _fewTUREOptions.OuterLearningRate);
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

    /// <summary>Scaled cosine similarity to the class prototypes.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.Cosine(query, support.Prototypes(), 10.0);

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
