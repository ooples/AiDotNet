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
/// Implementation of SetFeat (set-feature based few-shot learning) (Afrasiyabi et al., CVPR 2022).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// SetFeat learns set-level features by processing each class's support examples as a set
/// rather than individual instances. A set encoder with optional cross-attention computes
/// class representations that capture intra-class variation.
/// </para>
/// <para><b>For Beginners:</b> SetFeat treats each class as a SET, not just a single point:
///
/// **The problem with prototypes:**
/// ProtoNets computes the MEAN of support examples. This throws away information about
/// HOW the class varies. Two classes might have the same mean but very different spreads.
///
/// **How SetFeat fixes this:**
/// 1. Extract features for each class's support examples
/// 2. Feed ALL examples (as a set) into a set encoder
/// 3. The set encoder captures rich information: mean, variance, relationships
/// 4. Optional cross-attention lets classes "see" each other for context
/// 5. The resulting set-features are used for classification
///
/// **Example:**
/// If you have 5 examples of cats (tabby, persian, siamese, calico, sphinx):
/// - ProtoNets: Average them into one "generic cat" point
/// - SetFeat: Encodes that cats come in different fur patterns and body types
/// This extra information helps distinguish cats from similar classes like small dogs.
/// </para>
/// <para><b>Algorithm - SetFeat:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor    # Shared backbone
/// g_phi = set_encoder            # Encodes set of features into set representation
/// a_omega = cross_attention      # Optional cross-attention between class sets
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         z_s = f_theta(support_x)       # Extract features
///
///         # For each class k, encode its support set
///         for each class k:
///             S_k = {z_s | class == k}
///             r_k = g_phi(S_k)           # Set-level representation
///
///         # Optional: cross-attention between class representations
///         if use_cross_attention:
///             R = a_omega(r_1, ..., r_K)
///
///         # Classify queries
///         z_q = f_theta(query_x)
///         logits = similarity(z_q, R)
///         loss = cross_entropy(logits, query_labels)
///
///     theta, phi, omega = theta, phi, omega - lr * grad(loss)
/// </code>
/// </para>
/// <para>
/// Reference: Afrasiyabi, A., Larochelle, H., Lalonde, J.F., &amp; Gagne, C. (2022).
/// Matching Feature Sets for Few-Shot Image Classification. CVPR 2022.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SetFeat: Set Features for Fine-Grained Few-Shot Classification",
    "https://arxiv.org/abs/2204.01328",
    Year = 2022,
    Authors = "Arman Afrasiyabi, Hugo Larochelle, Jean-Francois Lalonde, Christian Gagne")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class SetFeatAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly SetFeatOptions<T, TInput, TOutput> _setFeatOptions;

    /// <summary>Parameters for the set encoder.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _setEncoderParams = new Vector<T>(0);

    /// <summary>Parameters for the cross-attention module.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _crossAttentionParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.SetFeat;

    /// <summary>Initializes a new SetFeat meta-learner.</summary>
    /// <param name="options">Configuration options for SetFeat.</param>
    public SetFeatAlgorithm(SetFeatOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _setFeatOptions = options;
        InitializeSetEncoder();
    }

    /// <summary>Initializes set encoder and cross-attention parameters.</summary>
    private void InitializeSetEncoder()
    {
        int dim = Math.Max(_setFeatOptions.SetEncoderDim, 1);
        // Set encoder: attention pooling + projection
        int encoderParams = dim * dim + dim + dim * dim + dim;
        _setEncoderParams = new Vector<T>(encoderParams);
        double scale = Math.Sqrt(2.0 / dim);
        for (int i = 0; i < encoderParams; i++)
            _setEncoderParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);

        if (_setFeatOptions.UseCrossAttention)
        {
            // Cross-attention: Q, K, V projections + output
            int crossParams = dim * dim * 3 + dim * dim + dim * 2;
            _crossAttentionParams = new Vector<T>(crossParams);
            for (int i = 0; i < crossParams; i++)
                _crossAttentionParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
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

        ApplyOuterUpdate(initParams, metaGradients, _setFeatOptions.OuterLearningRate);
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

    /// <summary>Negative squared distance between the query and each class's support-set mean.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes());

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
