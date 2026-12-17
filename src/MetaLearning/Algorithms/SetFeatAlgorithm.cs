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
    }

    /// <summary>The layouts of the set encoder and of the cross-attention module for the current embedding width.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _encoderLayout;

    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _crossLayout;

    /// <summary>
    /// Builds the modules for embedding width <c>d</c> and set width <c>m = SetEncoderDim</c>: the set encoder is a
    /// per-element map <c>ReLU(x W1 + b1) W2 + b2</c> (<c>d -> m -> m</c>) followed by a self-attention block over the
    /// whole support set; the cross-attention module is one attention block from the queries to the encoded set.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0];
        int dim = Math.Max(1, _setFeatOptions.SetEncoderDim);
        var encoder = new HeadLayout();
        HeadOps<T>.AddMlp(encoder, width, dim, dim, hiddenLayers: 1);
        HeadOps<T>.AddAttentionBlock(encoder, dim, 1, dim);
        _encoderLayout = encoder;
        _setEncoderParams = encoder.Initialize<T>(RandomGenerator);
        if (_setFeatOptions.UseCrossAttention)
        {
            var cross = new HeadLayout();
            HeadOps<T>.AddAttentionBlock(cross, dim, 1, dim);
            _crossLayout = cross;
            _crossAttentionParams = cross.Initialize<T>(RandomGenerator);
        }
        else
        {
            _crossLayout = null;
            _crossAttentionParams = new Vector<T>(0);
        }
    }

    /// <summary>
    /// Meta-trains the embedding network, the set encoder and (when enabled) the cross-attention module together:
    /// each episode's support set is encoded as a set, the queries attend to it, and the query loss on
    /// <c>-||q' - p_c||^2</c> is backpropagated into all three.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var encoder = _encoderLayout ?? throw new InvalidOperationException("The set encoder was not allocated.");
        var cross = _crossLayout;
        var parameters = cross is null ? new[] { _setEncoderParams } : new[] { _setEncoderParams, _crossAttentionParams };
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _setFeatOptions.OuterLearningRate, parameters,
            p => (support, query) => Head(support, query, encoder.Split(p[0]), cross is null ? null : cross.Split(p[1])));
        _setEncoderParams = head[0];
        if (cross is not null) _crossAttentionParams = head[1];
        return loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings with copies of the trained set encoder and cross-attention module; the
    /// adapted model scores queries exactly as training does, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var encoder = (_encoderLayout ?? throw new InvalidOperationException("The set encoder was not allocated."))
            .Split(Tensor<T>.FromVector(_setEncoderParams.Clone()));
        var cross = _crossLayout?.Split(Tensor<T>.FromVector(_crossAttentionParams.Clone()));
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, encoder, cross));
    }

    /// <summary>
    /// Encodes the support set as a set (element map, then self-attention across all support examples), takes the
    /// class means of the encoded set as prototypes, maps the queries with the same element map, lets them attend to
    /// the encoded set when <paramref name="cross"/> is given, and scores <c>-||q' - p_c||^2</c>.
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] encoder, Tensor<T>[]? cross)
    {
        var elements = HeadOps<T>.Mlp(support.Embeddings, encoder, 0, hiddenLayers: 1);
        var set = HeadOps<T>.AttentionBlock(elements, null, encoder, 4, 1);
        var queries = HeadOps<T>.Mlp(query, encoder, 0, hiddenLayers: 1);
        if (cross is not null) queries = HeadOps<T>.AttentionBlock(queries, set, cross, 0, 1);
        return FewShotHeads<T>.NegativeSquaredDistance(queries, support.Prototypes(set));
    }
}
