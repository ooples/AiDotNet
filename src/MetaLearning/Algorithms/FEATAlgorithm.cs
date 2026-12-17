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
/// Implementation of FEAT (Few-shot Embedding Adaptation with Transformer).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// FEAT uses a set-to-set transformer to adapt class prototypes based on inter-class
/// relationships. Initial prototypes (class means) are fed through the transformer,
/// which outputs task-adapted prototypes that are more discriminative.
/// </para>
/// <para><b>For Beginners:</b> FEAT makes prototypes smarter by letting them "see" each other:
///
/// **The insight:**
/// ProtoNets computes each class prototype in isolation. But if you know that class A
/// and class B are very similar, you should push their prototypes apart to avoid confusion.
/// FEAT uses a transformer to automatically learn these adjustments.
///
/// **How it works:**
/// 1. Compute initial prototypes (mean of support features per class, like ProtoNets)
/// 2. Feed ALL prototypes through a transformer
///    - The transformer uses self-attention so each prototype can "see" all others
///    - It learns to adjust prototypes based on the specific set of classes
/// 3. Use the adapted prototypes for nearest-prototype classification
/// 4. Train with both classification loss AND contrastive loss
///
/// **Why the transformer helps:**
/// - In a 5-way task with dogs vs cats: Prototypes need to capture species differences
/// - In a 5-way task with dog breeds: Same dog features need to capture breed differences
/// - The transformer adjusts prototypes based on what's needed for THIS specific task
/// </para>
/// <para><b>Algorithm - FEAT:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor           # Shared backbone
/// T_phi = set_to_set_transformer        # Prototype adaptation
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract features
///         z_s = f_theta(support_x)      # Support features
///         z_q = f_theta(query_x)        # Query features
///
///         # 2. Compute initial prototypes (class means)
///         p_k = mean(z_s[class == k])   # Initial prototypes
///
///         # 3. Adapt prototypes with transformer
///         p_adapted = T_phi(p_1, ..., p_K)  # Self-attention adaptation
///
///         # 4. Classify queries by distance to adapted prototypes
///         logits = -distance(z_q, p_adapted) * temperature
///         class_loss = cross_entropy(logits, query_labels)
///
///         # 5. Contrastive loss: adapted should stay close to original
///         contrast_loss = contrastive(p_adapted, p_original)
///
///         # 6. Combined loss
///         meta_loss = alpha * contrast_loss + (1-alpha) * class_loss
///
///     # Update backbone and transformer
///     theta, phi = theta, phi - lr * grad(meta_loss)
/// </code>
/// </para>
/// <para>
/// Reference: Ye, H.J., Hu, H., Zhan, D.C., &amp; Sha, F. (2020).
/// Few-Shot Learning via Embedding Adaptation with Set-to-Set Functions. CVPR 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Few-Shot Learning via Embedding Adaptation with Set-to-Set Functions",
    "https://arxiv.org/abs/1812.03664",
    Year = 2020,
    Authors = "Han-Jia Ye, Hexiang Hu, De-Chuan Zhan, Fei Sha")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class FEATAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly FEATOptions<T, TInput, TOutput> _featOptions;

    /// <summary>
    /// The set-to-set transformer's parameters (Ye et al. 2020): per layer, multi-head attention projections
    /// <c>Wq, Wk, Wv [d, heads * TransformerDim]</c>, the output map <c>Wo, bo</c> and a layer norm, for embedding
    /// width <c>d</c>. Allocated when the first episode reveals <c>d</c>.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _transformerParams = new Vector<T>(0);

    /// <summary>The transformer's layout and the layer and head counts it was built with.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _layout;

    [AiDotNet.Attributes.Scratch]
    private int _layers;

    [AiDotNet.Attributes.Scratch]
    private int _heads = 1;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.FEAT;

    /// <summary>
    /// Initializes a new FEAT meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for FEAT.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a FEAT instance with:
    /// - A feature extractor (backbone) that maps inputs to features
    /// - A set-to-set transformer that adapts prototypes to be task-specific
    /// Both are trained jointly during meta-training.
    /// </para>
    /// </remarks>
    public FEATAlgorithm(FEATOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _featOptions = options;
    }

    /// <summary>
    /// Builds the transformer for embedding width <c>d</c>: <see cref="FEATOptions{T, TInput, TOutput}.NumTransformerLayers"/>
    /// post-norm attention blocks of <see cref="FEATOptions{T, TInput, TOutput}.NumTransformerHeads"/> heads, each head
    /// projecting to <see cref="FEATOptions{T, TInput, TOutput}.TransformerDim"/> dimensions (Glorot weights, zero biases,
    /// unit layer-norm gains).
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0];
        _layers = Math.Max(0, _featOptions.NumTransformerLayers);
        _heads = Math.Max(1, _featOptions.NumTransformerHeads);
        int keyDim = Math.Max(1, _featOptions.TransformerDim);
        var head = new HeadLayout();
        for (int l = 0; l < _layers; l++) HeadOps<T>.AddAttentionBlock(head, width, _heads, keyDim);
        _layout = head;
        _transformerParams = head.Count == 0 ? new Vector<T>(0) : head.Initialize<T>(RandomGenerator);
    }

    /// <summary>
    /// Meta-trains the embedding network and the set-to-set transformer together: each episode's class prototypes
    /// are adapted by the transformer, the queries are scored by <c>-||q - p'||^2 / temperature</c>, and the query loss
    /// is backpropagated into both.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var layout = _layout ?? new HeadLayout();
        int layers = _layers, heads = _heads;
        double temperature = Math.Max(_featOptions.Temperature, 1e-8);
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _featOptions.OuterLearningRate, new[] { _transformerParams },
            p => (support, query) => Head(support, query, Blocks(layout, p[0]), layers, heads, temperature));
        _transformerParams = head[0];
        return loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings with a copy of the trained transformer; the adapted model scores each
    /// query against the transformer-adapted prototypes, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var blocks = Blocks(_layout ?? new HeadLayout(), Tensor<T>.FromVector(_transformerParams.Clone()));
        int layers = _layers, heads = _heads;
        double temperature = Math.Max(_featOptions.Temperature, 1e-8);
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, blocks, layers, heads, temperature));
    }

    /// <summary>
    /// The transformer-adapted prototypes for <paramref name="prototypes"/> <c>[classes, d]</c>; with no transformer
    /// layers the set-to-set function is the identity and the prototypes come back unchanged (as a copy).
    /// </summary>
    internal Tensor<T> AdaptPrototypes(Tensor<T> prototypes)
    {
        if (prototypes is null) throw new ArgumentNullException(nameof(prototypes));
        using var noGrad = new NoGradScope<T>();
        if (_layout is null && _featOptions.NumTransformerLayers <= 0)
            return Tensor<T>.FromVector(prototypes.ToVector().Clone(), prototypes.Shape.ToArray());
        EnsureHeadLayout(prototypes.Shape[1]);
        var blocks = Blocks(_layout ?? new HeadLayout(), Tensor<T>.FromVector(_transformerParams));
        var adapted = Transform(prototypes, blocks, _layers, _heads);
        return Tensor<T>.FromVector(adapted.ToVector().Clone(), adapted.Shape.ToArray());
    }

    private static Tensor<T>[] Blocks(HeadLayout layout, Tensor<T> parameters)
        => layout.Count == 0 ? Array.Empty<Tensor<T>>() : layout.Split(parameters);

    /// <summary>The set-to-set function: <paramref name="layers"/> self-attention blocks over the prototypes.</summary>
    private static Tensor<T> Transform(Tensor<T> prototypes, Tensor<T>[] blocks, int layers, int heads)
    {
        var x = prototypes;
        for (int l = 0; l < layers; l++) x = HeadOps<T>.AttentionBlock(x, null, blocks, l * 7, heads);
        return x;
    }

    /// <summary>Negative squared distance to the adapted prototypes divided by the temperature (Ye et al. 2020, eq. 2).</summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] blocks, int layers, int heads, double temperature)
        => AiDotNetEngine.Current.TensorMultiplyScalar(
            FewShotHeads<T>.NegativeSquaredDistance(query, Transform(support.Prototypes(), blocks, layers, heads)),
            MathHelper.GetNumericOperations<T>().FromDouble(1.0 / temperature));
}
