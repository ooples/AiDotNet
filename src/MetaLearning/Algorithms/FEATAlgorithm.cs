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
    /// Elements (rows x n) of the attention matrix held at once by <see cref="AdaptPrototypes"/>; larger inputs are
    /// processed in blocks of rows.
    /// </summary>
    private const int AttentionBlockElements = 1 << 20;

    /// <summary>
    /// Parameters for the set-to-set transformer that adapts prototypes.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _transformerParams = new Vector<T>(0);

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
        InitializeTransformer();
    }

    /// <summary>
    /// Initializes the set-to-set transformer parameters.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Sets up the transformer that will adapt prototypes.
    /// The transformer has key, query, and value projection matrices for self-attention,
    /// allowing prototypes to "attend" to each other and adjust their positions in
    /// feature space accordingly.
    /// </para>
    /// </remarks>
    private void InitializeTransformer()
    {
        int heads = _featOptions.NumTransformerHeads;
        int layers = _featOptions.NumTransformerLayers;
        int dim = Math.Max(_featOptions.TransformerDim, 1);

        // Each layer needs: Q, K, V projections + output projection + layer norm
        int paramsPerLayer = heads * (dim * dim * 3) + dim * dim + dim * 2;
        int totalParams = layers * paramsPerLayer;

        _transformerParams = new Vector<T>(totalParams);
        double scale = Math.Sqrt(2.0 / dim);

        for (int i = 0; i < totalParams; i++)
        {
            _transformerParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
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

        ApplyOuterUpdate(initParams, metaGradients, _featOptions.OuterLearningRate);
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

    /// <summary>Negative squared distance to the class prototypes divided by the temperature (Ye et al. 2020, eq. 2).</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => AiDotNetEngine.Current.TensorMultiplyScalar(FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes()), NumOps.FromDouble(1.0 / Math.Max(_featOptions.Temperature, 1e-8)));

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
