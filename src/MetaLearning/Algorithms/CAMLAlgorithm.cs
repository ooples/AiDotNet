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
/// Implementation of CAML (Context-Aware Meta-Learning) (Fifty et al., NeurIPS 2023).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// CAML uses a frozen pretrained backbone with a lightweight context module that adapts
/// features based on the support set. Classification is performed by comparing query features
/// to context-adapted class prototypes.
/// </para>
/// <para><b>For Beginners:</b> CAML is built on a simple but powerful insight:
///
/// **The insight:**
/// Modern pretrained models (CLIP, DINO) produce such good features that you don't
/// need to fine-tune them. Instead, learn a lightweight context module that adapts
/// how you USE the features for each specific task.
///
/// **How it works:**
/// 1. Extract features using a frozen pretrained backbone (no gradient computation needed)
/// 2. Compute class prototypes from support features (like ProtoNets)
/// 3. Pass prototypes through a context module that adjusts them based on the task
/// 4. Classify queries by distance to context-adapted prototypes
///
/// **Why freeze the backbone?**
/// - Much faster training (no backbone gradients)
/// - Avoids overfitting on small support sets
/// - Preserves the rich representations learned during pretraining
/// - Only the small context module needs to be meta-learned
/// </para>
/// <para><b>Algorithm - CAML:</b>
/// <code>
/// # Components
/// f_theta = frozen_backbone           # Pretrained feature extractor (NOT updated)
/// g_phi = context_module              # Lightweight context adaptation (meta-learned)
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract features (no gradient needed for backbone)
///         z_s = f_theta(support_x)
///         z_q = f_theta(query_x)
///
///         # 2. Compute class prototypes
///         p_k = mean(z_s[class == k])
///
///         # 3. Context adaptation
///         context = aggregate(z_s)           # Summarize support set
///         p_adapted = g_phi(p_k, context)    # Adapt prototypes using context
///
///         # 4. Classify queries
///         logits = cosine_similarity(z_q, p_adapted)
///         loss = cross_entropy(logits, query_labels)
///
///     # Only update context module
///     phi = phi - lr * grad(loss)
/// </code>
/// </para>
/// <para>
/// Reference: Fifty, C., Duan, D., Junkins, R.G., Amid, E., Leskovec, J.,
/// Re, C., &amp; Thrun, S. (2023). Context-Aware Meta-Learning. NeurIPS 2023.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Context-Aware Meta-Learning",
    "https://arxiv.org/abs/2310.10971",
    Year = 2023,
    Authors = "Christopher Fifty, Dennis Duan, Ronald G. Junkins, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class CAMLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly CAMLOptions<T, TInput, TOutput> _camlOptions;

    /// <summary>Parameters for the lightweight context module.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _contextParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.CAML;

    /// <summary>Initializes a new CAML meta-learner.</summary>
    /// <param name="options">Configuration options for CAML.</param>
    public CAMLAlgorithm(CAMLOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _camlOptions = options;
    }

    /// <summary>The context module's layout for the current embedding width.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _layout;

    /// <summary>
    /// Builds the context module for embedding width <c>d</c> and context width <c>m = ContextDimension</c>: an input
    /// map <c>[x, label] W + b</c> (<c>2d -> m</c>), a learned "unknown label" vector <c>[1, d]</c> for the queries, and
    /// a non-causal self-attention block over the whole episode sequence.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0];
        int dim = Math.Max(1, _camlOptions.ContextDimension);
        var head = new HeadLayout();
        head.Linear(2 * width, dim);
        head.Add(1, width, HeadInit.Zeros);
        HeadOps<T>.AddAttentionBlock(head, dim, 1, dim);
        _layout = head;
        _contextParams = head.Initialize<T>(RandomGenerator);
    }

    /// <summary>
    /// Meta-trains the context module on a frozen backbone (Fifty et al. 2024 keep the pretrained encoder fixed and learn
    /// only the sequence model): each episode is encoded as one sequence of support and query elements, and the query
    /// loss is backpropagated into the context module alone.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var layout = _layout ?? throw new InvalidOperationException("The context module was not allocated.");
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _camlOptions.OuterLearningRate, new[] { _contextParams },
            p => (support, query) => Head(support, query, layout.Split(p[0])), trainEmbedding: false);
        _contextParams = head[0];
        return loss;
    }

    /// <summary>
    /// Adapts with no gradient steps, as CAML does: the adapted model runs the episode sequence through a copy of the
    /// trained context module and scores each query, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var weights = (_layout ?? throw new InvalidOperationException("The context module was not allocated."))
            .Split(Tensor<T>.FromVector(_contextParams.Clone()));
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, weights));
    }

    /// <summary>
    /// The episode sequence model. Each support element is <c>[x, p_y]</c>: its embedding beside the mean embedding of
    /// its class, which carries the label without fixing a class order (the paper's label encoding plays the same
    /// role); each query is <c>[q, u]</c> with the learned unknown-label vector <c>u</c>. All elements attend to each
    /// other; each query output is scored by <c>-||z_q - mean_c(z_s)||^2</c> against the class means of the support
    /// outputs.
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] p)
    {
        var engine = AiDotNetEngine.Current;
        int rows = support.Embeddings.Shape[0];
        var labelRows = engine.TensorMatMul(support.OneHot, support.Prototypes());
        var supportElements = engine.TensorConcatenate(new[] { support.Embeddings, labelRows }, 1);
        var unknown = engine.TensorBroadcastTo(p[2], new[] { query.Shape[0], p[2].Shape[1] });
        var queryElements = engine.TensorConcatenate(new[] { query, unknown }, 1);
        var sequence = HeadOps<T>.Linear(engine.TensorConcatenate(new[] { supportElements, queryElements }, 0), p[0], p[1]);
        var context = HeadOps<T>.AttentionBlock(sequence, null, p, 3, 1);
        var supportOut = HeadOps<T>.Rows(context, 0, rows);
        var queryOut = HeadOps<T>.Rows(context, rows, query.Shape[0]);
        return FewShotHeads<T>.NegativeSquaredDistance(queryOut, support.Prototypes(supportOut));
    }
}
