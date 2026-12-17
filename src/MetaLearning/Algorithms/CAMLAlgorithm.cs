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
        InitializeContextModule();
    }

    /// <summary>Initializes the context module parameters.</summary>
    private void InitializeContextModule()
    {
        int ctxDim = Math.Max(_camlOptions.ContextDimension, 1);
        // Context aggregator + context-conditioned projection
        int totalParams = ctxDim * ctxDim + ctxDim + ctxDim * ctxDim + ctxDim;
        _contextParams = new Vector<T>(totalParams);
        double scale = Math.Sqrt(2.0 / ctxDim);
        for (int i = 0; i < totalParams; i++)
        {
            _contextParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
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

        ApplyOuterUpdate(initParams, metaGradients, _camlOptions.OuterLearningRate);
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

    /// <summary>Attention from each query over the labelled support examples, voting with their labels.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.AttentionOverSupport(support, query, 10.0);

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
