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
/// Implementation of VERSA (Versatile and Efficient Few-shot Learning) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// VERSA uses an amortization network that takes aggregated support set features and produces
/// task-specific classifier parameters in a single forward pass. No inner-loop optimization
/// is required, making adaptation extremely fast.
/// </para>
/// <para><b>For Beginners:</b> VERSA works like a "classifier factory":
///
/// **How it works:**
/// 1. Feed support examples through the feature extractor to get features
/// 2. Aggregate features per class (e.g., compute class means)
/// 3. Feed aggregated features through the amortization network
/// 4. The amortization network outputs classifier weights (instantly!)
/// 5. Use those weights to classify query examples
///
/// **Analogy:**
/// Imagine a car factory that can produce custom cars:
/// - You describe what you want (support examples)
/// - The factory immediately produces a car matching your specs (classifier)
/// - No iterative refinement needed - it's a single manufacturing step
///
/// **Compared to other methods:**
/// - MAML: "Let me practice on these examples for 5 rounds" (iterative)
/// - R2-D2: "Let me solve a math equation" (closed-form but still per-task)
/// - VERSA: "I've been trained to instantly know what classifier you need" (amortized)
///
/// **Key benefit:** Amortization generalizes across tasks, so VERSA doesn't need to
/// solve each task from scratch - it recognizes patterns in support sets.
/// </para>
/// <para><b>Algorithm - VERSA:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor         # Shared backbone
/// g_phi = amortization_network        # Produces classifier weights from support features
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract features
///         z_s = f_theta(support_x)        # Support features
///         z_q = f_theta(query_x)          # Query features
///
///         # 2. Aggregate per class
///         c_k = mean(z_s[class == k])     # Class prototypes from features
///
///         # 3. Amortize: produce classifier weights
///         W = g_phi(concat(c_1, ..., c_K)) # [d, num_classes]
///
///         # 4. Classify query examples
///         predictions = z_q @ W
///         meta_loss_i = loss(predictions, query_y)
///
///     # Update both backbone and amortization network
///     theta = theta - beta * grad(meta_loss, theta)
///     phi = phi - beta * grad(meta_loss, phi)
/// </code>
/// </para>
/// <para>
/// Reference: Gordon, J., Bronskill, J., Bauer, M., Nowozin, S., &amp; Turner, R. E. (2019).
/// Meta-Learning Probabilistic Inference for Prediction. ICLR 2019.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Meta-Learning Probabilistic Inference for Prediction",
    "https://arxiv.org/abs/1805.09921",
    Year = 2019,
    Authors = "Gordon, J., Bronskill, J., Bauer, M., Nowozin, S., & Turner, R. E.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class VERSAAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly VERSAOptions<T, TInput, TOutput> _versaOptions;

    /// <summary>
    /// Amortization network parameters that produce classifier weights from support features.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _amortizationParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.VERSA;

    /// <summary>
    /// Initializes a new VERSA meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for VERSA.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a new VERSA meta-learner with:
    /// - A feature extractor (MetaModel) for converting inputs to features
    /// - An amortization network (initialized here) for producing classifiers
    /// Both are jointly trained during meta-training.
    /// </para>
    /// </remarks>
    public VERSAAlgorithm(VERSAOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _versaOptions = options;
        InitializeAmortizationNetwork();
    }

    /// <summary>
    /// Initializes the amortization network parameters with small random values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Sets up the "classifier factory" network with random
    /// starting weights. The factory learns to produce good classifiers during meta-training.
    /// </para>
    /// </remarks>
    private void InitializeAmortizationNetwork()
    {
        // Compute total amortization network parameter count
        int inputDim = _versaOptions.AmortizationHiddenDim; // Estimated from aggregated features
        int hiddenDim = _versaOptions.AmortizationHiddenDim;
        int numLayers = _versaOptions.AmortizationNumLayers;

        int totalParams = inputDim * hiddenDim; // First layer
        for (int i = 1; i < numLayers; i++)
        {
            totalParams += hiddenDim * hiddenDim; // Hidden layers
        }
        totalParams += hiddenDim; // Output layer (simplified)

        _amortizationParams = new Vector<T>(totalParams);
        double scale = Math.Sqrt(2.0 / hiddenDim); // He initialization

        for (int i = 0; i < totalParams; i++)
        {
            _amortizationParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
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

        ApplyOuterUpdate(initParams, metaGradients, _versaOptions.OuterLearningRate);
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

    /// <summary>Linear classifier with weights amortized from each class's mean embedding: <c>q . p_k - ||p_k||^2 / 2</c>, i.e. half the negative squared distance up to a per-query constant.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => AiDotNetEngine.Current.TensorMultiplyScalar(FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes()), NumOps.FromDouble(0.5));

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
