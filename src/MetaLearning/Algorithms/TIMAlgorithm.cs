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
/// Implementation of TIM (Transductive Information Maximization) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// TIM is a transductive few-shot method that refines query predictions by maximizing
/// mutual information between features and predicted labels. It processes all query
/// examples jointly, using the query set's structure for better classification.
/// </para>
/// <para><b>For Beginners:</b> TIM lets query examples help classify each other:
///
/// **The key insight:**
/// If you're classifying 15 query examples into 5 classes, you know each class
/// should get roughly 3 examples. TIM uses this constraint along with confidence
/// maximization to iteratively refine predictions.
///
/// **How it works:**
/// 1. Start with initial predictions (e.g., nearest centroid from support set)
/// 2. Iteratively refine by optimizing:
///    - Each query should be confidently assigned to ONE class (low conditional entropy)
///    - Classes should be balanced overall (high marginal entropy)
///    - Don't deviate too far from initial predictions
/// 3. After convergence, output the refined predictions
///
/// **Why it works:**
/// By processing queries together, TIM avoids "lonely" misclassifications.
/// If most queries near a centroid say "class A", the outlier gets pulled in too.
/// </para>
/// <para><b>Algorithm - TIM:</b>
/// <code>
/// # Given: support features z_s, query features z_q, support labels y_s
///
/// # 1. Initial predictions using prototypes
/// p_k = mean(z_s[class == k])           # Class prototypes
/// logits_0 = -||z_q - p_k||^2 * temp   # Initial logits
/// q_0 = softmax(logits_0)               # Initial soft assignments
///
/// # 2. Transductive refinement
/// for t in range(T):
///     # Conditional entropy: encourage confident predictions
///     H_cond = -sum(q_t * log(q_t))
///
///     # Marginal entropy: encourage balanced class usage
///     q_bar = mean(q_t, axis=0)          # Average assignment per class
///     H_marg = -sum(q_bar * log(q_bar))
///
///     # Objective: maximize mutual information = H_marg - H_cond
///     L = alpha * H_cond - beta * H_marg
///
///     # Gradient step on soft assignments
///     q_{t+1} = q_t - lr * grad(L, q_t)
///     q_{t+1} = softmax(q_{t+1})         # Re-normalize
///
/// # 3. Output refined predictions
/// predictions = argmax(q_T)
/// </code>
/// </para>
/// <para>
/// Reference: Boudiaf, M., Ziko, I., Rony, J., Dolz, J., Piantanida, P., &amp; Ben Ayed, I. (2020).
/// Information Maximization for Few-Shot Learning. NeurIPS 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Information Maximization for Few-Shot Learning",
    "https://arxiv.org/abs/2008.11297",
    Year = 2020,
    Authors = "Boudiaf, M., Ziko, I., Rony, J., Dolz, J., Piantanida, P., & Ben Ayed, I.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class TIMAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly TIMOptions<T, TInput, TOutput> _timOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.TIM;

    /// <summary>
    /// Initializes a new TIM meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for TIM.</param>
    public TIMAlgorithm(TIMOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _timOptions = options;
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

        ApplyOuterUpdate(initParams, metaGradients, _timOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies the head, with the settings captured now, to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        double temperature = _timOptions.Temperature;
        int iterations = _timOptions.TransductiveIterations;
        double step = _timOptions.InnerLearningRate;
        double conditional = _timOptions.ConditionalEntropyWeight;
        double marginal = _timOptions.MarginalEntropyWeight;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => FewShotHeads<T>.MutualInformation(support, query, temperature, iterations, step, 0.1, conditional, marginal));
    }

    /// <summary>Training scores the queries by <c>-temperature / 2 * ||z - c_k||^2</c> to the class centroids.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => AiDotNetEngine.Current.TensorMultiplyScalar(
            FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes()), NumOps.FromDouble(_timOptions.Temperature / 2));

    /// <summary>
    /// TIM (Boudiaf et al. 2020): the classifier weights maximize the mutual information between the query
    /// features and their predictions, regularized by the support cross-entropy (weight 0.1 as in the paper).
    /// </summary>
}
