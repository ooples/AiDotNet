using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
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
/// Implementation of R2-D2 (Meta-learning with Differentiable Closed-form Solvers) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// R2-D2 replaces MAML's iterative inner-loop gradient descent with a differentiable closed-form
/// ridge regression solver. The feature extractor (backbone) is meta-learned, and the final
/// classifier is computed analytically using ridge regression on the extracted features.
/// </para>
/// <para><b>For Beginners:</b> R2-D2 is a clever approach to few-shot learning:
///
/// **The Key Insight:**
/// Instead of slowly learning a classifier through gradient descent (like MAML does),
/// R2-D2 computes the optimal classifier instantly using a mathematical formula.
///
/// **How it works:**
/// 1. Pass support set through the feature extractor to get features
/// 2. Solve ridge regression on those features: w = (X^T X + lambda I)^-1 X^T y
/// 3. This gives the OPTIMAL linear classifier in one step!
/// 4. Evaluate on query set using this optimal classifier
/// 5. Backpropagate through the entire process (including the matrix solve)
/// 6. Update the feature extractor to produce better features
///
/// **Why it works:**
/// - The ridge regression formula has a known, exact derivative
/// - We can backpropagate through matrix inversion (using implicit differentiation)
/// - This trains the feature extractor to produce features that are easy to classify
///
/// **Analogy:**
/// Traditional few-shot (MAML):
///   "Here are 5 photos. Let me practice classifying them for 10 rounds... okay, now I'm ready."
/// R2-D2:
///   "Here are 5 photos. *does instant math* I know the optimal classifier. Done."
/// </para>
/// <para><b>Algorithm - R2-D2:</b>
/// <code>
/// # Initialization
/// theta = feature_extractor_params   # Meta-learned backbone
/// lambda = regularization_param      # Optionally meta-learned
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # Extract features from support set
///         X_s = feature_extractor(support_x; theta)  # [n_support, d]
///         Y_s = support_y                             # [n_support, n_classes]
///
///         # Closed-form ridge regression (the magic step!)
///         # w = (X_s^T X_s + lambda I)^-1 X_s^T Y_s
///         A = X_s^T @ X_s + lambda * I               # [d, d]
///         w = solve(A, X_s^T @ Y_s)                  # [d, n_classes]
///
///         # Extract features from query set and classify
///         X_q = feature_extractor(query_x; theta)    # [n_query, d]
///         predictions = X_q @ w                       # [n_query, n_classes]
///
///         # Compute query loss
///         meta_loss_i = loss(predictions, query_y)
///
///     # Outer loop: Update backbone (and optionally lambda)
///     theta = theta - beta * mean(grad(meta_loss, theta))
///     if learn_lambda:
///         lambda = lambda - beta * mean(grad(meta_loss, lambda))
/// </code>
/// </para>
/// <para><b>Key Insights:</b>
///
/// 1. **Closed-Form = No Inner Loop**: Ridge regression has an exact solution, so there's
///    no iterative optimization. This is both faster and more stable than MAML.
///
/// 2. **Differentiable Matrix Solve**: The gradient of the loss with respect to the features
///    flows through the matrix inversion using the identity: d(A^-1)/dA = -A^-1 (dA) A^-1.
///
/// 3. **Feature Learning**: The backbone learns to produce features where ridge regression
///    works well, which means linearly separable features with good margins.
///
/// 4. **Woodbury Identity**: When n_support &lt;&lt; d (few-shot), we can use the Woodbury
///    identity to invert a smaller n x n matrix instead of d x d.
/// </para>
/// <para>
/// Reference: Bertinetto, L., Henriques, J. F., Torr, P., &amp; Vedaldi, A. (2019).
/// Meta-learning with Differentiable Closed-form Solvers. ICLR 2019.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Meta-Learning with Differentiable Closed-Form Solvers",
    "https://arxiv.org/abs/1805.08136",
    Year = 2019,
    Authors = "Luca Bertinetto, Joao F. Henriques, Philip H.S. Torr, Andrea Vedaldi")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class R2D2Algorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly R2D2Options<T, TInput, TOutput> _r2d2Options;

    /// <summary>
    /// The current ridge regression regularization parameter (lambda).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Lambda can be meta-learned (when LearnLambda is true) or kept fixed.
    /// It controls the trade-off between fitting the support set and regularization.
    /// </para>
    /// <para><b>For Beginners:</b> This is the regularization strength for the ridge regression
    /// classifier. If LearnLambda is true, this value will be automatically optimized during
    /// meta-training to find the best balance.
    /// </para>
    /// </remarks>
    private double _lambda;

    /// <summary>
    /// Gets the current lambda (regularization) value.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns the current regularization strength. If LearnLambda
    /// was set to true, this may differ from the initial value as the algorithm has optimized it.
    /// </para>
    /// </remarks>
    public double Lambda => _lambda;

    /// <summary>
    /// Initializes a new instance of the R2-D2 algorithm.
    /// </summary>
    /// <param name="options">Configuration options for R2-D2.</param>
    /// <exception cref="ArgumentNullException">Thrown when options or MetaModel is null.</exception>
    /// <remarks>
    /// <para>
    /// Initializes the feature extractor, ridge regression lambda, and meta-training state.
    /// </para>
    /// <para><b>For Beginners:</b> Creates a new R2-D2 meta-learner. You need:
    /// - A feature extractor (MetaModel) that converts inputs to feature vectors
    /// - Configuration options (lambda, learning rates, etc.)
    /// The algorithm will meta-learn the feature extractor and optionally lambda.
    /// </para>
    /// </remarks>
    public R2D2Algorithm(R2D2Options<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _r2d2Options = options;
        _lambda = options.Lambda;
    }

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.R2D2;

    /// <summary>
    /// Trains the embedding network through the ridge-regression head (Bertinetto et al. 2019): each episode solves
    /// the ridge problem on its support embeddings, scores its queries with <c>alpha * Q W + beta</c>, and
    /// backpropagates the query cross-entropy into the network. With <see cref="R2D2Options{T, TInput, TOutput}.LearnLambda"/>
    /// the regularizer is then meta-learned in log space by a central difference of the same loss.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var metaGradients = new List<Vector<T>>();
        var losses = new List<T>();
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            ParamModel.SetParameters(initParams);
            var (loss, gradient) = FewShotHeadEpisode(task, Head);
            losses.Add(loss);
            metaGradients.Add(ClipGradients(gradient));
        }

        ApplyOuterUpdate(initParams, metaGradients, _r2d2Options.OuterLearningRate);
        if (_r2d2Options.LearnLambda)
        {
            UpdateLambda(taskBatch);
        }

        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by solving the ridge regression on the support embeddings; the adapted model scores queries with
    /// <c>alpha * Q W + beta</c>, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        double lambda = _lambda;
        return new FewShotHeadModel<T, TInput, TOutput>(
            MetaModel, task.SupportInput, task.SupportOutput, (support, query) => FewShotHeads<T>.Ridge(support, query, lambda, 1.0, 0.0));
    }

    private Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query) => FewShotHeads<T>.Ridge(support, query, _lambda, 1.0, 0.0);

    /// <summary>One step on log(lambda) along the central-difference derivative of the batch's query loss.</summary>
    private void UpdateLambda(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        const double step = 1e-3;
        double logLambda = Math.Log(Math.Max(_lambda, 1e-8));
        double up = BatchLoss(taskBatch, Math.Exp(logLambda + step));
        double down = BatchLoss(taskBatch, Math.Exp(logLambda - step));
        double derivative = (up - down) / (2 * step);
        if (double.IsNaN(derivative) || double.IsInfinity(derivative)) return;
        _lambda = Math.Exp(Math.Max(-10.0, Math.Min(10.0, logLambda - _r2d2Options.OuterLearningRate * derivative)));
    }

    private double BatchLoss(TaskBatch<T, TInput, TOutput> taskBatch, double lambda)
    {
        if (taskBatch.Tasks.Length == 0) return 0;
        using var noGrad = new NoGradScope<T>();
        var crossEntropy = new AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss<T>();
        Tensor<T>? total = null;
        foreach (var task in taskBatch.Tasks)
        {
            var supportLabels = Engine.TensorRound(ClassifierOutputs<T>.Labels(task.SupportOutput, int.MaxValue)).Cast<int>().ToArray();
            var queryLabels = Engine.TensorRound(ClassifierOutputs<T>.Labels(task.QueryOutput, int.MaxValue)).Cast<int>().ToArray();
            var episode = PrototypeEpisode<T>.Build(supportLabels, queryLabels);
            var support = new FewShotSupport<T>(ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.SupportInput)), supportLabels, episode);
            var logits = FewShotHeads<T>.Ridge(support, ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.QueryInput)), lambda, 1.0, 0.0);
            var loss = crossEntropy.ComputeTapeLoss(logits, episode.QueryTarget);
            total = total is null ? loss : Engine.TensorAdd(total, loss);
        }

        // One host read for the whole batch rather than one per task.
        return total is null ? 0 : NumOps.ToDouble(total.GetFlat(0)) / taskBatch.Tasks.Length;
    }
}
