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
/// Implementation of LaplacianShot (Laplacian Regularized Few-Shot Learning).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// LaplacianShot augments nearest-centroid classification with Laplacian regularization
/// over a kNN graph of query features. This propagates labels from confident predictions
/// to uncertain ones based on feature similarity.
/// </para>
/// <para><b>For Beginners:</b> LaplacianShot adds graph-based label propagation:
///
/// **Step 1: Initial classification (like SimpleShot)**
/// Classify each query by distance to support centroids.
///
/// **Step 2: Build similarity graph**
/// Connect each query to its k nearest neighbors (in feature space).
///
/// **Step 3: Label propagation**
/// Iteratively smooth predictions across the graph:
/// - If your neighbors are confidently "cat", you should also lean toward "cat"
/// - The Laplacian matrix encodes this smoothness constraint mathematically
///
/// **Why it helps:**
/// Query examples near the decision boundary get "pulled" toward the correct class
/// by their more confident neighbors, reducing boundary errors.
/// </para>
/// <para><b>Algorithm - LaplacianShot:</b>
/// <code>
/// # Given: prototypes p_k, query features z_q
///
/// # 1. Initial logits from nearest centroid
/// logits = -||z_q - p_k||^2              # [Q, K]
///
/// # 2. Build kNN graph over query features
/// W[i,j] = exp(-||z_q[i] - z_q[j]||^2 / sigma)  if j in kNN(i)
/// D = diag(sum(W, axis=1))               # Degree matrix
/// L = D - W                               # Graph Laplacian
///
/// # 3. Laplacian-regularized classification
/// # Solve: min_Y ||Y - logits||^2 + lambda * trace(Y^T L Y)
/// # Solution: Y = (I + lambda * L)^-1 * logits
/// predictions = (I + lambda * L)^-1 @ logits
/// </code>
/// </para>
/// <para>
/// Reference: Ziko, I., Dolz, J., Granger, E., &amp; Ben Ayed, I. (2020).
/// Laplacian Regularized Few-Shot Learning. ICML 2020.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Laplacian Regularized Few-Shot Learning",
    "https://arxiv.org/abs/2006.15486",
    Year = 2020,
    Authors = "Imtiaz Masud Ziko, Jose Dolz, Eric Granger, Ismail Ben Ayed")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class LaplacianShotAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly LaplacianShotOptions<T, TInput, TOutput> _lapShotOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.LaplacianShot;

    /// <summary>
    /// Initializes a new LaplacianShot meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for LaplacianShot.</param>
    public LaplacianShotAlgorithm(LaplacianShotOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _lapShotOptions = options;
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

        ApplyOuterUpdate(initParams, metaGradients, _lapShotOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies the head, with the settings captured now, to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        int neighbours = _lapShotOptions.KNearestNeighbors;
        double weight = _lapShotOptions.LaplacianWeight;
        int iterations = _lapShotOptions.PropagationIterations;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => FewShotHeads<T>.LaplacianRefine(support, query, neighbours, weight, iterations));
    }

    /// <summary>Training scores the queries by negative squared distance to the class centroids.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes());

    /// <summary>
    /// Laplacian-regularized transductive assignment (Ziko et al. 2020): unary distances to the class centroids plus
    /// a k-nearest-neighbour Laplacian term between the queries, solved by the bound-optimization iterations.
    /// </summary>
}
