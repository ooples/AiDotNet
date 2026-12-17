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
/// Implementation of SIB (Sequential Information Bottleneck) for transductive few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// SIB uses the information bottleneck principle to iteratively refine cluster assignments
/// for transductive few-shot classification. It processes all examples (support + query) jointly,
/// optimizing a trade-off between information retention and compression.
/// </para>
/// <para><b>For Beginners:</b> SIB is like an intelligent clustering algorithm:
///
/// **How it works:**
/// 1. Start with class prototypes from support examples
/// 2. Assign all query examples to the closest prototype (initial clusters)
/// 3. Iteratively refine:
///    a. For each example, compute KL divergence to each cluster
///    b. Reassign to the best cluster (minimum KL divergence)
///    c. Update cluster statistics
///    d. Repeat until convergence
/// 4. Multiple restarts ensure we don't get stuck in bad solutions
///
/// **Information Bottleneck trade-off:**
/// - Want to KEEP: Information about which class each example belongs to
/// - Want to REMOVE: Noise, irrelevant variations, outlier effects
/// - Beta parameter controls this balance
///
/// **Why multiple restarts?**
/// The SIB optimization landscape can have local optima. Running from different
/// starting points increases the chance of finding the globally best clustering.
/// </para>
/// <para><b>Algorithm - SIB:</b>
/// <code>
/// # Given: support features z_s, query features z_q, support labels y_s
///
/// best_score = -inf
/// for restart in range(R):
///     # 1. Initialize centroids from support prototypes (with random perturbation)
///     centroids = class_means(z_s, y_s) + noise
///
///     # 2. SIB optimization loop
///     for iter in range(T):
///         # Assign all examples to clusters via KL divergence
///         for each example x:
///             p(c|x) = softmax(-beta * KL(p(.|x) || p(.|c)) / temperature)
///
///         # Update cluster statistics
///         for each cluster c:
///             p(.|c) = weighted_mean(p(.|x) for x assigned to c)
///
///         # Check convergence
///         if assignments_unchanged: break
///
///     # 3. Keep best restart
///     score = mutual_information(assignments)
///     if score > best_score:
///         best_assignments = assignments
///         best_score = score
///
/// # Output query labels from best_assignments
/// </code>
/// </para>
/// <para>
/// Reference: Hu, Y., Gripon, V., &amp; Pateux, S. (2020).
/// Leveraging the Feature Distribution in Transfer-based Few-Shot Learning.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Transductive Information Maximization for Few-Shot Learning",
    "https://arxiv.org/abs/2008.11297",
    Year = 2020,
    Authors = "Malik Boudiaf, Ziko Imtiaz Masud, Jerome Rony, Jose Dolz, Pablo Piantanida, Ismail Ben Ayed")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class SIBAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly SIBOptions<T, TInput, TOutput> _sibOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.SIB;

    /// <summary>
    /// Initializes a new SIB meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for SIB.</param>
    public SIBAlgorithm(SIBOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _sibOptions = options;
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

        ApplyOuterUpdate(initParams, metaGradients, _sibOptions.OuterLearningRate);
        return ComputeMean(losses);
    }

    /// <summary>
    /// Adapts by storing the support embeddings; the adapted model applies the head, with the settings captured now, to the query
    /// embeddings, one score column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        int restarts = Math.Max(1, _sibOptions.NumRestarts);
        int iterations = Math.Max(1, _sibOptions.NumSIBIterations);
        double temperature = Math.Max(_sibOptions.Temperature, 1e-8);
        int seed = RandomGenerator.Next();
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => RefineWithRestarts(support, query, restarts, iterations, temperature, seed).Logits);
    }

    /// <summary>Training uses the centroid distances; adaptation refines the class centres transductively on the queries (soft k-means).</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.NegativeSquaredDistance(query, support.Prototypes());

    /// <summary>
    /// Runs <paramref name="restarts"/> independent transductive refinements of <paramref name="iterations"/> rounds
    /// each and returns the logits and objective of the one with the lowest finite soft k-means objective. The first run starts at
    /// the support centroids; every other run starts at the centroids perturbed by Gaussian noise with the support
    /// set's per-feature spread, from its own seed.
    /// </summary>
    internal static (Tensor<T> Logits, double Objective) RefineWithRestarts(
        FewShotSupport<T> support, Tensor<T> query, int restarts, int iterations, double temperature, int seed)
    {
        var engine = AiDotNetEngine.Current;
        var centroids = support.Prototypes();
        Tensor<T>? best = null;
        double bestObjective = double.PositiveInfinity;
        double[] spread;
        using (new NoGradScope<T>())
        {
            var mean = engine.ReduceMean(support.Embeddings, new[] { 0 }, keepDims: true);
            var centered = engine.TensorSubtract(support.Embeddings, engine.TensorBroadcastTo(mean, support.Embeddings._shape));
            spread = engine.TensorSqrt(engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false))
                .Cast<double>().ToVector().ToArray();
        }

        for (int r = 0; r < restarts; r++)
        {
            var start = centroids;
            if (r > 0)
            {
                var random = RandomHelper.CreateSeededRandom(unchecked(seed + 7919 * r));
                int classes = centroids.Shape[0], width = centroids.Shape[1];
                var noise = new double[classes * width];
                for (int i = 0; i < noise.Length; i++)
                {
                    double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
                    noise[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * spread[i % width];
                }

                start = engine.TensorAdd(centroids, new Tensor<double>(noise, new[] { classes, width }).Cast<T>());
            }

            var (logits, prototypes) = FewShotHeads<T>.SoftKMeans(support, query, iterations, temperature, start);
            double objective = FewShotHeads<T>.SoftKMeansObjective(support, query, prototypes, temperature);
            if (best is null || (!double.IsNaN(objective) && !double.IsInfinity(objective) && objective < bestObjective))
            {
                best = logits;
                if (!double.IsNaN(objective) && !double.IsInfinity(objective)) bestObjective = objective;
            }
        }

        return best is null
            ? (FewShotHeads<T>.NegativeSquaredDistance(query, centroids), double.NaN)
            : (best, bestObjective);
    }
}
