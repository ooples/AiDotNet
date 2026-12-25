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
/// Implementation of SimpleShot for few-shot learning via nearest-centroid classification.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// SimpleShot shows that a well-trained feature extractor combined with simple feature
/// normalization and nearest-centroid classification can match or exceed many complex
/// meta-learning algorithms. No inner-loop adaptation is needed.
/// </para>
/// <para><b>For Beginners:</b> SimpleShot is the "surprisingly effective baseline":
///
/// **How it works:**
/// 1. Train a feature extractor on the raw features, without the normalization below
/// 2. For each new task:
///    a. Extract features from all support examples
///    b. Normalize features (L2 or centered L2)
///    c. Compute class centroids (average feature per class)
///    d. Classify queries by nearest centroid
///
/// **Why it matters:**
/// SimpleShot demonstrates that much of few-shot learning performance comes from
/// having a good feature extractor, not from complex adaptation mechanisms.
/// Many SOTA methods' improvements come from better features, not better meta-learning.
///
/// **When to use:**
/// - As a strong baseline before trying complex methods
/// - When you need fast inference with no adaptation cost
/// - When you have a good pretrained feature extractor
/// </para>
/// <para><b>Algorithm - SimpleShot:</b>
/// <code>
/// # Training: cross-entropy on the raw features, scored by squared distance to the class means
/// Train f_theta on episodes of the base classes
///
/// # For each few-shot task:
///     # 1. Extract features
///     z_s = f_theta(support_x)     # Support features [N*K, d]
///     z_q = f_theta(query_x)       # Query features [N*Q, d]
///
///     # 2. Normalize features
///     if CL2N:
///         mean = mean(z_s)          # Compute centroid of all support features
///         z_s = (z_s - mean) / ||z_s - mean||   # Center then L2 normalize
///         z_q = (z_q - mean) / ||z_q - mean||
///     elif L2:
///         z_s = z_s / ||z_s||
///         z_q = z_q / ||z_q||
///
///     # 3. Compute class centroids
///     c_k = mean(z_s[class == k])   # Centroid for class k
///
///     # 4. Classify by nearest centroid
///     predictions = argmin_k distance(z_q, c_k)
/// </code>
/// </para>
/// <para>
/// Reference: Wang, Y., Chao, W.L., Weinberger, K.Q., &amp; van der Maaten, L. (2019).
/// SimpleShot: Revisiting Nearest-Neighbor Classification for Few-Shot Learning.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SimpleShot: Revisiting Nearest-Neighbor Classification for Few-Shot Learning",
    "https://arxiv.org/abs/1911.04623",
    Year = 2019,
    Authors = "Yan Wang, Wei-Lun Chao, Kilian Q. Weinberger, Laurens van der Maaten")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class SimpleShotAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly SimpleShotOptions<T, TInput, TOutput> _simpleShotOptions;

    /// <summary>
    /// Cached feature mean for CL2N normalization, computed from training features.
    /// </summary>
    /// <remarks>
    /// Empty until meta-training computes it. It used to be null, which the parameter registry reads as a slot not
    /// yet fitted, so the learner's whole parameter surface - GetParameters, Serialize, every copy - threw
    /// ParameterLayoutNotReadyException before the first meta-training step.
    /// </remarks>
    [Buffer]
    private Vector<T> _featureMean = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.SimpleShot;

    /// <summary>
    /// Initializes a new SimpleShot meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for SimpleShot.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a SimpleShot instance with a feature extractor.
    /// SimpleShot trains the feature extractor normally (no episodic training), then
    /// uses nearest-centroid classification with normalized features for few-shot tasks.
    /// </para>
    /// </remarks>
    public SimpleShotAlgorithm(SimpleShotOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _simpleShotOptions = options;
    }

    /// <summary>
    /// Trains the embedding network through the nearest-centroid head: each episode's query embeddings are scored
    /// against its support centroids and cross-entropy on the query labels is backpropagated into the network.
    /// The CL2N centring mean is then refreshed from the batch's support embeddings.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        // The features are normalized and compared by the chosen metric only when a task is answered (Wang et al.,
        // 2019). Training uses the raw features, and squared distances to the class means are linear class scores.
        // Trained through the normalization the scores lie between -4 and 0, or -1 and 1 for the cosine: the
        // cross-entropy then stays large and keeps pulling, however well the classes are separated.
        var (loss, _) = MetaTrainThroughHead(
            taskBatch, _simpleShotOptions.OuterLearningRate, Array.Empty<Vector<T>>(),
            _ => (support, query) => Head(support, query, "euclidean"));
        UpdateFeatureMean(taskBatch);
        return loss;
    }

    /// <summary>
    /// Adapts by storing the normalized support embeddings: the adapted model scores each query by its distance to
    /// the class centroids (Wang et al. 2019), one column per support class. The normalization, the distance and the
    /// CL2N mean are captured now, so later meta-training does not change this adapted model.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        string normalization = _simpleShotOptions.NormalizationType;
        string metric = _simpleShotOptions.DistanceMetric;
        var mean = _featureMean.Clone();
        return new FewShotHeadModel<T, TInput, TOutput>(
            MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, metric),
            rows => Normalize(rows, normalization, mean));
    }

    /// <summary>Nearest-centroid logits: negative squared Euclidean distance, or cosine similarity.</summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, string metric)
    {
        var centroids = support.Prototypes();
        return string.Equals(metric, "cosine", StringComparison.OrdinalIgnoreCase)
            ? FewShotHeads<T>.Cosine(query, centroids, 1.0)
            : FewShotHeads<T>.NegativeSquaredDistance(query, centroids);
    }

    /// <summary>
    /// The feature transform: L2 normalization ("L2"), centring on <paramref name="mean"/> and then L2 normalization
    /// ("CL2N"; plain L2 until a mean of the right width has been learned), or none ("UN").
    /// </summary>
    private static Tensor<T> Normalize(Tensor<T> rows, string normalization, Vector<T> mean)
    {
        string type = normalization.ToUpperInvariant();
        if (type == "CL2N" && mean.Length == rows.Shape[1])
        {
            return FewShotHeads<T>.CenteredL2Normalize(rows, Tensor<T>.FromVector(mean));
        }

        return type == "L2" || type == "CL2N" ? FewShotHeads<T>.L2Normalize(rows) : rows;
    }

    /// <summary>The mean support embedding over the batch, per feature, used to centre features under CL2N.</summary>
    private void UpdateFeatureMean(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (_simpleShotOptions.NormalizationType.ToUpperInvariant() != "CL2N" || taskBatch.Tasks.Length == 0)
        {
            return;
        }

        using var noGrad = new NoGradScope<T>();
        var rows = taskBatch.Tasks
            .Select(task => ClassifierOutputs<T>.AsRows(MetaModel.Predict(task.SupportInput)))
            .ToArray();
        int width = rows[0].Shape[1];
        if (rows.Any(r => r.Shape[1] != width)) return;
        var all = Engine.TensorConcatenate(rows, 0);
        _featureMean = Engine.ReduceMean(all, new[] { 0 }, keepDims: false).ToVector();
    }
}
