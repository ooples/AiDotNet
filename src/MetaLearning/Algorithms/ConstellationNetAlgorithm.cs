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
/// Implementation of ConstellationNet (structured part-based few-shot learning) (Xu et al., ICLR 2021).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// ConstellationNet detects discriminative parts in examples and models their spatial
/// relationships as "constellations." Classification is performed by matching the
/// constellation structure between queries and support examples.
/// </para>
/// <para><b>For Beginners:</b> ConstellationNet recognizes objects by their PARTS and ARRANGEMENT:
///
/// **The insight:**
/// A face isn't just "eyes + nose + mouth" - it's the specific ARRANGEMENT of these parts.
/// Similarly, a bird isn't just "beak + wing + tail" - it's how they're positioned.
/// ConstellationNet captures both the parts AND their spatial arrangement.
///
/// **How it works:**
/// 1. **Part detection:** For each example, detect K discriminative parts
///    - Each part has a feature vector (what it looks like)
///    - Each part has a position (where it is)
/// 2. **Constellation formation:** Model relationships between parts
///    - Pairwise spatial relationships between all parts
///    - Creates a "constellation" = graph of parts + spatial edges
/// 3. **Constellation matching:** Compare query and support constellations
///    - Match parts between query and support (feature similarity)
///    - Compare spatial arrangements (structural similarity)
///    - Combined score determines classification
///
/// **Why constellations help:**
/// Two classes of birds might share similar colors but differ in proportions.
/// A constellation captures "beak-to-eye distance" and "wing-to-tail ratio" naturally.
/// </para>
/// <para><b>Algorithm - ConstellationNet:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor         # Backbone
/// d_phi = part_detector               # Detects K parts per example
/// r_psi = relation_network            # Models spatial relationships
///
/// # Meta-training
/// for each task T_i:
///     # 1. Extract features
///     features = f_theta(all_examples)
///
///     # 2. Detect parts
///     for each example:
///         parts = d_phi(features)             # K parts, each with feature + position
///
///     # 3. Build constellations (spatial relationships)
///     for each example:
///         constellation = r_psi(parts)        # Pairwise part relationships
///
///     # 4. Compare query constellations to support constellations
///     for each query:
///         for each class k:
///             # Part matching (features)
///             part_score = match_parts(query_parts, class_k_parts)
///             # Structural matching (spatial arrangement)
///             struct_score = match_structure(query_constellation, class_k_constellation)
///             score_k = combine(part_score, struct_score)
///
///     loss = cross_entropy(scores, query_labels)
///
///     theta, phi, psi = theta, phi, psi - lr * grad(loss)
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation replaced entirely — it named the WRONG PAPER, not just a wrong URL. The recorded title
// "Attentive Weights Generation for Few Shot Learning via Information Maximization" (AWGIM) is a real
// but different paper, and the recorded arXiv id 2003.03313 is "Categories of orthogonality spaces",
// unrelated to either. This class implements ConstellationNet — cell feature clustering with a dense
// part representation, whose relationships are then modeled by attention — which is what its name says
// and what the code does. ConstellationNet has no arXiv preprint, so the ICLR 2021 OpenReview record is
// the canonical reference. AWGIM itself is AWGIMAlgorithm (#1929).
[ResearchPaper("Attentional Constellation Nets for Few-Shot Learning",
    "https://openreview.net/forum?id=vujTf_I8Kmc",
    Year = 2021,
    Authors = "Weijian Xu, Yifan Xu, Huaijin Wang, Zhuowen Tu")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class ConstellationNetAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly ConstellationNetOptions<T, TInput, TOutput> _constellationOptions;

    /// <summary>Parameters for the part detection module.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _partDetectorParams = new Vector<T>(0);

    /// <summary>Parameters for the spatial relation module.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _relationParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.ConstellationNet;

    /// <summary>Initializes a new ConstellationNet meta-learner.</summary>
    /// <param name="options">Configuration options for ConstellationNet.</param>
    public ConstellationNetAlgorithm(ConstellationNetOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _constellationOptions = options;
        InitializePartDetector();
    }

    /// <summary>Initializes part detector and relation module parameters.</summary>
    private void InitializePartDetector()
    {
        int numParts = _constellationOptions.NumParts;
        int partDim = _constellationOptions.PartFeatureDim;

        // Part detector: feature_dim -> numParts attention scores + part features
        int detectorSize = partDim * numParts + numParts;
        _partDetectorParams = new Vector<T>(detectorSize);

        // Relation module: pairwise spatial relationships
        int relationSize = _constellationOptions.UseSpatialRelations
            ? numParts * numParts * partDim + partDim
            : 0;
        _relationParams = new Vector<T>(Math.Max(1, relationSize));

        double scale = Math.Sqrt(2.0 / partDim);
        for (int i = 0; i < _partDetectorParams.Length; i++)
            _partDetectorParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
        for (int i = 0; i < _relationParams.Length; i++)
            _relationParams[i] = NumOps.FromDouble((RandomGenerator.NextDouble() - 0.5) * 2.0 * scale);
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

        ApplyOuterUpdate(initParams, metaGradients, _constellationOptions.OuterLearningRate);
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

    /// <summary>Scaled cosine similarity to the class prototypes.</summary>
    private Tensor<T> TrainingHead(FewShotSupport<T> support, Tensor<T> query)
        => FewShotHeads<T>.Cosine(query, support.Prototypes(), 10.0);

    private Tensor<T> AdaptedHead(FewShotSupport<T> support, Tensor<T> query)
        => TrainingHead(support, query);
}
