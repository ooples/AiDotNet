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
    }

    /// <summary>The part detector's and relation module's layouts for the current local-feature width.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _partLayout;

    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _relationLayout;

    /// <summary>
    /// Builds the constellation modules for local-feature width <c>D</c>, <c>K = NumParts</c> and
    /// <c>P = PartFeatureDim</c>: the part detector holds <c>K</c> learned part centres <c>[K, D]</c> and a projection of
    /// the cell-to-part distance map <c>[K, P]</c>; the relation module is a self-attention block over the <c>P</c>-wide
    /// part codes of one example's cells.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int channels = layout[0];
        int parts = Math.Max(1, _constellationOptions.NumParts);
        int partDim = Math.Max(1, _constellationOptions.PartFeatureDim);
        var detector = new HeadLayout();
        detector.Add(parts, channels);
        detector.Linear(parts, partDim);
        _partLayout = detector;
        _partDetectorParams = detector.Initialize<T>(RandomGenerator);
        if (_constellationOptions.UseSpatialRelations)
        {
            var relation = new HeadLayout();
            HeadOps<T>.AddAttentionBlock(relation, partDim, 1, partDim);
            _relationLayout = relation;
            _relationParams = relation.Initialize<T>(RandomGenerator);
        }
        else
        {
            _relationLayout = null;
            _relationParams = new Vector<T>(0);
        }
    }

    /// <summary>The local-feature width of the network's output for <paramref name="input"/>.</summary>
    private int ChannelWidth(TInput input)
    {
        using (new NoGradScope<T>())
        {
            var output = FewShotEpisodeObjective<T>.Snapshot(MetaModel.Predict(input));
            var shape = output.Shape.ToArray().Skip(1).ToArray();
            return FewShotSupport<T>.LocalFeatureLayout(shape.Length == 0 ? new[] { 1 } : shape).Channels;
        }
    }

    /// <summary>
    /// Meta-trains the embedding network, the part detector and the relation module together through the
    /// constellation head; the query loss reaches all three.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));
        EnsureHeadLayout(ChannelWidth(taskBatch.Tasks[0].SupportInput));
        var detector = _partLayout ?? throw new InvalidOperationException("The part detector was not allocated.");
        var relation = _relationLayout;
        var parameters = relation is null ? new[] { _partDetectorParams } : new[] { _partDetectorParams, _relationParams };
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _constellationOptions.OuterLearningRate, parameters,
            p => (support, query) => Head(support, query, detector.Split(p[0]), relation is null ? null : relation.Split(p[1])));
        _partDetectorParams = head[0];
        if (relation is not null) _relationParams = head[1];
        return loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings with copies of the trained modules; the adapted model scores queries
    /// exactly as training does, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(ChannelWidth(task.SupportInput));
        var detector = (_partLayout ?? throw new InvalidOperationException("The part detector was not allocated."))
            .Split(Tensor<T>.FromVector(_partDetectorParams.Clone()));
        var relation = _relationLayout?.Split(Tensor<T>.FromVector(_relationParams.Clone()));
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, detector, relation));
    }

    /// <summary>
    /// The constellation head (Xu et al. 2021): scaled cosine similarity of the query constellation features to the
    /// class means of the support constellation features.
    /// </summary>
    private static Tensor<T> Head(FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] detector, Tensor<T>[]? relation)
    {
        var supportFeatures = Constellation(support, support.Embeddings, detector, relation);
        var queryFeatures = Constellation(support, query, detector, relation);
        return FewShotHeads<T>.Cosine(queryFeatures, support.Prototypes(supportFeatures), 10.0);
    }

    /// <summary>
    /// The constellation features of <paramref name="rows"/>: each cell <c>f</c> (feature-map location, token, or the
    /// whole vector) gets a soft assignment to the part centres <c>softmax_k(-||f - c_k||^2)</c> (the distance map),
    /// projected to a <c>P</c>-wide part code; with relations, the codes of one example's cells attend to each other
    /// (attention masked to the example); each cell's <c>[f, code]</c> is then averaged over the example's cells.
    /// </summary>
    private static Tensor<T> Constellation(FewShotSupport<T> support, Tensor<T> rows, Tensor<T>[] detector, Tensor<T>[]? relation)
    {
        var engine = AiDotNetEngine.Current;
        int n = rows.Shape[0];
        int locations = support.LocationsPerExample;
        var cells = support.LocalFeatures(rows);
        var distanceMap = engine.Softmax(FewShotHeads<T>.NegativeSquaredDistance(cells, detector[0]), axis: 1);
        var codes = HeadOps<T>.Linear(distanceMap, detector[1], detector[2]);
        if (relation is not null)
        {
            Tensor<T>? mask = null;
            if (n > 1)
            {
                int total = n * locations;
                var bias = new double[total * total];
                for (int i = 0; i < total; i++)
                    for (int j = 0; j < total; j++)
                        bias[i * total + j] = i / locations == j / locations ? 0.0 : -1e4;
                mask = new Tensor<double>(bias, new[] { total, total }).Cast<T>();
            }

            codes = HeadOps<T>.AttentionBlock(codes, null, relation, 0, 1, mask);
        }

        var combined = engine.TensorConcatenate(new[] { cells, codes }, 1);
        if (locations == 1) return combined;
        var pool = new double[n * n * locations];
        for (int i = 0; i < n; i++)
            for (int l = 0; l < locations; l++)
                pool[i * n * locations + i * locations + l] = 1.0 / locations;
        return engine.TensorMatMul(new Tensor<double>(pool, new[] { n, n * locations }).Cast<T>(), combined);
    }
}
