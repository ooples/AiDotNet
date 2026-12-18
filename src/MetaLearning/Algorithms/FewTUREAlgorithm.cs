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
/// Implementation of FewTURE (Few-shot Transformer with Uncertainty and Reliable Estimation)
/// (Hiller et al., ECCV 2022).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// FewTURE uses vision transformers with token-level local features and uncertainty estimation
/// for few-shot classification. Instead of comparing global image features, it compares at the
/// patch/token level and weights predictions by their estimated reliability.
/// </para>
/// <para><b>For Beginners:</b> FewTURE compares images piece by piece, not as wholes:
///
/// **Standard approach:**
/// Represent each image as ONE feature vector, compare vectors.
/// Problem: A bird's beak might be the key difference, but it's a tiny part of the image.
///
/// **FewTURE's approach:**
/// 1. Split each image into patches (like a puzzle, e.g., 14x14 = 196 patches)
/// 2. Use a Vision Transformer to get a feature for each patch (token)
/// 3. Compare queries to support classes at the PATCH level
/// 4. Estimate uncertainty for each patch comparison
/// 5. Weight reliable patches more, uncertain patches less
///
/// **Why uncertainty matters:**
/// Not all patches are equally informative:
/// - Background patches are mostly noise (high uncertainty)
/// - Discriminative patches (beak, stripes) are informative (low uncertainty)
/// FewTURE learns to focus on the informative patches automatically.
/// </para>
/// <para><b>Algorithm - FewTURE:</b>
/// <code>
/// # Components
/// ViT = vision_transformer           # Extracts patch tokens
/// u_phi = uncertainty_estimator      # Estimates per-token uncertainty
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract patch tokens
///         tokens_s = ViT(support_x)    # [N_support, num_patches, dim]
///         tokens_q = ViT(query_x)      # [N_query, num_patches, dim]
///
///         # 2. Compute per-token similarity between query and class prototypes
///         for each class k:
///             proto_tokens_k = mean(tokens_s[class == k])  # Per-patch prototypes
///
///         # 3. Estimate uncertainty for each token match
///         uncertainty = u_phi(tokens_q, proto_tokens)
///
///         # 4. Weighted aggregation (reliable tokens contribute more)
///         weights = 1 / (uncertainty + eps)
///         logits = weighted_sum(similarity * weights) / sum(weights)
///
///         loss = cross_entropy(logits, query_labels)
///
///     Update ViT and uncertainty estimator
/// </code>
/// </para>
/// <para>
/// Reference: Hiller, M., Ma, R., Harber, M., &amp; Ommer, B. (2022).
/// Rethinking Generalization in Few-Shot Classification. ECCV 2022.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Rethinking Generalization in Few-Shot Classification",
    "https://arxiv.org/abs/2206.07267",
    Year = 2022,
    Authors = "Markus Hiller, Rongkai Ma, Mehrtash Harber, Bjorn Ommer")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class FewTUREAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly FewTUREOptions<T, TInput, TOutput> _fewTUREOptions;

    /// <summary>Parameters for the uncertainty estimation module.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _uncertaintyParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.FewTURE;

    /// <summary>Initializes a new FewTURE meta-learner.</summary>
    /// <param name="options">Configuration options for FewTURE.</param>
    public FewTUREAlgorithm(FewTUREOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _fewTUREOptions = options;
    }

    /// <summary>The hidden width of the token-importance network.</summary>
    private const int ImportanceHidden = 64;

    /// <summary>The number of dropout passes the Monte Carlo uncertainty averages over, and their drop rate.</summary>
    private const int DropoutPasses = 5;

    private const double DropoutRate = 0.1;

    /// <summary>The scale of the token similarities (a cosine classifier's temperature).</summary>
    private const double SimilarityScale = 10.0;

    /// <summary>The token-importance network's layout for the current token width.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _layout;

    /// <summary>
    /// Builds the token-importance network for token width <c>D</c>: <c>ReLU(t W1 + b1) W2 + b2</c>,
    /// <c>D -> 64 -> 1</c>, a learned log-importance per query token.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        var head = new HeadLayout();
        HeadOps<T>.AddMlp(head, layout[0], ImportanceHidden, 1, hiddenLayers: 1);
        _layout = head;
        _uncertaintyParams = head.Initialize<T>(RandomGenerator);
    }

    /// <summary>The token width of the network's output for <paramref name="input"/>.</summary>
    private int TokenWidth(TInput input)
    {
        using (new NoGradScope<T>())
        {
            var output = FewShotEpisodeObjective<T>.Snapshot(MetaModel.Predict(input));
            var shape = output.Shape.ToArray().Skip(1).ToArray();
            return FewShotSupport<T>.LocalFeatureLayout(shape.Length == 0 ? new[] { 1 } : shape).Channels;
        }
    }

    /// <summary>
    /// Meta-trains the embedding network and the token-importance network together through the token-matching head;
    /// the query loss reaches both.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));
        EnsureHeadLayout(TokenWidth(taskBatch.Tasks[0].SupportInput));
        var layout = _layout ?? throw new InvalidOperationException("The token-importance network was not allocated.");
        int tokens = Math.Max(1, _fewTUREOptions.NumTokens);
        var method = _fewTUREOptions.UncertaintyMethod;
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _fewTUREOptions.OuterLearningRate, new[] { _uncertaintyParams },
            p => (support, query) => Head(support, query, layout.Split(p[0]), tokens, method));
        _uncertaintyParams = head[0];
        return loss;
    }

    /// <summary>
    /// Adapts by storing the support embeddings with a copy of the trained token-importance network; the adapted model
    /// scores queries exactly as training does, one column per support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(TokenWidth(task.SupportInput));
        var weights = (_layout ?? throw new InvalidOperationException("The token-importance network was not allocated."))
            .Split(Tensor<T>.FromVector(_uncertaintyParams.Clone()));
        int tokens = Math.Max(1, _fewTUREOptions.NumTokens);
        var method = _fewTUREOptions.UncertaintyMethod;
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, weights, tokens, method));
    }

    /// <summary>
    /// Token-level matching with uncertainty-weighted aggregation (Hiller et al. 2022). Every query token is matched to
    /// its best token of each class's support examples, scoring support token <c>j</c> by its cosine plus
    /// <c>g(s_j) / 10</c> - the learned log-importance added to the logits as the paper's importance weights are - giving
    /// token-class similarities <c>s_tc</c>. Each token's weight is <c>softmax_t(g(q_t) - u_t)</c> over the query's tokens: the
    /// learned log-importance minus the token's uncertainty - the entropy of <c>softmax_c(10 s_tc)</c>, the negative
    /// spread of <c>s_t.</c> across classes, or the entropy of the posterior averaged over Monte Carlo dropout passes on
    /// the query tokens. The class score is <c>10 sum_t w_t s_tc</c>. Only the first
    /// <paramref name="maxTokens"/> tokens of each example are used.
    /// </summary>
    private static Tensor<T> Head(
        FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] p, int maxTokens, FewTUREUncertaintyMethod method)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int locations = support.LocationsPerExample;
        int used = Math.Min(locations, maxTokens);
        int m = query.Shape[0], s = support.Embeddings.Shape[0];
        var queryTokens = FirstTokens(support.LocalFeatures(query), m, locations, used);
        var rawSupportTokens = FirstTokens(support.LocalFeatures(support.Embeddings), s, locations, used);
        var supportTokens = FewShotHeads<T>.L2Normalize(rawSupportTokens);
        var classTokens = ClassTokenMask(support, used);
        var scale = ops.FromDouble(SimilarityScale);

        // Each support token's learned log-importance v_j is added to its logits (Hiller et al. 2022, Eq. 1: the
        // importance weights are added column-wise to the similarity logits). The similarities are scaled by 10 below,
        // so v_j / 10 is added to the cosines. This keeps the importance network in the loss when every example is a
        // single token, where the softmax over a query's tokens is the constant 1.
        var supportImportance = engine.TensorMultiplyScalar(
            engine.TensorTranspose(HeadOps<T>.Mlp(rawSupportTokens, p, 0, hiddenLayers: 1)), ops.FromDouble(1.0 / SimilarityScale));
        var similarity = ClassSimilarity(FewShotHeads<T>.L2Normalize(queryTokens), supportTokens, classTokens, supportImportance);
        Tensor<T> uncertainty;
        switch (method)
        {
            case FewTUREUncertaintyMethod.Variance:
            {
                var mean = engine.ReduceMean(similarity, new[] { 1 }, keepDims: true);
                var centered = engine.TensorSubtract(similarity, engine.TensorBroadcastTo(mean, similarity._shape));
                uncertainty = engine.TensorNegate(engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true));
                break;
            }
            case FewTUREUncertaintyMethod.MCDropout:
            {
                Tensor<T>? total = null;
                for (int pass = 0; pass < DropoutPasses; pass++)
                {
                    var dropped = engine.TensorMultiply(queryTokens, DropoutMask(queryTokens.Shape[0], queryTokens.Shape[1], pass));
                    var posterior = engine.Softmax(engine.TensorMultiplyScalar(
                        ClassSimilarity(FewShotHeads<T>.L2Normalize(dropped), supportTokens, classTokens, supportImportance), scale), axis: 1);
                    total = total is null ? posterior : engine.TensorAdd(total, posterior);
                }

                uncertainty = Entropy(engine.TensorMultiplyScalar(total ?? similarity, ops.FromDouble(1.0 / DropoutPasses)));
                break;
            }
            default:
                uncertainty = Entropy(engine.Softmax(engine.TensorMultiplyScalar(similarity, scale), axis: 1));
                break;
        }

        var importance = engine.TensorSubtract(HeadOps<T>.Mlp(queryTokens, p, 0, hiddenLayers: 1), uncertainty);
        var tokenWeights = engine.Reshape(engine.Softmax(engine.Reshape(importance, new[] { m, used }), axis: 1), new[] { m * used, 1 });
        var weighted = engine.TensorMultiply(similarity, engine.TensorBroadcastTo(tokenWeights, similarity._shape));
        var pool = new double[m * m * used];
        for (int i = 0; i < m; i++)
            for (int t = 0; t < used; t++)
                pool[i * m * used + i * used + t] = 1.0;
        var pooled = engine.TensorMatMul(new Tensor<double>(pool, new[] { m, m * used }).Cast<T>(), weighted);
        return engine.TensorMultiplyScalar(pooled, scale);
    }

    /// <summary>The first <paramref name="used"/> of each example's <paramref name="locations"/> token rows.</summary>
    private static Tensor<T> FirstTokens(Tensor<T> tokens, int examples, int locations, int used)
    {
        if (used == locations) return tokens;
        var engine = AiDotNetEngine.Current;
        var parts = new Tensor<T>[examples];
        for (int i = 0; i < examples; i++) parts[i] = HeadOps<T>.Rows(tokens, i * locations, used);
        return engine.TensorConcatenate(parts, 0);
    }

    /// <summary>The 0/1 mask <c>[classes, s * used]</c> of which support tokens belong to each class.</summary>
    private static Tensor<T> ClassTokenMask(FewShotSupport<T> support, int used)
    {
        int s = support.Labels.Length;
        var expand = new double[s * s * used];
        for (int i = 0; i < s; i++)
            for (int t = 0; t < used; t++)
                expand[i * s * used + i * used + t] = 1.0;
        return AiDotNetEngine.Current.TensorMatMul(
            support.Episode.Membership, new Tensor<double>(expand, new[] { s, s * used }).Cast<T>());
    }

    /// <summary>
    /// For unit query tokens and support tokens, each query token's best cosine plus support-token log-importance
    /// (<paramref name="supportImportance"/>, <c>[1, support tokens]</c>, on the cosine scale) to each class's tokens,
    /// <c>[tokens, classes]</c>.
    /// </summary>
    private static Tensor<T> ClassSimilarity(
        Tensor<T> queryTokens, Tensor<T> supportTokens, Tensor<T> classTokens, Tensor<T> supportImportance)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var raw = engine.TensorMatMul(queryTokens, engine.TensorTranspose(supportTokens));
        var cosine = engine.TensorAdd(raw, engine.TensorBroadcastTo(supportImportance, raw._shape));
        int classes = classTokens.Shape[0];
        var minusOne = ops.FromDouble(-1.0);
        var far = ops.FromDouble(1e4);
        var columns = new Tensor<T>[classes];
        for (int c = 0; c < classes; c++)
        {
            // Tokens of other classes are pushed far below any cosine before the maximum.
            var row = engine.TensorSlice(classTokens, new[] { c, 0 }, new[] { 1, classTokens.Shape[1] });
            var penalty = engine.TensorMultiplyScalar(engine.TensorAddScalar(row, minusOne), far);
            var masked = engine.TensorAdd(cosine, engine.TensorBroadcastTo(penalty, cosine._shape));
            columns[c] = engine.ReduceMax(masked, new[] { 1 }, keepDims: true, out _);
        }

        return classes == 1 ? columns[0] : engine.TensorConcatenate(columns, 1);
    }

    /// <summary>The entropy of each row of a probability matrix, <c>[rows, 1]</c>.</summary>
    private static Tensor<T> Entropy(Tensor<T> probabilities)
    {
        var engine = AiDotNetEngine.Current;
        var logs = engine.TensorLog(engine.TensorClampMin(probabilities, MathHelper.GetNumericOperations<T>().FromDouble(1e-12)));
        return engine.TensorNegate(engine.ReduceSum(engine.TensorMultiply(probabilities, logs), new[] { 1 }, keepDims: true));
    }

    /// <summary>A fixed inverted-dropout mask for Monte Carlo pass <paramref name="pass"/>, so every evaluation agrees.</summary>
    private static Tensor<T> DropoutMask(int rows, int cols, int pass)
    {
        var random = RandomHelper.CreateSeededRandom(7919 + pass);
        var mask = new double[rows * cols];
        double keep = 1.0 / (1.0 - DropoutRate);
        for (int i = 0; i < mask.Length; i++) mask[i] = random.NextDouble() < DropoutRate ? 0.0 : keep;
        return new Tensor<double>(mask, new[] { rows, cols }).Cast<T>();
    }
}
