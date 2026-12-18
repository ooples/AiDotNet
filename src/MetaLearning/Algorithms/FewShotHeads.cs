using AiDotNet.Attributes;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// One few-shot episode's support set as seen by a classification head: the support embeddings, one row per
/// example, and their class membership.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class FewShotSupport<T>
{
    internal FewShotSupport(Tensor<T> embeddings, int[] labels)
        : this(embeddings, labels, PrototypeEpisode<T>.Build(labels, Array.Empty<int>()))
    {
    }

    /// <summary>A support set whose class layout comes from an episode built over the same support labels.</summary>
    /// <param name="embeddings">The support embeddings, <c>[n, width]</c>.</param>
    /// <param name="labels">The class label of each row.</param>
    /// <param name="episode">The episode built over <paramref name="labels"/>.</param>
    /// <param name="exampleShape">
    /// The embedding network's per-example output shape the rows were flattened from (<c>[width]</c> when null):
    /// <c>[C, H, W]</c> is a feature map with <c>H * W</c> locations of <c>C</c> channels, <c>[L, D]</c> is <c>L</c>
    /// local features (tokens) of width <c>D</c>.
    /// </param>
    internal FewShotSupport(Tensor<T> embeddings, int[] labels, PrototypeEpisode<T> episode, int[]? exampleShape = null)
    {
        Embeddings = embeddings;
        Labels = labels;
        Episode = episode;
        ExampleShape = exampleShape ?? new[] { embeddings.Shape.Length > 1 ? embeddings.Shape[1] : 1 };
    }

    /// <summary>The support embeddings, <c>[n, width]</c>.</summary>
    internal Tensor<T> Embeddings { get; }

    /// <summary>The class label of each support row.</summary>
    internal int[] Labels { get; }

    /// <summary>The episode: <c>Membership</c> is <c>[classes, n]</c> and <c>ClassSlots</c> maps columns to labels.</summary>
    internal PrototypeEpisode<T> Episode { get; }

    /// <summary>The per-example shape the embedding rows were flattened from.</summary>
    internal int[] ExampleShape { get; }

    /// <summary>The number of classes (score columns), one per distinct support label in ascending order.</summary>
    internal int Classes => Episode.ClassSlots.Length;

    /// <summary>One-hot labels, <c>[n, classes]</c>.</summary>
    internal Tensor<T> OneHot => AiDotNetEngine.Current.TensorTranspose(Episode.Membership);

    /// <summary>Class means of <paramref name="rows"/> (the support embeddings when null), <c>[classes, width]</c>.</summary>
    internal Tensor<T> Prototypes(Tensor<T>? rows = null)
        => PrototypeMetric<T>.Prototypes(rows ?? Embeddings, Episode.Membership, null);

    /// <summary>The number of local features each example carries (feature-map locations or tokens; 1 for a plain vector).</summary>
    internal int LocationsPerExample => LocalFeatureLayout(ExampleShape).Locations;

    /// <summary>
    /// The local features of <paramref name="rows"/> (<c>[n, width]</c> flattened from <see cref="ExampleShape"/>):
    /// <c>[n * locations, channels]</c>, example by example. A <c>[C, H, W]</c> map gives its <c>H * W</c> locations
    /// as <c>C</c>-wide rows; <c>[L, D]</c> gives its <c>L</c> tokens; a vector is one location.
    /// </summary>
    internal Tensor<T> LocalFeatures(Tensor<T> rows)
    {
        var engine = AiDotNetEngine.Current;
        var (locations, channels) = LocalFeatureLayout(ExampleShape);
        int n = rows.Shape[0];
        if (locations == 1) return rows;
        if (ExampleShape.Length == 2) return engine.Reshape(rows, new[] { n * locations, channels });

        // Channel-first map: each example's [C, H*W] block, transposed to one C-wide row per location.
        var perExample = new Tensor<T>[n];
        for (int i = 0; i < n; i++)
        {
            var map = engine.Reshape(engine.TensorSlice(rows, new[] { i, 0 }, new[] { 1, rows.Shape[1] }), new[] { channels, locations });
            perExample[i] = engine.TensorTranspose(map);
        }

        return engine.TensorConcatenate(perExample, 0);
    }

    /// <summary>(locations, channels) of a per-example shape.</summary>
    internal static (int Locations, int Channels) LocalFeatureLayout(int[] exampleShape)
    {
        if (exampleShape.Length == 3) return (exampleShape[1] * exampleShape[2], exampleShape[0]);
        if (exampleShape.Length == 2) return (exampleShape[0], exampleShape[1]);
        int width = 1;
        foreach (int d in exampleShape) width *= d;
        return (1, width);
    }
}

/// <summary>The loss and gradients of one few-shot episode trained through its head.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class FewShotEpisodeResult<T>
{
    internal FewShotEpisodeResult(T loss, Vector<T> gradient, Vector<T>[] headGradients)
    {
        Loss = loss;
        Gradient = gradient;
        HeadGradients = headGradients;
    }

    /// <summary>The query loss.</summary>
    internal T Loss { get; }

    /// <summary>The embedding network's gradient (empty when the network was frozen).</summary>
    internal Vector<T> Gradient { get; }

    /// <summary>Each head tensor's gradient, in the order the tensors were given.</summary>
    internal Vector<T>[] HeadGradients { get; }

    /// <summary>The loss and the embedding network's gradient.</summary>
    internal void Deconstruct(out T loss, out Vector<T> gradient)
    {
        loss = Loss;
        gradient = Gradient;
    }
}

/// <summary>
/// A few-shot episode's objective over the embedding network's output: support and query rows are split, the head
/// scores the queries, and the configured loss scores the head.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Cross-entropy with logits, the default categorical cross-entropy (of which it is the numerically stable form) or
/// a null loss scores the logits against the query class columns. Any other configured loss scores the class
/// probabilities <c>softmax(logits)</c> against one-hot targets, its input contract for classification.
/// </para>
/// <para>
/// When asked to, the objective keeps a value copy of the next network output it is handed, so the caller can take
/// the head's gradients over exactly the embeddings of the network's own training forward.
/// </para>
/// </remarks>
internal sealed class FewShotEpisodeObjective<T> : ILossFunction<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly int[] _supportLabels;
    private readonly PrototypeEpisode<T> _episode;
    private readonly Func<FewShotSupport<T>, Tensor<T>, Tensor<T>> _head;
    private readonly Func<Tensor<T>, Tensor<T>>? _embed;
    private readonly Func<FewShotSupport<T>, Tensor<T>, Tensor<T>>? _auxiliary;
    private readonly ILossFunction<T>? _probabilityLoss;
    private readonly CrossEntropyWithLogitsLoss<T> _crossEntropy = new CrossEntropyWithLogitsLoss<T>();
    private bool _capture;
    private Tensor<T>? _captured;

    internal FewShotEpisodeObjective(
        int[] supportLabels,
        PrototypeEpisode<T> episode,
        Func<FewShotSupport<T>, Tensor<T>, Tensor<T>> head,
        Func<Tensor<T>, Tensor<T>>? embed,
        Func<FewShotSupport<T>, Tensor<T>, Tensor<T>>? auxiliary,
        ILossFunction<T>? configuredLoss)
    {
        _supportLabels = supportLabels ?? throw new ArgumentNullException(nameof(supportLabels));
        _episode = episode ?? throw new ArgumentNullException(nameof(episode));
        _head = head ?? throw new ArgumentNullException(nameof(head));
        _embed = embed;
        _auxiliary = auxiliary;
        _probabilityLoss = IsCrossEntropy(configuredLoss) ? null : configuredLoss;
    }

    /// <summary>True for the losses that score logits against class indices: none, cross-entropy with logits, categorical cross-entropy.</summary>
    internal static bool IsCrossEntropy(ILossFunction<T>? loss)
        => loss is null or CrossEntropyWithLogitsLoss<T> or CategoricalCrossEntropyLoss<T> or CrossEntropyLoss<T>;

    /// <summary>Keeps a copy of the next network output this objective is evaluated on.</summary>
    internal void CaptureNextEmbeddings()
    {
        _capture = true;
        _captured = null;
    }

    /// <summary>The output kept by <see cref="CaptureNextEmbeddings"/>, or null when none was evaluated.</summary>
    internal Tensor<T>? TakeCapturedEmbeddings()
    {
        var captured = _captured;
        _captured = null;
        _capture = false;
        return captured;
    }

    /// <summary>A value copy of a network output as a tensor of its own shape.</summary>
    internal static Tensor<T> Snapshot(object? output)
    {
        switch (output)
        {
            case Tensor<T> tensor:
                return Tensor<T>.FromVector(tensor.ToVector().Clone(), tensor.Shape.ToArray());
            case Matrix<T> matrix:
                return Tensor<T>.FromMatrix(matrix.Clone());
            case Vector<T> vector:
                return Tensor<T>.FromVector(vector.Clone(), new[] { vector.Length, 1 });
            default:
                throw new NotSupportedException(
                    $"A few-shot learner needs Tensor<T>, Matrix<T> or Vector<T> embeddings, not '{output?.GetType().Name ?? "null"}'.");
        }
    }

    /// <inheritdoc/>
    /// <remarks>The rows of <paramref name="predicted"/> are the support examples followed by the query examples; the target is ignored.</remarks>
    public Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (_capture && _captured is null)
        {
            using (new NoGradScope<T>())
            {
                _captured = Snapshot(predicted);
            }
        }

        var engine = AiDotNetEngine.Current;
        int total = _episode.Rows;
        int n = _supportLabels.Length;
        int m = total - n;
        int[] exampleShape = predicted.Shape.Length > 1 && predicted.Shape[0] == total
            ? predicted.Shape.ToArray().Skip(1).ToArray()
            : new[] { predicted.Length / Math.Max(total, 1) };
        var rows = predicted.Shape.Length == 2 && predicted.Shape[0] == total
            ? predicted
            : engine.Reshape(predicted, new[] { total, predicted.Length / Math.Max(total, 1) });
        if (_embed is not null)
        {
            rows = _embed(rows);
            exampleShape = new[] { rows.Shape[1] };
        }

        var support = new FewShotSupport<T>(HeadOps<T>.Rows(rows, 0, n), _supportLabels, _episode, exampleShape);
        var query = HeadOps<T>.Rows(rows, n, m);
        var logits = _head(support, query);
        var loss = Score(logits);
        if (_auxiliary is not null)
            loss = engine.TensorAdd(loss, engine.Reshape(_auxiliary(support, query), loss._shape));
        return loss;
    }

    /// <summary>The configured loss of the query logits against the query classes.</summary>
    private Tensor<T> Score(Tensor<T> logits)
    {
        if (_probabilityLoss is null) return _crossEntropy.ComputeTapeLoss(logits, _episode.QueryTarget);
        var engine = AiDotNetEngine.Current;
        var columns = engine.TensorRound(_episode.QueryTarget).Cast<int>();
        var oneHot = engine.TensorOneHot<T>(columns, logits.Shape[1]);
        return _probabilityLoss.ComputeTapeLoss(engine.Softmax(logits, axis: 1), oneHot);
    }

    /// <inheritdoc/>
    public T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        using var noGrad = new NoGradScope<T>();
        return ComputeTapeLoss(Tensor<T>.FromVector(predicted), Tensor<T>.FromVector(actual))[0];
    }

    /// <inheritdoc/>
    public (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var (loss, gradient) = LossFunctionExtensions.ComputeLossAndGradient(this, predicted, actual);
        return (loss, gradient);
    }
}

/// <summary>
/// The classification heads few-shot meta-learners apply to query embeddings. Every head returns logits,
/// <c>[queries, classes]</c>, whose columns follow <see cref="FewShotSupport{T}.Classes"/>, so relabeling the
/// support set permutes the columns.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class FewShotHeads<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Rows scaled to unit L2 norm.</summary>
    /// <summary>
    /// The episode loss of <paramref name="embeddings"/> and its gradient with respect to each of
    /// <paramref name="parameters"/>, read from one gradient tape (a zero gradient for a tensor the loss does not use).
    /// </summary>
    /// <remarks>Only reads gradients; the caller averages them over the batch and applies the update.</remarks>
    internal static (T Loss, Vector<T>[] Gradients) LossAndGradients(
        ILossFunction<T> objective, Tensor<T> embeddings, Tensor<T> placeholder, IReadOnlyList<Tensor<T>> parameters)
    {
        var result = new Vector<T>[parameters.Count];
        using var tape = new GradientTape<T>();
        var lossTensor = objective.ComputeTapeLoss(embeddings, placeholder);
        if (parameters.Count > 0)
        {
            var gradients = tape.ComputeGradients(lossTensor, parameters.ToArray());
            for (int i = 0; i < parameters.Count; i++)
            {
                result[i] = gradients.TryGetValue(parameters[i], out var g) ? g.ToVector() : new Vector<T>(parameters[i].Length);
            }
        }

        return (lossTensor[0], result);
    }

    internal static Tensor<T> L2Normalize(Tensor<T> rows) => PrototypeMetric<T>.Normalized(rows, normalize: true);

    /// <summary>Rows minus <paramref name="mean"/> (a <c>[width]</c> vector), then scaled to unit norm (CL2N).</summary>
    internal static Tensor<T> CenteredL2Normalize(Tensor<T> rows, Tensor<T> mean)
        => L2Normalize(Engine.TensorSubtract(rows, Engine.TensorBroadcastTo(
            Engine.Reshape(mean, new[] { 1, mean.Length }), rows._shape)));

    /// <summary>
    /// Negative squared Euclidean distances <c>-||q_i - p_k||^2</c>, <c>[queries, classes]</c>.
    /// </summary>
    /// <remarks>
    /// The distance is invariant to a shared translation, so both sets are first centred on the prototypes' mean (a
    /// constant, outside the gradient). The expanded form <c>|q|^2 + |p|^2 - 2 q.p</c> then works on small numbers:
    /// on embeddings that share a large offset it no longer cancels the difference it is meant to measure.
    /// </remarks>
    internal static Tensor<T> NegativeSquaredDistance(Tensor<T> query, Tensor<T> prototypes)
    {
        var engine = Engine;
        var center = engine.StopGradient(engine.ReduceMean(prototypes, new[] { 0 }, keepDims: true));
        var q = engine.TensorSubtract(query, engine.TensorBroadcastTo(center, query._shape));
        var p = engine.TensorSubtract(prototypes, engine.TensorBroadcastTo(center, prototypes._shape));
        var cross = engine.TensorMatMul(q, engine.TensorTranspose(p));
        var queryNorm = engine.ReduceSum(engine.TensorMultiply(q, q), new[] { 1 }, keepDims: true);
        var protoNorm = engine.Reshape(
            engine.ReduceSum(engine.TensorMultiply(p, p), new[] { 1 }, keepDims: false),
            new[] { 1, p.Shape[0] });
        return engine.TensorAdd(
            engine.TensorSubtract(engine.TensorMultiplyScalar(cross, Ops.FromDouble(2.0)),
                engine.TensorBroadcastTo(queryNorm, cross._shape)),
            engine.TensorNegate(engine.TensorBroadcastTo(protoNorm, cross._shape)));
    }

    /// <summary>Cosine similarity between every query and every prototype, times <paramref name="scale"/>.</summary>
    internal static Tensor<T> Cosine(Tensor<T> query, Tensor<T> prototypes, double scale)
        => Engine.TensorMultiplyScalar(
            Engine.TensorMatMul(L2Normalize(query), Engine.TensorTranspose(L2Normalize(prototypes))), Ops.FromDouble(scale));

    /// <summary>
    /// Ridge regression onto the one-hot support labels solved in the dual (Bertinetto et al. 2019, eq. 4):
    /// <c>W = S^T (S S^T + lambda I)^-1 Y</c>, scored as <c>alpha * Q W + beta</c>.
    /// </summary>
    internal static Tensor<T> Ridge(FewShotSupport<T> support, Tensor<T> query, double lambda, double alpha, double beta)
    {
        var engine = Engine;
        var kernel = engine.TensorMatMul(support.Embeddings, engine.TensorTranspose(support.Embeddings));
        var (dual, _) = ConvexBaseLearners<T>.SolveRidgeDual(kernel, support.OneHot, lambda);
        var scores = engine.TensorMatMul(
            engine.TensorMatMul(query, engine.TensorTranspose(support.Embeddings)), dual);
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(scores, Ops.FromDouble(alpha)), Ops.FromDouble(beta));
    }

    /// <summary>
    /// A constant <c>[count, n]</c> matrix selecting the support rows of class column <paramref name="column"/>; its
    /// product with the embeddings is differentiable, unlike an index gather.
    /// </summary>
    internal static Tensor<T> ClassRowSelector(FewShotSupport<T> support, int column)
    {
        var engine = Engine;
        int[] rows = Enumerable.Range(0, support.Labels.Length)
            .Where(i => support.Labels[i] == support.Episode.ClassSlots[column]).ToArray();
        return engine.TensorOneHot<T>(PrototypeEpisode<T>.IndexTensor(rows), support.Labels.Length);
    }

    /// <summary>
    /// Feature-map reconstruction (Wertheimer et al. 2021, eq. 3-6). Every class pools the local features of its
    /// support examples, <c>S_c [shots * r, d]</c>; each query location is reconstructed by ridge regression on them,
    /// <c>Q_hat = Q S_c^T (S_c S_c^T + lambda I)^-1 S_c</c>, and the logit is minus the squared reconstruction error
    /// averaged over the query's <c>r</c> locations, times <paramref name="scale"/>. A plain embedding is one location.
    /// </summary>
    internal static Tensor<T> ReconstructionDistance(FewShotSupport<T> support, Tensor<T> query, double lambda, double scale)
    {
        var engine = Engine;
        int locations = support.LocationsPerExample;
        int m = query.Shape[0];
        var queryLocal = support.LocalFeatures(query);
        var columns = new Tensor<T>[support.Classes];
        for (int c = 0; c < support.Classes; c++)
        {
            var classRows = support.LocalFeatures(engine.TensorMatMul(ClassRowSelector(support, c), support.Embeddings));
            var kernel = engine.TensorMatMul(classRows, engine.TensorTranspose(classRows));
            var (dual, _) = ConvexBaseLearners<T>.SolveRidgeDual(kernel, classRows, lambda);
            var reconstruction = engine.TensorMatMul(engine.TensorMatMul(queryLocal, engine.TensorTranspose(classRows)), dual);
            var error = engine.TensorSubtract(queryLocal, reconstruction);
            var perLocation = engine.ReduceSum(engine.TensorMultiply(error, error), new[] { 1 }, keepDims: false);
            columns[c] = engine.ReduceMean(engine.Reshape(perLocation, new[] { m, locations }), new[] { 1 }, keepDims: true);
        }

        return engine.TensorMultiplyScalar(engine.TensorConcatenate(columns, 1), Ops.FromDouble(-scale));
    }

    /// <summary>
    /// Transductive refinement by soft k-means (Ren et al. 2018): starting from <paramref name="initial"/> (the support
    /// prototypes when null), each round assigns the queries softly by <c>softmax(-||q - p||^2 / temperature)</c> and
    /// recomputes every prototype as the weighted mean of its support rows and the queries assigned to it. Returns the
    /// refined logits and the final prototypes.
    /// </summary>
    internal static (Tensor<T> Logits, Tensor<T> Prototypes) SoftKMeans(
        FewShotSupport<T> support, Tensor<T> query, int iterations, double temperature, Tensor<T>? initial = null)
    {
        var engine = Engine;
        var supportWeights = support.Episode.Membership;
        var prototypes = initial ?? support.Prototypes();
        var counts = engine.ReduceSum(supportWeights, new[] { 1 }, keepDims: true);
        var supportSums = engine.TensorMatMul(supportWeights, support.Embeddings);
        for (int t = 0; t < iterations; t++)
        {
            var assignment = engine.Softmax(
                engine.TensorMultiplyScalar(NegativeSquaredDistance(query, prototypes), Ops.FromDouble(1.0 / temperature)), axis: 1);
            var assignedT = engine.TensorTranspose(assignment);
            var sums = engine.TensorAdd(supportSums, engine.TensorMatMul(assignedT, query));
            var totals = engine.TensorAdd(counts, engine.ReduceSum(assignedT, new[] { 1 }, keepDims: true));
            prototypes = engine.TensorDivide(sums, engine.TensorBroadcastTo(totals, sums._shape));
        }

        return (engine.TensorMultiplyScalar(NegativeSquaredDistance(query, prototypes), Ops.FromDouble(1.0 / temperature)), prototypes);
    }

    /// <summary>
    /// The soft k-means objective of a solution: the support rows' squared distance to their own prototype plus the
    /// queries' expected squared distance under their soft assignment, minus <c>temperature</c> times the assignment
    /// entropy (the free energy soft k-means descends). Lower is better.
    /// </summary>
    internal static double SoftKMeansObjective(FewShotSupport<T> support, Tensor<T> query, Tensor<T> prototypes, double temperature)
    {
        using var noGrad = new NoGradScope<T>();
        var engine = Engine;
        var supportDistance = engine.TensorNegate(NegativeSquaredDistance(support.Embeddings, prototypes));
        double supportTerm = Ops.ToDouble(engine.TensorSum(engine.TensorMultiply(supportDistance, support.OneHot)));
        var logits = engine.TensorMultiplyScalar(NegativeSquaredDistance(query, prototypes), Ops.FromDouble(1.0 / temperature));
        var assignment = engine.Softmax(logits, axis: 1);
        var queryDistance = engine.TensorNegate(NegativeSquaredDistance(query, prototypes));
        double queryTerm = Ops.ToDouble(engine.TensorSum(engine.TensorMultiply(assignment, queryDistance)));
        var logAssignment = engine.TensorLog(engine.TensorClampMin(assignment, Ops.FromDouble(1e-12)));
        double entropy = -Ops.ToDouble(engine.TensorSum(engine.TensorMultiply(assignment, logAssignment)));
        return supportTerm + queryTerm - temperature * entropy;
    }

    /// <summary>
    /// Laplacian-regularized transductive inference (Ziko et al. 2020, eq. 9): with unary costs <c>a_q = ||q - p_k||^2</c>
    /// and a symmetric k-nearest-neighbour affinity <c>W</c> between queries, iterate
    /// <c>Y = softmax(-a + lambda W Y)</c> from <c>Y = softmax(-a)</c>. Returns <c>log Y</c>.
    /// </summary>
    internal static Tensor<T> LaplacianRefine(FewShotSupport<T> support, Tensor<T> query, int neighbours, double lambda, int iterations)
    {
        var engine = Engine;
        var unary = NegativeSquaredDistance(query, support.Prototypes());
        int m = query.Shape[0];
        var affinity = KnnAffinity(query, Math.Min(neighbours, Math.Max(0, m - 1)));
        var assignment = engine.Softmax(unary, axis: 1);
        for (int t = 0; t < iterations; t++)
        {
            var pairwise = engine.TensorMultiplyScalar(engine.TensorMatMul(affinity, assignment), Ops.FromDouble(lambda));
            assignment = engine.Softmax(engine.TensorAdd(unary, pairwise), axis: 1);
        }

        return engine.TensorLog(engine.TensorClampMin(assignment, Ops.FromDouble(1e-12)));
    }

    /// <summary>
    /// Transductive Information Maximization, gradient form (Boudiaf et al. 2020, eq. 5-6): starting from the class
    /// centroids, the classifier weights <c>W</c> descend <c>ceWeight * CE(support) - marginalWeight * H(Y_Q)
    /// + conditionalWeight * H(Y_Q | X_Q)</c> with logits <c>-temperature / 2 * ||z - w_k||^2</c>. The gradient is
    /// analytic: with <c>G = dL/dlogits</c>, <c>dL/dw_k = temperature * (sum_i G_ik z_i - (sum_i G_ik) w_k)</c>.
    /// Returns the final query logits.
    /// </summary>
    internal static Tensor<T> MutualInformation(
        FewShotSupport<T> support, Tensor<T> query, double temperature, int iterations, double step,
        double ceWeight, double conditionalWeight, double marginalWeight)
    {
        var engine = Engine;
        var weights = support.Prototypes();
        var oneHot = support.OneHot;
        int n = support.Embeddings.Shape[0];
        int m = query.Shape[0];
        var tiny = Ops.FromDouble(1e-12);
        Tensor<T> LogitsOf(Tensor<T> rows) => engine.TensorMultiplyScalar(NegativeSquaredDistance(rows, weights), Ops.FromDouble(temperature / 2));

        for (int t = 0; t < iterations && m > 0; t++)
        {
            var supportProbs = engine.Softmax(LogitsOf(support.Embeddings), axis: 1);
            var supportGrad = engine.TensorMultiplyScalar(engine.TensorSubtract(supportProbs, oneHot), Ops.FromDouble(ceWeight / n));

            var queryProbs = engine.Softmax(LogitsOf(query), axis: 1);
            var logProbs = engine.TensorLog(engine.TensorClampMin(queryProbs, tiny));
            // dH(Y|X)/dlogit_ik = -(1/m) p_ik (log p_ik - sum_l p_il log p_il)
            var expectedLog = engine.ReduceSum(engine.TensorMultiply(queryProbs, logProbs), new[] { 1 }, keepDims: true);
            var conditional = engine.TensorMultiplyScalar(
                engine.TensorMultiply(queryProbs, engine.TensorSubtract(logProbs, engine.TensorBroadcastTo(expectedLog, logProbs._shape))),
                Ops.FromDouble(-1.0 / m));
            // dH(Y)/dlogit_ik = (1/m) p_ik (b_k - sum_l p_il b_l), b_k = -(log pbar_k + 1)
            var marginal = engine.ReduceMean(queryProbs, new[] { 0 }, keepDims: true);
            var b = engine.TensorNegate(engine.TensorAddScalar(engine.TensorLog(engine.TensorClampMin(marginal, tiny)), Ops.One));
            var bRows = engine.TensorBroadcastTo(b, queryProbs._shape);
            var expectedB = engine.ReduceSum(engine.TensorMultiply(queryProbs, bRows), new[] { 1 }, keepDims: true);
            var marginalGrad = engine.TensorMultiplyScalar(
                engine.TensorMultiply(queryProbs, engine.TensorSubtract(bRows, engine.TensorBroadcastTo(expectedB, bRows._shape))),
                Ops.FromDouble(1.0 / m));
            var queryGrad = engine.TensorAdd(
                engine.TensorMultiplyScalar(conditional, Ops.FromDouble(conditionalWeight)),
                engine.TensorMultiplyScalar(marginalGrad, Ops.FromDouble(-marginalWeight)));

            var pulled = engine.TensorAdd(
                engine.TensorMatMul(engine.TensorTranspose(supportGrad), support.Embeddings),
                engine.TensorMatMul(engine.TensorTranspose(queryGrad), query));
            var mass = engine.TensorAdd(
                engine.TensorTranspose(engine.ReduceSum(supportGrad, new[] { 0 }, keepDims: true)),
                engine.TensorTranspose(engine.ReduceSum(queryGrad, new[] { 0 }, keepDims: true)));
            var gradient = engine.TensorMultiplyScalar(
                engine.TensorSubtract(pulled, engine.TensorMultiply(engine.TensorBroadcastTo(mass, weights._shape), weights)),
                Ops.FromDouble(temperature));
            weights = engine.TensorSubtract(weights, engine.TensorMultiplyScalar(gradient, Ops.FromDouble(step)));
        }

        return LogitsOf(query);
    }

    /// <summary>
    /// Attention over the labelled support set (Vinyals et al. 2016, eq. 1): <c>log(softmax_j(scale * cos(q, s_j)) Y)</c>,
    /// the log of the attention-weighted vote of the support labels.
    /// </summary>
    internal static Tensor<T> AttentionOverSupport(FewShotSupport<T> support, Tensor<T> query, double scale)
    {
        var engine = Engine;
        var attention = engine.Softmax(Cosine(query, support.Embeddings, scale), axis: 1);
        var votes = engine.TensorMatMul(attention, support.OneHot);
        return engine.TensorLog(engine.TensorClampMin(votes, Ops.FromDouble(1e-12)));
    }

    /// <summary>
    /// Gaussian-process regression onto the one-hot support labels with an RBF kernel
    /// <c>k(a, b) = exp(-||a - b||^2 / (2 l^2))</c> (Patacchiola et al. 2020): the predictive mean
    /// <c>K_qs (K_ss + noise I)^-1 Y</c>, used as the class scores.
    /// </summary>
    internal static Tensor<T> GaussianProcess(FewShotSupport<T> support, Tensor<T> query, double lengthScale, double noise, double scale)
    {
        var engine = Engine;
        double gamma = 1.0 / (2 * Math.Max(lengthScale * lengthScale, 1e-12));
        var kernel = engine.TensorExp(engine.TensorMultiplyScalar(
            NegativeSquaredDistance(support.Embeddings, support.Embeddings), Ops.FromDouble(gamma)));
        var cross = engine.TensorExp(engine.TensorMultiplyScalar(
            NegativeSquaredDistance(query, support.Embeddings), Ops.FromDouble(gamma)));
        var (dual, _) = ConvexBaseLearners<T>.SolveRidgeDual(kernel, support.OneHot, Math.Max(noise, 1e-8));
        return engine.TensorMultiplyScalar(engine.TensorMatMul(cross, dual), Ops.FromDouble(scale));
    }

    /// <summary>
    /// Kernel ridge regression onto the one-hot support labels with a kernel given as tensors, so its
    /// hyperparameters can be learned: the scores are <c>K_qs (K_ss + noise I)^-1 Y</c> times <paramref name="scale"/>.
    /// </summary>
    /// <param name="support">The support set.</param>
    /// <param name="supportKernel"><c>K_ss</c>, <c>[n, n]</c>.</param>
    /// <param name="crossKernel"><c>K_qs</c>, <c>[queries, n]</c>.</param>
    /// <param name="noise">The noise variance, a <c>[1, 1]</c> tensor (it may carry gradient).</param>
    /// <param name="scale">The score scale.</param>
    internal static Tensor<T> KernelRidge(FewShotSupport<T> support, Tensor<T> supportKernel, Tensor<T> crossKernel, Tensor<T> noise, double scale)
    {
        var engine = Engine;
        int n = supportKernel.Shape[0];
        var noisy = engine.TensorAdd(supportKernel, engine.TensorMultiply(engine.TensorEye<T>(n), engine.TensorBroadcastTo(noise, new[] { n, n })));
        var (dual, _) = ConvexBaseLearners<T>.SolveRidgeDual(noisy, support.OneHot, 1e-8);
        return engine.TensorMultiplyScalar(engine.TensorMatMul(crossKernel, dual), Ops.FromDouble(scale));
    }

    /// <summary>
    /// Transductive label propagation (Zhou et al. 2004; Liu et al. 2019): over the support and query rows, a
    /// symmetrically normalized k-NN Gaussian affinity <c>S</c> spreads the labels by <c>F = alpha S F + (1 - alpha) Y</c>
    /// (iterated to its fixed point). Returns <c>log</c> of the normalized query scores. A query in a graph component
    /// no support row reaches receives no label mass; it is scored by its distance to the support centroids instead.
    /// </summary>
    internal static Tensor<T> LabelPropagation(FewShotSupport<T> support, Tensor<T> query, int neighbours, double alpha, int iterations)
    {
        var engine = Engine;
        int n = support.Embeddings.Shape[0];
        int m = query.Shape[0];
        var all = engine.TensorConcatenate(new[] { support.Embeddings, query }, 0);
        int total = n + m;
        var distances = NegativeSquaredDistance(all, all);
        var meanDistance = Ops.ToDouble(engine.TensorMean(engine.TensorNegate(distances)));
        var gaussian = engine.TensorExp(engine.TensorMultiplyScalar(distances, Ops.FromDouble(1.0 / Math.Max(meanDistance, 1e-12))));
        var mask = KnnAffinity(all, Math.Min(neighbours, total - 1));
        var weights = engine.TensorMultiply(gaussian, mask);
        var degree = engine.TensorSqrt(engine.TensorClampMin(engine.ReduceSum(weights, new[] { 1 }, keepDims: true), Ops.FromDouble(1e-12)));
        var normalized = engine.TensorDivide(
            engine.TensorDivide(weights, engine.TensorBroadcastTo(degree, weights._shape)),
            engine.TensorBroadcastTo(engine.TensorTranspose(degree), weights._shape));
        var seeds = engine.TensorConcatenate(new[] { support.OneHot, new Tensor<T>(new[] { m, support.Classes }) }, 0);
        var scores = seeds;
        for (int t = 0; t < iterations; t++)
        {
            scores = engine.TensorAdd(
                engine.TensorMultiplyScalar(engine.TensorMatMul(normalized, scores), Ops.FromDouble(alpha)),
                engine.TensorMultiplyScalar(seeds, Ops.FromDouble(1 - alpha)));
        }

        var queryScores = engine.TensorSlice(scores, new[] { n, 0 }, new[] { m, support.Classes });
        var rowSums = engine.ReduceSum(queryScores, new[] { 1 }, keepDims: true);
        var propagated = engine.TensorDivide(queryScores,
            engine.TensorBroadcastTo(engine.TensorClampMin(rowSums, Ops.FromDouble(1e-12)), queryScores._shape));

        // Rows the propagation never reached (no path to a labelled row) fall back to the centroid posterior.
        Tensor<T> reached;
        using (new NoGradScope<T>())
        {
            reached = engine.TensorGreaterThan(rowSums, Ops.FromDouble(1e-12));
        }

        var centroid = engine.Softmax(NegativeSquaredDistance(query, support.Prototypes()), axis: 1);
        var reachedRows = engine.TensorBroadcastTo(reached, propagated._shape);
        var unreachedRows = engine.TensorAddScalar(engine.TensorNegate(reachedRows), Ops.One);
        var probabilities = engine.TensorAdd(engine.TensorMultiply(propagated, reachedRows), engine.TensorMultiply(centroid, unreachedRows));
        return engine.TensorLog(engine.TensorClampMin(probabilities, Ops.FromDouble(1e-12)));
    }

    /// <summary>
    /// Binary symmetric k-NN affinity between the rows (no self loops), <c>[m, m]</c>: each row selects exactly
    /// <paramref name="k"/> other rows, nearest first with ties broken by the lower row index, and the directed edges
    /// are then symmetrized (so a row's degree can exceed <paramref name="k"/>).
    /// </summary>
    /// <remarks>
    /// The selection is a discrete choice, not a function the gradient passes through, so it runs on the host over the
    /// <c>m x m</c> distances: <c>O(m^2 log m)</c> time and <c>O(m^2)</c> memory, with no comparison cube and no
    /// sentinel value that could overflow a narrow numeric type. A non-finite distance ranks last.
    /// </remarks>
    internal static Tensor<T> KnnAffinity(Tensor<T> rows, int k)
    {
        int m = rows.Shape[0];
        if (k <= 0 || m <= 1) return new Tensor<T>(new[] { m, m });
        k = Math.Min(k, m - 1);
        double[] distance;
        using (new NoGradScope<T>())
        {
            distance = Engine.TensorNegate(NegativeSquaredDistance(rows, rows)).Cast<double>().ToArray();
        }

        var mask = new double[m * m];
        var order = new int[m];
        var keys = new double[m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++)
            {
                order[j] = j;
                double d = distance[i * m + j];
                keys[j] = j == i || double.IsNaN(d) ? double.PositiveInfinity : d;
            }

            // Stable: equal distances keep ascending row order.
            Array.Sort(order, (a, b) =>
            {
                int byDistance = keys[a].CompareTo(keys[b]);
                return byDistance != 0 ? byDistance : a.CompareTo(b);
            });
            int taken = 0;
            for (int r = 0; r < m && taken < k; r++)
            {
                int j = order[r];
                if (j == i) continue;
                mask[i * m + j] = 1.0;
                mask[j * m + i] = 1.0;
                taken++;
            }
        }

        return new Tensor<double>(mask, new[] { m, m }).Cast<T>();
    }

    /// <summary>
    /// PT-MAP (Hu et al. 2021): power transform <c>sign(x) |x|^beta</c> and unit norm, then alternate a Sinkhorn
    /// balanced assignment of the queries with prototype updates moved toward the assigned query means by
    /// <paramref name="alpha"/>. Returns <c>log</c> of the final balanced assignment. A single query has nothing to
    /// balance against, so it keeps its transformed centroid posterior.
    /// </summary>
    internal static Tensor<T> PowerTransformMap(
        FewShotSupport<T> support, Tensor<T> query, double beta, double lambda, double alpha, int iterations, int sinkhornIterations)
    {
        var engine = Engine;
        Tensor<T> Transform(Tensor<T> x)
        {
            // sign(x) |x|^beta: the magnitude is powered and the sign (a constant) restored, so opposite features stay distinct.
            Tensor<T> sign;
            using (new NoGradScope<T>())
            {
                var negative = engine.TensorLessThan(x, Ops.Zero);
                sign = engine.TensorAddScalar(engine.TensorMultiplyScalar(negative, Ops.FromDouble(-2.0)), Ops.One);
            }

            var magnitude = engine.TensorMultiply(x, sign);
            var powered = engine.TensorExp(engine.TensorMultiplyScalar(
                engine.TensorLog(engine.TensorAddScalar(magnitude, Ops.FromDouble(1e-6))), Ops.FromDouble(beta)));
            return L2Normalize(engine.TensorMultiply(powered, sign));
        }

        var supportT = Transform(support.Embeddings);
        var queryT = Transform(query);
        var prototypes = support.Prototypes(supportT);
        int m = queryT.Shape[0];
        int classes = support.Classes;
        if (m == 1)
        {
            var single = engine.TensorMultiplyScalar(NegativeSquaredDistance(queryT, prototypes), Ops.FromDouble(lambda));
            return engine.TensorLog(engine.TensorClampMin(engine.Softmax(single, axis: 1), Ops.FromDouble(1e-12)));
        }

        var assignment = new Tensor<T>(new[] { m, classes });
        for (int t = 0; t < Math.Max(1, iterations); t++)
        {
            assignment = Sinkhorn(engine.TensorMultiplyScalar(NegativeSquaredDistance(queryT, prototypes), Ops.FromDouble(lambda)),
                (double)m / classes, sinkhornIterations);
            var assignedT = engine.TensorTranspose(assignment);
            var counts = engine.TensorAdd(
                engine.ReduceSum(support.Episode.Membership, new[] { 1 }, keepDims: true),
                engine.ReduceSum(assignedT, new[] { 1 }, keepDims: true));
            var sums = engine.TensorAdd(engine.TensorMatMul(support.Episode.Membership, supportT), engine.TensorMatMul(assignedT, queryT));
            var target = engine.TensorDivide(sums, engine.TensorBroadcastTo(counts, sums._shape));
            prototypes = engine.TensorAdd(prototypes,
                engine.TensorMultiplyScalar(engine.TensorSubtract(target, prototypes), Ops.FromDouble(alpha)));
        }

        return engine.TensorLog(engine.TensorClampMin(assignment, Ops.FromDouble(1e-12)));
    }

    /// <summary>
    /// Sinkhorn-Knopp: <c>exp(logits)</c> rescaled so every row sums to 1 and every column to <paramref name="columnMass"/>.
    /// </summary>
    private static Tensor<T> Sinkhorn(Tensor<T> logits, double columnMass, int iterations)
    {
        var engine = Engine;
        var shifted = engine.TensorSubtract(logits, engine.TensorBroadcastTo(
            engine.ReduceMax(logits, new[] { 1 }, keepDims: true, out _), logits._shape));
        var plan = engine.TensorExp(shifted);
        var tiny = Ops.FromDouble(1e-12);
        for (int t = 0; t < Math.Max(1, iterations); t++)
        {
            var rowSums = engine.TensorClampMin(engine.ReduceSum(plan, new[] { 1 }, keepDims: true), tiny);
            plan = engine.TensorDivide(plan, engine.TensorBroadcastTo(rowSums, plan._shape));
            var colSums = engine.TensorClampMin(engine.ReduceSum(plan, new[] { 0 }, keepDims: true), tiny);
            plan = engine.TensorMultiplyScalar(
                engine.TensorDivide(plan, engine.TensorBroadcastTo(colSums, plan._shape)), Ops.FromDouble(columnMass));
        }

        var finalRows = engine.TensorClampMin(engine.ReduceSum(plan, new[] { 1 }, keepDims: true), tiny);
        return engine.TensorDivide(plan, engine.TensorBroadcastTo(finalRows, plan._shape));
    }

    /// <summary>
    /// The entropic optimal transport plan between node weights <paramref name="a"/> <c>[r, 1]</c> and
    /// <paramref name="b"/> <c>[s, 1]</c> under <paramref name="cost"/> <c>[r, s]</c> (Cuturi 2013), from
    /// <paramref name="iterations"/> unrolled Sinkhorn steps in the log domain (so a small <paramref name="epsilon"/>
    /// cannot underflow the kernel): <c>f = eps (log a - LSE_j((g_j - C_ij) / eps))</c>,
    /// <c>g = eps (log b - LSE_i((f_i - C_ij) / eps))</c>, plan <c>exp((f_i + g_j - C_ij) / eps)</c>.
    /// </summary>
    internal static Tensor<T> TransportPlan(Tensor<T> cost, Tensor<T> a, Tensor<T> b, double epsilon, int iterations)
    {
        var engine = Engine;
        double eps = Math.Max(epsilon, 1e-6);
        var inverse = Ops.FromDouble(1.0 / eps);
        var scale = Ops.FromDouble(eps);
        var logA = engine.TensorLog(a);
        var logB = engine.TensorTranspose(engine.TensorLog(b));
        var f = engine.TensorMultiplyScalar(a, Ops.Zero);
        var g = engine.TensorMultiplyScalar(logB, Ops.Zero);
        for (int t = 0; t < Math.Max(1, iterations); t++)
        {
            var rowArgument = engine.TensorMultiplyScalar(engine.TensorSubtract(engine.TensorBroadcastTo(g, cost._shape), cost), inverse);
            f = engine.TensorMultiplyScalar(engine.TensorSubtract(logA, LogSumExp(rowArgument, 1)), scale);
            var columnArgument = engine.TensorMultiplyScalar(engine.TensorSubtract(engine.TensorBroadcastTo(f, cost._shape), cost), inverse);
            g = engine.TensorMultiplyScalar(engine.TensorSubtract(logB, LogSumExp(columnArgument, 0)), scale);
        }

        var potential = engine.TensorAdd(engine.TensorBroadcastTo(f, cost._shape), engine.TensorBroadcastTo(g, cost._shape));
        return engine.TensorExp(engine.TensorMultiplyScalar(engine.TensorSubtract(potential, cost), inverse));
    }

    /// <summary><c>log sum exp</c> over <paramref name="axis"/> of a matrix, keeping the axis; shifted by its (constant) maximum.</summary>
    private static Tensor<T> LogSumExp(Tensor<T> x, int axis)
    {
        var engine = Engine;
        var max = engine.StopGradient(engine.ReduceMax(x, new[] { axis }, keepDims: true, out _));
        var shifted = engine.TensorSubtract(x, engine.TensorBroadcastTo(max, x._shape));
        return engine.TensorAdd(max, engine.TensorLog(engine.ReduceSum(engine.TensorExp(shifted), new[] { axis }, keepDims: true)));
    }

    /// <summary>
    /// DeepEMD (Zhang et al. 2020): each query and each class prototype is a set of local features; the similarity is
    /// <c>sum_ij (1 - c_ij) x_ij</c> under the optimal flow <c>x</c> for the cosine cost <c>c_ij = 1 - cos(q_i, s_j)</c>,
    /// with the cross-reference node weights <c>w_i = max(0, q_i . mean_j s_j) + eps</c> (and symmetrically for the
    /// prototype), normalized to unit mass. The flow is the entropic (Sinkhorn) solution. The class prototype's nodes
    /// are the location-wise mean of the class's support features. Returns <c>[queries, classes]</c> similarities
    /// times <paramref name="temperature"/>.
    /// </summary>
    internal static Tensor<T> EarthMoversSimilarity(
        FewShotSupport<T> support, Tensor<T> query, double temperature, double epsilon, int iterations)
    {
        var engine = Engine;
        int locations = support.LocationsPerExample;
        int m = query.Shape[0];
        var queryNodes = support.LocalFeatures(query);
        var prototypeRows = support.Prototypes();
        var prototypeNodes = support.LocalFeatures(prototypeRows);
        var scores = new Tensor<T>[m];
        var floor = Ops.FromDouble(1e-3);
        for (int q = 0; q < m; q++)
        {
            var qNodes = HeadOps<T>.Rows(queryNodes, q * locations, locations);
            var qUnit = L2Normalize(qNodes);
            var qMean = engine.ReduceMean(qNodes, new[] { 0 }, keepDims: true);
            var columns = new Tensor<T>[support.Classes];
            for (int c = 0; c < support.Classes; c++)
            {
                var sNodes = HeadOps<T>.Rows(prototypeNodes, c * locations, locations);
                var similarity = engine.TensorMatMul(qUnit, engine.TensorTranspose(L2Normalize(sNodes)));
                var cost = engine.TensorAddScalar(engine.TensorNegate(similarity), Ops.One);
                var sMean = engine.ReduceMean(sNodes, new[] { 0 }, keepDims: true);
                var qWeights = NodeWeights(qNodes, sMean, floor);
                var sWeights = NodeWeights(sNodes, qMean, floor);
                var plan = TransportPlan(cost, qWeights, sWeights, epsilon, iterations);
                columns[c] = engine.ReduceSum(engine.TensorMultiply(plan, similarity), new[] { 0, 1 }, keepDims: true);
            }

            scores[q] = engine.TensorConcatenate(columns, 1);
        }

        return engine.TensorMultiplyScalar(engine.TensorConcatenate(scores, 0), Ops.FromDouble(temperature));
    }

    /// <summary>Cross-reference node weights <c>max(0, nodes . reference) + floor</c>, normalized to unit mass, <c>[r, 1]</c>.</summary>
    private static Tensor<T> NodeWeights(Tensor<T> nodes, Tensor<T> reference, T floor)
    {
        var engine = Engine;
        var raw = engine.TensorAddScalar(engine.ReLU(engine.TensorMatMul(nodes, engine.TensorTranspose(reference))), floor);
        var total = engine.ReduceSum(raw, new[] { 0 }, keepDims: true);
        return engine.TensorDivide(raw, engine.TensorBroadcastTo(total, raw._shape));
    }
}

/// <summary>
/// The model a few-shot classifier's <c>Adapt</c> returns: the meta-learned embedding network (its own copy) and
/// the episode's support set, scored by the algorithm's head. <c>Predict</c> embeds the queries and returns the
/// head's class probabilities (Tensor or Matrix outputs, one row per query and one column per support class in
/// ascending label order) or, for Vector outputs, each query's predicted label.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input type.</typeparam>
/// <typeparam name="TOutput">The output type.</typeparam>
/// <remarks>
/// The head a learner hands over must close over copies of its learned parameters and settings, taken when it
/// adapts: later meta-training or option changes then leave an adapted model's predictions unchanged.
/// </remarks>
internal sealed class FewShotHeadModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>, IAdaptedMetaModel<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly IFullModel<T, TInput, TOutput> _encoder;
    private readonly Func<Tensor<T>, Tensor<T>>? _embed;
    private readonly Func<FewShotSupport<T>, Tensor<T>, Tensor<T>> _head;
    private readonly FewShotSupport<T> _support;

    /// <param name="encoder">The embedding network; the model keeps its own copy.</param>
    /// <param name="supportInput">The support examples.</param>
    /// <param name="supportOutput">The support class labels: one index per example, or one-hot rows.</param>
    /// <param name="head">Logits <c>[queries, classes]</c> from the support set and the query embeddings.</param>
    /// <param name="embed">A per-row transform applied to support and query embeddings alike (identity when null).</param>
    internal FewShotHeadModel(
        IFullModel<T, TInput, TOutput> encoder,
        TInput supportInput,
        TOutput supportOutput,
        Func<FewShotSupport<T>, Tensor<T>, Tensor<T>> head,
        Func<Tensor<T>, Tensor<T>>? embed = null)
    {
        Guard.NotNull(encoder);
        Guard.NotNull(head);
        _encoder = encoder.DeepCopy();
        _head = head;
        _embed = embed;

        int rows = ClassifierOutputs<T>.RowCount(supportInput);
        var labels = ClassifierOutputs<T>.ClassIds(supportOutput, rows, nameof(supportOutput));
        if (labels.Length == 0)
            throw new ArgumentException("The support set is empty, so there is nothing to classify against.", nameof(supportOutput));

        using var noGrad = new NoGradScope<T>();
        var (embeddings, exampleShape) = Embed(supportInput);
        if (embeddings.Shape[0] != labels.Length)
            throw new ArgumentException(
                $"The support set has {labels.Length} labels but the embedding network produced {embeddings.Shape[0]} rows.",
                nameof(supportOutput));
        _support = new FewShotSupport<T>(embeddings, labels, PrototypeEpisode<T>.Build(labels, Array.Empty<int>()), exampleShape);
    }

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <summary>The support embeddings, flattened row-major.</summary>
    public Vector<T>? AdaptedSupportFeatures => _support.Embeddings.ToVector();

    /// <summary>Always null: the adapted model is the embedding network plus a head, not a rescaled backbone.</summary>
    public Vector<T>? ParameterModulationFactors => null;

    /// <summary>The class label of each score column.</summary>
    internal int[] ClassLabels => _support.Episode.ClassSlots;

    /// <summary>The embeddings of <paramref name="input"/> as a model-owned copy, and the per-example shape they were flattened from.</summary>
    private (Tensor<T> Rows, int[] ExampleShape) Embed(TInput input)
    {
        var output = FewShotEpisodeObjective<T>.Snapshot(_encoder.Predict(input));
        int[] exampleShape = output.Shape.Length > 1 ? output.Shape.ToArray().Skip(1).ToArray() : new[] { 1 };
        var flat = ClassifierOutputs<T>.AsRows(output);
        if (_embed is not null)
        {
            flat = _embed(flat);
            exampleShape = new[] { flat.Shape[1] };
        }

        return (flat, exampleShape);
    }

    /// <summary>The head's logits for <paramref name="input"/>, <c>[queries, classes]</c>.</summary>
    internal Tensor<T> Logits(TInput input)
    {
        using var noGrad = new NoGradScope<T>();
        return _head(_support, Embed(input).Rows);
    }

    /// <inheritdoc/>
    public TOutput Predict(TInput input)
    {
        var engine = AiDotNetEngine.Current;
        var probabilities = engine.Softmax(Logits(input), axis: 1);
        if (typeof(TOutput) == typeof(Vector<T>))
        {
            int rows = probabilities.Shape[0];
            if (rows == 0) return (TOutput)(object)new Vector<T>(0);
            var best = engine.TensorArgMax(probabilities, 1);
            var slots = PrototypeEpisode<T>.IndexTensor(_support.Episode.ClassSlots).Cast<T>();
            return (TOutput)(object)engine.TensorIndexSelect(slots, best, 0).ToVector();
        }

        return ClassifierOutputs<T>.ToOutput<TOutput>(probabilities);
    }

    /// <summary>
    /// The loss and accuracy of this model on labelled examples, scored with its own class mapping. The accuracy is
    /// the fraction of rows whose highest-scoring column is the row's label (a label with no support class is always
    /// wrong). The loss is the configured loss of the head (cross-entropy of the logits, or the configured loss of
    /// the class probabilities against one-hot targets); a label with no support class is scored as probability
    /// <c>1e-12</c> on its class.
    /// </summary>
    internal (T Loss, T Accuracy) Score(TInput input, TOutput expected, ILossFunction<T> loss)
    {
        var engine = AiDotNetEngine.Current;
        int rows = ClassifierOutputs<T>.RowCount(input);
        var labels = ClassifierOutputs<T>.ClassIds(expected, rows, nameof(expected));
        var logits = Logits(input);
        if (logits.Shape[0] != labels.Length)
            throw new ArgumentException($"{labels.Length} labels for {logits.Shape[0]} predictions.", nameof(expected));
        if (labels.Length == 0) return (Ops.Zero, Ops.Zero);

        var column = new Dictionary<int, int>();
        for (int c = 0; c < ClassLabels.Length; c++) column[ClassLabels[c]] = c;
        var best = engine.TensorArgMax(logits, 1).ToArray();
        int correct = 0;
        var columns = new int[labels.Length];
        var known = new double[labels.Length];
        for (int i = 0; i < labels.Length; i++)
        {
            bool has = column.TryGetValue(labels[i], out int c);
            columns[i] = has ? c : 0;
            known[i] = has ? 1.0 : 0.0;
            if (has && best[i] == c) correct++;
        }

        using var noGrad = new NoGradScope<T>();
        var probabilities = engine.Softmax(logits, axis: 1);
        var oneHot = engine.TensorMultiply(
            engine.TensorOneHot<T>(PrototypeEpisode<T>.IndexTensor(columns), logits.Shape[1]),
            engine.TensorBroadcastTo(new Tensor<double>(known, new[] { labels.Length, 1 }).Cast<T>(), logits._shape));
        T lossValue;
        if (FewShotEpisodeObjective<T>.IsCrossEntropy(loss))
        {
            var trueProbability = engine.ReduceSum(engine.TensorMultiply(probabilities, oneHot), new[] { 1 }, keepDims: false);
            var logLikelihood = engine.TensorLog(engine.TensorClampMin(trueProbability, Ops.FromDouble(1e-12)));
            lossValue = Ops.Negate(engine.TensorMean(logLikelihood));
        }
        else
        {
            lossValue = loss.ComputeTapeLoss(probabilities, oneHot)[0];
        }

        return (lossValue, Ops.FromDouble((double)correct / labels.Length));
    }

    /// <inheritdoc/>
    public void Train(TInput inputs, TOutput targets)
        => throw new NotSupportedException("Adapted few-shot models are not trained directly; meta-train the algorithm and adapt again.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
