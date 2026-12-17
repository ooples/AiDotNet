using AiDotNet.Attributes;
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
    internal FewShotSupport(Tensor<T> embeddings, int[] labels, PrototypeEpisode<T> episode)
    {
        Embeddings = embeddings;
        Labels = labels;
        Episode = episode;
    }

    /// <summary>The support embeddings, <c>[n, width]</c>.</summary>
    internal Tensor<T> Embeddings { get; }

    /// <summary>The class label of each support row.</summary>
    internal int[] Labels { get; }

    /// <summary>The episode: <c>Membership</c> is <c>[classes, n]</c> and <c>ClassSlots</c> maps columns to labels.</summary>
    internal PrototypeEpisode<T> Episode { get; }

    /// <summary>The number of classes (score columns), one per distinct support label in ascending order.</summary>
    internal int Classes => Episode.ClassSlots.Length;

    /// <summary>One-hot labels, <c>[n, classes]</c>.</summary>
    internal Tensor<T> OneHot => AiDotNetEngine.Current.TensorTranspose(Episode.Membership);

    /// <summary>Class means of <paramref name="rows"/> (the support embeddings when null), <c>[classes, width]</c>.</summary>
    internal Tensor<T> Prototypes(Tensor<T>? rows = null)
        => PrototypeMetric<T>.Prototypes(rows ?? Embeddings, Episode.Membership, null);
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
    internal static Tensor<T> L2Normalize(Tensor<T> rows) => PrototypeMetric<T>.Normalized(rows, normalize: true);

    /// <summary>Rows minus <paramref name="mean"/> (a <c>[width]</c> vector), then scaled to unit norm (CL2N).</summary>
    internal static Tensor<T> CenteredL2Normalize(Tensor<T> rows, Tensor<T> mean)
        => L2Normalize(Engine.TensorSubtract(rows, Engine.TensorBroadcastTo(
            Engine.Reshape(mean, new[] { 1, mean.Length }), rows._shape)));

    /// <summary>Negative squared Euclidean distances <c>-||q_i - p_k||^2</c>, <c>[queries, classes]</c>.</summary>
    internal static Tensor<T> NegativeSquaredDistance(Tensor<T> query, Tensor<T> prototypes)
    {
        var engine = Engine;
        var cross = engine.TensorMatMul(query, engine.TensorTranspose(prototypes));
        var queryNorm = engine.ReduceSum(engine.TensorMultiply(query, query), new[] { 1 }, keepDims: true);
        var protoNorm = engine.Reshape(
            engine.ReduceSum(engine.TensorMultiply(prototypes, prototypes), new[] { 1 }, keepDims: false),
            new[] { 1, prototypes.Shape[0] });
        var squared = engine.TensorAdd(
            engine.TensorSubtract(engine.TensorMultiplyScalar(cross, Ops.FromDouble(2.0)),
                engine.TensorBroadcastTo(queryNorm, cross._shape)),
            engine.TensorNegate(engine.TensorBroadcastTo(protoNorm, cross._shape)));
        return squared;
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
    /// Feature-map reconstruction (Wertheimer et al. 2021, eq. 3-6): each class's support rows reconstruct the query
    /// by ridge regression, <c>Q_hat = Q S_c^T (S_c S_c^T + lambda I)^-1 S_c</c>, and the logit is the negative squared
    /// reconstruction error times <paramref name="scale"/>.
    /// </summary>
    internal static Tensor<T> ReconstructionDistance(FewShotSupport<T> support, Tensor<T> query, double lambda, double scale)
    {
        var engine = Engine;
        var columns = new Tensor<T>[support.Classes];
        for (int c = 0; c < support.Classes; c++)
        {
            int[] rows = Enumerable.Range(0, support.Labels.Length)
                .Where(i => support.Labels[i] == support.Episode.ClassSlots[c]).ToArray();
            var classRows = engine.TensorIndexSelect(support.Embeddings, new Tensor<int>(rows, new[] { rows.Length }), 0);
            var kernel = engine.TensorMatMul(classRows, engine.TensorTranspose(classRows));
            var (dual, _) = ConvexBaseLearners<T>.SolveRidgeDual(kernel, classRows, lambda);
            var reconstruction = engine.TensorMatMul(engine.TensorMatMul(query, engine.TensorTranspose(classRows)), dual);
            var error = engine.TensorSubtract(query, reconstruction);
            columns[c] = engine.ReduceSum(engine.TensorMultiply(error, error), new[] { 1 }, keepDims: true);
        }

        return engine.TensorMultiplyScalar(engine.TensorConcatenate(columns, 1), Ops.FromDouble(-scale));
    }

    /// <summary>
    /// Transductive refinement by soft k-means (Ren et al. 2018): starting from the support prototypes, each round
    /// assigns the queries softly by <c>softmax(-||q - p||^2 / temperature)</c> and recomputes every prototype as the
    /// weighted mean of its support rows and the queries assigned to it. Returns the refined logits.
    /// </summary>
    internal static Tensor<T> SoftKMeans(FewShotSupport<T> support, Tensor<T> query, int iterations, double temperature)
    {
        var engine = Engine;
        var supportWeights = support.Episode.Membership;
        var prototypes = support.Prototypes();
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

        return engine.TensorMultiplyScalar(NegativeSquaredDistance(query, prototypes), Ops.FromDouble(1.0 / temperature));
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
    /// Transductive label propagation (Zhou et al. 2004; Liu et al. 2019): over the support and query rows, a
    /// symmetrically normalized k-NN Gaussian affinity <c>S</c> spreads the labels by <c>F = alpha S F + (1 - alpha) Y</c>
    /// (iterated to its fixed point). Returns <c>log</c> of the normalized query scores.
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
        var rowSums = engine.TensorClampMin(engine.ReduceSum(queryScores, new[] { 1 }, keepDims: true), Ops.FromDouble(1e-12));
        return engine.TensorLog(engine.TensorClampMin(
            engine.TensorDivide(queryScores, engine.TensorBroadcastTo(rowSums, queryScores._shape)), Ops.FromDouble(1e-12)));
    }

    /// <summary>Binary symmetric k-NN affinity between the rows (no self loops), <c>[m, m]</c>.</summary>
    private static Tensor<T> KnnAffinity(Tensor<T> rows, int k)
    {
        var engine = Engine;
        int m = rows.Shape[0];
        if (k <= 0) return new Tensor<T>(new[] { m, m });
        var similarity = NegativeSquaredDistance(rows, rows);
        // Exclude each row from its own neighbours.
        var eye = engine.TensorEye<T>(m);
        similarity = engine.TensorSubtract(similarity, engine.TensorMultiplyScalar(eye, Ops.FromDouble(1e30)));
        // rank_ij = #{l : s_il > s_ij}; j is one of i's k nearest when rank_ij < k.
        var cube = new[] { m, m, m };
        var others = engine.TensorBroadcastTo(engine.Reshape(similarity, new[] { m, 1, m }), cube);
        var own = engine.TensorBroadcastTo(engine.Reshape(similarity, new[] { m, m, 1 }), cube);
        var rank = engine.ReduceSum(engine.TensorGreaterThan(others, own), new[] { 2 }, keepDims: false);
        var knn = engine.TensorLessThan(rank, Ops.FromDouble(k - 0.5));
        return engine.TensorClamp(engine.TensorAdd(knn, engine.TensorTranspose(knn)), Ops.Zero, Ops.One);
    }

    /// <summary>
    /// PT-MAP (Hu et al. 2021): power transform <c>(x + eps)^beta</c> and unit norm, then alternate a Sinkhorn
    /// balanced assignment of the queries with prototype updates moved toward the assigned query means by
    /// <paramref name="alpha"/>. Returns <c>log</c> of the final balanced assignment.
    /// </summary>
    internal static Tensor<T> PowerTransformMap(
        FewShotSupport<T> support, Tensor<T> query, double beta, double lambda, double alpha, int iterations, int sinkhornIterations)
    {
        var engine = Engine;
        Tensor<T> Transform(Tensor<T> x)
            => L2Normalize(engine.TensorExp(engine.TensorMultiplyScalar(
                engine.TensorLog(engine.TensorClampMin(engine.TensorAddScalar(x, Ops.FromDouble(1e-6)), Ops.FromDouble(1e-6))),
                Ops.FromDouble(beta))));

        var supportT = Transform(support.Embeddings);
        var queryT = Transform(query);
        var prototypes = support.Prototypes(supportT);
        int m = queryT.Shape[0];
        int classes = support.Classes;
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
internal sealed class FewShotHeadModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>, IAdaptedMetaModel<T>
{
    private readonly IFullModel<T, TInput, TOutput> _encoder;
    private readonly Func<Tensor<T>, Tensor<T>> _embed;
    private readonly Func<FewShotSupport<T>, Tensor<T>, Tensor<T>> _head;
    private readonly FewShotSupport<T> _support;

    /// <param name="encoder">The embedding network; the model keeps its own copy.</param>
    /// <param name="supportInput">The support examples.</param>
    /// <param name="supportOutput">The support class labels.</param>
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
        _embed = embed ?? (rows => rows);

        var labels = AiDotNetEngine.Current.TensorRound(ClassifierOutputs<T>.Labels(supportOutput, int.MaxValue)).Cast<int>().ToArray();
        if (labels.Length == 0)
            throw new ArgumentException("The support set is empty, so there is nothing to classify against.", nameof(supportOutput));

        using var noGrad = new NoGradScope<T>();
        var embeddings = _embed(ClassifierOutputs<T>.AsRows(_encoder.Predict(supportInput)));
        if (embeddings.Shape[0] != labels.Length)
            throw new ArgumentException(
                $"The support set has {labels.Length} labels but the embedding network produced {embeddings.Shape[0]} rows.",
                nameof(supportOutput));
        _support = new FewShotSupport<T>(embeddings, labels);
    }

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <summary>The support embeddings, flattened row-major.</summary>
    public Vector<T>? AdaptedSupportFeatures => _support.Embeddings.ToVector();

    /// <summary>Always null: the adapted model is the embedding network plus a head, not a rescaled backbone.</summary>
    public Vector<T>? ParameterModulationFactors => null;

    /// <summary>The class label of each score column.</summary>
    internal int[] ClassLabels => _support.Episode.ClassSlots;

    /// <summary>The head's logits for <paramref name="input"/>, <c>[queries, classes]</c>.</summary>
    internal Tensor<T> Logits(TInput input)
    {
        using var noGrad = new NoGradScope<T>();
        return _head(_support, _embed(ClassifierOutputs<T>.AsRows(_encoder.Predict(input))));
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

    /// <inheritdoc/>
    public void Train(TInput inputs, TOutput targets)
        => throw new NotSupportedException("Adapted few-shot models are not trained directly; meta-train the algorithm and adapt again.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
