using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// NPBML, Neural Procedural Bias Meta-Learning (Raymond, Chen, Xue and Zhang 2024): a gradient-based few-shot learner
/// that meta-learns a task-adaptive initialization, an optimizer and a loss function together.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// The configured <c>MetaModel</c> is the pretrained, frozen feature extractor (the authors freeze the first three
/// blocks of their pretrained backbone). On its embeddings NPBML builds the authors' trainable top, with each 3x3
/// convolution of their network a linear map here because the embeddings are vectors:
/// </para>
/// <code>
/// adapt(x) = ReLU(FiLM_a(x, BN(x A^T)))                 A, FiLM_a: base parameters, their initial values meta-learned
/// warp(h)  = FiLM_w(h, BN(h W^T))                       W (identity at start), FiLM_w: meta-learned, fixed in the inner loop
/// logits   = warp(adapt(x)) O^T + o                     O, o: C copies of one meta-learned row (permutation invariant)
/// FiLM(x, z) = (1 + gamma) * z + beta,  [gamma, beta] = mean over the batch of (x F^T + f)
/// BN: batch statistics, no affine parameters (the authors' are never trained)
/// </code>
/// <para>
/// Inner loop: <c>AdaptationSteps</c> steps of SGD with Nesterov momentum and weight decay on the meta-learned loss
/// over the support and query inputs together (the query labels are never used):
/// </para>
/// <code>
/// M = CE(support) + L_S + L_Q + R
/// L_S = mean FiLM-MLP_S([f(x_s), onehot(y_s), CE_s])          inductive term
/// L_Q = mean FiLM-MLP_Q([f(x_q), r_q, CE(f(x_q), argmax r_q)])  transductive term; r = task-encoder class scores
/// R   = FiLM-MLP_R([mean, std, L1, L2 of each base tensor])   mean and std held constant
/// FiLM-MLP: in -> H -> H -> 1, ReLU, ReLU, then 0.25 z + 0.75 softplus(5 z) / 5
/// </code>
/// <para>
/// Outer loop: the query cross-entropy of the adapted network, averaged over the batch and differentiated through
/// the inner steps (second order unless <c>UseFirstOrder</c>), and an Adam step with cosine decay - or the configured
/// <c>MetaOptimizer</c>.
/// </para>
/// <para>
/// This follows the paper where the authors' code (Decadz/Neural-Procedural-Bias-Meta-Learning) departs from it, in
/// three places: the transductive term has its own network (the code evaluates the inductive network there); the L1
/// statistic is the L1 norm (the code computes the L2 norm twice); and the output row receives its meta-gradient (the
/// code copies it into the output layer through <c>.data</c>, which cuts it out of the graph). Everything else -
/// architecture, initialization and every default - is the authors' code.
/// </para>
/// <para>
/// The adapted network normalizes with the statistics of the batch it is given, as the authors' does (their batch
/// normalization keeps no running statistics), so predict a task's query examples together rather than one by one.
/// </para>
/// <para><b>For Beginners:</b> Fine-tuning a network on five examples normally uses a fixed starting point, a fixed
/// optimizer and a fixed loss. NPBML learns all three from many small training tasks, so the few steps it takes on a
/// new task count for more.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Meta-Learning Neural Procedural Biases",
    "https://arxiv.org/abs/2406.07983",
    Year = 2024,
    Authors = "Christian Raymond, Qi Chen, Bing Xue, Mengjie Zhang")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class NPBMLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    /// <summary>Batch-normalization epsilon, PyTorch's default.</summary>
    private const double BatchNormEpsilon = 1e-5;

    /// <summary>The number of base (inner-adapted) tensors, which sets the regularization network's input width.</summary>
    private const int BaseTensorCount = 5;

    private readonly NPBMLOptions<T, TInput, TOutput> _npbmlOptions;

    /// <summary>
    /// Every meta-learned weight, in the order of <see cref="Segments"/>: the adapt block, the warp block, the output
    /// row, then the inductive, transductive and regularization loss networks. Sized by the first episode.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _metaWeights = new Vector<T>(0);

    // The internal Adam's state (used when no MetaOptimizer is configured); a reloaded learner restarts it.
    [AiDotNet.Attributes.Scratch]
    private Vector<T> _adamFirst = new Vector<T>(0);

    [AiDotNet.Attributes.Scratch]
    private Vector<T> _adamSecond = new Vector<T>(0);

    [AiDotNet.Attributes.Scratch]
    private int _adamSteps;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.NPBML;

    /// <summary>Initializes a new NPBML meta-learner.</summary>
    /// <param name="options">Configuration options for NPBML.</param>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="ArgumentException">A setting is out of range, or an InnerOptimizer is set.</exception>
    public NPBMLAlgorithm(NPBMLOptions<T, TInput, TOutput> options)
        : base(
            (options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
            options.LossFunction ?? new CrossEntropyWithLogitsLoss<T>(),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        options.Validate();
        _npbmlOptions = options;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// For each task the inner loop runs from the meta-learned initialization on the learned loss, and the adapted
    /// network's query cross-entropy is differentiated through it with respect to every meta-learned weight. The
    /// batch-mean gradient takes one outer step. The feature extractor stays frozen.
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch is null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) throw new ArgumentException("The task batch is empty.", nameof(taskBatch));

        var episodes = taskBatch.Tasks.Select(task => BuildEpisode(task, withQueryLabels: true)).ToArray();
        foreach (var episode in episodes) EnsureHeadLayout(episode.Width, episode.Classes);

        var sum = new Vector<T>(_metaWeights.Length);
        T total = Ops.Zero;
        foreach (var episode in episodes)
        {
            var (loss, gradient) = EpisodeGradient(episode, _metaWeights);
            total = Ops.Add(total, loss);
            sum = sum.Add(gradient);
        }

        T batch = Ops.FromDouble(episodes.Length);
        var meanGradient = sum.Divide(batch);
        if (_npbmlOptions.GradientClipThreshold is { } clip) meanGradient = ClipGradients(meanGradient, clip);
        _metaWeights = OuterStep(_metaWeights, meanGradient);
        return Ops.Divide(total, batch);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The inner loop on the task's support labels and support and query inputs - the query inputs enter only the
    /// transductive loss term, as in the paper; their labels are never read. The adapted network, which returns class logits, is returned.
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task is null) throw new ArgumentNullException(nameof(task));
        var episode = BuildEpisode(task, withQueryLabels: false);
        EnsureHeadLayout(episode.Width, episode.Classes);
        Tensor<T>[] weights;
        Tensor<T>[] adapted;
        using (TensorArenaSuspend())
        {
            weights = Leaves(_metaWeights, episode.Width, episode.Classes);
            adapted = InnerLoop(episode, weights, createGraph: false)
                .Select(t => Tensor<T>.FromVector(t.ToVector(), t.Shape.ToArray())).ToArray();
        }

        return new NPBMLModel<T, TInput, TOutput>(MetaModel, adapted, weights[3], weights[4], weights[5], episode.ClassSlots);
    }

    /// <inheritdoc/>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0], classes = layout[1];
        var segments = Segments(width, classes, _npbmlOptions.LossNetworkHiddenSize);
        var weights = new Vector<T>(segments.Sum(s => s.Rows * s.Columns));
        int offset = 0;
        foreach (var segment in segments)
        {
            Initialize(weights, offset, segment);
            offset += segment.Rows * segment.Columns;
        }

        _metaWeights = weights;
        _adamFirst = new Vector<T>(0);
        _adamSecond = new Vector<T>(0);
        _adamSteps = 0;
    }

    #region Episode

    private sealed class Episode
    {
        public Episode(Tensor<T> all, Tensor<T> query, Tensor<T> supportPick, Tensor<T> queryPick, Tensor<T> supportOneHot,
            Tensor<T>? scores, Tensor<T>? scoreOneHot, Tensor<T>? queryTarget, int[] classSlots)
        {
            All = all;
            Query = query;
            SupportPick = supportPick;
            QueryPick = queryPick;
            SupportOneHot = supportOneHot;
            Scores = scores;
            ScoreOneHot = scoreOneHot;
            QueryTarget = queryTarget;
            ClassSlots = classSlots;
        }

        /// <summary>Support then query embeddings, <c>[rows, width]</c>.</summary>
        public Tensor<T> All { get; }

        /// <summary>The query embeddings alone, <c>[query, width]</c>.</summary>
        public Tensor<T> Query { get; }

        public Tensor<T> SupportPick { get; }
        public Tensor<T> QueryPick { get; }
        public Tensor<T> SupportOneHot { get; }

        /// <summary>The task encoder's class scores for each query row, <c>[query, classes]</c>; null without query rows.</summary>
        public Tensor<T>? Scores { get; }

        public Tensor<T>? ScoreOneHot { get; }

        /// <summary>Each query row's class column, <c>[query]</c>; null when the labels are not to be read.</summary>
        public Tensor<T>? QueryTarget { get; }

        public int[] ClassSlots { get; }
        public int Width => All.Shape[1];
        public int Classes => ClassSlots.Length;
        public int QueryRows => Query.Shape[0];
    }

    private Episode BuildEpisode(IMetaLearningTask<T, TInput, TOutput> task, bool withQueryLabels)
    {
        int supportRows = ClassifierOutputs<T>.RowCount(task.SupportInput);
        int queryRows = task.QueryInput is null ? 0 : ClassifierOutputs<T>.RowCount(task.QueryInput);
        var supportLabels = ClassifierOutputs<T>.ClassIds(task.SupportOutput, supportRows, nameof(task.SupportOutput));
        int[]? queryLabels = withQueryLabels
            ? ClassifierOutputs<T>.ClassIds(task.QueryOutput, queryRows, nameof(task.QueryOutput))
            : null;
        if (withQueryLabels && queryRows == 0)
            throw new ArgumentException("NPBML meta-trains on the query loss, so every training task needs query examples.", nameof(task));

        var stacked = queryRows == 0 ? task.SupportInput : ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput);
        Tensor<T> embeddings;
        using (new NoGradScope<T>())
        {
            embeddings = ClassifierOutputs<T>.AsRows(MetaModel.Predict(stacked));
        }

        if (embeddings.Shape[0] != supportRows + queryRows)
            throw new InvalidOperationException(
                $"The feature extractor returned {embeddings.Shape[0]} rows for {supportRows + queryRows} examples; it must return one embedding row per example.");

        Tensor<T>? scores = null;
        if (queryRows > 0)
        {
            int classes = supportLabels.Distinct().Count();
            scores = _npbmlOptions.TaskEncoder is { } encoder
                ? EncoderScores(encoder, stacked, supportRows, queryRows, classes)
                : null;
        }

        return EpisodeFromEmbeddings(embeddings, supportLabels, queryLabels, queryRows, scores);
    }

    /// <summary>The configured relation network's class scores for the query rows.</summary>
    private static Tensor<T> EncoderScores(IFullModel<T, TInput, TOutput> encoder, TInput stacked, int supportRows, int queryRows, int classes)
    {
        Tensor<T> rows;
        using (new NoGradScope<T>())
        {
            rows = ClassifierOutputs<T>.AsRows(encoder.Predict(stacked));
        }

        if (rows.Shape[0] == supportRows + queryRows && supportRows > 0)
            rows = AiDotNetEngine.Current.TensorSlice(rows, new[] { supportRows, 0 }, new[] { queryRows, rows.Shape[1] });
        if (rows.Shape[0] != queryRows || rows.Shape[1] != classes)
            throw new InvalidOperationException(
                $"The task encoder must return {classes} class scores for each of the {queryRows} query examples (or for every "
                + $"support and query example), but returned [{rows.Shape[0]}, {rows.Shape[1]}].");
        return Tensor<T>.FromVector(rows.ToVector(), new[] { queryRows, classes });
    }

    /// <summary>
    /// The episode from its stacked embeddings. Without task-encoder scores the query rows are scored by the softmax of
    /// their negative squared distances to the support class means.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Episode bookkeeping: label columns, one-hot rows and selectors over a few dozen rows.")]
    private static Episode EpisodeFromEmbeddings(Tensor<T> embeddings, int[] supportLabels, int[]? queryLabels, int queryRows, Tensor<T>? scores)
    {
        using var heap = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var engine = AiDotNetEngine.Current;
        int supportRows = supportLabels.Length, rows = supportRows + queryRows, width = embeddings.Shape[1];
        var slots = supportLabels.Distinct().OrderBy(label => label).ToArray();
        var column = slots.Select((label, index) => (label, index)).ToDictionary(p => p.label, p => p.index);
        int classes = slots.Length;
        var all = Tensor<T>.FromVector(embeddings.ToVector(), new[] { rows, width });

        var supportPick = Constant(supportRows, rows, (r, c) => r == c ? 1 : 0);
        var queryPick = Constant(queryRows, rows, (r, c) => supportRows + r == c ? 1 : 0);
        var supportOneHot = Constant(supportRows, classes, (r, c) => column[supportLabels[r]] == c ? 1 : 0);
        var query = queryRows == 0 ? new Tensor<T>(new[] { 0, width }) : engine.TensorMatMul(queryPick, all);

        Tensor<T>? queryTarget = null;
        if (queryLabels is not null)
        {
            var targets = new T[queryRows];
            for (int q = 0; q < queryRows; q++)
            {
                if (!column.TryGetValue(queryLabels[q], out int c))
                    throw new ArgumentException($"Query label {queryLabels[q]} has no support example.", nameof(queryLabels));
                targets[q] = Ops.FromDouble(c);
            }

            queryTarget = new Tensor<T>(new[] { queryRows }, new Vector<T>(targets));
        }

        Tensor<T>? scoreOneHot = null;
        if (queryRows > 0)
        {
            scores ??= PrototypeScores(all, supportOneHot, supportPick, query);
            var values = scores.ToVector();
            var best = new int[queryRows];
            for (int q = 0; q < queryRows; q++)
            {
                for (int c = 1; c < classes; c++)
                    if (Ops.GreaterThan(values[q * classes + c], values[q * classes + best[q]])) best[q] = c;
            }

            scoreOneHot = Constant(queryRows, classes, (r, c) => best[r] == c ? 1 : 0);
        }

        return new Episode(all, Tensor<T>.FromVector(query.ToVector(), new[] { queryRows, width }), supportPick, queryPick,
            supportOneHot, scores, scoreOneHot, queryTarget, slots);
    }

    /// <summary>softmax(-|q - mean_c|^2) over the support class means: the stand-in for a pretrained relation network.</summary>
    private static Tensor<T> PrototypeScores(Tensor<T> all, Tensor<T> supportOneHot, Tensor<T> supportPick, Tensor<T> query)
    {
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        var support = engine.TensorMatMul(supportPick, all);
        var membership = engine.TensorTranspose(supportOneHot);
        var counts = engine.TensorMatMul(membership, Ones(membership.Shape[1], 1));
        var means = engine.TensorDivide(engine.TensorMatMul(membership, support), engine.TensorMatMul(counts, Ones(1, support.Shape[1])));
        var qq = engine.TensorMatMul(engine.TensorMultiply(query, query), Ones(query.Shape[1], 1));
        var mm = engine.TensorMatMul(engine.TensorMultiply(means, means), Ones(means.Shape[1], 1));
        var cross = engine.TensorMatMul(query, engine.TensorTranspose(means));
        var distances = engine.TensorAdd(
            engine.TensorAdd(engine.TensorMatMul(qq, Ones(1, means.Shape[0])), engine.TensorMatMul(Ones(query.Shape[0], 1), engine.TensorTranspose(mm))),
            engine.TensorMultiplyScalar(cross, Ops.FromDouble(-2)));
        var scores = engine.TensorSoftmax(engine.TensorNegate(distances), 1);
        return Tensor<T>.FromVector(scores.ToVector(), scores.Shape.ToArray());
    }

    /// <summary>One task's query loss and its gradient with respect to every meta-learned weight.</summary>
    private (T Loss, Vector<T> Gradient) EpisodeGradient(Episode episode, Vector<T> metaWeights)
    {
        var queryTarget = episode.QueryTarget ?? throw new InvalidOperationException("A training episode needs its query labels.");
        Tensor<T>[] leaves;
        using (TensorArenaSuspend()) leaves = Leaves(metaWeights, episode.Width, episode.Classes);
        var gradient = new Vector<T>(metaWeights.Length);
        T loss = AiDotNet.Training.TapeGradients<T>.Of(
            () =>
            {
                var adapted = InnerLoop(episode, leaves, createGraph: !_npbmlOptions.UseFirstOrder);
                var logits = Forward(episode.Query, adapted, leaves);
                return AiDotNetEngine.Current.Reshape(LossFunction.ComputeTapeLoss(logits, queryTarget), new[] { 1 });
            },
            leaves,
            gradients =>
            {
                int offset = 0;
                foreach (var leaf in leaves)
                {
                    if (gradients.TryGetValue(leaf, out var g))
                        g.ToVector().AsSpan().Slice(0, leaf.Length).CopyTo(gradient.AsWritableSpan().Slice(offset, leaf.Length));
                    offset += leaf.Length;
                }
            },
            persistent: true);
        return (loss, gradient);
    }

    /// <summary>
    /// The inner loop: the base tensors from their meta-learned initial values, then <c>AdaptationSteps</c> steps of
    /// PyTorch's SGD with Nesterov momentum and weight decay on the learned loss. Returns
    /// <c>{A, F_a, f_a, O, o}</c>.
    /// </summary>
    private Tensor<T>[] InnerLoop(Episode episode, Tensor<T>[] weights, bool createGraph)
    {
        var engine = AiDotNetEngine.Current;
        int classes = episode.Classes;
        var current = new[]
        {
            weights[0], weights[1], weights[2],
            engine.TensorMatMul(Ones(classes, 1), weights[6]),
            engine.TensorMatMul(weights[7], Ones(1, classes)),
        };
        T rate = Ops.FromDouble(_npbmlOptions.InnerLearningRate);
        T momentum = Ops.FromDouble(_npbmlOptions.InnerMomentum);
        T decay = Ops.FromDouble(_npbmlOptions.InnerWeightDecay);
        Tensor<T>[]? buffers = null;
        for (int step = 0; step < _npbmlOptions.AdaptationSteps; step++)
        {
            var parameters = current;
            var gradients = AiDotNet.Training.TapeGradients<T>.Nested(parameters, () => LearnedLoss(episode, parameters, weights), createGraph);
            var next = new Tensor<T>[parameters.Length];
            var nextBuffers = new Tensor<T>[parameters.Length];
            for (int i = 0; i < parameters.Length; i++)
            {
                var g = engine.TensorAdd(gradients[i], engine.TensorMultiplyScalar(parameters[i], decay));
                var buffer = buffers is null ? g : engine.TensorAdd(engine.TensorMultiplyScalar(buffers[i], momentum), g);
                var direction = engine.TensorAdd(g, engine.TensorMultiplyScalar(buffer, momentum));
                next[i] = engine.TensorSubtract(parameters[i], engine.TensorMultiplyScalar(direction, rate));
                nextBuffers[i] = buffer;
            }

            current = next;
            buffers = nextBuffers;
        }

        return current;
    }

    /// <summary>The meta-learned loss M = CE(support) + L_S + L_Q + R on a forward over support and query inputs.</summary>
    private Tensor<T> LearnedLoss(Episode episode, Tensor<T>[] parameters, Tensor<T>[] weights)
    {
        var engine = AiDotNetEngine.Current;
        int classes = episode.Classes;
        var outputs = Forward(episode.All, parameters, weights);
        var support = engine.TensorMatMul(episode.SupportPick, outputs);
        var supportLoss = RowCrossEntropy(support, episode.SupportOneHot);
        var loss = engine.TensorAdd(RowMean(supportLoss),
            RowMean(FilmMlp(Place(support, episode.SupportOneHot, supportLoss, classes), weights, 8)));

        if (episode.QueryRows > 0 && episode.Scores is { } scores && episode.ScoreOneHot is { } scoreOneHot)
        {
            // The transductive term on its own network, as the paper describes (the authors' code evaluates the
            // inductive network here).
            var query = engine.TensorMatMul(episode.QueryPick, outputs);
            var queryLoss = RowCrossEntropy(query, scoreOneHot);
            loss = engine.TensorAdd(loss, RowMean(FilmMlp(Place(query, scores, queryLoss, classes), weights, 20)));
        }

        loss = engine.TensorAdd(loss, FilmMlp(Statistics(parameters), weights, 32));
        return engine.Reshape(loss, new[] { 1 });
    }

    /// <summary>
    /// The regularization network's input: mean, standard deviation (both held constant, unbiased), L1 norm and L2
    /// norm of each base tensor, <c>[1, 4 * 5]</c>. The authors' code computes the L2 norm in the L1 slot; this is the
    /// paper's L1 norm.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Twenty summary statistics, each placed into one column of a single row.")]
    private static Tensor<T> Statistics(Tensor<T>[] parameters)
    {
        var engine = AiDotNetEngine.Current;
        int width = 4 * parameters.Length;
        Tensor<T>? row = null;
        for (int i = 0; i < parameters.Length; i++)
        {
            var p = parameters[i];
            int rows = p.Shape[0], columns = p.Shape[1];
            double mean, std;
            using (new NoGradScope<T>())
            {
                var values = p.ToVector();
                mean = Enumerable.Range(0, values.Length).Average(k => Ops.ToDouble(values[k]));
                double squares = Enumerable.Range(0, values.Length).Sum(k => Math.Pow(Ops.ToDouble(values[k]) - mean, 2));
                std = Math.Sqrt(squares / Math.Max(1, values.Length - 1));
            }

            var l1 = Total(Abs(p), rows, columns);
            // The square root's derivative is infinite at 0, and the output bias starts at exactly 0; a 1e-30 floor keeps
            // the gradient there 0, as PyTorch's norm gives, and changes no value that is not itself about 1e-15.
            var l2 = engine.TensorSqrt(engine.TensorAddScalar(Total(engine.TensorMultiply(p, p), rows, columns), Ops.FromDouble(1e-30)));
            var terms = new[]
            {
                engine.TensorMatMul(Constant(1, 1, (_, _) => mean), Unit(width, 4 * i)),
                engine.TensorMatMul(Constant(1, 1, (_, _) => std), Unit(width, 4 * i + 1)),
                engine.TensorMatMul(l1, Unit(width, 4 * i + 2)),
                engine.TensorMatMul(l2, Unit(width, 4 * i + 3)),
            };
            foreach (var term in terms) row = row is null ? term : engine.TensorAdd(row, term);
        }

        return row ?? new Tensor<T>(new[] { 1, width });
    }

    #endregion

    #region Network

    /// <summary>adapt, warp and the classifier on <paramref name="x"/>, <c>[rows, classes]</c>.</summary>
    private static Tensor<T> Forward(Tensor<T> x, Tensor<T>[] parameters, Tensor<T>[] weights)
    {
        var engine = AiDotNetEngine.Current;
        int width = x.Shape[1];
        var z = BatchNorm(engine.TensorMatMul(x, engine.TensorTranspose(parameters[0])));
        var h = engine.ReLU(Film(x, z, parameters[1], parameters[2], width));
        z = BatchNorm(engine.TensorMatMul(h, engine.TensorTranspose(weights[3])));
        h = Film(h, z, weights[4], weights[5], width);
        return Linear(h, parameters[3], parameters[4]);
    }

    /// <summary>(1 + gamma) z + beta with [gamma, beta] the batch mean of <c>x F^T + f</c>.</summary>
    private static Tensor<T> Film(Tensor<T> x, Tensor<T> z, Tensor<T> filmWeight, Tensor<T> filmBias, int width)
    {
        var engine = AiDotNetEngine.Current;
        int rows = z.Shape[0];
        var mean = RowMean(Linear(x, filmWeight, filmBias));
        var gamma = engine.TensorMatMul(Ones(rows, 1), engine.TensorMatMul(mean, Selector(2 * width, width, 0)));
        var beta = engine.TensorMatMul(Ones(rows, 1), engine.TensorMatMul(mean, Selector(2 * width, width, width)));
        return engine.TensorAdd(engine.TensorAdd(z, engine.TensorMultiply(gamma, z)), beta);
    }

    /// <summary>Batch normalization with batch statistics (biased variance) and no affine parameters.</summary>
    private static Tensor<T> BatchNorm(Tensor<T> z)
    {
        var engine = AiDotNetEngine.Current;
        int rows = z.Shape[0];
        var centered = engine.TensorSubtract(z, engine.TensorMatMul(Ones(rows, 1), RowMean(z)));
        var variance = RowMean(engine.TensorMultiply(centered, centered));
        var scale = engine.TensorSqrt(engine.TensorAddScalar(variance, Ops.FromDouble(BatchNormEpsilon)));
        return engine.TensorDivide(centered, engine.TensorMatMul(Ones(rows, 1), scale));
    }

    /// <summary>A three-block FiLM network starting at weight index <paramref name="first"/>.</summary>
    private static Tensor<T> FilmMlp(Tensor<T> x, Tensor<T>[] weights, int first)
    {
        var engine = AiDotNetEngine.Current;
        for (int block = 0; block < 3; block++)
        {
            int i = first + 4 * block;
            int outputs = weights[i].Shape[0];
            var z = Linear(x, weights[i], weights[i + 1]);
            z = Film(x, z, weights[i + 2], weights[i + 3], outputs);
            x = block < 2 ? engine.ReLU(z) : SmoothLeakyReLU(z);
        }

        return x;
    }

    /// <summary>0.25 z + 0.75 softplus(5 z) / 5, the authors' smooth leaky ReLU, with softplus in its stable form.</summary>
    private static Tensor<T> SmoothLeakyReLU(Tensor<T> z)
    {
        var engine = AiDotNetEngine.Current;
        var scaled = engine.TensorMultiplyScalar(z, Ops.FromDouble(5));
        var tail = engine.TensorLog(engine.TensorAddScalar(engine.TensorExp(engine.TensorNegate(Abs(scaled))), Ops.One));
        var softplus = engine.TensorAdd(engine.ReLU(scaled), tail);
        return engine.TensorAdd(engine.TensorMultiplyScalar(z, Ops.FromDouble(0.25)), engine.TensorMultiplyScalar(softplus, Ops.FromDouble(0.15)));
    }

    /// <summary>Per-row softmax cross-entropy against one-hot targets, <c>[rows, 1]</c>.</summary>
    private static Tensor<T> RowCrossEntropy(Tensor<T> logits, Tensor<T> oneHot)
    {
        var engine = AiDotNetEngine.Current;
        int rows = logits.Shape[0], classes = logits.Shape[1];
        Tensor<T> shift;
        using (new NoGradScope<T>())
        {
            var max = engine.ReduceMax(logits, new[] { 1 }, true);
            shift = Tensor<T>.FromVector(max.ToVector(), new[] { rows, 1 });
        }

        var shifted = engine.TensorSubtract(logits, engine.TensorMatMul(shift, Ones(1, classes)));
        var logSum = engine.TensorAdd(engine.TensorLog(engine.TensorMatMul(engine.TensorExp(shifted), Ones(classes, 1))), shift);
        var picked = engine.TensorMatMul(engine.TensorMultiply(logits, oneHot), Ones(classes, 1));
        return engine.TensorSubtract(logSum, picked);
    }

    /// <summary>[a, b, c] side by side, <c>[rows, 2 * classes + 1]</c>.</summary>
    private static Tensor<T> Place(Tensor<T> a, Tensor<T> b, Tensor<T> c, int classes)
    {
        var engine = AiDotNetEngine.Current;
        int width = 2 * classes + 1;
        return engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorMatMul(a, Constant(classes, width, (r, col) => r == col ? 1 : 0)),
                engine.TensorMatMul(b, Constant(classes, width, (r, col) => classes + r == col ? 1 : 0))),
            engine.TensorMatMul(c, Unit(width, 2 * classes)));
    }

    /// <summary>
    /// |x| as ReLU(x) + ReLU(-x): the same value, with gradient 0 at 0 as PyTorch's abs gives (the output bias starts at
    /// exactly 0).
    /// </summary>
    private static Tensor<T> Abs(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorAdd(engine.ReLU(x), engine.ReLU(engine.TensorNegate(x)));
    }

    private static Tensor<T> Linear(Tensor<T> x, Tensor<T> weight, Tensor<T> bias)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorAdd(engine.TensorMatMul(x, engine.TensorTranspose(weight)), engine.TensorMatMul(Ones(x.Shape[0], 1), bias));
    }

    private static Tensor<T> RowMean(Tensor<T> x)
        => AiDotNetEngine.Current.TensorMatMul(Constant(1, x.Shape[0], (_, _) => 1.0 / x.Shape[0]), x);

    private static Tensor<T> Total(Tensor<T> x, int rows, int columns)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMatMul(engine.TensorMatMul(Ones(1, rows), x), Ones(columns, 1));
    }

    private static Tensor<T> Ones(int rows, int columns) => Constant(rows, columns, (_, _) => 1);

    private static Tensor<T> Unit(int width, int column) => Constant(1, width, (_, c) => c == column ? 1 : 0);

    private static Tensor<T> Selector(int rows, int columns, int start) => Constant(rows, columns, (r, c) => r == start + c ? 1 : 0);

    [AiDotNet.Attributes.ScalarKernel("Builds small constant matrices (selectors, ones) from a generator.")]
    private static Tensor<T> Constant(int rows, int columns, Func<int, int, double> value)
    {
        var data = new T[rows * columns];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++)
                data[r * columns + c] = Ops.FromDouble(value(r, c));
        return new Tensor<T>(new[] { rows, columns }, new Vector<T>(data));
    }

    #endregion

    #region Weights

    private readonly struct Segment
    {
        public Segment(int rows, int columns, SegmentInit init, int fanIn)
        {
            Rows = rows;
            Columns = columns;
            Init = init;
            FanIn = fanIn;
        }

        public int Rows { get; }
        public int Columns { get; }
        public SegmentInit Init { get; }
        public int FanIn { get; }
    }

    private enum SegmentInit
    {
        Normal,
        Identity,
        Zero,
        DefaultBias,
    }

    /// <summary>
    /// The meta-learned tensors in order: A, F_a, f_a, W, F_w, f_w, the output row and its bias, then for each of the
    /// inductive, transductive and regularization networks three blocks of (weight, bias, FiLM weight, FiLM bias).
    /// Initialization follows the authors' code: N(0, 0.01) weights, an identity warp, a zero output bias and PyTorch's
    /// default U(-1/sqrt(fan in), 1/sqrt(fan in)) for the remaining biases.
    /// </summary>
    private static Segment[] Segments(int width, int classes, int hidden)
    {
        var segments = new List<Segment>
        {
            new Segment(width, width, SegmentInit.Normal, width),
            new Segment(2 * width, width, SegmentInit.Normal, width),
            new Segment(1, 2 * width, SegmentInit.DefaultBias, width),
            new Segment(width, width, SegmentInit.Identity, width),
            new Segment(2 * width, width, SegmentInit.Normal, width),
            new Segment(1, 2 * width, SegmentInit.DefaultBias, width),
            new Segment(1, width, SegmentInit.Normal, width),
            new Segment(1, 1, SegmentInit.Zero, width),
        };
        foreach (int fanIn in new[] { 2 * classes + 1, 2 * classes + 1, 4 * BaseTensorCount })
        {
            int input = fanIn;
            foreach (int output in new[] { hidden, hidden, 1 })
            {
                segments.Add(new Segment(output, input, SegmentInit.Normal, input));
                segments.Add(new Segment(1, output, SegmentInit.DefaultBias, input));
                segments.Add(new Segment(2 * output, input, SegmentInit.Normal, input));
                segments.Add(new Segment(1, 2 * output, SegmentInit.DefaultBias, input));
                input = output;
            }
        }

        return segments.ToArray();
    }

    [AiDotNet.Attributes.ScalarKernel("One-off random initialization of the meta-learned weights.")]
    private void Initialize(Vector<T> weights, int offset, Segment segment)
    {
        int count = segment.Rows * segment.Columns;
        double bound = 1.0 / Math.Sqrt(segment.FanIn);
        for (int k = 0; k < count; k++)
        {
            double value = segment.Init switch
            {
                SegmentInit.Normal => 0.01 * Gaussian(),
                SegmentInit.Identity => k / segment.Columns == k % segment.Columns ? 1.0 : 0.0,
                SegmentInit.DefaultBias => (2 * RandomGenerator.NextDouble() - 1) * bound,
                _ => 0.0,
            };
            weights[offset + k] = Ops.FromDouble(value);
        }
    }

    private double Gaussian()
    {
        double u1 = 1.0 - RandomGenerator.NextDouble(), u2 = RandomGenerator.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    /// <summary>The meta-learned weights as one tape leaf per tensor, in <see cref="Segments"/> order.</summary>
    private Tensor<T>[] Leaves(Vector<T> metaWeights, int width, int classes)
    {
        var segments = Segments(width, classes, _npbmlOptions.LossNetworkHiddenSize);
        var leaves = new Tensor<T>[segments.Length];
        int offset = 0;
        for (int i = 0; i < segments.Length; i++)
        {
            var leaf = new Tensor<T>(new[] { segments[i].Rows, segments[i].Columns });
            metaWeights.AsSpan().Slice(offset, leaf.Length).CopyTo(leaf.AsWritableSpan());
            leaves[i] = leaf;
            offset += leaf.Length;
        }

        if (offset != metaWeights.Length)
            throw new InvalidOperationException($"NPBML holds {metaWeights.Length} meta-weights but the layout needs {offset}.");
        return leaves;
    }

    /// <summary>
    /// The outer step: the configured MetaOptimizer, or the authors' Adam (betas 0.9 and 0.999, epsilon 1e-8) with the
    /// learning rate on a cosine from OuterLearningRate down to a tenth of it over NumMetaIterations.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Adam's per-weight moment update, as torch.optim.Adam takes it.")]
    private Vector<T> OuterStep(Vector<T> weights, Vector<T> gradient)
    {
        if (MetaOptimizer is not null) return ApplyOuterGradients(_npbmlOptions.OuterLearningRate, (weights, gradient))[0];

        const double beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
        if (_adamFirst.Length != weights.Length)
        {
            _adamFirst = new Vector<T>(weights.Length);
            _adamSecond = new Vector<T>(weights.Length);
            _adamSteps = 0;
        }

        int horizon = _npbmlOptions.NumMetaIterations;
        double peak = _npbmlOptions.OuterLearningRate, floor = peak / 10;
        double rate = floor + (peak - floor) * (1 + Math.Cos(Math.PI * Math.Min(_adamSteps, horizon) / horizon)) / 2;
        _adamSteps++;
        double firstCorrection = 1 - Math.Pow(beta1, _adamSteps), secondCorrection = Math.Sqrt(1 - Math.Pow(beta2, _adamSteps));
        var updated = new Vector<T>(weights.Length);
        for (int k = 0; k < weights.Length; k++)
        {
            double g = Ops.ToDouble(gradient[k]);
            double m = beta1 * Ops.ToDouble(_adamFirst[k]) + (1 - beta1) * g;
            double v = beta2 * Ops.ToDouble(_adamSecond[k]) + (1 - beta2) * g * g;
            _adamFirst[k] = Ops.FromDouble(m);
            _adamSecond[k] = Ops.FromDouble(v);
            updated[k] = Ops.FromDouble(Ops.ToDouble(weights[k]) - rate / firstCorrection * m / (Math.Sqrt(v) / secondCorrection + epsilon));
        }

        return updated;
    }

    /// <summary>The network's class logits, for the adapted model (which holds only the adapted and warp tensors).</summary>
    internal static Tensor<T> ForwardForModel(Tensor<T> x, Tensor<T>[] adapted, Tensor<T>[] weights) => Forward(x, adapted, weights);

    /// <summary>
    /// Episode-column logits as one column per class label up to the largest support label; a label with no support
    /// example gets a logit 100 below the row's smallest, so its probability is negligible.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Moves a few logit columns to their label positions.")]
    internal static Tensor<T> ToLabelColumns(Tensor<T> logits, int[] classSlots)
    {
        int rows = logits.Shape[0], classes = classSlots.Length;
        if (classSlots.Select((label, index) => label == index).All(same => same)) return logits;
        int columns = classSlots.Max() + 1;
        var spread = new Tensor<T>(new[] { rows, columns });
        for (int r = 0; r < rows; r++)
        {
            double floor = Enumerable.Range(0, classes).Min(c => Ops.ToDouble(logits[r, c])) - 100;
            for (int label = 0; label < columns; label++) spread[r, label] = Ops.FromDouble(floor);
            for (int c = 0; c < classes; c++) spread[r, classSlots[c]] = logits[r, c];
        }

        return spread;
    }

    private static IDisposable TensorArenaSuspend() => AiDotNet.Tensors.Helpers.TensorArena.Suspend();

    #endregion

    #region Testing

    /// <summary>The meta-learned weights, in the authors' parameter order (see <see cref="Segments"/>).</summary>
    internal Vector<T> GetMetaWeightsForTesting() => _metaWeights.Clone();

    /// <summary>Replaces the meta-learned weights.</summary>
    internal void SetMetaWeightsForTesting(Vector<T> weights) => _metaWeights = weights.Clone();

    /// <summary>Sizes the meta-learned weights for <paramref name="width"/>-wide embeddings and <paramref name="classes"/> classes.</summary>
    internal void SizeForTesting(int width, int classes) => EnsureHeadLayout(width, classes);

    /// <summary>The query loss, its meta-gradient and the adapted query logits, from fixed embeddings.</summary>
    internal (T Loss, Vector<T> Gradient, Vector<T> QueryLogits) EpisodeForTesting(
        Tensor<T> embeddings, int[] supportLabels, int[] queryLabels)
    {
        var episode = EpisodeFromEmbeddings(embeddings, supportLabels, queryLabels, queryLabels.Length, null);
        EnsureHeadLayout(episode.Width, episode.Classes);
        var (loss, gradient) = EpisodeGradient(episode, _metaWeights);
        Vector<T> logits;
        using (TensorArenaSuspend())
        {
            var leaves = Leaves(_metaWeights, episode.Width, episode.Classes);
            logits = Forward(episode.Query, InnerLoop(episode, leaves, createGraph: false), leaves).ToVector();
        }

        return (loss, gradient, logits);
    }

    /// <summary>One outer step on <paramref name="gradient"/>, updating the meta-learned weights.</summary>
    internal void OuterStepForTesting(Vector<T> gradient) => _metaWeights = OuterStep(_metaWeights, gradient);

    #endregion
}

/// <summary>An NPBML network adapted to one task: the frozen feature extractor, the adapted blocks and the warp block.</summary>
internal class NPBMLModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>
{
    private readonly IFullModel<T, TInput, TOutput> _featureExtractor;
    private readonly Tensor<T>[] _adapted;
    private readonly Tensor<T>[] _warp;
    private readonly int[] _classSlots;

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    internal NPBMLModel(IFullModel<T, TInput, TOutput> featureExtractor, Tensor<T>[] adapted, Tensor<T> warp,
        Tensor<T> warpFilmWeight, Tensor<T> warpFilmBias, int[] classSlots)
    {
        _featureExtractor = (featureExtractor ?? throw new ArgumentNullException(nameof(featureExtractor))).DeepCopy();
        _adapted = adapted;
        _warp = new[] { warp, warpFilmWeight, warpFilmBias };
        _classSlots = classSlots;
    }

    /// <summary>
    /// Class logits, one row per input and one column per class label up to the largest support label. The network
    /// normalizes with the statistics of this batch, as the authors' does.
    /// </summary>
    public TOutput Predict(TInput input)
    {
        using var noGrad = new NoGradScope<T>();
        var embeddings = ClassifierOutputs<T>.AsRows(_featureExtractor.Predict(input));
        var weights = new Tensor<T>[6];
        weights[3] = _warp[0];
        weights[4] = _warp[1];
        weights[5] = _warp[2];
        var logits = NPBMLAlgorithm<T, TInput, TOutput>.ForwardForModel(embeddings, _adapted, weights);
        return ClassifierOutputs<T>.ToOutput<TOutput>(NPBMLAlgorithm<T, TInput, TOutput>.ToLabelColumns(logits, _classSlots));
    }

    /// <inheritdoc/>
    public void Train(TInput inputs, TOutput targets) =>
        throw new NotSupportedException("Adapted meta-learning models do not support direct training. Use the meta-learning algorithm's MetaTrain method instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
