using System.Text.Json;
using AiDotNet.ActiveLearning.Interfaces;
using AiDotNet.Attributes;
using AiDotNet.ContinualLearning.Interfaces;
using AiDotNet.ContinualLearning.Memory;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.ContinualLearning.Strategies;

/// <summary>
/// Configuration options for Gradient Episodic Memory strategies.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> These options control how GEM prevents forgetting by
/// constraining gradients to not harm previous task performance.</para>
/// </remarks>
public class GEMOptions<T>
{
    /// <summary>
    /// Number of examples to store per task. Default: 256.
    /// </summary>
    /// <remarks>
    /// <para>More examples = better gradient estimates but higher memory cost.</para>
    /// <para><b>Industry Standard:</b> 256-1000 examples per task is common.</para>
    /// </remarks>
    public int? MemorySizePerTask { get; set; }

    /// <summary>
    /// Margin/epsilon for constraint violations. Default: 0.0.
    /// </summary>
    /// <remarks>
    /// <para>Positive values allow small constraint violations for faster convergence.</para>
    /// <para>Negative values require strict improvement on all tasks.</para>
    /// <para><b>Reference:</b> Lopez-Paz et al. used 0.5 in their experiments.</para>
    /// </remarks>
    public double? Margin { get; set; }

    /// <summary>
    /// Whether to use Averaged GEM (A-GEM) instead of full GEM. Default: false.
    /// </summary>
    /// <remarks>
    /// <para><b>A-GEM:</b> Projects gradient onto the average reference gradient from a
    /// random sample of memory, instead of checking all task constraints individually.</para>
    /// <para><b>Advantage:</b> O(1) complexity vs O(t) for t tasks.</para>
    /// <para><b>Disadvantage:</b> Weaker guarantees but much faster.</para>
    /// <para><b>Reference:</b> Chaudhry et al. "Efficient Lifelong Learning with A-GEM" (2019)</para>
    /// </remarks>
    public bool? UseAGEM { get; set; }

    /// <summary>
    /// Batch size for gradient computation from memory. Default: 64.
    /// </summary>
    /// <remarks>
    /// <para>Larger batches give more accurate gradient estimates but are slower.</para>
    /// </remarks>
    public int? GradientBatchSize { get; set; }

    /// <summary>
    /// Maximum number of iterations for the QP solver. Default: 100.
    /// </summary>
    /// <remarks>
    /// <para>The gradient projection is solved via quadratic programming.
    /// More iterations = more accurate solution but slower.</para>
    /// </remarks>
    public int? MaxQPIterations { get; set; }

    /// <summary>
    /// Tolerance for QP solver convergence. Default: 1e-6.
    /// </summary>
    public double? QPTolerance { get; set; }

    /// <summary>
    /// Whether to normalize gradients before checking constraints. Default: true.
    /// </summary>
    /// <remarks>
    /// <para>Normalization helps when task gradients have very different magnitudes.</para>
    /// </remarks>
    public bool? NormalizeGradients { get; set; }

    /// <summary>
    /// Memory sampling strategy for storing examples. Default: Reservoir.
    /// </summary>
    public MemorySamplingStrategy? MemorySamplingStrategy { get; set; }

    /// <summary>
    /// Replay sampling strategy for gradient computation. Default: TaskBalanced.
    /// </summary>
    public ReplaySamplingStrategy? ReplaySamplingStrategy { get; set; }

    /// <summary>
    /// Random seed for reproducibility. Default: null (use secure random).
    /// </summary>
    public int? RandomSeed { get; set; }
}

/// <summary>
/// Gradient Episodic Memory (GEM) strategy for continual learning with gradient constraints.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> GEM prevents forgetting by ensuring that parameter updates
/// for new tasks don't increase the loss on any previous task. It does this by:
/// 1. Storing representative examples from each task (episodic memory)
/// 2. Computing reference gradients for each previous task
/// 3. Projecting the current gradient to satisfy all task constraints
/// </para>
///
/// <para><b>How Gradient Projection Works:</b>
/// If the current gradient g would increase loss on task k (i.e., g · g_k &lt; 0), we project
/// g to the closest gradient g' such that g' · g_k ≥ 0 for all previous tasks.
/// This is a Quadratic Programming (QP) problem.</para>
///
/// <para><b>GEM vs A-GEM:</b>
/// <list type="bullet">
/// <item><description><b>GEM:</b> Checks all task constraints individually. Strong guarantees but O(t) complexity.</description></item>
/// <item><description><b>A-GEM:</b> Uses average reference gradient. O(1) but weaker guarantees.</description></item>
/// </list>
/// </para>
///
/// <para><b>Advantages:</b>
/// <list type="bullet">
/// <item><description>Strong theoretical guarantees (never increases loss on previous tasks)</description></item>
/// <item><description>Works with limited memory</description></item>
/// <item><description>Applicable to any gradient-based optimizer</description></item>
/// </list>
/// </para>
///
/// <para><b>Disadvantages:</b>
/// <list type="bullet">
/// <item><description>Requires solving QP for gradient projection</description></item>
/// <item><description>Needs access to gradients (not just loss values)</description></item>
/// <item><description>Memory scales linearly with number of tasks</description></item>
/// </list>
/// </para>
///
/// <para><b>References:</b>
/// <list type="bullet">
/// <item><description>Lopez-Paz &amp; Ranzato "Gradient Episodic Memory for Continual Learning" (NeurIPS 2017)</description></item>
/// <item><description>Chaudhry et al. "Efficient Lifelong Learning with A-GEM" (ICLR 2019)</description></item>
/// </list>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Gradient Episodic Memory for Continual Learning", "https://arxiv.org/abs/1706.08840", Year = 2017, Authors = "David Lopez-Paz, Marc'Aurelio Ranzato")]
[ComponentType(ComponentType.ContinualLearner)]
[PipelineStage(PipelineStage.Training)]
public class GradientEpisodicMemory<T, TInput, TOutput>
    : ContinualLearningStrategyBase<T, TInput, TOutput>,
      IGradientConstraintStrategy<T, TInput, TOutput>
{
    // Configuration
    private readonly int _memorySizePerTask;
    private readonly T _margin;
    private readonly bool _useAGEM;
    private readonly int _gradientBatchSize;
    private readonly int _maxQPIterations;
    private readonly double _qpTolerance;
    private readonly bool _normalizeGradients;

    // Task gradients for constraint checking
    private readonly List<Vector<T>> _taskGradients;

    // Memory buffer for storing examples
    private readonly ExperienceReplayBuffer<T, TInput, TOutput> _memoryBuffer;

    // Sampling of the A-GEM reference batch
    private readonly Random _random;

    // Metrics tracking
    private int _totalProjections;
    private int _violationCount;
    private double _averageProjectionMagnitude;

    /// <summary>
    /// Initializes a new Gradient Episodic Memory strategy.
    /// </summary>
    /// <param name="lossFunction">The loss function to use.</param>
    /// <param name="options">Configuration options. If null, uses defaults.</param>
    public GradientEpisodicMemory(
        ILossFunction<T> lossFunction,
        GEMOptions<T>? options = null)
        : base(lossFunction)
    {
        options ??= new GEMOptions<T>();

        _memorySizePerTask = options.MemorySizePerTask ?? 256;
        _margin = NumOps.FromDouble(options.Margin ?? 0.0);
        _useAGEM = options.UseAGEM ?? false;
        _gradientBatchSize = options.GradientBatchSize ?? 64;
        if (_gradientBatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), _gradientBatchSize,
                "GEMOptions.GradientBatchSize must be positive: it is the number of memory examples each reference gradient averages.");
        if (_memorySizePerTask <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), _memorySizePerTask,
                "GEMOptions.MemorySizePerTask must be positive.");
        _maxQPIterations = options.MaxQPIterations ?? 100;
        _qpTolerance = options.QPTolerance ?? 1e-6;
        _normalizeGradients = options.NormalizeGradients ?? true;

        var memorySamplingStrategy = options.MemorySamplingStrategy ?? Interfaces.MemorySamplingStrategy.Reservoir;
        var replaySamplingStrategy = options.ReplaySamplingStrategy ?? ReplaySamplingStrategy.TaskBalanced;

        _taskGradients = new List<Vector<T>>();
        _random = options.RandomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(options.RandomSeed.Value)
            : RandomHelper.CreateSecureRandom();
        _memoryBuffer = new ExperienceReplayBuffer<T, TInput, TOutput>(
            _memorySizePerTask * 100, // Total memory capacity for all tasks
            memorySamplingStrategy,
            replaySamplingStrategy,
            options.RandomSeed);

        _totalProjections = 0;
        _violationCount = 0;
        _averageProjectionMagnitude = 0.0;
    }

    /// <inheritdoc/>
    public override string Name => _useAGEM ? "A-GEM" : "GEM";

    /// <inheritdoc/>
    public override bool RequiresMemoryBuffer => true;

    /// <inheritdoc/>
    public override bool ModifiesArchitecture => false;

    /// <inheritdoc/>
    public override long MemoryUsageBytes
    {
        get
        {
            long gradientMemory = _taskGradients.Sum(g => EstimateVectorMemory(g));
            long bufferMemory = _memoryBuffer.EstimatedMemoryBytes;
            return gradientMemory + bufferMemory + 1024; // +1KB overhead
        }
    }

    #region IGradientConstraintStrategy Implementation

    /// <inheritdoc/>
    public int StoredExampleCount => _memoryBuffer.Count;

    /// <inheritdoc/>
    public int MaxExamples => _memoryBuffer.MaxSize;

    /// <inheritdoc/>
    public int StoredGradientCount => _taskGradients.Count;

    /// <inheritdoc/>
    public void StoreTaskExamples(IDataset<T, TInput, TOutput> taskData)
    {
        _memoryBuffer.AddTaskExamples(taskData, TaskCount, _memorySizePerTask);
    }

    /// <inheritdoc/>
    public IReadOnlyList<(TInput Input, TOutput Output, int TaskId)> SampleExamples(int batchSize)
    {
        var samples = _memoryBuffer.SampleBatch(batchSize);
        return samples.Select(dp => (dp.Input, dp.Output, dp.TaskId)).ToList();
    }

    /// <inheritdoc/>
    public void ClearMemory()
    {
        _memoryBuffer.Clear();
        _taskGradients.Clear();
    }

    /// <inheritdoc/>
    public void StoreTaskGradient(Vector<T> taskGradient)
    {
        if (taskGradient == null)
            throw new ArgumentNullException(nameof(taskGradient));

        var gradientToStore = _normalizeGradients ? VectorHelper.Normalize(taskGradient) : CloneVector(taskGradient);

        // Replace the most recent placeholder or add new
        if (_taskGradients.Count > TaskCount)
        {
            _taskGradients[TaskCount] = gradientToStore;
        }
        else
        {
            _taskGradients.Add(gradientToStore);
        }

        RecordMetric($"Task{TaskCount}_GradientNorm", NumOps.ToDouble(VectorHelper.L2Norm(gradientToStore)));
    }

    /// <inheritdoc/>
    public Vector<T> ProjectGradient(Vector<T> gradient)
    {
        if (_taskGradients.Count == 0)
            return gradient;

        return ProjectOnto(gradient, StoredReferenceGradients());
    }

    /// <inheritdoc/>
    public bool ViolatesConstraint(Vector<T> gradient)
    {
        if (_taskGradients.Count == 0) return false;
        return Violates(gradient, StoredReferenceGradients());
    }

    private bool Violates(Vector<T> gradient, IReadOnlyList<Vector<T>> references)
    {
        if (references.Count == 0) return false;
        var rows = references.Select(taskGradient =>
            Engine.Reshape(Tensor<T>.FromVector(taskGradient), new[] { 1, taskGradient.Length })).ToArray();
        var memories = Engine.TensorConcatenate(rows, 0);
        var products = Engine.TensorMatMul(memories,
            Engine.Reshape(Tensor<T>.FromVector(gradient), new[] { gradient.Length, 1 }));
        return NumOps.ToDouble(Engine.TensorMinValue(products)) < NumOps.ToDouble(_margin);
    }

    #endregion

    #region IContinualLearningStrategy Implementation

    /// <inheritdoc/>
    public override void PrepareForTask(IFullModel<T, TInput, TOutput> model, IDataset<T, TInput, TOutput> taskData)
    {
        // Fill the episodic memory of the task about to be learned (once; callers may also have used
        // StoreTaskExamples). The reference gradients of earlier tasks are computed from these examples at
        // the current parameters on every AdjustGradients call.
        if (taskData != null && taskData.Count > 0 && _memoryBuffer.GetTaskExamples(TaskCount).Count == 0)
        {
            _memoryBuffer.AddTaskExamples(taskData, TaskCount, _memorySizePerTask);
        }

        RecordMetric($"Task{TaskCount}_TrainingSamples", taskData?.Count ?? 0);
    }

    /// <inheritdoc/>
    public override T ComputeRegularizationLoss(IFullModel<T, TInput, TOutput> model)
    {
        // GEM doesn't use regularization loss - it modifies gradients directly
        return NumOps.Zero;
    }

    /// <inheritdoc/>
    public override Vector<T> AdjustGradients(IFullModel<T, TInput, TOutput> model, Vector<T> gradients)
        => AdjustGradients(model, gradients, out _);

    /// <summary>
    /// <see cref="AdjustGradients(IFullModel{T, TInput, TOutput}, Vector{T})"/>, also reporting whether the
    /// gradient violated a constraint. The violation is judged against the same reference gradients the projection
    /// uses (one evaluation, one A-GEM sample), so a trainer's violation count matches the projections applied.
    /// </summary>
    internal Vector<T> AdjustGradients(IFullModel<T, TInput, TOutput> model, Vector<T> gradients, out bool violated)
    {
        violated = false;
        if (_taskGradients.Count == 0)
            return gradients;

        // Constraint directions are the memory gradients at the CURRENT parameters (GEM: one per earlier
        // task; A-GEM: one over a random memory batch), not vectors frozen when each task ended.
        var references = CurrentReferenceGradients(model);
        var normalizedGradient = _normalizeGradients ? VectorHelper.Normalize(gradients) : gradients;
        bool violates = Violates(normalizedGradient, references);
        violated = violates;

        if (!violates)
        {
            return gradients; // No violation, use original gradients
        }

        _violationCount++;
        var projected = ProjectOnto(normalizedGradient, references);
        _totalProjections++;

        // Scale back to original magnitude if we normalized
        if (_normalizeGradients)
        {
            T originalMagnitude = VectorHelper.L2Norm(gradients);
            T projectedMagnitude = VectorHelper.L2Norm(projected);

            if (NumOps.ToDouble(projectedMagnitude) > 1e-10)
            {
                T scale = NumOps.Divide(originalMagnitude, projectedMagnitude);
                projected = ScaleVector(projected, scale);
            }
        }

        // Track projection magnitude
        T projMag = VectorHelper.L2Norm(SubtractVectors(projected, gradients));
        _averageProjectionMagnitude = (_averageProjectionMagnitude * (_totalProjections - 1) +
                                        NumOps.ToDouble(projMag)) / _totalProjections;

        return projected;
    }

    /// <inheritdoc/>
    public override void FinalizeTask(IFullModel<T, TInput, TOutput> model)
    {
        // Store a placeholder gradient if not already provided
        // In practice, the trainer should call StoreTaskGradient with actual gradients
        if (_taskGradients.Count <= TaskCount)
        {
            var zeroGradient = Engine.Fill((int)InterfaceGuard.Parameterizable(model).ParameterCount, NumOps.Zero);
            _taskGradients.Add(zeroGradient);
        }

        TaskCount++;
        RecordMetric($"Task{TaskCount - 1}_MemoryExamples", _memoryBuffer.GetTaskExamples(TaskCount - 1).Count);
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _taskGradients.Clear();
        _memoryBuffer.Clear();
        _totalProjections = 0;
        _violationCount = 0;
        _averageProjectionMagnitude = 0.0;
    }

    #endregion

    #region Gradient Projection Methods

    /// <summary>
    /// Projects gradient using full GEM (all task constraints).
    /// </summary>
    /// <remarks>
    /// <para>Solves: min ||g' - g||^2 s.t. g' · g_k ≥ margin ∀k</para>
    /// <para>Uses the dual formulation with iterative projected gradient descent.</para>
    /// </remarks>
    private Vector<T> ProjectOnto(Vector<T> gradient, IReadOnlyList<Vector<T>> references)
        => _useAGEM
            ? (references.Count == 0 ? gradient : ProjectGradientAGEM(gradient, references[0]))
            : ProjectGradientGEM(gradient, references);

    private Vector<T> ProjectGradientGEM(Vector<T> gradient, IReadOnlyList<Vector<T>> references)
    {
        if (references.Count == 0)
            return gradient;

        foreach (var taskGradient in references)
        {
            if (taskGradient.Length != gradient.Length)
                throw new ArgumentException("Vectors must have the same length");
        }

        // The projection runs in double whatever T is. In Half the Gram entries g_i · g_j of
        // unnormalized gradients overflow past 65504 (a gradient norm above 256 is enough), and the QP
        // tolerance is far below Half's resolution, so the multipliers would be lost.
        var g = gradient.AsTensor().Cast<double>();
        var taskRows = Engine.TensorStack(references.Select(t => t.AsTensor().Cast<double>()).ToArray(), 0);
        double margin = NumOps.ToDouble(_margin);
        var dots = Engine.TensorMatMul(taskRows, g.Reshape(g.Length, 1)).Reshape(references.Count);
        var violations = Engine.TensorNonzero(Engine.TensorLessThan(dots, margin)).ToArray();

        if (violations.Length == 0)
            return gradient;

        // The dual QP covers EVERY stored constraint, not only the ones the unprojected gradient violates
        // (Lopez-Paz & Ranzato 2017, Eq. 10-11): projecting onto the violated subset can push the result
        // across a constraint that was satisfied before. Constraints that do not bind get lambda_k = 0.
        // G[i,j] = g_i · g_j, a[i] = margin - g · g_i.
        int numConstraints = references.Count;
        var G = Engine.TensorMatMul(taskRows, Engine.TensorTranspose(taskRows));
        var a = Engine.ScalarMinusTensor(margin, dots);

        // Solve the dual QP exactly
        var lambda = SolveQPDual(G, a);

        // Compute projected gradient: g' = g + sum(lambda_k * g_k) over the multipliers above 1e-10
        var activeLambda = Engine.TensorWhere(
            Engine.TensorGreaterThan(lambda, 1e-10),
            lambda,
            new Tensor<double>(new[] { numConstraints }));
        var correction = Engine.TensorMatMul(
            Engine.TensorTranspose(taskRows), activeLambda.Reshape(numConstraints, 1));

        return Engine.TensorAdd(g, correction.Reshape(g.Length)).Cast<T>().AsVector();
    }

    /// <summary>
    /// Projects gradient using A-GEM (one reference gradient).
    /// </summary>
    /// <remarks>
    /// <para>A-GEM simplifies GEM by using a single reference gradient, computed on a random batch of the
    /// episodic memory, instead of one constraint per task.</para>
    /// <para>Projection: g' = g - (g · g_ref / ||g_ref||^2) * g_ref when g · g_ref &lt; 0</para>
    /// </remarks>
    private Vector<T> ProjectGradientAGEM(Vector<T> gradient, Vector<T> refGradient)
    {
        T dotProduct = ComputeDotProduct(gradient, refGradient);
        T refNormSq = ComputeDotProduct(refGradient, refGradient);

        // If no violation, return original gradient
        if (NumOps.ToDouble(dotProduct) >= NumOps.ToDouble(_margin))
            return gradient;

        // Project: g' = g - (g · g_ref / ||g_ref||^2) * g_ref
        if (NumOps.ToDouble(refNormSq) < 1e-10)
            return gradient;

        T factor = NumOps.Divide(dotProduct, refNormSq);
        return Engine.Subtract(gradient, Engine.Multiply(refGradient, factor));
    }

    /// <summary>
    /// Reference gradients from the stored task-gradient vectors only (used when no model is available,
    /// i.e. by <see cref="ProjectGradient"/> and <see cref="ViolatesConstraint"/>).
    /// </summary>
    private IReadOnlyList<Vector<T>> StoredReferenceGradients()
    {
        if (!_useAGEM)
            return _taskGradients;
        var average = AverageOf(_taskGradients);
        return average is null ? Array.Empty<Vector<T>>() : new[] { average };
    }

    /// <summary>
    /// Reference gradients at the model's current parameters. GEM: for every earlier task k, the mean loss
    /// gradient over task k's episodic memory. A-GEM: one mean gradient over a random batch of
    /// <c>GradientBatchSize</c> examples drawn from the memories of all earlier tasks. Tasks with no stored
    /// examples (or a model that cannot compute gradients) fall back to the stored task-gradient vector.
    /// </summary>
    private IReadOnlyList<Vector<T>> CurrentReferenceGradients(IFullModel<T, TInput, TOutput> model)
    {
        var gradientModel = model as IGradientComputable<T, TInput, TOutput>;

        if (_useAGEM)
        {
            if (gradientModel != null)
            {
                var pool = _memoryBuffer.GetAll().Where(dp => dp.TaskId < TaskCount).ToList();
                if (pool.Count > 0)
                {
                    var batch = pool.Count <= _gradientBatchSize
                        ? pool
                        : pool.OrderBy(_ => _random.Next()).Take(_gradientBatchSize).ToList();
                    return new[] { MemoryGradient(gradientModel, batch) };
                }
            }

            return StoredReferenceGradients();
        }

        var references = new List<Vector<T>>(_taskGradients.Count);
        for (int k = 0; k < _taskGradients.Count; k++)
        {
            var examples = gradientModel != null && k < TaskCount
                ? _memoryBuffer.GetTaskExamples(k)
                : Array.Empty<DataPoint<T, TInput, TOutput>>();
            if (gradientModel != null && examples.Count > 0)
            {
                var batch = examples.Count <= _gradientBatchSize
                    ? examples.ToList()
                    : _memoryBuffer.SampleFromTask(k, _gradientBatchSize);
                references.Add(MemoryGradient(gradientModel, batch));
            }
            else
            {
                references.Add(_taskGradients[k]);
            }
        }

        return references;
    }

    /// <summary>
    /// Mean loss gradient over <paramref name="examples"/> at the model's current parameters
    /// (normalized when <c>NormalizeGradients</c> is set, like the stored vectors).
    /// </summary>
    private Vector<T> MemoryGradient(IGradientComputable<T, TInput, TOutput> gradientModel, IReadOnlyList<DataPoint<T, TInput, TOutput>> examples)
    {
        Vector<T>? sum = null;
        foreach (var example in examples)
        {
            var g = gradientModel.ComputeGradients(example.Input, example.Output, LossFunction);
            sum = sum is null ? CloneVector(g) : Engine.Add(sum, g);
        }

        if (sum is null)
            throw new InvalidOperationException("A memory gradient needs at least one example.");

        var mean = Engine.Multiply(sum, NumOps.FromDouble(1.0 / examples.Count));
        return _normalizeGradients ? VectorHelper.Normalize(mean) : mean;
    }

    /// <summary>
    /// Element-wise mean of the stored task-gradient vectors (A-GEM fallback when there is no memory).
    /// </summary>
    private Vector<T>? AverageOf(IReadOnlyList<Vector<T>> vectors)
    {
        if (vectors.Count == 0)
            return null;

        int length = vectors[0].Length;
        var avgGradient = Engine.Fill(length, NumOps.Zero);
        var sum = avgGradient.AsTensor();

        foreach (var taskGrad in vectors)
        {
            Engine.TensorAdd(sum, Head(taskGrad, length)).AsSpan().CopyTo(sum.AsWritableSpan());
        }

        T invCount = NumOps.FromDouble(1.0 / vectors.Count);
        return Engine.Multiply(avgGradient, invCount);
    }

    /// <summary>
    /// Solves the dual QP exactly with an active-set quadratic-programming solver.
    /// </summary>
    /// <remarks>
    /// <para>Dual problem: max -0.5 * λᵀGλ + aᵀλ s.t. λ ≥ 0</para>
    /// <para>
    /// Negating turns this into the minimization form the solver expects:
    /// <c>minimize ½·λᵀGλ − aᵀλ subject to λ ≥ 0</c>, a bound-constrained convex quadratic program.
    /// </para>
    /// <para>
    /// Lopez-Paz and Ranzato (2017) solve this dual <b>exactly</b> with a quadratic-programming
    /// routine, and the exactness matters: the projected gradient it replaces is the step that
    /// decides how much of the proposed update survives, so an approximate multiplier lets some
    /// interference with previous tasks through — which is the specific thing GEM exists to prevent.
    /// The previous implementation ran projected gradient ascent with a hardcoded step size of 0.1,
    /// stopping on a gradient-norm tolerance that says nothing about how close the multipliers are
    /// to the constrained optimum.
    /// </para>
    /// </remarks>
    private Tensor<double> SolveQPDual(Tensor<double> G, Tensor<double> a)
    {
        int n = a.Length;

        var quadratic = G.ToMatrix();
        var linear = Engine.TensorNegate(a).AsVector();

        var program = new AiDotNet.Solvers.QuadraticProgramming.QuadraticProgram<double>(
            quadratic,
            linear,
            lowerBounds: new Vector<double>(n));      // all zeros: lambda >= 0

        // Solve the KKT systems without the solver's diagonal regularization first: the Gram matrix of distinct
        // task gradients is positive definite, and a 1e-10 tilt of it shifts the multipliers (and so the projected
        // gradient) by about 1e-10 times its condition number. Only a singular Gram matrix (linearly dependent
        // task gradients) needs the regularized solve.
        AiDotNet.Solvers.QuadraticProgramming.QuadraticProgramSolution<double> solution;
        try
        {
            solution = QpSolver(singularityRegularization: 0.0).Solve(program);
        }
        catch (InvalidOperationException)
        {
            solution = QpSolver(new ActiveSetQuadraticProgramSolverOptions().SingularityRegularization).Solve(program);
        }

        // lambda = 0 means "apply the proposed gradient unchanged", which is the correct fallback
        // when no constraint binds and the only safe one if the solve could not complete.
        if (solution.Solution is null ||
            solution.Status != AiDotNet.Solvers.LinearProgramming.LinearProgramStatus.Optimal)
        {
            return new Tensor<double>(new[] { n });
        }

        // Clamp away any residue on the wrong side of the bound; a negative multiplier would
        // flip the sign of that memory's contribution to the projected gradient.
        return Engine.TensorMax(solution.Solution.AsTensor(), 0.0);
    }

    private AiDotNet.Solvers.QuadraticProgramming.ActiveSetQuadraticProgramSolver<double> QpSolver(double singularityRegularization)
        => new(new ActiveSetQuadraticProgramSolverOptions
        {
            MaxIterations = _maxQPIterations,
            Tolerance = _qpTolerance,
            SingularityRegularization = singularityRegularization,
        });

    #endregion

    #region Helper Methods

    private Vector<T> ScaleVector(Vector<T> vector, T scale)
    {
        return Engine.Multiply(vector, scale);
    }

    private Vector<T> SubtractVectors(Vector<T> a, Vector<T> b)
    {
        return Engine.Subtract(a, b);
    }

    #endregion

    #region State Serialization

    /// <inheritdoc/>
    protected override Dictionary<string, object> GetStateForSerialization()
    {
        var state = base.GetStateForSerialization();

        state["MemorySizePerTask"] = _memorySizePerTask;
        state["Margin"] = NumOps.ToDouble(_margin);
        state["UseAGEM"] = _useAGEM;
        state["NormalizeGradients"] = _normalizeGradients;
        state["TotalProjections"] = _totalProjections;
        state["ViolationCount"] = _violationCount;
        state["AverageProjectionMagnitude"] = _averageProjectionMagnitude;

        // Save task gradients
        // Written as double arrays, master's format: LoadStateFromSerialization reads them with GetDouble,
        // and an arbitrary T (Half, or a polyfilled numeric type) need not serialize as a JSON number.
        state["TaskGradients"] = _taskGradients.Select(g => g.AsTensor().Cast<double>().ToArray()).ToList();

        // The episodic memory: the reference gradients are recomputed from it at the current parameters, so a
        // restored strategy without it would fall back to the frozen task-gradient vectors. Examples whose input and
        // output are tensors or vectors are written as shape + values.
        var memory = new List<Dictionary<string, object>>();
        foreach (var example in _memoryBuffer.GetAll())
        {
            if (TryFlatten(example.Input, out var inputShape, out var inputValues)
                && TryFlatten(example.Output, out var outputShape, out var outputValues))
            {
                memory.Add(new Dictionary<string, object>
                {
                    ["TaskId"] = example.TaskId,
                    ["InputShape"] = inputShape,
                    ["Input"] = inputValues,
                    ["OutputShape"] = outputShape,
                    ["Output"] = outputValues,
                });
            }
        }

        state["Memory"] = memory;

        return state;
    }

    /// <inheritdoc/>
    protected override void LoadStateFromSerialization(Dictionary<string, JsonElement> state)
    {
        base.LoadStateFromSerialization(state);

        if (state.TryGetValue("TotalProjections", out var projElement))
        {
            _totalProjections = projElement.GetInt32();
        }

        if (state.TryGetValue("ViolationCount", out var violElement))
        {
            _violationCount = violElement.GetInt32();
        }

        if (state.TryGetValue("AverageProjectionMagnitude", out var avgProjElement))
        {
            _averageProjectionMagnitude = avgProjElement.GetDouble();
        }

        if (state.TryGetValue("TaskGradients", out var gradientsElement))
        {
            _taskGradients.Clear();
            foreach (var gradElement in gradientsElement.EnumerateArray())
            {
                var arr = gradElement.EnumerateArray().Select(e => e.GetDouble()).ToArray();
                var grad = new Vector<T>(arr.Length);
                for (int i = 0; i < arr.Length; i++)
                {
                    grad[i] = NumOps.FromDouble(arr[i]);
                }
                _taskGradients.Add(grad);
            }
        }

        if (state.TryGetValue("Memory", out var memoryElement) && memoryElement.ValueKind == JsonValueKind.Array)
        {
            _memoryBuffer.Clear();
            foreach (var entry in memoryElement.EnumerateArray())
            {
                int taskId = entry.GetProperty("TaskId").GetInt32();
                if (Rebuild(typeof(TInput), entry.GetProperty("InputShape"), entry.GetProperty("Input")) is TInput input
                    && Rebuild(typeof(TOutput), entry.GetProperty("OutputShape"), entry.GetProperty("Output")) is TOutput output)
                {
                    _memoryBuffer.Restore(new DataPoint<T, TInput, TOutput>(input, output, taskId));
                }
            }
        }
    }

    private static bool TryFlatten(object? value, out int[] shape, out double[] values)
    {
        switch (value)
        {
            case Tensor<T> tensor:
                shape = tensor.Shape.ToArray();
                values = tensor.Contiguous().Cast<double>().ToArray();
                return true;
            case Vector<T> vector:
                shape = new[] { vector.Length };
                values = vector.AsTensor().Cast<double>().ToArray();
                return true;
            default:
                shape = Array.Empty<int>();
                values = Array.Empty<double>();
                return false;
        }
    }

    private static object? Rebuild(Type target, JsonElement shapeElement, JsonElement valuesElement)
    {
        int[] shape = shapeElement.EnumerateArray().Select(e => e.GetInt32()).ToArray();
        double[] values = valuesElement.EnumerateArray().Select(e => e.GetDouble()).ToArray();
        var tensor = new Tensor<double>(shape, new Vector<double>(values)).Cast<T>();
        if (target == typeof(Tensor<T>)) return tensor;
        if (target == typeof(Vector<T>)) return tensor.AsVector();
        return null;
    }

    #endregion

    /// <inheritdoc/>
    public override IReadOnlyDictionary<string, object> GetMetrics()
    {
        var baseMetrics = base.GetMetrics();
        var metrics = new Dictionary<string, object>(baseMetrics.Count + 8);
        foreach (var kvp in baseMetrics)
        {
            metrics[kvp.Key] = kvp.Value;
        }
        metrics["StoredExamples"] = StoredExampleCount;
        metrics["StoredGradients"] = StoredGradientCount;
        metrics["TotalProjections"] = _totalProjections;
        metrics["ViolationCount"] = _violationCount;
        metrics["ViolationRate"] = _totalProjections > 0 ? (double)_violationCount / _totalProjections : 0;
        metrics["AverageProjectionMagnitude"] = _averageProjectionMagnitude;
        metrics["UseAGEM"] = _useAGEM;
        metrics["MemorySizePerTask"] = _memorySizePerTask;

        // Add buffer statistics
        var bufferStats = _memoryBuffer.GetStatistics();
        metrics["BufferFillRatio"] = bufferStats.FillRatio;
        metrics["BufferTaskCount"] = bufferStats.TaskCount;

        return metrics;
    }

    /// <summary>
    /// Gets the episodic memory buffer.
    /// </summary>
    public ExperienceReplayBuffer<T, TInput, TOutput> MemoryBuffer => _memoryBuffer;
}
