
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Abstract base class for knowledge distillation strategies.
/// Provides common functionality for computing losses and gradients in student-teacher training.
/// </summary>
/// <typeparam name="T">The numeric type for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A distillation strategy defines how to measure the difference
/// between student and teacher predictions. This base class provides common functionality that
/// all strategies need, like temperature and alpha parameters.</para>
///
/// <para><b>Design Philosophy:</b>
/// Different distillation strategies focus on different aspects:
/// - **Response-based**: Match final outputs (logits/probabilities)
/// - **Feature-based**: Match intermediate layer representations
/// - **Relation-based**: Match relationships between samples
/// - **Attention-based**: Match attention patterns (for transformers)</para>
///
/// <para>This base class ensures all strategies handle temperature and alpha consistently,
/// while allowing flexibility in how loss is computed.</para>
///
/// <para><b>Batch Processing:</b> All strategies now operate on batches (Matrix&lt;T&gt;) for efficiency.
/// Each row in the matrices represents one sample in the batch.</para>
///
/// <para><b>Template Method Pattern:</b> The base class defines the structure (properties, validation),
/// and subclasses implement the specifics (loss computation logic).</para>
/// </remarks>
public abstract class DistillationStrategyBase<T> : ITensorDistillationStrategy<T>
{
    /// <summary>
    /// When set, the training step adds this batch's loss components (indexed by <see cref="DistillationComponentSlots"/>)
    /// into it. Set only around a training step's loss, so evaluation passes never count toward the training metrics.
    /// Strategies whose loss has no soft-KL / hard-CE decomposition ignore it.
    /// </summary>
    internal Tensor<T>? ComponentAccumulator { get; set; }

    /// <summary>
    /// Numeric operations for the specified type T.
    /// </summary>
    protected readonly INumericOperations<T> NumOps;

    /// <summary>
    /// Hardware-accelerated engine for vector/tensor operations.
    /// </summary>
    protected static IEngine Engine => AiDotNetEngine.Current;

    private double _temperature;
    private double _alpha;

    /// <summary>
    /// Gets or sets the temperature parameter for softening probability distributions.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Higher temperature makes predictions "softer", revealing
    /// more about the model's uncertainty and class relationships.</para>
    ///
    /// <para>Temperature effects:
    /// - T = 1: Standard predictions (sharp)
    /// - T = 2-5: Softer predictions (recommended for distillation)
    /// - T > 10: Very soft (may be too smooth)</para>
    ///
    /// <para><b>Validation:</b> Must be positive (&gt; 0). Setting invalid values throws ArgumentException.</para>
    /// </remarks>
    public double Temperature
    {
        get => _temperature;
        set
        {
            if (value <= 0)
                throw new ArgumentException("Temperature must be positive (> 0)", nameof(value));
            _temperature = value;
        }
    }

    /// <summary>
    /// Gets or sets the balance parameter between hard loss and soft loss.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Alpha controls the trade-off between learning from true labels
    /// (hard loss) and learning from the teacher (soft loss).</para>
    ///
    /// <para>Alpha values:
    /// - α = 0: Only learn from teacher (pure distillation)
    /// - α = 0.3-0.5: Balanced (recommended)
    /// - α = 1: Only learn from labels (no distillation)</para>
    ///
    /// <para><b>Validation:</b> Must be between 0 and 1. Setting invalid values throws ArgumentException.</para>
    /// </remarks>
    public double Alpha
    {
        get => _alpha;
        set
        {
            if (value < 0 || value > 1)
                throw new ArgumentException("Alpha must be between 0 and 1 (inclusive)", nameof(value));
            _alpha = value;
        }
    }

    /// <summary>
    /// Initializes a new instance of the distillation strategy base class.
    /// </summary>
    /// <param name="temperature">Softmax temperature (default 3.0).</param>
    /// <param name="alpha">Balance between hard and soft loss (default 0.3).</param>
    protected DistillationStrategyBase(double temperature = 3.0, double alpha = 0.3)
    {
        // Validate and set through properties (which have validation logic)
        Temperature = temperature;
        Alpha = alpha;
        NumOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Computes the distillation loss between student and teacher batch outputs.
    /// </summary>
    /// <param name="studentBatchOutput">The student model's output logits for a batch. Shape: [batch_size x num_classes]</param>
    /// <param name="teacherBatchOutput">The teacher model's output logits for a batch. Shape: [batch_size x num_classes]</param>
    /// <param name="trueLabelsBatch">Ground truth labels for the batch (optional). Shape: [batch_size x num_classes]</param>
    /// <returns>The computed distillation loss value (scalar) for the batch.</returns>
    /// <remarks>
    /// <para><b>For Implementers:</b> Override this method to define your strategy's loss computation.
    /// The base class handles temperature and alpha; you focus on the loss calculation logic.</para>
    ///
    /// <para><b>Batch Processing:</b> The loss should be computed over all samples in the batch
    /// and typically averaged. Each row in the input matrices represents one sample.</para>
    /// </remarks>
    /// <inheritdoc />
    public virtual bool SupportsTensorExecution => false;

    /// <inheritdoc />
    public virtual bool SupportsCompiledTrainingPlan => SupportsTensorExecution;

    /// <inheritdoc />
    public virtual Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null)
    {
        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (teacherBatchOutput is null) throw new ArgumentNullException(nameof(teacherBatchOutput));

        var (rows, cols) = ResolveLogitPairShape(studentBatchOutput, teacherBatchOutput);

        // Supplied labels are either dense [rows, cols] targets or one class index per row; anything else is rejected
        // rather than dropped, which would silently train against the teacher alone.
        Matrix<T>? labelsMat = null;
        if (trueLabelIndices is not null && trueLabelIndices.Length > 0)
        {
            if (trueLabelIndices.Length != rows)
            {
                throw new ArgumentException(
                    $"{trueLabelIndices.Length} label indices do not give one class index for each of {rows} rows of {cols} classes.",
                    nameof(trueLabelIndices));
            }

            var flatIdx = trueLabelIndices.Rank == 1 ? trueLabelIndices : trueLabelIndices.Reshape(new[] { rows });
            labelsMat = OneHotLabels(flatIdx, rows, cols);
        }
        else if (trueLabelsBatch is not null && trueLabelsBatch.Length > 0)
        {
            if (trueLabelsBatch.Length == rows * cols)
            {
                labelsMat = ToBatchMatrix2D(trueLabelsBatch, rows, cols);
            }
            else if (cols > 1 && trueLabelsBatch.Length == rows)
            {
                var flatIdx = Engine.Reshape(trueLabelsBatch, new[] { rows }).Cast<int>();
                labelsMat = OneHotLabels(flatIdx, rows, cols);
            }
            else
            {
                throw new ArgumentException(
                    $"Labels of {trueLabelsBatch.Length} values match neither {rows}x{cols} dense targets nor {rows} class indices.",
                    nameof(trueLabelsBatch));
            }
        }

        bool recording = !AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>.IsSuppressed
            && (AiDotNet.Tensors.Engines.Autodiff.DifferentiableOps.IsRecording<T>()
                || AiDotNet.Tensors.Engines.Compilation.GraphMode.Current is not null);

        if (!recording)
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var stuMat = ToBatchMatrix2D(studentBatchOutput, rows, cols);
                var teaMat = ToBatchMatrix2D(teacherBatchOutput, rows, cols);
                T lossValue = ComputeLoss(stuMat, teaMat, labelsMat);
                return new Tensor<T>(Array.Empty<int>(), new Vector<T>(new[] { lossValue }));
            }
        }

        // Preserve full backward-compatibility for custom Matrix<T>-only strategies via differentiable cotangent dot product.
        Matrix<T> grad;
        T scalarLoss;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var stuMat = ToBatchMatrix2D(studentBatchOutput, rows, cols);
            var teaMat = ToBatchMatrix2D(teacherBatchOutput, rows, cols);
            scalarLoss = ComputeLoss(stuMat, teaMat, labelsMat);
            grad = ComputeGradient(stuMat, teaMat, labelsMat);
        }

        var gradTensor = Tensor<T>.FromMatrix(grad);
        var gConst = studentBatchOutput.Rank == 2 && studentBatchOutput.Shape[0] == rows && studentBatchOutput.Shape[1] == cols
            ? gradTensor
            : Engine.Reshape(gradTensor, studentBatchOutput.Shape.ToArray());
        var surrogate = Engine.ReduceSum(
            Engine.TensorMultiply(gConst, studentBatchOutput),
            GetAllAxes(studentBatchOutput.Rank),
            keepDims: false);
        Tensor<T> detachedNegSurrogate;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            detachedNegSurrogate = Engine.TensorNegate(surrogate);
        }

        // Cancel the surrogate first, then add the loss: adding the loss to the detached negative first would round it
        // away when the surrogate is large (1e20f + 1f == 1e20f), reporting 0 for a loss of 1.
        return Engine.TensorAddScalar(Engine.TensorAdd(surrogate, detachedNegSurrogate), scalarLoss);
    }

    private static readonly int[][] s_allAxesCache = CreateAllAxesCache();

    private static int[][] CreateAllAxesCache()
    {
        var cache = new int[9][];
        for (int rank = 0; rank < cache.Length; rank++)
        {
            var axes = new int[rank];
            for (int i = 0; i < rank; i++) axes[i] = i;
            cache[rank] = axes;
        }
        return cache;
    }

    private static int[] GetAllAxes(int rank)
    {
        if ((uint)rank < (uint)s_allAxesCache.Length)
            return s_allAxesCache[rank];
        var axes = new int[rank];
        for (int i = 0; i < rank; i++) axes[i] = i;
        return axes;
    }

    private static Matrix<T> OneHotLabels(Tensor<int> classIndices, int rows, int cols)
    {
        var span = (classIndices.IsContiguous ? classIndices : classIndices.Contiguous()).AsSpan();
        var one = MathHelper.GetNumericOperations<T>().One;
        var result = new Matrix<T>(rows, cols);
        var dst = result.AsWritableSpan();
        for (int r = 0; r < rows; r++)
        {
            int cls = span[r];
            if ((uint)cls >= (uint)cols)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(classIndices), $"Label index {cls} at row {r} is outside [0, {cols}).");
            }
            dst[r * cols + cls] = one;
        }

        return result;
    }

    private static Matrix<T> ToBatchMatrix2D(Tensor<T> tensor, int rows, int cols)
        => tensor.Rank == 2 && tensor.Shape[0] == rows && tensor.Shape[1] == cols
            ? tensor.ToMatrix()
            : Engine.Reshape(tensor, new[] { rows, cols }).ToMatrix();

    /// <summary>
    /// Resolves the <c>[rows, classes]</c> layout shared by a student and teacher logit batch: the last axis is the class
    /// axis and every leading axis is folded into rows, so equivalent layouts (<c>[2, 4, 3]</c> and <c>[8, 3]</c>) match.
    /// </summary>
    /// <exception cref="ArgumentException">The teacher does not have the student's class axis and row count.</exception>
    private protected static (int Rows, int Cols) ResolveLogitPairShape(Tensor<T> studentBatchOutput, Tensor<T> teacherBatchOutput)
    {
        if (studentBatchOutput is null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (teacherBatchOutput is null) throw new ArgumentNullException(nameof(teacherBatchOutput));

        int cols = studentBatchOutput.Rank <= 1
            ? Math.Max(1, studentBatchOutput.Length)
            : Math.Max(1, studentBatchOutput.Shape[studentBatchOutput.Rank - 1]);
        int rows = Math.Max(1, studentBatchOutput.Length / cols);

        // The teacher must share the student's class axis and row count; equivalent layouts ([2,4,3] vs [8,3]) are fine.
        int teacherCols = teacherBatchOutput.Rank <= 1
            ? Math.Max(1, teacherBatchOutput.Length)
            : Math.Max(1, teacherBatchOutput.Shape[teacherBatchOutput.Rank - 1]);
        if (teacherCols != cols || teacherBatchOutput.Length != rows * cols)
        {
            throw new ArgumentException(
                $"Teacher logits [{string.Join(",", teacherBatchOutput.Shape.ToArray())}] do not match the student's "
                + $"{rows} rows of {cols} classes [{string.Join(",", studentBatchOutput.Shape.ToArray())}].",
                nameof(teacherBatchOutput));
        }

        return (rows, cols);
    }

    /// <summary>Views <paramref name="tensor"/> as <c>[rows, cols]</c>, returning it unchanged when it already is.</summary>
    private protected static Tensor<T> As2D(Tensor<T> tensor, int rows, int cols)
        => tensor.Rank == 2 && tensor.Shape[0] == rows && tensor.Shape[1] == cols
            ? tensor
            : Engine.Reshape(tensor, new[] { rows, cols });

    /// <summary>
    /// Blends a soft distillation loss with the hard-label cross-entropy as <c>Alpha * CE + (1 - Alpha) * soft</c>,
    /// returning the soft loss unchanged when no labels are supplied or <see cref="Alpha"/> is zero.
    /// </summary>
    /// <param name="softLoss">The scalar soft (teacher-matching) loss.</param>
    /// <param name="student2D">The student logits as <c>[rows, cols]</c> (temperature 1 for the hard term).</param>
    /// <param name="trueLabelsBatch">Dense <c>[rows, cols]</c> targets or one class index per row, or null.</param>
    /// <param name="trueLabelIndices">One class index per row, or null.</param>
    private protected Tensor<T> BlendWithHardLabels(
        Tensor<T> softLoss,
        Tensor<T> student2D,
        Tensor<T>? trueLabelsBatch,
        Tensor<int>? trueLabelIndices)
    {
        bool hasLabels = (trueLabelsBatch is not null && trueLabelsBatch.Length > 0)
            || (trueLabelIndices is not null && trueLabelIndices.Length > 0);
        if (!hasLabels || Alpha <= 0.0)
            return softLoss;

        int rows = student2D.Shape[0];
        int cols = student2D.Shape[1];
        var hard = DistillationTensorEngineBridge<T>.HardLabelCrossEntropy(
            Engine, student2D, trueLabelsBatch, trueLabelIndices, rows, cols);
        if (Alpha >= 1.0)
            return hard;

        return Engine.TensorAdd(
            Engine.TensorMultiplyScalar(hard, NumOps.FromDouble(Alpha)),
            Engine.TensorMultiplyScalar(softLoss, NumOps.FromDouble(1.0 - Alpha)));
    }

    /// <summary>
    /// Evaluates a tensor loss on matrix inputs with no gradient recording, for the matrix <c>ComputeLoss</c> surface.
    /// </summary>
    private protected T EvaluateTensorLoss(
        Matrix<T> studentBatchOutput,
        Matrix<T> teacherBatchOutput,
        Matrix<T>? trueLabelsBatch,
        Func<Tensor<T>, Tensor<T>, Tensor<T>?, Tensor<T>> loss)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var lossTensor = loss(
            Tensor<T>.FromMatrix(studentBatchOutput),
            Tensor<T>.FromMatrix(teacherBatchOutput),
            trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch));
        return lossTensor.Length > 0 ? lossTensor.GetFlat(0) : NumOps.Zero;
    }

    /// <summary>
    /// Differentiates a tensor loss with respect to the student logits on a fresh gradient tape, for the matrix
    /// <c>ComputeGradient</c> surface. The result is exactly the gradient the training tape applies.
    /// </summary>
    private protected Matrix<T> DifferentiateTensorLoss(
        Matrix<T> studentBatchOutput,
        Matrix<T> teacherBatchOutput,
        Matrix<T>? trueLabelsBatch,
        Func<Tensor<T>, Tensor<T>, Tensor<T>?, Tensor<T>> loss)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        var student = Tensor<T>.FromMatrix(studentBatchOutput);
        var teacher = Tensor<T>.FromMatrix(teacherBatchOutput);
        var labels = trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch);

        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>(
            new AiDotNet.Tensors.Engines.Autodiff.GradientTapeOptions { Persistent = false });
        var lossTensor = loss(student, teacher, labels);
        var grads = tape.ComputeGradients(lossTensor, new[] { student });
        return grads.TryGetValue(student, out var gradient)
            ? As2D(gradient, studentBatchOutput.Rows, studentBatchOutput.Columns).ToMatrix()
            : new Matrix<T>(studentBatchOutput.Rows, studentBatchOutput.Columns);
    }

    /// <summary>
    /// Computes this strategy's distillation loss over a batch given as matrices.
    /// </summary>
    /// <param name="studentBatchOutput">The student's outputs, one row per sample.</param>
    /// <param name="teacherBatchOutput">The teacher's outputs, the same shape as <paramref name="studentBatchOutput"/>.</param>
    /// <param name="trueLabelsBatch">Optional true labels, the same shape; null when the strategy uses only the teacher.</param>
    /// <returns>The batch's mean loss.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each distillation strategy decides how to compare the student with the teacher; this
    /// is the matrix form of that comparison, for callers that do not hold tensors.</para>
    /// </remarks>
    public abstract T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null);

    /// <summary>
    /// Computes the gradient of the distillation loss for backpropagation.
    /// </summary>
    /// <param name="studentBatchOutput">The student model's output logits for a batch. Shape: [batch_size x num_classes]</param>
    /// <param name="teacherBatchOutput">The teacher model's output logits for a batch. Shape: [batch_size x num_classes]</param>
    /// <param name="trueLabelsBatch">Ground truth labels for the batch (optional). Shape: [batch_size x num_classes]</param>
    /// <returns>The gradient of the loss with respect to student outputs. Shape: [batch_size x num_classes]</returns>
    /// <remarks>
    /// <para><b>For Implementers:</b> Override this method to compute gradients for your strategy.
    /// The gradient should match the loss computation in ComputeLoss.</para>
    ///
    /// <para><b>Batch Processing:</b> Returns a gradient matrix with the same shape as the input,
    /// one gradient row for each sample in the batch.</para>
    /// </remarks>
    public abstract Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null);

    /// <summary>
    /// Validates that student and teacher batch outputs have matching dimensions.
    /// </summary>
    /// <param name="studentBatchOutput">Student batch output to validate.</param>
    /// <param name="teacherBatchOutput">Teacher batch output to validate.</param>
    /// <exception cref="ArgumentNullException">Thrown when outputs are null.</exception>
    /// <exception cref="ArgumentException">Thrown when dimensions don't match.</exception>
    /// <remarks>
    /// <para>Checks both batch size (rows) and output dimension (columns) match between student and teacher.</para>
    /// </remarks>
    protected void ValidateOutputDimensions(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput)
    {
        if (studentBatchOutput == null) throw new ArgumentNullException(nameof(studentBatchOutput));
        if (teacherBatchOutput == null) throw new ArgumentNullException(nameof(teacherBatchOutput));

        if (studentBatchOutput.Rows != teacherBatchOutput.Rows)
        {
            throw new ArgumentException(
                $"Student and teacher batch sizes must match. Student: {studentBatchOutput.Rows}, Teacher: {teacherBatchOutput.Rows}");
        }

        if (studentBatchOutput.Columns != teacherBatchOutput.Columns)
        {
            throw new ArgumentException(
                $"Student and teacher output dimensions must match. Student: {studentBatchOutput.Columns}, Teacher: {teacherBatchOutput.Columns}");
        }
    }

    /// <summary>
    /// Validates that batch outputs and labels have matching dimensions (if labels are provided).
    /// </summary>
    /// <param name="batchOutput">Batch output to validate.</param>
    /// <param name="labelsBatch">Labels batch to validate (can be null).</param>
    /// <exception cref="ArgumentException">Thrown when dimensions don't match.</exception>
    /// <remarks>
    /// <para>If labels are null, validation is skipped (for pure soft distillation without labels).</para>
    /// </remarks>
    protected void ValidateLabelDimensions(Matrix<T> batchOutput, Matrix<T>? labelsBatch)
    {
        if (labelsBatch == null) return;

        if (batchOutput.Rows != labelsBatch.Rows)
        {
            throw new ArgumentException(
                $"Output and label batch sizes must match. Output: {batchOutput.Rows}, Labels: {labelsBatch.Rows}");
        }

        if (batchOutput.Columns != labelsBatch.Columns)
        {
            throw new ArgumentException(
                $"Output and label dimensions must match. Output: {batchOutput.Columns}, Labels: {labelsBatch.Columns}");
        }
    }

    /// <summary>
    /// Gets the epsilon value for numerical stability (to avoid log(0), division by zero, etc.).
    /// </summary>
    protected const double Epsilon = 1e-10;
}
