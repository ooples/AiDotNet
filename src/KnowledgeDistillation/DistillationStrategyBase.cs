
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

        // Supplied labels are either dense [rows, cols] targets or one class index per row; anything else is rejected
        // rather than dropped, which would silently train against the teacher alone.
        Matrix<T>? labelsMat = null;
        if (trueLabelsBatch is not null && trueLabelsBatch.Length > 0)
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
        else if (trueLabelIndices is not null && trueLabelIndices.Length > 0)
        {
            if (cols <= 1 || trueLabelIndices.Length != rows)
            {
                throw new ArgumentException(
                    $"{trueLabelIndices.Length} label indices do not give one class index for each of {rows} rows of {cols} classes.",
                    nameof(trueLabelIndices));
            }

            var flatIdx = trueLabelIndices.Rank == 1 ? trueLabelIndices : trueLabelIndices.Reshape(new[] { rows });
            labelsMat = OneHotLabels(flatIdx, rows, cols);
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

        var gConst = Engine.Reshape(Tensor<T>.FromMatrix(grad), studentBatchOutput.Shape.ToArray());
        var surrogate = Engine.ReduceSum(
            Engine.TensorMultiply(gConst, studentBatchOutput),
            System.Linq.Enumerable.Range(0, studentBatchOutput.Rank).ToArray(),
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

    private static Matrix<T> OneHotLabels(Tensor<int> classIndices, int rows, int cols)
    {
        var span = (classIndices.IsContiguous ? classIndices : classIndices.Contiguous()).AsSpan();
        for (int r = 0; r < rows; r++)
        {
            if ((uint)span[r] >= (uint)cols)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(classIndices), $"Label index {span[r]} at row {r} is outside [0, {cols}).");
            }
        }

        return Engine.TensorOneHot<T>(classIndices, cols).ToMatrix();
    }

    private static Matrix<T> ToBatchMatrix2D(Tensor<T> tensor, int rows, int cols)
        => tensor.Rank == 2 && tensor.Shape[0] == rows && tensor.Shape[1] == cols
            ? tensor.ToMatrix()
            : Engine.Reshape(tensor, new[] { rows, cols }).ToMatrix();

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
