using AiDotNet.Interfaces;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.SelfSupervisedLearning.Losses;

/// <summary>
/// DINO (Self-Distillation with No Labels) Loss for self-supervised learning.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DINO loss is a cross-entropy loss between student and teacher
/// outputs, where the teacher is an EMA of the student. It uses centering and sharpening
/// to prevent collapse.</para>
///
/// <para><b>Key components:</b></para>
/// <list type="bullet">
/// <item><b>Sharpening:</b> Lower temperature for teacher outputs (default: 0.04)</item>
/// <item><b>Student temperature:</b> Higher temperature for student (default: 0.1)</item>
/// <item><b>Centering:</b> Subtract running mean from teacher outputs to prevent collapse</item>
/// </list>
///
/// <para><b>Loss formula:</b></para>
/// <code>
/// L = -Σ_crops Σ_k P_t(k) * log(P_s(k))
/// where P_t = softmax((z_t - c) / τ_t) and P_s = softmax(z_s / τ_s)
/// </code>
///
/// <para><b>Reference:</b> Caron et al., "Emerging Properties in Self-Supervised Vision
/// Transformers" (ICCV 2021)</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Emerging Properties in Self-Supervised Vision Transformers", "https://arxiv.org/abs/2104.14294", Year = 2021, Authors = "Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin")]
public class DINOLoss<T> : ContrastiveLossBase<T>
{


    // Engine and NumOps come from ContrastiveLossBase; redeclaring them here shadows the base
    // members rather than adding anything.

    private readonly double _studentTemperature;
    private double _teacherTemperature;
    private readonly int _outputDim;
    private T[] _center;
    private readonly double _centerMomentum;

    /// <summary>
    /// Gets the student temperature parameter.
    /// </summary>
    public double StudentTemperature => _studentTemperature;

    /// <summary>
    /// Gets the teacher temperature parameter.
    /// </summary>
    public double TeacherTemperature => _teacherTemperature;

    /// <summary>Sets the teacher's temperature for the coming steps; the methods raise it during their first epochs.</summary>
    internal void SetTeacherTemperature(double temperature)
    {
        if (double.IsNaN(temperature) || temperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "The teacher temperature must be positive.");
        _teacherTemperature = temperature;
    }

    /// <summary>
    /// Initializes a new instance of the DINOLoss class.
    /// </summary>
    /// <param name="outputDim">Output dimension of the network.</param>
    /// <param name="studentTemperature">Temperature for student outputs (default: 0.1).</param>
    /// <param name="teacherTemperature">Temperature for teacher outputs (default: 0.04).</param>
    /// <param name="centerMomentum">Momentum for center update (default: 0.9).</param>
    public DINOLoss(
        int outputDim,
        double studentTemperature = 0.1,
        double teacherTemperature = 0.04,
        double centerMomentum = 0.9)
    {
        if (studentTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(studentTemperature), "Temperature must be positive");
        if (teacherTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(teacherTemperature), "Temperature must be positive");

        _studentTemperature = studentTemperature;
        _teacherTemperature = teacherTemperature;
        _outputDim = outputDim;
        _centerMomentum = centerMomentum;

        // Initialize center to zeros
        _center = new T[outputDim];
        for (int i = 0; i < outputDim; i++)
        {
            _center[i] = NumOps.Zero;
        }
    }

    /// <summary>
    /// Computes the DINO loss between student and teacher outputs.
    /// </summary>
    /// <param name="studentOutput">Student network output [batch_size, dim].</param>
    /// <param name="teacherOutput">Teacher network output [batch_size, dim].</param>
    /// <param name="updateCenter">Whether to update the center (default: true).</param>
    /// <returns>The computed loss value.</returns>
    public T ComputeLoss(Tensor<T> studentOutput, Tensor<T> teacherOutput, bool updateCenter = true)
    {
        if (studentOutput is null) throw new ArgumentNullException(nameof(studentOutput));
        if (teacherOutput is null) throw new ArgumentNullException(nameof(teacherOutput));

        var batchSize = studentOutput.Shape[0];

        // Apply centering to teacher output
        var centeredTeacher = ApplyCenter(teacherOutput);

        // Compute softmax with different temperatures
        var studentProbs = Softmax(studentOutput, _studentTemperature);
        var teacherProbs = Softmax(centeredTeacher, _teacherTemperature);

        // Compute cross-entropy loss: L = -sum P_t * log(P_s)
        T totalLoss = CrossEntropySum(teacherProbs, studentProbs);

        // Update center with EMA
        if (updateCenter)
        {
            UpdateCenter(teacherOutput);
        }

        return NumOps.Divide(totalLoss, NumOps.FromDouble(batchSize));
    }

    /// <summary>
    /// -sum over the leading [batch, outputDim] block of P_t * log(P_s + 1e-8).
    /// </summary>
    private T CrossEntropySum(Tensor<T> teacherProbs, Tensor<T> studentProbs)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var batchSize = studentProbs.Shape[0];

        // Master read studentProbs[b, d] and teacherProbs[b, d] for b < the student batch and d < outputDim, so a
        // larger teacher batch used its leading rows and a short one threw on the first missing element. Probe the
        // same elements in master's first-failure order to keep its exceptions.
        if (batchSize > 0 && _outputDim > 0)
        {
            _ = studentProbs[0, _outputDim - 1];
            _ = teacherProbs[0, _outputDim - 1];
            _ = teacherProbs[batchSize - 1, 0];
        }

        var shape = new[] { batchSize, _outputDim };
        var logPs = Engine.TensorLog(Engine.TensorAddScalar(
            Engine.TensorSlice(studentProbs, new[] { 0, 0 }, shape), ObjectiveOps.Epsilon<T>(1e-8)));
        var pt = Engine.TensorSlice(teacherProbs, new[] { 0, 0 }, shape);
        return NumOps.Negate(Engine.TensorSum(Engine.TensorMultiply(pt, logPs)));
    }

    /// <summary>
    /// Computes DINO loss for multiple student crops against global teacher views.
    /// </summary>
    /// <param name="studentOutputs">List of student outputs (local + global crops).</param>
    /// <param name="teacherOutputs">List of teacher outputs (global crops only).</param>
    /// <returns>The computed loss value.</returns>
    public T ComputeMultiCropLoss(
        IList<Tensor<T>> studentOutputs,
        IList<Tensor<T>> teacherOutputs)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (studentOutputs.Count == 0)
            throw new ArgumentException("Must provide at least one student output", nameof(studentOutputs));
        if (teacherOutputs.Count == 0)
            throw new ArgumentException("Must provide at least one teacher output", nameof(teacherOutputs));

        var pairLosses = new List<T>();
        int pairCount = 0;

        // For each teacher output (global views)
        foreach (var teacherOut in teacherOutputs)
        {
            var centeredTeacher = ApplyCenter(teacherOut);
            var teacherProbs = Softmax(centeredTeacher, _teacherTemperature);

            // For each student output
            foreach (var studentOut in studentOutputs)
            {
                // Skip if same view (avoid trivial solution)
                if (ReferenceEquals(studentOut, teacherOut))
                    continue;

                var studentProbs = Softmax(studentOut, _studentTemperature);
                var batchSize = studentProbs.Shape[0];

                pairLosses.Add(CrossEntropySum(teacherProbs, studentProbs));

                pairCount += batchSize;
            }
        }

        // Update center with mean of all teacher outputs
        UpdateCenterFromMultiple(teacherOutputs);

        if (pairCount == 0)
            return NumOps.Zero;

        T totalLoss = Engine.TensorSum(new Tensor<T>(pairLosses.ToArray(), new[] { pairLosses.Count }));
        return NumOps.Divide(totalLoss, NumOps.FromDouble(pairCount));
    }

    /// <summary>
    /// Computes DINO loss with gradients for backpropagation.
    /// </summary>
    public (T loss, Tensor<T> gradStudent) ComputeLossWithGradients(
        Tensor<T> studentOutput, Tensor<T> teacherOutput)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var batchSize = studentOutput.Shape[0];

        var centeredTeacher = ApplyCenter(teacherOutput);
        var studentProbs = Softmax(studentOutput, _studentTemperature);
        var teacherProbs = Softmax(centeredTeacher, _teacherTemperature);

        // Cross-entropy loss
        T totalLoss = CrossEntropySum(teacherProbs, studentProbs);

        // Gradient: (P_s - P_t) / tau_s, then scaled by 1/batchSize
        var shape = new[] { batchSize, _outputDim };
        var invStudentTemp = NumOps.FromDouble(1.0 / _studentTemperature);
        var gradStudent = Engine.TensorMultiplyScalar(
            Engine.TensorSubtract(
                Engine.TensorSlice(studentProbs, new[] { 0, 0 }, shape),
                Engine.TensorSlice(teacherProbs, new[] { 0, 0 }, shape)),
            invStudentTemp);

        var avgLoss = NumOps.Divide(totalLoss, NumOps.FromDouble(batchSize));
        var scale = NumOps.FromDouble(1.0 / batchSize);
        gradStudent = Engine.TensorMultiplyScalar(gradStudent, scale);

        UpdateCenter(teacherOutput);

        return (avgLoss, gradStudent);
    }

    /// <summary>
    /// Gets the current center values.
    /// </summary>
    public T[] GetCenter() => (T[])_center.Clone();

    /// <summary>
    /// Resets the center to zeros.
    /// </summary>
    public void ResetCenter()
    {
        for (int i = 0; i < _outputDim; i++)
        {
            _center[i] = NumOps.Zero;
        }
    }

    private Tensor<T> ApplyCenter(Tensor<T> output)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // output[:, :outputDim] - center
        var batchSize = output.Shape[0];
        var rows = Engine.TensorSlice(output, new[] { 0, 0 }, new[] { batchSize, _outputDim });
        return Engine.TensorSubtract(rows, CenterTensor.Reshape(1, _outputDim));
    }

    /// <summary>Zero-copy tensor view of the center.</summary>
    private Tensor<T> CenterTensor => Vector<T>.Wrap(_center).AsTensor();

    /// <summary>Column sums of the leading <c>outputDim</c> features of a [batch, features] tensor.</summary>
    private Tensor<T> ColumnSums(Tensor<T> batch)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var batchSize = batch.Shape[0];
        var columns = Engine.TensorSlice(batch, new[] { 0, 0 }, new[] { batchSize, _outputDim });
        return Engine.ReduceSum(columns, new[] { 0 }, keepDims: false);
    }

    /// <summary>EMA update: center = momentum * center + (1 - momentum) * batchMean.</summary>
    private void BlendIntoCenter(Tensor<T> batchMean)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var momentum = NumOps.FromDouble(_centerMomentum);
        var oneMinusMomentum = NumOps.Subtract(NumOps.One, momentum);
        var blended = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(CenterTensor, momentum),
            Engine.TensorMultiplyScalar(batchMean, oneMinusMomentum));
        blended.AsSpan().CopyTo(_center);
    }

    // Internal so a training step can advance the center once per step, after an objective that may be evaluated
    // more than once.
    internal void UpdateCenter(Tensor<T> teacherOutput)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var batchSize = teacherOutput.Shape[0];
        var invBatch = NumOps.FromDouble(1.0 / batchSize);

        // EMA update toward the batch mean of each dimension
        BlendIntoCenter(Engine.TensorMultiplyScalar(ColumnSums(teacherOutput), invBatch));
    }

    private void UpdateCenterFromMultiple(IList<Tensor<T>> teacherOutputs)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // Compute mean across all teacher outputs
        Tensor<T>? columnTotals = null;
        int totalSamples = 0;

        foreach (var output in teacherOutputs)
        {
            totalSamples += output.Shape[0];
            var sums = ColumnSums(output);
            columnTotals = columnTotals is null ? sums : Engine.TensorAdd(columnTotals, sums);
        }

        var invTotal = NumOps.FromDouble(1.0 / totalSamples);
        var totals = columnTotals ?? new Tensor<T>(new[] { _outputDim });

        BlendIntoCenter(Engine.TensorMultiplyScalar(totals, invTotal));
    }

    private Tensor<T> Softmax(Tensor<T> input, double temperature)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var invTemp = NumOps.FromDouble(1.0 / temperature);

        // exp((x - max) / tau), normalized per row
        var shifted = Engine.TensorSubtract(input, Engine.ReduceMax(input, new[] { 1 }, keepDims: true));
        var exps = Engine.TensorExp(Engine.TensorMultiplyScalar(shifted, invTemp));
        return Engine.TensorDivide(exps, Engine.ReduceSum(exps, new[] { 1 }, keepDims: true));
    }
    /// <summary>
    /// Differentiable DINO cross-entropy: -sum(P_teacher * log P_student).
    /// </summary>
    /// <param name="view1">Student output [batch, dim].</param>
    /// <param name="view2">Teacher output [batch, dim].</param>
    /// <param name="updateCenter">
    /// Whether to advance the teacher EMA center. Pass <c>false</c> to MEASURE the loss without
    /// changing state.
    /// </param>
    /// <remarks>
    /// <para>
    /// The teacher is centered and sharpened at its own temperature and is treated as a CONSTANT
    /// target (DINO stops the gradient through the teacher branch, Caron et al. 2021), so only the
    /// student path carries tape history. log P_student uses the stable log-softmax rather than
    /// log(softmax(x) + eps), which both loses precision and biases the loss.
    /// </para>
    /// <para>
    /// COMPUTING THE LOSS IS NOT SUPPOSED TO TRAIN THE TEACHER. <see cref="UpdateCenter"/> advances
    /// an EMA, so every call shifts the targets subsequent calls are scored against. Evaluating for
    /// validation or logging through a path that always updates makes a run depend on how many times
    /// the loss happened to be measured, which is not reproducible. The scalar three-argument
    /// <see cref="ComputeLoss(Tensor{T}, Tensor{T}, bool)"/> already exposed this control; the
    /// differentiable path now does too.
    /// </para>
    /// <para>
    /// It is a separate name rather than a <c>bool</c> overload because a
    /// <c>ComputeLoss(Tensor, Tensor, bool)</c> returning <c>Tensor&lt;T&gt;</c> would collide with
    /// the existing scalar overload of that exact signature -- same parameters, different return
    /// type, which C# rejects.
    /// </para>
    /// </remarks>
    public Tensor<T> ComputeDifferentiableLoss(Tensor<T> view1, Tensor<T> view2, bool updateCenter = true)
    {
        if (view1 is null) throw new ArgumentNullException(nameof(view1));
        if (view2 is null) throw new ArgumentNullException(nameof(view2));

        ContrastiveTapeOps<T>.RequireMatchingRank2(
            view1, view2, "DINO", nameof(view1), nameof(view2));

        // The output width is checked against the CONFIGURED one too: a mismatch would otherwise
        // surface as an engine broadcast error that never mentions the DINO output dimension the
        // caller actually got wrong.
        if (view2.Shape[1] != _outputDim)
        {
            throw new ArgumentException(
                $"DINO was configured for an output dimension of {_outputDim}, but the logits are "
                + $"{view2.Shape[1]} wide.", nameof(view2));
        }

        int batchSize = view1.Shape[0];

        // TEACHER DETACHED, NOT MERELY DOCUMENTED. The teacher is an EMA copy updated outside the
        // optimizer and its centre is a running statistic, so neither is differentiated -- but the
        // remarks saying so do not enforce it. ApplyCenter, TensorMultiplyScalar and Softmax all
        // record, so any tape history view2 arrived with leaks a gradient path into the teacher
        // branch. StopGradient blocks it at the boundary.
        var teacherSource = Engine.StopGradient(view2);

        var centeredTeacher = ApplyCenter(teacherSource);
        var teacherLogits = Engine.TensorMultiplyScalar(
            centeredTeacher, NumOps.FromDouble(1.0 / _teacherTemperature));
        var teacherProbs = Engine.Softmax(teacherLogits, axis: -1);

        var studentLogits = Engine.TensorMultiplyScalar(
            view1, NumOps.FromDouble(1.0 / _studentTemperature));
        var studentLogProbs = ObjectiveOps.LogSoftmax(studentLogits, axis: studentLogits.Shape.Length - 1);

        var crossEntropy = Engine.ReduceSum(
            Engine.TensorMultiply(teacherProbs, studentLogProbs), null, keepDims: false);

        if (updateCenter)
        {
            UpdateCenter(view2);
        }

        return Engine.TensorNegate(
            Engine.TensorDivideScalar(crossEntropy, NumOps.FromDouble(batchSize)));
    }

    /// <inheritdoc />
    /// <remarks>
    /// Updates the teacher EMA center, matching the training-path default. Call
    /// <see cref="ComputeDifferentiableLoss"/> with <c>updateCenter: false</c> to measure the loss
    /// without advancing it.
    /// </remarks>
    public override Tensor<T> ComputeLoss(Tensor<T> view1, Tensor<T> view2)
        => ComputeDifferentiableLoss(view1, view2, updateCenter: true);
}
