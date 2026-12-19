using System;
using System.Buffers;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// Shared helper methods for distillation strategies.
/// </summary>
internal static class DistillationHelper<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private static readonly bool NeedsDoublePrecision = typeof(T) != typeof(float) && typeof(T) != typeof(double);

    private static IEngine Engine => AiDotNetEngine.Current;

    private const double Epsilon = 1e-10;

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectCpuDouble()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && GradientTape<double>.Current is null;

    private static bool IsDirectTensor<U>(Tensor<U> tensor)
        => tensor is not SparseTensor<U> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// True when native arithmetic in <typeparamref name="T"/> cannot carry the temperature's scales: for float, a
    /// temperature whose value, square or reciprocal narrows to zero or infinity (1e-50, 2e19). Those use the double path.
    /// </summary>
    internal static bool TemperatureNeedsWidePrecision(double temperature)
    {
        if (typeof(T) != typeof(float))
            return false;
        return !IsNormalFloat(temperature) || !IsNormalFloat(temperature * temperature) || !IsNormalFloat(1.0 / temperature);

        static bool IsNormalFloat(double value)
        {
            float narrowed = (float)value;
            return !float.IsInfinity(narrowed) && !float.IsNaN(narrowed) && narrowed != 0f;
        }
    }

    /// <summary>
    /// Applies temperature-scaled softmax to logits.
    /// </summary>
    public static Vector<T> Softmax(Vector<T> logits, double temperature)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && !TemperatureNeedsWidePrecision(temperature) && logits.Length > 0)
        {
            int n = logits.Length;
            var result = new Vector<T>(n);
            if (typeof(T) == typeof(double))
            {
                SoftmaxRowDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan())),
                    n, 1.0 / temperature);
            }
            else
            {
                SoftmaxRowFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan())),
                    n, 1.0f / (float)temperature);
            }

            return result;
        }

        if (NeedsDoublePrecision || TemperatureNeedsWidePrecision(temperature))
        {
            return Engine.Softmax(
                Engine.TensorDivideScalar(Tensor<T>.FromVector(logits).Cast<double>(), temperature), -1).Cast<T>().ToVector();
        }

        return Engine.Softmax(
            Engine.TensorDivideScalar(Tensor<T>.FromVector(logits), NumOps.FromDouble(temperature)), -1).ToVector();
    }

    /// <summary>
    /// Computes KL divergence: KL(p || q) = sum(p * log(p / q)).
    /// </summary>
    public static T KLDivergence(Vector<T> p, Vector<T> q)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && p.Length == q.Length)
        {
            int n = p.Length;
            if (typeof(T) == typeof(double))
            {
                double sum = KLDivergenceRowDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(p.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q.AsSpan())),
                    n);
                return Unsafe.As<double, T>(ref sum);
            }
            else
            {
                float sum = KLDivergenceRowFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(p.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q.AsSpan())),
                    n);
                return Unsafe.As<float, T>(ref sum);
            }
        }

        if (NeedsDoublePrecision)
        {
            var pClampedWide = ClampBelowWide(Tensor<T>.FromVector(p).Cast<double>(), Epsilon);
            var qClampedWide = ClampBelowWide(Tensor<T>.FromVector(q).Cast<double>(), Epsilon);
            return NumOps.FromDouble(Engine.TensorSum(Engine.TensorMultiply(pClampedWide,
                Engine.TensorLog(Engine.TensorDivide(pClampedWide, qClampedWide)))));
        }

        T eps = NumOps.FromDouble(Epsilon);
        var pClamped = ClampBelowNative(Tensor<T>.FromVector(p), eps);
        var qClamped = ClampBelowNative(Tensor<T>.FromVector(q), eps);
        return Engine.TensorSum(Engine.TensorMultiply(pClamped,
            Engine.TensorLog(Engine.TensorDivide(pClamped, qClamped))));
    }

    /// <summary>
    /// Computes cross-entropy: H(p, q) = -sum(p * log(q)).
    /// </summary>
    public static T CrossEntropy(Vector<T> p, Vector<T> q)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && p.Length == q.Length)
        {
            int n = p.Length;
            if (typeof(T) == typeof(double))
            {
                double sum = CrossEntropyRowDouble(
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(p.AsSpan())),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q.AsSpan())),
                    n);
                return Unsafe.As<double, T>(ref sum);
            }
            else
            {
                float sum = CrossEntropyRowFloat(
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(p.AsSpan())),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q.AsSpan())),
                    n);
                return Unsafe.As<float, T>(ref sum);
            }
        }

        if (NeedsDoublePrecision)
        {
            var labelsWide = Tensor<T>.FromVector(p).Cast<double>();
            var predictionsWide = ClampBelowWide(Tensor<T>.FromVector(q).Cast<double>(), Epsilon);
            return NumOps.FromDouble(-Engine.TensorSum(Engine.TensorMultiply(labelsWide, Engine.TensorLog(predictionsWide))));
        }

        var labels = Tensor<T>.FromVector(p);
        var predictions = ClampBelowNative(Tensor<T>.FromVector(q), NumOps.FromDouble(Epsilon));
        return NumOps.Negate(Engine.TensorSum(Engine.TensorMultiply(labels, Engine.TensorLog(predictions))));
    }

    /// <summary>
    /// Applies temperature-scaled softmax to each row of a logits matrix.
    /// </summary>
    public static Matrix<T> SoftmaxRows(Matrix<T> logits, double temperature)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && !TemperatureNeedsWidePrecision(temperature) && logits.Rows > 0 && logits.Columns > 0)
        {
            int rows = logits.Rows;
            int cols = logits.Columns;
            var result = new Matrix<T>(rows, cols);
            if (typeof(T) == typeof(double))
            {
                double invT = 1.0 / temperature;
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    SoftmaxRowDouble(ref Unsafe.Add(ref src, off), ref Unsafe.Add(ref dst, off), cols, invT);
                }
            }
            else
            {
                float invT = 1.0f / (float)temperature;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    SoftmaxRowFloat(ref Unsafe.Add(ref src, off), ref Unsafe.Add(ref dst, off), cols, invT);
                }
            }

            return result;
        }

        if (NeedsDoublePrecision || TemperatureNeedsWidePrecision(temperature))
        {
            return Engine.Softmax(
                Engine.TensorDivideScalar(Tensor<T>.FromMatrix(logits).Cast<double>(), temperature), 1).Cast<T>().ToMatrix();
        }

        return Engine.Softmax(
            Engine.TensorDivideScalar(Tensor<T>.FromMatrix(logits), NumOps.FromDouble(temperature)), 1).ToMatrix();
    }

    /// <summary>
    /// Computes KL(p[r] || q[r]) for every row r (same clamping as <see cref="KLDivergence"/>).
    /// </summary>
    public static Vector<T> KLDivergenceRows(Matrix<T> p, Matrix<T> q)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && p.Rows == q.Rows && p.Columns == q.Columns)
        {
            int rows = p.Rows;
            int cols = p.Columns;
            var result = new Vector<T>(rows);
            if (rows > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(p.AsSpan()));
                    ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        Unsafe.Add(ref dRef, r) = KLDivergenceRowDouble(ref Unsafe.Add(ref pRef, off), ref Unsafe.Add(ref qRef, off), cols);
                    }
                }
                else
                {
                    ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(p.AsSpan()));
                    ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        Unsafe.Add(ref dRef, r) = KLDivergenceRowFloat(ref Unsafe.Add(ref pRef, off), ref Unsafe.Add(ref qRef, off), cols);
                    }
                }
            }

            return result;
        }

        if (NeedsDoublePrecision)
        {
            var pClampedWide = ClampBelowWide(Tensor<T>.FromMatrix(p).Cast<double>(), Epsilon);
            var qClampedWide = ClampBelowWide(Tensor<T>.FromMatrix(q).Cast<double>(), Epsilon);
            var termsWide = Engine.TensorMultiply(pClampedWide, Engine.TensorLog(Engine.TensorDivide(pClampedWide, qClampedWide)));
            return Engine.ReduceSum(termsWide, [1], keepDims: false).Cast<T>().ToVector();
        }

        T eps = NumOps.FromDouble(Epsilon);
        var pClamped = ClampBelowNative(Tensor<T>.FromMatrix(p), eps);
        var qClamped = ClampBelowNative(Tensor<T>.FromMatrix(q), eps);
        var terms = Engine.TensorMultiply(pClamped, Engine.TensorLog(Engine.TensorDivide(pClamped, qClamped)));
        return Engine.ReduceSum(terms, [1], keepDims: false).ToVector();
    }

    /// <summary>
    /// Computes H(p[r], q[r]) for every row r (same clamping as <see cref="CrossEntropy"/>).
    /// </summary>
    public static Vector<T> CrossEntropyRows(Matrix<T> p, Matrix<T> q)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && p.Rows == q.Rows && p.Columns == q.Columns)
        {
            int rows = p.Rows;
            int cols = p.Columns;
            var result = new Vector<T>(rows);
            if (rows > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(p.AsSpan()));
                    ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        Unsafe.Add(ref dRef, r) = CrossEntropyRowDouble(ref Unsafe.Add(ref pRef, off), ref Unsafe.Add(ref qRef, off), cols);
                    }
                }
                else
                {
                    ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(p.AsSpan()));
                    ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        Unsafe.Add(ref dRef, r) = CrossEntropyRowFloat(ref Unsafe.Add(ref pRef, off), ref Unsafe.Add(ref qRef, off), cols);
                    }
                }
            }

            return result;
        }

        if (NeedsDoublePrecision)
        {
            var labelsWide = Tensor<T>.FromMatrix(p).Cast<double>();
            var predictionsWide = ClampBelowWide(Tensor<T>.FromMatrix(q).Cast<double>(), Epsilon);
            var termsWide = Engine.TensorNegate(Engine.TensorMultiply(labelsWide, Engine.TensorLog(predictionsWide)));
            return Engine.ReduceSum(termsWide, [1], keepDims: false).Cast<T>().ToVector();
        }

        var labels = Tensor<T>.FromMatrix(p);
        var predictions = ClampBelowNative(Tensor<T>.FromMatrix(q), NumOps.FromDouble(Epsilon));
        var terms = Engine.TensorNegate(Engine.TensorMultiply(labels, Engine.TensorLog(predictions)));
        return Engine.ReduceSum(terms, [1], keepDims: false).ToVector();
    }

    /// <summary>
    /// Per-sample response-distillation loss at a fixed temperature: T² KL(teacher_soft || student_soft),
    /// blended as α × CE(student_probs, labels) + (1 - α) × soft when labels are provided.
    /// </summary>
    public static Vector<T> StandardSampleLosses(
        Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch, double temperature, double alpha)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && !TemperatureNeedsWidePrecision(temperature)
            && studentBatchOutput.Rows == teacherBatchOutput.Rows
            && studentBatchOutput.Columns == teacherBatchOutput.Columns
            && (trueLabelsBatch is null || (trueLabelsBatch.Rows == studentBatchOutput.Rows && trueLabelsBatch.Columns == studentBatchOutput.Columns))
            && studentBatchOutput.Rows > 0 && studentBatchOutput.Columns > 0)
        {
            int rows = studentBatchOutput.Rows;
            int cols = studentBatchOutput.Columns;
            var result = new Vector<T>(rows);
            bool hasLabels = trueLabelsBatch is not null;
            if (typeof(T) == typeof(double))
            {
                double invT = 1.0 / temperature;
                double tSq = temperature * temperature;
                double oneMinusAlpha = 1.0 - alpha;
                int bufSize = hasLabels ? cols * 3 : cols * 2;
                double[] scratch = ArrayPool<double>.Shared.Rent(bufSize);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(studentBatchOutput.AsSpan()));
                    ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(teacherBatchOutput.AsSpan()));
                    ref double yRef = ref trueLabelsBatch is not null
                        ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(trueLabelsBatch.AsSpan()))
                        : ref sRef;
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    ref double sSoft = ref MemoryMarshal.GetReference(scratch.AsSpan());
                    ref double tSoft = ref Unsafe.Add(ref sSoft, cols);
                    ref double sProb = ref Unsafe.Add(ref sSoft, cols * 2);

                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        ref double sRow = ref Unsafe.Add(ref sRef, off);
                        ref double tRow = ref Unsafe.Add(ref tRef, off);
                        SoftmaxRowDouble(ref sRow, ref sSoft, cols, invT);
                        SoftmaxRowDouble(ref tRow, ref tSoft, cols, invT);
                        double loss = KLDivergenceRowDouble(ref tSoft, ref sSoft, cols) * tSq;
                        if (hasLabels)
                        {
                            SoftmaxRowDouble(ref sRow, ref sProb, cols, 1.0);
                            double hard = CrossEntropyRowDouble(ref Unsafe.Add(ref yRef, off), ref sProb, cols);
                            loss = hard * alpha + loss * oneMinusAlpha;
                        }

                        Unsafe.Add(ref dRef, r) = loss;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(scratch);
                }
            }
            else
            {
                float invT = 1.0f / (float)temperature;
                float tSq = (float)(temperature * temperature);
                float alphaF = (float)alpha;
                float oneMinusAlpha = (float)(1.0 - alpha);
                int bufSize = hasLabels ? cols * 3 : cols * 2;
                float[] scratch = ArrayPool<float>.Shared.Rent(bufSize);
                try
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(studentBatchOutput.AsSpan()));
                    ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(teacherBatchOutput.AsSpan()));
                    ref float yRef = ref trueLabelsBatch is not null
                        ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(trueLabelsBatch.AsSpan()))
                        : ref sRef;
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    ref float sSoft = ref MemoryMarshal.GetReference(scratch.AsSpan());
                    ref float tSoft = ref Unsafe.Add(ref sSoft, cols);
                    ref float sProb = ref Unsafe.Add(ref sSoft, cols * 2);

                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        ref float sRow = ref Unsafe.Add(ref sRef, off);
                        ref float tRow = ref Unsafe.Add(ref tRef, off);
                        SoftmaxRowFloat(ref sRow, ref sSoft, cols, invT);
                        SoftmaxRowFloat(ref tRow, ref tSoft, cols, invT);
                        float loss = KLDivergenceRowFloat(ref tSoft, ref sSoft, cols) * tSq;
                        if (hasLabels)
                        {
                            SoftmaxRowFloat(ref sRow, ref sProb, cols, 1.0f);
                            float hard = CrossEntropyRowFloat(ref Unsafe.Add(ref yRef, off), ref sProb, cols);
                            loss = hard * alphaF + loss * oneMinusAlpha;
                        }

                        Unsafe.Add(ref dRef, r) = loss;
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(scratch);
                }
            }

            return result;
        }

        if (NeedsDoublePrecision || TemperatureNeedsWidePrecision(temperature))
            return Tensor<double>.FromVector(DistillationHelper<double>.StandardSampleLosses(
                Tensor<T>.FromMatrix(studentBatchOutput).Cast<double>().ToMatrix(),
                Tensor<T>.FromMatrix(teacherBatchOutput).Cast<double>().ToMatrix(),
                trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch).Cast<double>().ToMatrix(),
                temperature, alpha)).Cast<T>().ToVector();

        Matrix<T> studentSoft = SoftmaxRows(studentBatchOutput, temperature);
        Matrix<T> teacherSoft = SoftmaxRows(teacherBatchOutput, temperature);
        Vector<T> losses = Engine.Multiply(
            KLDivergenceRows(teacherSoft, studentSoft), NumOps.FromDouble(temperature * temperature));

        if (trueLabelsBatch != null)
        {
            Matrix<T> studentProbs = SoftmaxRows(studentBatchOutput, 1.0);
            Vector<T> hardLosses = CrossEntropyRows(trueLabelsBatch, studentProbs);
            losses = Engine.Add(
                Engine.Multiply(hardLosses, NumOps.FromDouble(alpha)),
                Engine.Multiply(losses, NumOps.FromDouble(1.0 - alpha)));
        }

        return losses;
    }

    /// <summary>
    /// Per-sample (not batch-averaged) gradient of <see cref="StandardSampleLosses"/> w.r.t. student logits:
    /// (student_soft - teacher_soft) × T, blended as α × (student_probs - labels) + (1 - α) × soft.
    /// </summary>
    public static Matrix<T> StandardSampleGradients(
        Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch, double temperature, double alpha)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && !TemperatureNeedsWidePrecision(temperature)
            && studentBatchOutput.Rows == teacherBatchOutput.Rows
            && studentBatchOutput.Columns == teacherBatchOutput.Columns
            && (trueLabelsBatch is null || (trueLabelsBatch.Rows == studentBatchOutput.Rows && trueLabelsBatch.Columns == studentBatchOutput.Columns))
            && studentBatchOutput.Rows > 0 && studentBatchOutput.Columns > 0)
        {
            int rows = studentBatchOutput.Rows;
            int cols = studentBatchOutput.Columns;
            var result = new Matrix<T>(rows, cols);
            bool hasLabels = trueLabelsBatch is not null;
            if (typeof(T) == typeof(double))
            {
                double invT = 1.0 / temperature;
                double oneMinusAlpha = 1.0 - alpha;
                int bufSize = hasLabels ? cols * 3 : cols * 2;
                double[] scratch = ArrayPool<double>.Shared.Rent(bufSize);
                try
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(studentBatchOutput.AsSpan()));
                    ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(teacherBatchOutput.AsSpan()));
                    ref double yRef = ref trueLabelsBatch is not null
                        ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(trueLabelsBatch.AsSpan()))
                        : ref sRef;
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    ref double sSoft = ref MemoryMarshal.GetReference(scratch.AsSpan());
                    ref double tSoft = ref Unsafe.Add(ref sSoft, cols);
                    ref double sProb = ref Unsafe.Add(ref sSoft, cols * 2);

                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        ref double sRow = ref Unsafe.Add(ref sRef, off);
                        ref double tRow = ref Unsafe.Add(ref tRef, off);
                        ref double dRow = ref Unsafe.Add(ref dRef, off);
                        SoftmaxRowDouble(ref sRow, ref sSoft, cols, invT);
                        SoftmaxRowDouble(ref tRow, ref tSoft, cols, invT);
                        if (hasLabels)
                        {
                            ref double yRow = ref Unsafe.Add(ref yRef, off);
                            SoftmaxRowDouble(ref sRow, ref sProb, cols, 1.0);
                            for (int c = 0; c < cols; c++)
                            {
                                double soft = (Unsafe.Add(ref sSoft, c) - Unsafe.Add(ref tSoft, c)) * temperature;
                                double hard = Unsafe.Add(ref sProb, c) - Unsafe.Add(ref yRow, c);
                                Unsafe.Add(ref dRow, c) = hard * alpha + soft * oneMinusAlpha;
                            }
                        }
                        else
                        {
                            for (int c = 0; c < cols; c++)
                            {
                                Unsafe.Add(ref dRow, c) = (Unsafe.Add(ref sSoft, c) - Unsafe.Add(ref tSoft, c)) * temperature;
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(scratch);
                }
            }
            else
            {
                float tempF = (float)temperature;
                float invT = 1.0f / tempF;
                float alphaF = (float)alpha;
                float oneMinusAlpha = (float)(1.0 - alpha);
                int bufSize = hasLabels ? cols * 3 : cols * 2;
                float[] scratch = ArrayPool<float>.Shared.Rent(bufSize);
                try
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(studentBatchOutput.AsSpan()));
                    ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(teacherBatchOutput.AsSpan()));
                    ref float yRef = ref trueLabelsBatch is not null
                        ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(trueLabelsBatch.AsSpan()))
                        : ref sRef;
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    ref float sSoft = ref MemoryMarshal.GetReference(scratch.AsSpan());
                    ref float tSoft = ref Unsafe.Add(ref sSoft, cols);
                    ref float sProb = ref Unsafe.Add(ref sSoft, cols * 2);

                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        ref float sRow = ref Unsafe.Add(ref sRef, off);
                        ref float tRow = ref Unsafe.Add(ref tRef, off);
                        ref float dRow = ref Unsafe.Add(ref dRef, off);
                        SoftmaxRowFloat(ref sRow, ref sSoft, cols, invT);
                        SoftmaxRowFloat(ref tRow, ref tSoft, cols, invT);
                        if (hasLabels)
                        {
                            ref float yRow = ref Unsafe.Add(ref yRef, off);
                            SoftmaxRowFloat(ref sRow, ref sProb, cols, 1.0f);
                            for (int c = 0; c < cols; c++)
                            {
                                float soft = (Unsafe.Add(ref sSoft, c) - Unsafe.Add(ref tSoft, c)) * tempF;
                                float hard = Unsafe.Add(ref sProb, c) - Unsafe.Add(ref yRow, c);
                                Unsafe.Add(ref dRow, c) = hard * alphaF + soft * oneMinusAlpha;
                            }
                        }
                        else
                        {
                            for (int c = 0; c < cols; c++)
                            {
                                Unsafe.Add(ref dRow, c) = (Unsafe.Add(ref sSoft, c) - Unsafe.Add(ref tSoft, c)) * tempF;
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(scratch);
                }
            }

            return result;
        }

        if (NeedsDoublePrecision || TemperatureNeedsWidePrecision(temperature))
            return Tensor<double>.FromMatrix(DistillationHelper<double>.StandardSampleGradients(
                Tensor<T>.FromMatrix(studentBatchOutput).Cast<double>().ToMatrix(),
                Tensor<T>.FromMatrix(teacherBatchOutput).Cast<double>().ToMatrix(),
                trueLabelsBatch is null ? null : Tensor<T>.FromMatrix(trueLabelsBatch).Cast<double>().ToMatrix(),
                temperature, alpha)).Cast<T>().ToMatrix();

        Matrix<T> studentSoft = SoftmaxRows(studentBatchOutput, temperature);
        Matrix<T> teacherSoft = SoftmaxRows(teacherBatchOutput, temperature);
        Matrix<T> gradient = Engine.MatrixMultiplyScalar(
            Engine.MatrixSubtract(studentSoft, teacherSoft), NumOps.FromDouble(temperature));

        if (trueLabelsBatch != null)
        {
            Matrix<T> studentProbs = SoftmaxRows(studentBatchOutput, 1.0);
            gradient = Engine.MatrixAdd(
                Engine.MatrixMultiplyScalar(Engine.MatrixSubtract(studentProbs, trueLabelsBatch), NumOps.FromDouble(alpha)),
                Engine.MatrixMultiplyScalar(gradient, NumOps.FromDouble(1.0 - alpha)));
        }

        return gradient;
    }

    /// <summary>
    /// Index of the largest element, matching a left-to-right scan that only moves on a strictly
    /// greater value: ties keep the first index, NaN entries never win, and a NaN first element
    /// yields 0. Throws for an empty vector, like reading its first element.
    /// </summary>
    public static int ArgMax(Vector<T> vector)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && vector.Length > 0)
        {
            int len = vector.Length;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vector.AsSpan()));
                double best = src;
                if (double.IsNaN(best)) return 0;
                int bestIdx = 0;
                for (int i = 1; i < len; i++)
                {
                    double v = Unsafe.Add(ref src, i);
                    if (v > best) { best = v; bestIdx = i; }
                }

                return bestIdx;
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vector.AsSpan()));
                float best = src;
                if (float.IsNaN(best)) return 0;
                int bestIdx = 0;
                for (int i = 1; i < len; i++)
                {
                    float v = Unsafe.Add(ref src, i);
                    if (v > best) { best = v; bestIdx = i; }
                }

                return bestIdx;
            }
        }

        T first = vector[0];
        if (NumOps.IsNaN(first)) return 0;
        int n = vector.Length;
        var values = Tensor<T>.FromVector(vector);
        var cleaned = Engine.TensorWhere(
            Engine.TensorNotEquals(values, values), Tensor<T>.CreateDefault([n], first), values);
        T max = Engine.TensorMaxValue(cleaned);
        var positions = Engine.TensorArange<int>(0, n, 1);
        return Engine.TensorMinValue(Engine.TensorWhere(
            Engine.TensorEquals(cleaned, max).Cast<int>(), positions, Tensor<int>.CreateDefault([n], n)));
    }

    /// <summary>
    /// Cosine similarity of every row of <paramref name="a"/> with every row of <paramref name="b"/>
    /// ([n, d] and [m, d] -> [n, m]) with VectorHelper.CosineSimilarity semantics: clamped to [-1, 1],
    /// and 0 where the norm product is at most 1e-10.
    /// </summary>
    public static Tensor<T> CosineSimilarityMatrix(Tensor<T> a, Tensor<T> b)
    {
        if (NeedsDoublePrecision)
        {
            return CosineSimilarityMatrixWide(a, b).Cast<T>();
        }

        var dot = Engine.TensorMatMul(a, Engine.TensorTranspose(b));
        var normsA = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(a, a), [1], keepDims: true));
        var normsB = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(b, b), [1], keepDims: true));
        var normProduct = Engine.TensorMatMul(normsA, Engine.TensorTranspose(normsB));

        // Squaring large finite rows (1e20f) overflows the norms while the dot product stays finite, which would turn a
        // cosine of 1 into 0. The dot product cannot overflow unless the norm product does (Cauchy-Schwarz), so a finite
        // norm product means the native result is exact; otherwise recompute in double.
        if (NumOps.IsInfinity(Engine.TensorMaxValue(normProduct)))
            return CosineSimilarityMatrixWide(a, b).Cast<T>();

        return GuardedCosineNative(dot, normProduct);
    }

    /// <summary>
    /// <see cref="CosineSimilarityMatrix"/> kept in double, for callers that exponentiate the result.
    /// </summary>
    public static Tensor<double> CosineSimilarityMatrixWide(Tensor<T> a, Tensor<T> b)
    {
        var wideA = a.Cast<double>();
        var wideB = b.Cast<double>();
        var dot = Engine.TensorMatMul(wideA, Engine.TensorTranspose(wideB));
        var normsA = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(wideA, wideA), [1], keepDims: true));
        var normsB = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(wideB, wideB), [1], keepDims: true));
        return GuardedCosine(dot, Engine.TensorMatMul(normsA, Engine.TensorTranspose(normsB)));
    }

    /// <summary>
    /// Cosine similarity of each row of <paramref name="a"/> with the same row of <paramref name="b"/>
    /// ([n, d] and [n, d] -> [n]), in double, with the same clamping and degenerate-norm rule as
    /// <see cref="CosineSimilarityMatrix"/>.
    /// </summary>
    public static Tensor<double> RowwiseCosineSimilarityWide(Tensor<T> a, Tensor<T> b)
    {
        if (IsDirectCpuDouble() && !NeedsDoublePrecision
            && IsDirectTensor(a) && IsDirectTensor(b)
            && a.Rank == 2 && b.Rank == 2
            && a.Shape[0] == b.Shape[0] && a.Shape[1] == b.Shape[1])
        {
            int rows = a.Shape[0];
            int cols = a.Shape[1];
            var result = new Tensor<double>(new[] { rows });
            if (rows > 0)
            {
                ref double dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                if (typeof(T) == typeof(double))
                {
                    ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        double dotSum = 0.0, na = 0.0, nb = 0.0;
                        for (int c = 0; c < cols; c++)
                        {
                            double av = Unsafe.Add(ref aRef, off + c);
                            double bv = Unsafe.Add(ref bRef, off + c);
                            dotSum += av * bv;
                            na += av * av;
                            nb += bv * bv;
                        }

                        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
                        if (denom > 1e-10)
                        {
                            double cos = dotSum / denom;
                            if (cos > 1.0) cos = 1.0;
                            else if (cos < -1.0) cos = -1.0;
                            Unsafe.Add(ref dst, r) = cos;
                        }
                    }
                }
                else
                {
                    ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                    ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        double dotSum = 0.0, na = 0.0, nb = 0.0;
                        for (int c = 0; c < cols; c++)
                        {
                            double av = Unsafe.Add(ref aRef, off + c);
                            double bv = Unsafe.Add(ref bRef, off + c);
                            dotSum += av * bv;
                            na += av * av;
                            nb += bv * bv;
                        }

                        double denom = Math.Sqrt(na) * Math.Sqrt(nb);
                        if (denom > 1e-10)
                        {
                            double cos = dotSum / denom;
                            if (cos > 1.0) cos = 1.0;
                            else if (cos < -1.0) cos = -1.0;
                            Unsafe.Add(ref dst, r) = cos;
                        }
                    }
                }
            }

            return result;
        }

        var wideA = a.Cast<double>();
        var wideB = b.Cast<double>();
        var dot = Engine.ReduceSum(Engine.TensorMultiply(wideA, wideB), [1], keepDims: false);
        var normsA = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(wideA, wideA), [1], keepDims: false));
        var normsB = Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(wideB, wideB), [1], keepDims: false));
        return GuardedCosine(dot, Engine.TensorMultiply(normsA, normsB));
    }

    // Norms are multiplied after their square roots so large finite rows cannot overflow the product.
    private static Tensor<double> GuardedCosine(Tensor<double> dot, Tensor<double> denom)
    {
        var positive = Engine.TensorGreaterThan(denom, 1e-10);
        var safeDenom = Engine.TensorWhere(positive, denom, Tensor<double>.CreateDefault(denom.Shape.ToArray(), 1.0));
        var cosine = Engine.TensorClamp(Engine.TensorDivide(dot, safeDenom), -1.0, 1.0);
        return Engine.TensorWhere(positive, cosine, new Tensor<double>(dot.Shape.ToArray()));
    }

    private static Tensor<T> GuardedCosineNative(Tensor<T> dot, Tensor<T> denom)
    {
        var positive = Engine.TensorGreaterThan(denom, NumOps.FromDouble(1e-10));
        var safeDenom = Engine.TensorWhere(positive, denom, Tensor<T>.CreateDefault(denom.Shape.ToArray(), NumOps.One));
        var cosine = Engine.TensorClamp(Engine.TensorDivide(dot, safeDenom), NumOps.FromDouble(-1.0), NumOps.One);
        return Engine.TensorWhere(positive, cosine, new Tensor<T>(dot.Shape.ToArray()));
    }

    /// <summary>
    /// Computes log(Σ_j exp(x_ij) + epsilon) for each row of an [n, m] logit tensor without overflow:
    /// each row is shifted by its maximum, and epsilon is folded in with a stable log-add-exp.
    /// Entries equal to negative infinity contribute nothing; every row needs one finite entry.
    /// </summary>
    public static Tensor<double> RowLogSumExp(Tensor<double> logits, double epsilon)
    {
        int n = logits.Shape[0], m = logits.Shape[1];
        if (IsDirectCpuDouble() && IsDirectTensor(logits) && logits.Rank == 2 && n > 0 && m > 0)
        {
            var result = new Tensor<double>(new[] { n });
            ref double src = ref MemoryMarshal.GetReference(logits.AsSpan());
            ref double dst = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            bool hasEps = epsilon > 0.0;
            double logEps = hasEps ? Math.Log(epsilon) : 0.0;
            for (int r = 0; r < n; r++)
            {
                int off = r * m;
                double maxVal = Unsafe.Add(ref src, off);
                for (int c = 1; c < m; c++)
                {
                    double v = Unsafe.Add(ref src, off + c);
                    if (double.IsNaN(v) || v > maxVal) maxVal = v;
                }

                double sum = 0.0;
                for (int c = 0; c < m; c++)
                {
                    sum += Math.Exp(Unsafe.Add(ref src, off + c) - maxVal);
                }

                double ls = Math.Log(sum) + maxVal;
                if (hasEps)
                {
                    double hi = ls >= logEps ? ls : logEps;
                    ls = hi + Math.Log(Math.Exp(-Math.Abs(ls - logEps)) + 1.0);
                }

                Unsafe.Add(ref dst, r) = ls;
            }

            return result;
        }

        var rowMax = Engine.ReduceMax(logits, [1], keepDims: true);
        var shifted = Engine.TensorExp(Engine.TensorSubtract(logits, Engine.TensorBroadcastTo(rowMax, [n, m])));
        var logSum = Engine.Reshape(
            Engine.TensorAdd(Engine.TensorLog(Engine.ReduceSum(shifted, [1], keepDims: true)), rowMax), [n]);
        if (epsilon <= 0.0) return logSum;

        // log(e^a + e^b) = max(a, b) + log(1 + e^-|a - b|), with b = log(epsilon)
        var logEpsilon = Tensor<double>.CreateDefault([n], Math.Log(epsilon));
        var gap = Engine.TensorNegate(Engine.TensorAbs(Engine.TensorSubtract(logSum, logEpsilon)));
        return Engine.TensorAdd(
            Engine.TensorMax(logSum, logEpsilon),
            Engine.TensorLog(Engine.TensorAddScalar(Engine.TensorExp(gap), 1.0)));
    }

    /// <summary>
    /// Stacks equally sized vectors as the rows of an [n, d] tensor.
    /// </summary>
    public static Tensor<T> StackRows(Vector<T>[] rows)
    {
        if (IsDirectCpu() && rows.Length > 0 && rows[0] is not null)
        {
            int count = rows.Length;
            int d = rows[0].Length;
            bool sameLen = true;
            for (int i = 1; i < count; i++)
            {
                if (rows[i] is null || rows[i].Length != d) { sameLen = false; break; }
            }

            if (sameLen)
            {
                var result = new Tensor<T>(new[] { count, d });
                if (d > 0)
                {
                    var dst = result.AsWritableSpan();
                    for (int i = 0; i < count; i++)
                    {
                        rows[i].AsSpan().CopyTo(dst.Slice(i * d, d));
                    }
                }

                return result;
            }
        }

        return Engine.TensorStack(rows.Select(row => Tensor<T>.FromVector(row)).ToArray(), 0);
    }

    /// <summary>
    /// The rows of <paramref name="matrix"/> as separate vectors.
    /// </summary>
    public static Vector<T>[] RowsOf(Matrix<T> matrix)
    {
        if (IsDirectCpu())
        {
            int rows = matrix.Rows;
            int cols = matrix.Columns;
            var result = new Vector<T>[rows];
            var src = matrix.AsSpan();
            for (int r = 0; r < rows; r++)
            {
                var row = new Vector<T>(cols);
                if (cols > 0)
                {
                    src.Slice(r * cols, cols).CopyTo(row.AsWritableSpan());
                }

                result[r] = row;
            }

            return result;
        }

        return Enumerable.Range(0, matrix.Rows).Select(r => matrix.GetRow(r)).ToArray();
    }

    /// <summary>
    /// [n, n] 1/0 mask of the pairs i &lt; j (<paramref name="upperOnly"/>) or of all pairs i != j.
    /// </summary>
    public static Tensor<T> PairMask(int n, bool upperOnly)
    {
        var rows = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorArange<T>(0, n, 1), [n, 1]), [n, n]);
        var cols = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorArange<T>(0, n, 1), [1, n]), [n, n]);
        return upperOnly ? Engine.TensorLessThan(rows, cols) : Engine.TensorNotEquals(rows, cols);
    }

    /// <summary>
    /// [n, n] mask that is 1 off the diagonal (pairs i != j) and 0 on it.
    /// </summary>
    public static Tensor<T> OffDiagonalMask(int n) => PairMask(n, upperOnly: false);

    /// <summary>
    /// Maps a gradient w.r.t. softmax(z / T) probabilities to a gradient w.r.t. the logits z:
    /// ∂L/∂z_k = p_k * (∂L/∂p_k - Σ_m (∂L/∂p_m) p_m) / T, row by row.
    /// </summary>
    public static Tensor<T> SoftmaxJacobianProduct(Tensor<T> probabilities, Tensor<T> probabilityGradient, double temperature)
    {
        var weightedSum = Engine.ReduceSum(Engine.TensorMultiply(probabilityGradient, probabilities), [1], keepDims: true);
        var centered = Engine.TensorSubtract(
            probabilityGradient, Engine.TensorBroadcastTo(weightedSum, probabilities.Shape.ToArray()));
        return Engine.TensorDivideScalar(Engine.TensorMultiply(probabilities, centered), NumOps.FromDouble(temperature));
    }

    /// <summary>
    /// Sums each row of a [rows, cols] tensor into a vector of length rows.
    /// </summary>
    public static Vector<T> RowSums(Tensor<T> matrix)
    {
        if (IsDirectCpu() && !NeedsDoublePrecision && IsDirectTensor(matrix) && matrix.Rank == 2)
        {
            int rows = matrix.Shape[0];
            int cols = matrix.Shape[1];
            var result = new Vector<T>(rows);
            if (rows > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        double sum = 0.0;
                        for (int c = 0; c < cols; c++) sum += Unsafe.Add(ref src, off + c);
                        Unsafe.Add(ref dst, r) = sum;
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        float sum = 0.0f;
                        for (int c = 0; c < cols; c++) sum += Unsafe.Add(ref src, off + c);
                        Unsafe.Add(ref dst, r) = sum;
                    }
                }
            }

            return result;
        }

        return Engine.ReduceSum(matrix, [1], keepDims: false).ToVector();
    }

    /// <summary>
    /// Elementwise max(value, floor); NaN entries stay NaN (like Math.Max).
    /// </summary>
    private static Tensor<double> ClampBelowWide(Tensor<double> values, double floor)
    {
        return Engine.TensorMax(Tensor<double>.CreateDefault(values.Shape.ToArray(), floor), values);
    }

    private static Tensor<T> ClampBelowNative(Tensor<T> values, T floor)
    {
        return Engine.TensorMax(Tensor<T>.CreateDefault(values.Shape.ToArray(), floor), values);
    }

    private static void SoftmaxRowDouble(ref double src, ref double dst, int n, double invT)
    {
        double maxVal = src * invT;
        for (int i = 1; i < n; i++)
        {
            double v = Unsafe.Add(ref src, i) * invT;
            if (double.IsNaN(v) || v > maxVal) maxVal = v;
        }

        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double e = Math.Exp(Unsafe.Add(ref src, i) * invT - maxVal);
            Unsafe.Add(ref dst, i) = e;
            sum += e;
        }

        double invSum = 1.0 / sum;
        for (int i = 0; i < n; i++)
        {
            Unsafe.Add(ref dst, i) *= invSum;
        }
    }

    private static void SoftmaxRowFloat(ref float src, ref float dst, int n, float invT)
    {
        float maxVal = src * invT;
        for (int i = 1; i < n; i++)
        {
            float v = Unsafe.Add(ref src, i) * invT;
            if (float.IsNaN(v) || v > maxVal) maxVal = v;
        }

        float sum = 0.0f;
        for (int i = 0; i < n; i++)
        {
            float e = (float)Math.Exp(Unsafe.Add(ref src, i) * invT - maxVal);
            Unsafe.Add(ref dst, i) = e;
            sum += e;
        }

        float invSum = 1.0f / sum;
        for (int i = 0; i < n; i++)
        {
            Unsafe.Add(ref dst, i) *= invSum;
        }
    }

    private static double KLDivergenceRowDouble(ref double p, ref double q, int n)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double pv = Unsafe.Add(ref p, i);
            double qv = Unsafe.Add(ref q, i);
            if (pv < Epsilon) pv = Epsilon;
            if (qv < Epsilon) qv = Epsilon;
            sum += pv * Math.Log(pv / qv);
        }

        return sum;
    }

    private static float KLDivergenceRowFloat(ref float p, ref float q, int n)
    {
        const float eps = (float)Epsilon;
        float sum = 0.0f;
        for (int i = 0; i < n; i++)
        {
            float pv = Unsafe.Add(ref p, i);
            float qv = Unsafe.Add(ref q, i);
            if (pv < eps) pv = eps;
            if (qv < eps) qv = eps;
            sum += pv * (float)Math.Log(pv / qv);
        }

        return sum;
    }

    private static double CrossEntropyRowDouble(ref double p, ref double q, int n)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double qv = Unsafe.Add(ref q, i);
            if (qv < Epsilon) qv = Epsilon;
            sum += Unsafe.Add(ref p, i) * Math.Log(qv);
        }

        return -sum;
    }

    private static float CrossEntropyRowFloat(ref float p, ref float q, int n)
    {
        const float eps = (float)Epsilon;
        float sum = 0.0f;
        for (int i = 0; i < n; i++)
        {
            float qv = Unsafe.Add(ref q, i);
            if (qv < eps) qv = eps;
            sum += Unsafe.Add(ref p, i) * (float)Math.Log(qv);
        }

        return -sum;
    }
}
