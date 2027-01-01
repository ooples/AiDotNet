

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements the Cosine Similarity Loss between two vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Cosine Similarity measures how similar two vectors are in terms of their orientation,
/// regardless of their magnitude (size).
/// 
/// The formula for cosine similarity is: cos(θ) = (A·B)/(||A||×||B||)
/// Where:
/// - A·B is the dot product of vectors A and B
/// - ||A|| and ||B|| are the magnitudes (lengths) of vectors A and B
/// - θ is the angle between vectors A and B
/// 
/// The loss is calculated as 1 - cosine similarity, so:
/// - A value of 0 means the vectors are perfectly aligned (very similar)
/// - A value of 1 means they are perpendicular (no similarity)
/// - A value of 2 means they point in exactly opposite directions
/// 
/// Cosine similarity loss is particularly useful for:
/// - Text similarity tasks (comparing document vectors)
/// - Recommendation systems
/// - Image retrieval
/// - Any task where the direction of vectors matters more than their magnitude
/// 
/// It's often preferred over Euclidean distance when working with high-dimensional sparse vectors.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Contrastive)]
[LossTask(LossTask.Embedding)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = true, IsSymmetric = true, ExpectedOutput = OutputType.Continuous)]
public class CosineSimilarityLoss<T> : LossFunctionBase<T>
{
    /// <summary>Epsilon added INSIDE each squared-norm square root.</summary>
    /// <remarks>
    /// One constant, because the three sites that use it are required to agree and a comment saying
    /// so is not a mechanism. The vector path, the derivative and the tape path each compute the same
    /// norm; if one of them drifts to a different epsilon the tape loss and the value it is supposed
    /// to be the gradient of stop describing the same function, which is the kind of disagreement
    /// that shows up as a wrong gradient rather than as an error.
    /// </remarks>
    private const double SquaredNormEpsilon = 1e-12;

    /// <summary>Epsilon added to the PRODUCT of the two norms, guarding only the division.</summary>
    /// <remarks>
    /// Deliberately larger and deliberately separate: this one keeps the quotient finite, while
    /// <see cref="SquaredNormEpsilon"/> keeps the square root's own backward pass finite. Collapsing
    /// them into one value would silently change one of the two guarantees.
    /// </remarks>
    private const double NormProductEpsilon = 1e-8;

    /// <summary>
    /// Initializes a new instance of the CosineSimilarityLoss class.
    /// </summary>
    public CosineSimilarityLoss()
    {
    }

    /// <summary>
    /// Calculates the Cosine Similarity Loss between two vectors.
    /// </summary>
    /// <param name="predicted">The predicted vector from the model.</param>
    /// <param name="actual">The actual (target) vector.</param>
    /// <returns>A scalar value representing the cosine similarity loss.</returns>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);

        if (predicted.Length > 0 && CanUseDirectCpu())
        {
            return CalculateLossDirectCpu(predicted.AsSpan(), actual.AsSpan());
        }

        T dotProduct = Engine.DotProduct(predicted, actual);
        // Regularize the squared norms with eps INSIDE the sqrt (sqrt(sum(x^2) + eps)), matching
        // ComputeTapeLoss. A bare sqrt(sum(x^2)) has an unbounded gradient as the norm -> 0; adding
        // eps before the sqrt bounds it to 1/(2*sqrt(eps)) and keeps this vector API numerically
        // consistent with the tape path (same loss definition on both surfaces).
        T sqEps = NumOps.FromDouble(SquaredNormEpsilon);
        T normPredicted = NumOps.Add(Engine.DotProduct(predicted, predicted), sqEps);
        T normActual = NumOps.Add(Engine.DotProduct(actual, actual), sqEps);

        T cosineSimilarity = NumericalStabilityHelper.SafeDiv(
            dotProduct,
            NumOps.Multiply(NumOps.Sqrt(normPredicted), NumOps.Sqrt(normActual)),
            NumericalStabilityHelper.SmallEpsilon
        );

        // Loss is 1 - similarity
        return NumOps.Subtract(NumOps.One, cosineSimilarity);
    }


    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        // Cosine similarity targets are continuous vectors, not class indices.
        // Only align when predicted has a trailing singleton dim (e.g., [B] → [B,1]).
        if (target.Shape.Length == predicted.Shape.Length - 1
            && predicted.Shape[predicted.Shape.Length - 1] == 1
            && target.Length == predicted.Length)
        {
            target = Engine.Reshape(target, predicted.Shape.ToArray());
        }
        // CosineSimilarity = 1 - dot(p,t) / (||p|| * ||t|| + eps)
        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted.Length == target.Length
            && predicted is not SparseTensor<T>
            && target is not SparseTensor<T>
            && predicted.IsContiguous
            && target.IsContiguous
            && !predicted.HasPendingGpuData
            && !target.HasPendingGpuData
            && predicted._shape.AsSpan().SequenceEqual(target._shape.AsSpan()))
        {
            return ComputeTapeLossDirectCpu(predicted.AsSpan(), target.AsSpan());
        }
        var dotProduct = Engine.TensorMultiply(predicted, target);
        var allAxes = Enumerable.Range(0, dotProduct.Shape.Length).ToArray();
        var dot = Engine.ReduceSum(dotProduct, allAxes, keepDims: false);
        var predSq = Engine.TensorMultiply(predicted, predicted);
        var targSq = Engine.TensorMultiply(target, target);
        // Epsilon goes INSIDE the sqrt: sqrt(sum(x^2) + eps). d/dx sqrt(s) = 1/(2*sqrt(s)), so a bare
        // sqrt(sum(x^2)) has an UNBOUNDED gradient as the norm -> 0 and produces a NaN/Inf gradient the
        // moment an embedding underflows to (near-)zero norm — the classic contrastive-loss training
        // blow-up (and it only surfaces on the runner whose FMA/SIMD trajectory drives the norm that
        // low). Adding eps before the sqrt bounds the gradient to 1/(2*sqrt(eps)); the earlier +1e-8 on
        // the PRODUCT below only guarded the division, not these sqrt backward passes.
        var sqEps = NumOps.FromDouble(SquaredNormEpsilon);
        var predNorm = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.ReduceSum(predSq, allAxes, keepDims: false), sqEps));
        var targNorm = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.ReduceSum(targSq, allAxes, keepDims: false), sqEps));
        var normProduct = Engine.TensorMultiply(predNorm, targNorm);
        var safeNorm = Engine.TensorAddScalar(normProduct, NumOps.FromDouble(NormProductEpsilon));
        var similarity = Engine.TensorDivide(dot, safeNorm);
        return Engine.ScalarMinusTensor(NumOps.One, similarity);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static void ComputeDotAndSquaredNorms(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan, out double dot, out double pSq, out double tSq)
    {
        int n = pSpan.Length;
        dot = 0.0;
        pSq = 0.0;
        tSq = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(pSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tSpan));
            int i = 0;
            int width = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
            {
                var vDot = System.Numerics.Vector<double>.Zero;
                var vPSq = System.Numerics.Vector<double>.Zero;
                var vTSq = System.Numerics.Vector<double>.Zero;
                int limit = n - width;
                for (; i <= limit; i += width)
                {
                    var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vT = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                        ref Unsafe.As<double, byte>(ref Unsafe.Add(ref tRef, i)));
                    vDot += vP * vT;
                    vPSq += vP * vP;
                    vTSq += vT * vT;
                }

                for (int k = 0; k < width; k++)
                {
                    dot += vDot[k];
                    pSq += vPSq[k];
                    tSq += vTSq[k];
                }
            }

            for (; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double t = Unsafe.Add(ref tRef, i);
                dot += p * t;
                pSq += p * p;
                tSq += t * t;
            }
        }
        else
        {
            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(pSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tSpan));
            int i = 0;
            int width = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= width)
            {
                var vDot = System.Numerics.Vector<float>.Zero;
                var vPSq = System.Numerics.Vector<float>.Zero;
                var vTSq = System.Numerics.Vector<float>.Zero;
                int limit = n - width;
                for (; i <= limit; i += width)
                {
                    var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRef, i)));
                    var vT = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref tRef, i)));
                    vDot += vP * vT;
                    vPSq += vP * vP;
                    vTSq += vT * vT;
                }

                for (int k = 0; k < width; k++)
                {
                    dot += vDot[k];
                    pSq += vPSq[k];
                    tSq += vTSq[k];
                }
            }

            for (; i < n; i++)
            {
                double p = Unsafe.Add(ref pRef, i);
                double t = Unsafe.Add(ref tRef, i);
                dot += p * t;
                pSq += p * p;
                tSq += t * t;
            }
        }
    }

    private static T CalculateLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
    {
        ComputeDotAndSquaredNorms(pSpan, tSpan, out double dot, out double pSq, out double tSq);
        double denom = Math.Sqrt(pSq + SquaredNormEpsilon) * Math.Sqrt(tSq + SquaredNormEpsilon);
        double eps = NumericalStabilityHelper.SmallEpsilon;
        double safeDenom = Math.Abs(denom) < eps ? (denom < 0.0 ? -eps : eps) : denom;
        double val = 1.0 - dot / safeDenom;
        if (typeof(T) == typeof(double))
        {
            return Unsafe.As<double, T>(ref val);
        }

        float fVal = (float)val;
        return Unsafe.As<float, T>(ref fVal);
    }

    private static Tensor<T> ComputeTapeLossDirectCpu(ReadOnlySpan<T> pSpan, ReadOnlySpan<T> tSpan)
    {
        ComputeDotAndSquaredNorms(pSpan, tSpan, out double dot, out double pSq, out double tSq);
        double val = 1.0 - dot / (Math.Sqrt(pSq + SquaredNormEpsilon) * Math.Sqrt(tSq + SquaredNormEpsilon) + NormProductEpsilon);
        var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
        if (typeof(T) == typeof(double))
        {
            Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = val;
        }
        else
        {
            Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scalar.AsWritableSpan())) = (float)val;
        }

        return scalar;
    }
}
