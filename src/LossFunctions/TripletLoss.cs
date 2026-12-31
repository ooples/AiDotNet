using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.LossFunctions;

/// <summary>
/// Implements the Triplet Loss function for learning similarity embeddings.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Triplet Loss helps create embeddings (numerical representations) where similar items 
/// are close together and different items are far apart in a vector space.
/// 
/// It works with triplets of data:
/// - Anchor: A reference point (e.g., a person's face)
/// - Positive: An example similar to the anchor (e.g., another image of the same person)
/// - Negative: An example different from the anchor (e.g., an image of a different person)
/// 
/// The loss encourages the model to make the distance between the anchor and positive smaller than
/// the distance between the anchor and negative by at least a specified margin.
/// 
/// This loss function is commonly used in:
/// - Face recognition systems
/// - Image retrieval applications
/// - Recommendation systems
/// - Any task where you need to learn meaningful similarity metrics
/// 
/// By minimizing triplet loss, the model learns to create an embedding space where semantically 
/// similar items cluster together and dissimilar items are pushed apart.
/// </para>
/// </remarks>
[LossCategory(LossCategory.Ranking)]
[LossCategory(LossCategory.Contrastive)]
[LossTask(LossTask.Embedding)]
[LossTask(LossTask.Ranking)]
[LossProperty(IsNonNegative = true, ZeroForIdentical = false, ApiShape = LossApiShape.TripletMatrix, ExpectedOutput = OutputType.Distances)]
public class TripletLoss<T> : LossFunctionBase<T>
{
    /// <summary>
    /// The margin that enforces separation between positive and negative pairs.
    /// </summary>
    private readonly T _margin;

    /// <summary>
    /// Initializes a new instance of the TripletLoss class.
    /// </summary>
    /// <param name="margin">The minimum desired difference between positive and negative distances. Default is 1.0.</param>
    public TripletLoss(double margin = 1.0)
    {
        _margin = NumOps.FromDouble(margin);
    }

    /// <summary>
    /// Calculates the Triplet Loss for embedding learning.
    /// </summary>
    /// <param name="anchor">The anchor samples (reference points).</param>
    /// <param name="positive">The positive samples (similar to anchors).</param>
    /// <param name="negative">The negative samples (dissimilar to anchors).</param>
    /// <returns>A scalar value representing the triplet loss.</returns>
    /// <exception cref="ArgumentException">Thrown when input matrices have inconsistent dimensions.</exception>
    public T CalculateLoss(Matrix<T> anchor, Matrix<T> positive, Matrix<T> negative)
    {
        // Validate input dimensions
        if (anchor.Rows != positive.Rows || anchor.Rows != negative.Rows ||
            anchor.Columns != positive.Columns || anchor.Columns != negative.Columns)
        {
            throw new ArgumentException("Anchor, positive, and negative matrices must have the same dimensions.");
        }

        var batchSize = anchor.Rows;
        if (batchSize > 0 && anchor.Columns > 0 && CanUseDirectCpu())
        {
            return ComputeTripletDirectCpu(anchor.AsSpan(), positive.AsSpan(), negative.AsSpan(), batchSize, anchor.Columns, NumOps.ToDouble(_margin));
        }

        var anchorTensor = Tensor<T>.FromMatrix(anchor);
        var positiveDistance = EuclideanDistance(anchorTensor, Tensor<T>.FromMatrix(positive));
        var negativeDistance = EuclideanDistance(anchorTensor, Tensor<T>.FromMatrix(negative));

        // max(0, positive_distance - negative_distance + margin), per sample
        var loss = Engine.TensorMax(
            Engine.TensorAddScalar(Engine.TensorSubtract(positiveDistance, negativeDistance), _margin),
            NumOps.Zero);
        var totalLoss = Engine.TensorSum(loss);

        return NumOps.Divide(totalLoss, NumOps.FromDouble(batchSize));
    }

    /// <summary>
    /// This method is not used for Triplet Loss as it requires multiple input vectors.
    /// </summary>
    /// <param name="predicted">The predicted values vector.</param>
    /// <param name="actual">The actual (target) values vector.</param>
    /// <returns>Throws NotSupportedException.</returns>
    /// <exception cref="NotSupportedException">Always thrown as TripletLoss requires three input matrices.</exception>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        throw new NotSupportedException(
            "TripletLoss requires three input matrices (anchor, positive, negative). " +
            "Use the Calculate(Matrix<T>, Matrix<T>, Matrix<T>) method instead."
        );
    }

    /// <summary>
    /// Calculates Triplet Loss on GPU for batched input tensors.
    /// </summary>
    /// <param name="anchor">The anchor GPU tensor (batch of embeddings).</param>
    /// <param name="positive">The positive GPU tensor (similar to anchors).</param>
    /// <param name="negative">The negative GPU tensor (dissimilar to anchors).</param>
    /// <returns>A tuple containing the loss value and gradient tensors for anchor, positive, and negative.</returns>
    public (T Loss, Tensor<T> AnchorGradient, Tensor<T> PositiveGradient, Tensor<T> NegativeGradient) CalculateLossAndGradientGpu(
        Tensor<T> anchor, Tensor<T> positive, Tensor<T> negative)
    {
        // The tape loss runs on the current engine, so float stays on the GPU and double is computed in double. The
        // backends' triplet kernels are not used: they take squared distances, a different loss from CalculateLoss.
        var (loss, gradients) = DifferentiateTapeLoss(() => ComputeTapeLoss(anchor, positive, negative), anchor, positive, negative);
        return (loss, gradients[0], gradients[1], gradients[2]);
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (CanUseDirectCpu()
            && predicted.Length > 0
            && predicted is not SparseTensor<T>
            && predicted.IsContiguous
            && !predicted.HasPendingGpuData)
        {
            T val = ComputeHingeMeanDirectCpu(predicted.AsSpan(), NumOps.ToDouble(_margin));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        // Triplet: mean(max(0, d_pos - d_neg + margin))
        // predicted contains distance differences, target unused
        var marginTensor = new Tensor<T>(predicted._shape);
        marginTensor.Fill(_margin);
        var shifted = Engine.TensorAdd(predicted, marginTensor);
        var zeros = new Tensor<T>(shifted._shape);
        var clamped = Engine.TensorMax(shifted, zeros);
        var allAxes = Enumerable.Range(0, clamped.Shape.Length).ToArray();
        return Engine.ReduceMean(clamped, allAxes, keepDims: false);
    }

    /// <summary>
    /// Computes the triplet loss as a tape-differentiable scalar from the three embedding sets.
    /// </summary>
    /// <param name="anchor">Anchor embeddings, shaped [batch, features] (or [features] for one triplet).</param>
    /// <param name="positive">Embeddings that should be close to the anchor, same shape.</param>
    /// <param name="negative">Embeddings that should be far from the anchor, same shape.</param>
    /// <returns>A rank-0 scalar tensor holding mean(max(0, d(a,p) - d(a,n) + margin)).</returns>
    /// <exception cref="ArgumentNullException">Thrown when any argument is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the three shapes differ.</exception>
    /// <remarks>
    /// <para>
    /// This computes only the GEOMETRY -- the two Euclidean distances -- and then hands the
    /// distance difference to the two-argument <see cref="ComputeTapeLoss(Tensor{T}, Tensor{T})"/>,
    /// which owns the hinge. The margin rule therefore exists in exactly one place and the two
    /// entry points cannot drift apart.
    /// </para>
    /// <para>
    /// Gradients flow to all three inputs, which is what a triplet objective needs: the anchor is
    /// pulled toward the positive and pushed from the negative in the same backward pass.
    /// </para>
    /// </remarks>
    public Tensor<T> ComputeTapeLoss(Tensor<T> anchor, Tensor<T> positive, Tensor<T> negative)
    {
        if (anchor is null) throw new ArgumentNullException(nameof(anchor));
        if (positive is null) throw new ArgumentNullException(nameof(positive));
        if (negative is null) throw new ArgumentNullException(nameof(negative));

        if (!anchor._shape.SequenceEqual(positive._shape) || !anchor._shape.SequenceEqual(negative._shape))
        {
            throw new ArgumentException(
                "Anchor, positive and negative must have the same shape, but were "
                + $"[{string.Join(", ", anchor.Shape.ToArray())}], "
                + $"[{string.Join(", ", positive.Shape.ToArray())}] and "
                + $"[{string.Join(", ", negative.Shape.ToArray())}].",
                nameof(positive));
        }

        if (CanUseDirectCpu()
            && anchor.Length > 0
            && anchor is not SparseTensor<T>
            && positive is not SparseTensor<T>
            && negative is not SparseTensor<T>
            && anchor.IsContiguous
            && positive.IsContiguous
            && negative.IsContiguous
            && !anchor.HasPendingGpuData
            && !positive.HasPendingGpuData
            && !negative.HasPendingGpuData)
        {
            int cols = anchor._shape[anchor._shape.Length - 1];
            int rows = anchor.Length / cols;
            T val = ComputeTripletDirectCpu(anchor.AsSpan(), positive.AsSpan(), negative.AsSpan(), rows, cols, NumOps.ToDouble(_margin));
            var scalar = TensorAllocator.Rent<T>(Array.Empty<int>());
            MemoryMarshal.GetReference(scalar.AsWritableSpan()) = val;
            return scalar;
        }

        var difference = Engine.TensorSubtract(
            EuclideanDistance(anchor, positive),
            EuclideanDistance(anchor, negative));

        // The two-argument overload ignores its target; it reads the distance difference only.
        return ComputeTapeLoss(difference, new Tensor<T>(difference._shape));
    }

    /// <summary>
    /// Row-wise Euclidean distance between two equally shaped embedding tensors.
    /// </summary>
    /// <remarks>
    /// At coincidence the Euclidean norm has no unique derivative. Select the zero
    /// subgradient there, preserving the exact distance and derivative everywhere else.
    /// </remarks>
    private Tensor<T> EuclideanDistance(Tensor<T> left, Tensor<T> right)
    {
        var delta = Engine.TensorSubtract(left, right);
        var squared = Engine.TensorMultiply(delta, delta);

        // Reduce the feature axis, keeping one distance per sample.
        var featureAxis = new[] { squared.Shape.Length - 1 };
        var summed = Engine.ReduceSum(squared, featureAxis, keepDims: false);

        // A single un-batched triplet reduces to rank 0, and the hinge overload then calls
        // ReduceMean over an EMPTY axis list, whose backward rejects the empty shape. Keeping one
        // sample as [1] makes the un-batched case take the same path as a batch of one.
        if (summed.Shape.Length == 0)
        {
            summed = Engine.Reshape(summed, new[] { 1 });
        }

        // Guard the input to sqrt as well as its result. Masking only its result would
        // still compute 0 / (2 * sqrt(0)) during the backward pass.
        var coincident = Engine.TensorEquals(summed, NumOps.Zero);
        var safe = Engine.TensorWhere(coincident, Engine.TensorFullLike(summed, NumOps.One), summed);
        return Engine.TensorWhere(coincident, Engine.TensorFullLike(summed, NumOps.Zero), Engine.TensorSqrt(safe));
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));
    }

    private static T ComputeHingeMeanDirectCpu(ReadOnlySpan<T> diffSpan, double margin)
    {
        int n = diffSpan.Length;
        double sum = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(diffSpan));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref dRef, i) + margin;
                if (v > 0.0) sum += v;
            }

            double res = sum / n;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(diffSpan));
            for (int i = 0; i < n; i++)
            {
                double v = Unsafe.Add(ref dRef, i) + margin;
                if (v > 0.0) sum += v;
            }

            float res = (float)(sum / n);
            return Unsafe.As<float, T>(ref res);
        }
    }

    private static T ComputeTripletDirectCpu(
        ReadOnlySpan<T> anchorSpan,
        ReadOnlySpan<T> positiveSpan,
        ReadOnlySpan<T> negativeSpan,
        int rows,
        int cols,
        double margin)
    {
        double totalLoss = 0.0;
        if (typeof(T) == typeof(double))
        {
            ref double aBase = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(anchorSpan));
            ref double pBase = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(positiveSpan));
            ref double nBase = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(negativeSpan));
            int width = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && cols >= width;
            int simdLimit = cols - width;

            for (int r = 0; r < rows; r++)
            {
                int offset = r * cols;
                ref double aRow = ref Unsafe.Add(ref aBase, offset);
                ref double pRow = ref Unsafe.Add(ref pBase, offset);
                ref double nRow = ref Unsafe.Add(ref nBase, offset);

                double posSq = 0.0;
                double negSq = 0.0;
                int c = 0;
                if (useSimd)
                {
                    var vPos = System.Numerics.Vector<double>.Zero;
                    var vNeg = System.Numerics.Vector<double>.Zero;
                    for (; c <= simdLimit; c += width)
                    {
                        var vA = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRow, c)));
                        var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref pRow, c)));
                        var vN = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                            ref Unsafe.As<double, byte>(ref Unsafe.Add(ref nRow, c)));
                        var dP = vA - vP;
                        var dN = vA - vN;
                        vPos += dP * dP;
                        vNeg += dN * dN;
                    }

                    for (int k = 0; k < width; k++)
                    {
                        posSq += vPos[k];
                        negSq += vNeg[k];
                    }
                }

                for (; c < cols; c++)
                {
                    double a = Unsafe.Add(ref aRow, c);
                    double dp = a - Unsafe.Add(ref pRow, c);
                    double dn = a - Unsafe.Add(ref nRow, c);
                    posSq += dp * dp;
                    negSq += dn * dn;
                }

                double dPos = posSq > 0.0 ? Math.Sqrt(posSq) : 0.0;
                double dNeg = negSq > 0.0 ? Math.Sqrt(negSq) : 0.0;
                double hinge = dPos - dNeg + margin;
                if (hinge > 0.0) totalLoss += hinge;
            }

            double res = totalLoss / rows;
            return Unsafe.As<double, T>(ref res);
        }
        else
        {
            ref float aBase = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(anchorSpan));
            ref float pBase = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(positiveSpan));
            ref float nBase = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(negativeSpan));
            int width = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && cols >= width;
            int simdLimit = cols - width;

            for (int r = 0; r < rows; r++)
            {
                int offset = r * cols;
                ref float aRow = ref Unsafe.Add(ref aBase, offset);
                ref float pRow = ref Unsafe.Add(ref pBase, offset);
                ref float nRow = ref Unsafe.Add(ref nBase, offset);

                double posSq = 0.0;
                double negSq = 0.0;
                int c = 0;
                if (useSimd)
                {
                    var vPos = System.Numerics.Vector<float>.Zero;
                    var vNeg = System.Numerics.Vector<float>.Zero;
                    for (; c <= simdLimit; c += width)
                    {
                        var vA = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRow, c)));
                        var vP = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref pRow, c)));
                        var vN = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref nRow, c)));
                        var dP = vA - vP;
                        var dN = vA - vN;
                        vPos += dP * dP;
                        vNeg += dN * dN;
                    }

                    for (int k = 0; k < width; k++)
                    {
                        posSq += vPos[k];
                        negSq += vNeg[k];
                    }
                }

                for (; c < cols; c++)
                {
                    double a = Unsafe.Add(ref aRow, c);
                    double dp = a - Unsafe.Add(ref pRow, c);
                    double dn = a - Unsafe.Add(ref nRow, c);
                    posSq += dp * dp;
                    negSq += dn * dn;
                }

                double dPos = posSq > 0.0 ? Math.Sqrt(posSq) : 0.0;
                double dNeg = negSq > 0.0 ? Math.Sqrt(negSq) : 0.0;
                double hinge = dPos - dNeg + margin;
                if (hinge > 0.0) totalLoss += hinge;
            }

            float res = (float)(totalLoss / rows);
            return Unsafe.As<float, T>(ref res);
        }
    }
}
