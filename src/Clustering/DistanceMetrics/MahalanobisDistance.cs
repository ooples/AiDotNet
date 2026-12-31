using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Clustering.DistanceMetrics;

/// <summary>
/// Computes Mahalanobis distance between vectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Mahalanobis distance accounts for correlations between variables and scales
/// by variance. It's the standard metric used in Gaussian Mixture Models (GMM).
/// When the covariance matrix is the identity, it reduces to Euclidean distance.
/// </para>
/// <para>
/// Formula: d(a, b) = sqrt((a - b)^T × Σ^(-1) × (a - b))
/// where Σ is the covariance matrix.
/// </para>
/// <para><b>For Beginners:</b> Mahalanobis distance is "smart" about how features
/// relate to each other.
///
/// Example: If height and weight are correlated (tall people tend to weigh more),
/// Euclidean distance treats them as independent, but Mahalanobis distance
/// accounts for this relationship.
///
/// It's like asking "how many standard deviations away is this point?"
/// taking into account that the data might be stretched or tilted.
///
/// Best for:
/// - Detecting outliers
/// - Gaussian Mixture Models
/// - When features have different scales or correlations
/// </para>
/// </remarks>
[ComponentType(ComponentType.Evaluator)]
[PipelineStage(PipelineStage.Evaluation)]
public class MahalanobisDistance<T> : DistanceMetricBase<T>
{
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _inverseCovarianceMatrix;

    /// <summary>
    /// Initializes a new instance without a covariance matrix.
    /// The covariance matrix must be set before computing distances.
    /// </summary>
    public MahalanobisDistance()
    {
    }

    /// <summary>
    /// Initializes a new instance with a precomputed inverse covariance matrix.
    /// </summary>
    /// <param name="inverseCovarianceMatrix">The inverse of the covariance matrix.</param>
    public MahalanobisDistance(Matrix<T> inverseCovarianceMatrix)
    {
        _inverseCovarianceMatrix = inverseCovarianceMatrix ??
            throw new ArgumentNullException(nameof(inverseCovarianceMatrix));
    }

    /// <summary>
    /// Gets or sets the inverse covariance matrix used for distance computation.
    /// </summary>
    public Matrix<T>? InverseCovarianceMatrix
    {
        get => _inverseCovarianceMatrix;
        set => _inverseCovarianceMatrix = value;
    }

    /// <inheritdoc />
    public override string Name => "Mahalanobis";

    /// <inheritdoc />
    public override T Compute(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Vectors must have the same length. Got {a.Length} and {b.Length}.");
        }

        if (_inverseCovarianceMatrix is null)
        {
            // Fall back to Euclidean (identity covariance)
            if (CanUseDirectCpu())
            {
                if (typeof(T) == typeof(double))
                {
                    double dist = Math.Sqrt(EuclideanDistance<T>.ComputeSquaredDouble(a.AsSpan(), b.AsSpan()));
                    return Unsafe.As<double, T>(ref dist);
                }

                if (typeof(T) == typeof(float))
                {
                    float dist = (float)Math.Sqrt(EuclideanDistance<T>.ComputeSquaredFloat(a.AsSpan(), b.AsSpan()));
                    return Unsafe.As<float, T>(ref dist);
                }
            }
            return ComputeEuclidean(a, b);
        }

        if (_inverseCovarianceMatrix.Rows != a.Length || _inverseCovarianceMatrix.Columns != a.Length)
        {
            throw new ArgumentException(
                $"Inverse covariance matrix dimensions ({_inverseCovarianceMatrix.Rows}x{_inverseCovarianceMatrix.Columns}) " +
                $"must match vector length ({a.Length}).");
        }

        if (CanUseDirectCpu())
        {
            if (typeof(T) == typeof(double))
            {
                double dist = ComputeQuadraticDouble(a.AsSpan(), b.AsSpan(), _inverseCovarianceMatrix.AsSpan());
                return Unsafe.As<double, T>(ref dist);
            }

            if (typeof(T) == typeof(float))
            {
                float dist = (float)ComputeQuadraticFloat(a.AsSpan(), b.AsSpan(), _inverseCovarianceMatrix.AsSpan());
                return Unsafe.As<float, T>(ref dist);
            }
        }

        // Compute difference vector: d = a - b
        var diff = Engine.Subtract(a, b);

        // Compute Σ^(-1) × (a - b)
        var temp = Engine.MatrixVectorMultiply(_inverseCovarianceMatrix, diff);

        // Compute (a - b)^T × temp
        T result = Engine.DotProduct(diff, temp);

        // Non-negative in exact arithmetic; rounding can leave it slightly below zero for (nearly) equal vectors.
        return Sqrt(MathHelper.Max(result, NumOps.Zero));
    }

    /// <summary>
    /// Computes the Mahalanobis distance from data, estimating the covariance matrix.
    /// </summary>
    /// <param name="data">The data matrix to estimate covariance from.</param>
    /// <exception cref="ArgumentException">Thrown if data has fewer samples than features.</exception>
    public void FitFromData(Matrix<T> data)
    {
        if (data.Rows < data.Columns)
        {
            throw new ArgumentException(
                $"Need at least as many samples ({data.Rows}) as features ({data.Columns}) " +
                "to estimate covariance matrix.");
        }

        // Compute mean and the (unbiased) covariance of the centered data: C = X_c^T X_c / (n - 1)
        var centered = ClusteringTensorOps.SubtractRow(data, ClusteringTensorOps.ColumnMeans(data));
        var scatter = Engine.TensorMatMul(Engine.TensorTranspose(centered), centered);
        var covariance = Engine.TensorDivideScalar(scatter, NumOps.FromDouble(data.Rows - 1));

        // Add small regularization for numerical stability
        var ridge = Engine.TensorMultiplyScalar(Engine.TensorEye<T>(data.Columns), NumericTolerance.Of<T>(1e-6));

        _inverseCovarianceMatrix = InvertMatrix(Engine.TensorAdd(covariance, ridge).ToMatrix());
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeRowPairs(Tensor<T> a, Tensor<T> b)
    {
        if (_inverseCovarianceMatrix is null)
        {
            return ClusteringTensorOps.RowEuclidean(a, b);
        }

        int d = a.Shape[1];
        if (_inverseCovarianceMatrix.Rows != d || _inverseCovarianceMatrix.Columns != d)
        {
            throw new ArgumentException(
                $"Inverse covariance matrix dimensions ({_inverseCovarianceMatrix.Rows}x{_inverseCovarianceMatrix.Columns}) " +
                $"must match vector length ({d}).");
        }

        // Row i of diff * (S^-1)^T is S^-1 (a_i - b_i); its dot with (a_i - b_i) is the squared distance.
        var diff = Engine.TensorSubtract(a, b);
        var inverseT = Engine.TensorTranspose(Tensor<T>.FromMatrix(_inverseCovarianceMatrix));
        var quadratic = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorMatMul(diff, inverseT), diff), new[] { 1 }, false);

        // A sum of signed products: for (nearly) equal rows rounding can leave it slightly negative, and sqrt of a
        // negative number is NaN. The exact value is non-negative (S^-1 is positive definite).
        return Engine.TensorSqrt(Engine.TensorMax(quadratic, NumOps.Zero));
    }

    private T ComputeEuclidean(Vector<T> a, Vector<T> b)
    {
        return VectorHelper.EuclideanDistance(a, b);
    }

    private bool CanUseDirectCpu()
    {
        return Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;
    }

    private static double ComputeQuadraticDouble(ReadOnlySpan<T> a, ReadOnlySpan<T> b, ReadOnlySpan<T> invCov)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref double ra = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
        ref double rb = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
        ref double rInv = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(invCov));

        double total = 0.0;
        int width = System.Numerics.Vector<double>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= width;

        for (int i = 0; i < n; i++)
        {
            double di = Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            if (di == 0.0) continue;

            ref double rowPtr = ref Unsafe.Add(ref rInv, i * n);
            double rowDot = 0.0;
            int j = 0;

            if (useSimd)
            {
                var vSum = System.Numerics.Vector<double>.Zero;
                int limit = n - width;
                for (; j <= limit; j += width)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ra, j)));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rb, j)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowPtr, j)));
                    vSum += vm * (va - vb);
                }
                for (int k = 0; k < width; k++)
                {
                    rowDot += vSum[k];
                }
            }

            for (; j < n; j++)
            {
                rowDot += Unsafe.Add(ref rowPtr, j) * (Unsafe.Add(ref ra, j) - Unsafe.Add(ref rb, j));
            }

            total += di * rowDot;
        }

        return total > 0.0 ? Math.Sqrt(total) : 0.0;
    }

    private static double ComputeQuadraticFloat(ReadOnlySpan<T> a, ReadOnlySpan<T> b, ReadOnlySpan<T> invCov)
    {
        int n = a.Length;
        if (n == 0) return 0.0;

        ref float ra = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
        ref float rb = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
        ref float rInv = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(invCov));

        double total = 0.0;
        int width = System.Numerics.Vector<float>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= width;

        for (int i = 0; i < n; i++)
        {
            double di = (double)Unsafe.Add(ref ra, i) - Unsafe.Add(ref rb, i);
            if (di == 0.0) continue;

            ref float rowPtr = ref Unsafe.Add(ref rInv, i * n);
            double rowDot = 0.0;
            int j = 0;

            if (useSimd)
            {
                var vSum = System.Numerics.Vector<float>.Zero;
                int limit = n - width;
                for (; j <= limit; j += width)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ra, j)));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rb, j)));
                    var vm = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowPtr, j)));
                    vSum += vm * (va - vb);
                }
                for (int k = 0; k < width; k++)
                {
                    rowDot += vSum[k];
                }
            }

            for (; j < n; j++)
            {
                rowDot += (double)Unsafe.Add(ref rowPtr, j) * ((double)Unsafe.Add(ref ra, j) - Unsafe.Add(ref rb, j));
            }

            total += di * rowDot;
        }

        return total > 0.0 ? Math.Sqrt(total) : 0.0;
    }

    private Matrix<T> InvertMatrix(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (CanUseDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return InvertMatrixDirectCpu(matrix);
        }

        var engine = Engine;

        // Augmented matrix [A | I]
        var augmented = engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(matrix), engine.TensorEye<T>(n) }, 1).ToMatrix();
        var ones = engine.Fill(n, NumOps.One);
        var tolerance = NumericTolerance.Of<T>(1e-10);

        // Gauss-Jordan elimination with partial pivoting, one whole-matrix update per column
        for (int col = 0; col < n; col++)
        {
            // Pivot: the largest |entry| of this column at or below the diagonal (first one on ties)
            var below = engine.Abs(augmented.GetColumn(col).GetSubVector(col, n - col));
            int maxRow = col + below.IndexOfMax();
            if (maxRow != col)
            {
                engine.SwapRows(augmented, col, maxRow);
            }

            // Every candidate below the tolerance means the matrix is singular
            if (engine.TensorCountNonzero(engine.TensorLessThan(below.AsTensor(), tolerance)) == below.Length)
            {
                throw new InvalidOperationException("Matrix is singular and cannot be inverted.");
            }

            // Scale pivot row
            var pivotRow = augmented.GetRow(col);
            var scaledRow = engine.Divide(pivotRow, engine.Sum(pivotRow.GetSubVector(col, 1)));
            engine.SetRow(augmented, col, scaledRow);

            // Eliminate the column from every other row: A -= f * scaledRow^T with f[col] = 0
            var factors = engine.Multiply(
                augmented.GetColumn(col), engine.Subtract(ones, Vector<T>.CreateStandardBasis(n, col)));
            augmented = engine.MatrixSubtract(augmented, engine.OuterProduct(factors, scaledRow));
        }

        // Extract inverse matrix
        return augmented.GetSubMatrix(0, n, n, n);
    }

    private static Matrix<T> InvertMatrixDirectCpu(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        var result = new Matrix<T>(n, n);
        if (n == 0) return result;

        int stride = 2 * n;
        var aug = new double[n * stride];
        var srcSpan = matrix.AsSpan();

        if (typeof(T) == typeof(double))
        {
            ref double rSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            for (int r = 0; r < n; r++)
            {
                int srcOff = r * n;
                int dstOff = r * stride;
                for (int c = 0; c < n; c++)
                {
                    aug[dstOff + c] = Unsafe.Add(ref rSrc, srcOff + c);
                }
                aug[dstOff + n + r] = 1.0;
            }
        }
        else
        {
            ref float rSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            for (int r = 0; r < n; r++)
            {
                int srcOff = r * n;
                int dstOff = r * stride;
                for (int c = 0; c < n; c++)
                {
                    aug[dstOff + c] = Unsafe.Add(ref rSrc, srcOff + c);
                }
                aug[dstOff + n + r] = 1.0;
            }
        }

        const double FloatPivotTolerance = 1e-6;
        const double DoublePivotTolerance = 1e-10;
        double tolerance = typeof(T) == typeof(float)
            ? FloatPivotTolerance
            : DoublePivotTolerance;

        for (int col = 0; col < n; col++)
        {
            int maxRow = col;
            double maxAbs = Math.Abs(aug[col * stride + col]);
            for (int r = col + 1; r < n; r++)
            {
                double absVal = Math.Abs(aug[r * stride + col]);
                if (absVal > maxAbs)
                {
                    maxAbs = absVal;
                    maxRow = r;
                }
            }

            if (maxAbs < tolerance)
            {
                throw new InvalidOperationException("Matrix is singular and cannot be inverted.");
            }

            if (maxRow != col)
            {
                int rowA = col * stride;
                int rowB = maxRow * stride;
                for (int c = col; c < stride; c++)
                {
                    (aug[rowA + c], aug[rowB + c]) = (aug[rowB + c], aug[rowA + c]);
                }
            }

            int pivotOff = col * stride;
            double invPivot = 1.0 / aug[pivotOff + col];
            aug[pivotOff + col] = 1.0;
            for (int c = col + 1; c < stride; c++)
            {
                aug[pivotOff + c] *= invPivot;
            }

            for (int r = 0; r < n; r++)
            {
                if (r == col) continue;
                int rOff = r * stride;
                double factor = aug[rOff + col];
                if (factor == 0.0) continue;
                aug[rOff + col] = 0.0;
                for (int c = col + 1; c < stride; c++)
                {
                    aug[rOff + c] -= factor * aug[pivotOff + c];
                }
            }
        }

        var dstSpan = result.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double rDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < n; r++)
            {
                int srcOff = r * stride + n;
                int dstOff = r * n;
                for (int c = 0; c < n; c++)
                {
                    Unsafe.Add(ref rDst, dstOff + c) = aug[srcOff + c];
                }
            }
        }
        else
        {
            ref float rDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < n; r++)
            {
                int srcOff = r * stride + n;
                int dstOff = r * n;
                for (int c = 0; c < n; c++)
                {
                    Unsafe.Add(ref rDst, dstOff + c) = (float)aug[srcOff + c];
                }
            }
        }

        return result;
    }
}
