using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.DimensionalityReduction;

/// <summary>
/// Truncated Singular Value Decomposition for dimensionality reduction.
/// </summary>
/// <remarks>
/// <para>
/// TruncatedSVD performs dimensionality reduction by computing the truncated
/// singular value decomposition. Unlike PCA, it does not center the data,
/// making it suitable for sparse matrices (e.g., TF-IDF from text).
/// </para>
/// <para>
/// Also known as Latent Semantic Analysis (LSA) when applied to document-term matrices.
/// </para>
/// <para><b>For Beginners:</b> SVD is similar to PCA but:
/// - Doesn't center the data (preserves sparsity in sparse matrices)
/// - Can be more memory-efficient for large sparse datasets
/// - Often used for text analysis (finding hidden topics in documents)
///
/// Example: In text analysis, TruncatedSVD can find that "car" and "automobile"
/// are related even if they never appear together in the same document.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.DimensionReducer)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TruncatedSVD<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int _nComponents;
    private readonly int _randomState;
    private readonly int _nIterations;

    // Fitted parameters
    private Matrix<T>? _components; // Right singular vectors (V^T)
    private Vector<T>? _singularValues;
    private Vector<T>? _explainedVariance;
    private Vector<T>? _explainedVarianceRatio;
    private int _nFeaturesIn;

    /// <summary>
    /// Gets the number of components.
    /// </summary>
    public int NComponents => _nComponents;

    /// <summary>
    /// Gets the number of iterations for randomized SVD.
    /// </summary>
    public int NIterations => _nIterations;

    /// <summary>
    /// Gets the components (right singular vectors).
    /// </summary>
    public Matrix<T>? Components => _components;

    /// <summary>
    /// Gets the singular values.
    /// </summary>
    public Vector<T>? SingularValues => _singularValues;

    /// <summary>
    /// Gets the explained variance for each component.
    /// </summary>
    public Vector<T>? ExplainedVariance => _explainedVariance;

    /// <summary>
    /// Gets the explained variance ratio for each component.
    /// </summary>
    public Vector<T>? ExplainedVarianceRatio => _explainedVarianceRatio;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="TruncatedSVD{T}"/>.
    /// </summary>
    /// <param name="nComponents">Number of components to keep. Defaults to 2.</param>
    /// <param name="nIterations">Iteration budget kept for API compatibility (the decomposition is exact). Defaults to 5.</param>
    /// <param name="randomState">Random seed for reproducibility. Defaults to 0.</param>
    /// <param name="columnIndices">The column indices to use, or null for all columns.</param>
    public TruncatedSVD(
        int nComponents = 2,
        int nIterations = 5,
        int randomState = 0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nComponents < 1)
        {
            throw new ArgumentException("Number of components must be at least 1.", nameof(nComponents));
        }

        if (nIterations < 1)
        {
            throw new ArgumentException("Number of iterations must be at least 1.", nameof(nIterations));
        }

        _nComponents = nComponents;
        _randomState = randomState;
        _nIterations = nIterations;
    }

    /// <summary>
    /// Fits TruncatedSVD by computing singular value decomposition.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        var engine = Engine;
        _nFeaturesIn = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        int k = Math.Min(_nComponents, Math.Min(n, p));

        if (typeof(T) == typeof(double)
            && engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && n > 0 && p > 0)
        {
            FitCoreDouble(data, n, p, k);
            return;
        }

        var x = Tensor<T>.FromMatrix(data);

        // Right singular vectors are the eigenvectors of X^T X; the singular values are sqrt(eigenvalues)
        var gram = DimensionalityReductionOps.TransposeMatMul(x, x);
        // Components signed like scikit-learn's svd_flip(u_based_decision=False): largest-magnitude entry positive
        var (eigenvalues, eigenvectors) = DimensionalityReductionOps.SymmetricEigen(gram, descending: true);
        var squaredSingularValues = engine.TensorClampMin(engine.TensorNarrow(eigenvalues, 0, 0, k), NumOps.Zero);
        var components = engine.TensorTranspose(DimensionalityReductionOps.FirstColumns(eigenvectors, k));

        // As scikit-learn: explained_variance_ = var(X V^T, axis=0) and the ratio is over var(X, axis=0).sum()
        // (population variances, the data itself is not centred)
        var projected = DimensionalityReductionOps.MatMulTranspose(x, components);
        var explainedVariance = ColumnVariances(projected);
        T totalVariance = engine.TensorSum(ColumnVariances(x));
        var explainedVarianceRatio = NumOps.GreaterThan(totalVariance, DimensionalityReductionOps.Tolerance<T>(1e-10))
            ? engine.TensorDivideScalar(explainedVariance, totalVariance)
            : new Tensor<T>(new[] { k });

        _components = components.ToMatrix();
        _singularValues = engine.TensorSqrt(squaredSingularValues).ToVector();
        _explainedVariance = explainedVariance.ToVector();
        _explainedVarianceRatio = explainedVarianceRatio.ToVector();
    }

    private void FitCoreDouble(Matrix<T> data, int n, int p, int k)
    {
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        int simdWidth = System.Numerics.Vector<double>.Count;

        var gram = new double[checked(p * p)];
        double[] colMeans = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(colMeans, 0, p);
            ref double mRef = ref colMeans[0];
            ref double gRef = ref gram[0];

            // Pass 1: accumulate column means and upper-triangle Gram matrix X^T X
            for (int r = 0; r < n; r++)
            {
                int rowOff = r * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)), m + v);
                }
                for (; j < p; j++)
                {
                    Unsafe.Add(ref mRef, j) += Unsafe.Add(ref src, rowOff + j);
                }

                for (int i = 0; i < p; i++)
                {
                    double ri = Unsafe.Add(ref src, rowOff + i);
                    var vRi = new System.Numerics.Vector<double>(ri);
                    int gOff = i * p;
                    int col = i;
                    for (; col <= p - simdWidth; col += simdWidth)
                    {
                        var rk = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + col)));
                        var gk = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, gOff + col)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, gOff + col)), gk + vRi * rk);
                    }
                    for (; col < p; col++)
                    {
                        Unsafe.Add(ref gRef, gOff + col) += ri * Unsafe.Add(ref src, rowOff + col);
                    }
                }
            }

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
            {
                Unsafe.Add(ref mRef, j) *= invN;
            }

            for (int i = 0; i < p; i++)
            {
                for (int j = i + 1; j < p; j++)
                {
                    Unsafe.Add(ref gRef, j * p + i) = Unsafe.Add(ref gRef, i * p + j);
                }
            }

            var (eigenvalues, eigenvectors) = DimensionalityReductionOps.SymmetricEigen(
                new Tensor<double>(gram, new[] { p, p }), descending: true);

            var compMat = new Matrix<T>(k, p);
            var svVec = new Vector<T>(k);
            ref double compRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(compMat.AsWritableSpan()));
            ref double svRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svVec.AsWritableSpan()));
            var evSpan = eigenvalues.AsSpan();
            var evecSpan = eigenvectors.AsSpan();

            for (int c = 0; c < k; c++)
            {
                double ev = evSpan[c];
                Unsafe.Add(ref svRef, c) = ev > 0.0 ? Math.Sqrt(ev) : 0.0;
                int compOff = c * p;
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref compRef, compOff + j) = evecSpan[j * p + c];
                }
            }

            // Compute mean of projected columns: meanProj[c] = dot(colMeans, comp[c])
            double[] projMeans = ArrayPool<double>.Shared.Rent(k);
            double[] projVar = ArrayPool<double>.Shared.Rent(k);
            try
            {
                Array.Clear(projVar, 0, k);
                for (int c = 0; c < k; c++)
                {
                    double sum = 0.0;
                    int compOff = c * p;
                    for (int j = 0; j < p; j++)
                    {
                        sum += Unsafe.Add(ref mRef, j) * Unsafe.Add(ref compRef, compOff + j);
                    }
                    projMeans[c] = sum;
                }

                // Pass 2: compute totalVariance of X and explainedVariance of X * V^T without allocating [n, k]
                double totalVarSum = 0.0;
                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    var vTot = System.Numerics.Vector<double>.Zero;
                    int j = 0;
                    for (; j <= p - simdWidth; j += simdWidth)
                    {
                        var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                        var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                        var d = v - m;
                        vTot += d * d;
                    }
                    for (int lane = 0; lane < simdWidth; lane++) totalVarSum += vTot[lane];
                    for (; j < p; j++)
                    {
                        double d = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref mRef, j);
                        totalVarSum += d * d;
                    }

                    for (int c = 0; c < k; c++)
                    {
                        int compOff = c * p;
                        var vDot = System.Numerics.Vector<double>.Zero;
                        int col = 0;
                        for (; col <= p - simdWidth; col += simdWidth)
                        {
                            var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + col)));
                            var cv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref compRef, compOff + col)));
                            vDot += xv * cv;
                        }
                        double dot = 0.0;
                        for (int lane = 0; lane < simdWidth; lane++) dot += vDot[lane];
                        for (; col < p; col++)
                        {
                            dot += Unsafe.Add(ref src, rowOff + col) * Unsafe.Add(ref compRef, compOff + col);
                        }
                        double pd = dot - projMeans[c];
                        projVar[c] += pd * pd;
                    }
                }

                double totalVariance = totalVarSum * invN;
                var evVec = new Vector<T>(k);
                var evrVec = new Vector<T>(k);
                ref double evOutRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(evVec.AsWritableSpan()));
                ref double evrOutRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(evrVec.AsWritableSpan()));
                bool hasTotalVar = totalVariance > 1e-10;
                double invTotalVar = hasTotalVar ? 1.0 / totalVariance : 0.0;

                for (int c = 0; c < k; c++)
                {
                    double v = projVar[c] * invN;
                    Unsafe.Add(ref evOutRef, c) = v;
                    Unsafe.Add(ref evrOutRef, c) = hasTotalVar ? v * invTotalVar : 0.0;
                }

                _components = compMat;
                _singularValues = svVec;
                _explainedVariance = evVec;
                _explainedVarianceRatio = evrVec;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(projMeans);
                ArrayPool<double>.Shared.Return(projVar);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colMeans);
        }
    }

    /// <summary>Population (ddof = 0) variance of every column of a [n, p] tensor.</summary>
    private Tensor<T> ColumnVariances(Tensor<T> x)
    {
        var centered = DimensionalityReductionOps.SubtractRow(x, DimensionalityReductionOps.ColumnMeans(x));
        return Engine.ReduceMean(Engine.TensorSquare(centered), new[] { 0 }, false);
    }

    /// <summary>
    /// Transforms the data by projecting onto singular vectors.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_components is null)
        {
            throw new InvalidOperationException("TruncatedSVD has not been fitted.");
        }

        if (typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _components.Rows;
            var result = new Matrix<T>(n, k);
            if (n == 0 || k == 0 || p == 0) return result;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double comp = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_components.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            int simdWidth = System.Numerics.Vector<double>.Count;

            for (int r = 0; r < n; r++)
            {
                int rowOff = r * p;
                int dstOff = r * k;
                for (int c = 0; c < k; c++)
                {
                    int compOff = c * p;
                    var vDot = System.Numerics.Vector<double>.Zero;
                    int j = 0;
                    for (; j <= p - simdWidth; j += simdWidth)
                    {
                        var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                        var cv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref comp, compOff + j)));
                        vDot += xv * cv;
                    }
                    double dot = 0.0;
                    for (int lane = 0; lane < simdWidth; lane++) dot += vDot[lane];
                    for (; j < p; j++)
                    {
                        dot += Unsafe.Add(ref src, rowOff + j) * Unsafe.Add(ref comp, compOff + j);
                    }
                    Unsafe.Add(ref dst, dstOff + c) = dot;
                }
            }
            return result;
        }

        return DimensionalityReductionOps.MatMulTranspose(Tensor<T>.FromMatrix(data), Tensor<T>.FromMatrix(_components)).ToMatrix();
    }

    /// <summary>
    /// Transforms data back to original space.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>Data in original feature space.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_components is null)
        {
            throw new InvalidOperationException("TruncatedSVD has not been fitted.");
        }

        int k = _components.Rows;
        if (typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            int n = data.Rows;
            int inCols = data.Columns;
            int p = _components.Columns;
            var result = new Matrix<T>(n, p);
            if (n == 0 || p == 0 || k == 0) return result;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double comp = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_components.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            int simdWidth = System.Numerics.Vector<double>.Count;
            int useK = Math.Min(k, inCols);

            for (int r = 0; r < n; r++)
            {
                int srcOff = r * inCols;
                int dstOff = r * p;
                for (int c = 0; c < useK; c++)
                {
                    double s = Unsafe.Add(ref src, srcOff + c);
                    var vS = new System.Numerics.Vector<double>(s);
                    int compOff = c * p;
                    int j = 0;
                    for (; j <= p - simdWidth; j += simdWidth)
                    {
                        var cv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref comp, compOff + j)));
                        var dv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, dstOff + j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, dstOff + j)), dv + vS * cv);
                    }
                    for (; j < p; j++)
                    {
                        Unsafe.Add(ref dst, dstOff + j) += s * Unsafe.Add(ref comp, compOff + j);
                    }
                }
            }
            return result;
        }

        var scores = DimensionalityReductionOps.FirstColumns(Tensor<T>.FromMatrix(data), k);
        return Engine.TensorMatMul(scores, Tensor<T>.FromMatrix(_components)).ToMatrix();
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        int k = _components?.Rows ?? _nComponents;
        var names = new string[k];
        for (int i = 0; i < k; i++)
        {
            names[i] = $"Component{i + 1}";
        }
        return names;
    }
}
