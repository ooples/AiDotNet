using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Regression;

/// <summary>
/// Ridge Regression Importance based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their coefficient magnitudes from ridge regression,
/// which handles multicollinearity well while preserving all features.
/// </para>
/// <para><b>For Beginners:</b> Ridge regression shrinks coefficients toward zero
/// but doesn't eliminate them. Features with larger coefficients after this
/// shrinkage are more important. Unlike Lasso, Ridge handles correlated features
/// gracefully by sharing importance among them.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RidgeImportanceSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RidgeImportanceSelector(
        int nFeaturesToSelect = 10,
        double alpha = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RidgeImportanceSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        // Standardize X (population std; near-constant columns keep scale 1) and centre y
        var x = SelectorTensorOps.StandardizeColumns(Tensor<T>.FromMatrix(data));
        var y = SelectorTensorOps.CenteredColumn(target);

        // Solve (X^T X + alpha I) beta = X^T y
        var coefficients = SelectorTensorOps.RidgeCoefficients(x, y, NumOps.FromDouble(_alpha));
        _coefficients = coefficients.ToVector();

        // Select features with largest coefficients
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(Engine.TensorAbs(coefficients), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] xStd = ArrayPool<double>.Shared.Rent(n * p);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] xMeans = ArrayPool<double>.Shared.Rent(p);
        double[] xInvStds = ArrayPool<double>.Shared.Rent(p);
        double[] gram = ArrayPool<double>.Shared.Rent(p * p);
        double[] rhs = ArrayPool<double>.Shared.Rent(p);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(xMeans, 0, p);
            Array.Clear(xInvStds, 0, p);
            Array.Clear(gram, 0, p * p);
            Array.Clear(rhs, 0, p);

            double invN = 1.0 / n;
            double yMean = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    yCentered[i] = Unsafe.Add(ref yRef, i) - yMean;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    yMean += Unsafe.Add(ref yRef, i);
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                yMean *= invN;
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    yCentered[i] = Unsafe.Add(ref yRef, i) - yMean;
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
                    }
                }
            }

            for (int j = 0; j < p; j++)
            {
                double s = Math.Sqrt(xInvStds[j] * invN);
                xInvStds[j] = s < 1e-10 ? 1.0 : (1.0 / s);
            }

            for (int i = 0; i < n; i++)
            {
                int rowBase = i * p;
                double yi = yCentered[i];
                for (int j = 0; j < p; j++)
                {
                    double xij = xStd[rowBase + j] * xInvStds[j];
                    xStd[rowBase + j] = xij;
                    rhs[j] += xij * yi;
                }

                for (int j = 0; j < p; j++)
                {
                    double xij = xStd[rowBase + j];
                    int gRow = j * p;
                    for (int k = j; k < p; k++)
                        gram[gRow + k] += xij * xStd[rowBase + k];
                }
            }

            for (int j = 0; j < p; j++)
            {
                int gRow = j * p;
                gram[gRow + j] += _alpha;
                for (int k = j + 1; k < p; k++)
                    gram[k * p + j] = gram[gRow + k];
            }

            // Solve symmetric system (X^T X + alpha I) beta = X^T y in-place via Cholesky or Gaussian elimination
            if (!TrySolveCholesky(gram, rhs, p))
                SolveGaussianElimination(gram, rhs, p);

            var coefVec = new Vector<T>(p);
            var coefSpan = coefVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = rhs[j];
                    absScores[j] = Math.Abs(c);
                    Unsafe.Add(ref dstRef, j) = c;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    float cf = (float)rhs[j];
                    absScores[j] = Math.Abs(cf);
                    Unsafe.Add(ref dstRef, j) = cf;
                }
            }

            _coefficients = coefVec;
            _selectedIndices = SelectTopKIndicesSorted(absScores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xMeans);
            ArrayPool<double>.Shared.Return(xInvStds);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(rhs);
            ArrayPool<double>.Shared.Return(absScores);
        }
    }

    private static bool TrySolveCholesky(double[] a, double[] b, int p)
    {
        double[] l = ArrayPool<double>.Shared.Rent(p * p);
        try
        {
            Array.Clear(l, 0, p * p);
            for (int i = 0; i < p; i++)
            {
                int iRow = i * p;
                for (int j = 0; j <= i; j++)
                {
                    int jRow = j * p;
                    double sum = a[iRow + j];
                    for (int k = 0; k < j; k++)
                        sum -= l[iRow + k] * l[jRow + k];

                    if (i == j)
                    {
                        double diagOrig = a[iRow + i];
                        if (sum <= 0.0 || sum <= 1e-14 * diagOrig)
                            return false;
                        l[iRow + j] = Math.Sqrt(sum);
                    }
                    else
                    {
                        l[iRow + j] = sum / l[jRow + j];
                    }
                }
            }

            // Forward substitution L y = b
            for (int i = 0; i < p; i++)
            {
                int iRow = i * p;
                double sum = b[i];
                for (int k = 0; k < i; k++)
                    sum -= l[iRow + k] * b[k];
                b[i] = sum / l[iRow + i];
            }

            // Backward substitution L^T x = y
            for (int i = p - 1; i >= 0; i--)
            {
                double sum = b[i];
                for (int k = i + 1; k < p; k++)
                    sum -= l[k * p + i] * b[k];
                b[i] = sum / l[i * p + i];
            }

            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(l);
        }
    }

    private static void SolveGaussianElimination(double[] a, double[] b, int p)
    {
        double[] diagScales = ArrayPool<double>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++)
                diagScales[i] = Math.Abs(a[i * p + i]);

            for (int col = 0; col < p; col++)
            {
                int pivot = col;
                double maxAbs = Math.Abs(a[col * p + col]);
                for (int r = col + 1; r < p; r++)
                {
                    double av = Math.Abs(a[r * p + col]);
                    if (av > maxAbs)
                    {
                        maxAbs = av;
                        pivot = r;
                    }
                }

                if (pivot != col)
                {
                    int pRow = pivot * p;
                    int cRow = col * p;
                    for (int k = col; k < p; k++)
                    {
                        double tmp = a[cRow + k];
                        a[cRow + k] = a[pRow + k];
                        a[pRow + k] = tmp;
                    }
                    double tb = b[col];
                    b[col] = b[pivot];
                    b[pivot] = tb;
                }

                double diag = a[col * p + col];
                double tol = 1e-14 * diagScales[col];
                if (diag == 0.0 || Math.Abs(diag) < tol)
                    continue;

                double invDiag = 1.0 / diag;
                for (int r = col + 1; r < p; r++)
                {
                    int rRow = r * p;
                    double factor = a[rRow + col] * invDiag;
                    int cRow = col * p;
                    for (int k = col + 1; k < p; k++)
                        a[rRow + k] -= factor * a[cRow + k];
                    b[r] -= factor * b[col];
                }
            }

            for (int i = p - 1; i >= 0; i--)
            {
                int iRow = i * p;
                double sum = b[i];
                for (int k = i + 1; k < p; k++)
                    sum -= a[iRow + k] * b[k];
                double diag = a[iRow + i];
                double tol = 1e-14 * diagScales[i];
                b[i] = (diag != 0.0 && Math.Abs(diag) > tol) ? (sum / diag) : 0.0;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(diagScales);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        if (k <= 0)
            return [];

        if (k >= p)
        {
            var all = new int[p];
            for (int i = 0; i < p; i++)
                all[i] = i;
            return all;
        }

        var heap = new int[k];
        for (int i = 0; i < k; i++)
            heap[i] = i;

        for (int i = (k >> 1) - 1; i >= 0; i--)
            SiftDownWorst(heap, scores, k, i);

        for (int j = k; j < p; j++)
        {
            if (IsBetter(scores[j], j, scores[heap[0]], heap[0]))
            {
                heap[0] = j;
                SiftDownWorst(heap, scores, k, 0);
            }
        }

        Array.Sort(heap);
        return heap;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsBetter(double scoreA, int idxA, double scoreB, int idxB)
    {
        if (double.IsNaN(scoreA))
            return double.IsNaN(scoreB) && idxA < idxB;
        if (double.IsNaN(scoreB))
            return true;
        return scoreA > scoreB || (scoreA == scoreB && idxA < idxB);
    }

    private static void SiftDownWorst(int[] heap, double[] scores, int size, int pos)
    {
        int item = heap[pos];
        double itemScore = scores[item];
        int half = size >> 1;

        while (pos < half)
        {
            int child = (pos << 1) + 1;
            int right = child + 1;
            if (right < size && IsBetter(scores[heap[child]], heap[child], scores[heap[right]], heap[right]))
                child = right;

            if (IsBetter(scores[heap[child]], heap[child], itemScore, item))
                break;

            heap[pos] = heap[child];
            pos = child;
        }

        heap[pos] = item;
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RidgeImportanceSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("RidgeImportanceSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RidgeImportanceSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
