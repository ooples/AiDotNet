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

namespace AiDotNet.Preprocessing.FeatureSelection.Sparsity;

/// <summary>
/// Elastic Net based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features using Elastic Net regularization, which combines
/// L1 and L2 penalties for better stability with correlated features.
/// </para>
/// <para><b>For Beginners:</b> Elastic Net combines Lasso (L1) and Ridge (L2)
/// penalties. L1 selects features by zeroing coefficients; L2 groups correlated
/// features together. The mix gives stable feature selection even when features
/// are correlated, which pure Lasso struggles with.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ElasticNetSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly double _l1Ratio;
    private readonly int _maxIterations;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public double L1Ratio => _l1Ratio;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ElasticNetSelector(
        int nFeaturesToSelect = 10,
        double alpha = 0.1,
        double l1Ratio = 0.5,
        int maxIterations = 1000,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (alpha < 0)
            throw new ArgumentException("Alpha must be non-negative.", nameof(alpha));
        if (l1Ratio < 0 || l1Ratio > 1)
            throw new ArgumentException("L1 ratio must be between 0 and 1.", nameof(l1Ratio));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _l1Ratio = l1Ratio;
        _maxIterations = maxIterations;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ElasticNetSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Standardize features (population std, 1 for a constant column)
        var x = SelectorTensorOps.StandardizeColumns(Tensor<T>.FromMatrix(data));
        var y = Engine.Reshape(Tensor<T>.FromVector(target), new[] { data.Rows, 1 });

        // Elastic net (scikit-learn ElasticNet objective
        // (1/2n) ||y - X b||^2 + alpha l1Ratio ||b||_1 + alpha (1 - l1Ratio) / 2 ||b||^2)
        var coefficients = SparseRegressionOps.SparseGroupElasticNet(x, y, Enumerable.Range(0, p).ToArray(),
            _alpha * _l1Ratio, _alpha * (1 - _l1Ratio), 0, _maxIterations, 1e-6);
        _coefficients = coefficients.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(
            Engine.TensorAbs(coefficients), Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] xStd = ArrayPool<double>.Shared.Rent(n * p);
        double[] xMeans = ArrayPool<double>.Shared.Rent(p);
        double[] xInvStds = ArrayPool<double>.Shared.Rent(p);
        double[] hessian = ArrayPool<double>.Shared.Rent(p * p);
        double[] xty = ArrayPool<double>.Shared.Rent(p);
        double[] coef = ArrayPool<double>.Shared.Rent(p);
        double[] mom = ArrayPool<double>.Shared.Rent(p);
        double[] next = ArrayPool<double>.Shared.Rent(p);
        double[] eigVec = ArrayPool<double>.Shared.Rent(p);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(xMeans, 0, p);
            Array.Clear(xInvStds, 0, p);
            Array.Clear(hessian, 0, p * p);
            Array.Clear(xty, 0, p);
            Array.Clear(coef, 0, p);
            Array.Clear(mom, 0, p);

            double invN = 1.0 / n;

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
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
                    double yi = Unsafe.Add(ref yRef, i);
                    for (int j = 0; j < p; j++)
                    {
                        double xij = xStd[rowBase + j] * xInvStds[j];
                        xStd[rowBase + j] = xij;
                        xty[j] += xij * yi;
                    }

                    for (int j = 0; j < p; j++)
                    {
                        double xij = xStd[rowBase + j];
                        int hRow = j * p;
                        for (int k = j; k < p; k++)
                            hessian[hRow + k] += xij * xStd[rowBase + k];
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                        xMeans[j] += Unsafe.Add(ref xRef, rowBase + j);
                }
                for (int j = 0; j < p; j++)
                    xMeans[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int rowBase = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowBase + j) - xMeans[j];
                        xStd[rowBase + j] = dx;
                        xInvStds[j] += dx * dx;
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
                    double yi = Unsafe.Add(ref yRef, i);
                    for (int j = 0; j < p; j++)
                    {
                        double xij = xStd[rowBase + j] * xInvStds[j];
                        xStd[rowBase + j] = xij;
                        xty[j] += xij * yi;
                    }

                    for (int j = 0; j < p; j++)
                    {
                        double xij = xStd[rowBase + j];
                        int hRow = j * p;
                        for (int k = j; k < p; k++)
                            hessian[hRow + k] += xij * xStd[rowBase + k];
                    }
                }
            }

            double l1 = _alpha * _l1Ratio;
            double l2 = _alpha * (1.0 - _l1Ratio);

            for (int j = 0; j < p; j++)
            {
                xty[j] *= invN;
                int hRow = j * p;
                hessian[hRow + j] = hessian[hRow + j] * invN + l2;
                for (int k = j + 1; k < p; k++)
                {
                    double h = hessian[hRow + k] * invN;
                    hessian[hRow + k] = h;
                    hessian[k * p + j] = h;
                }
            }

            double lipschitz = EstimateLargestEigenvalue(hessian, eigVec, next, p);
            if (lipschitz > 0.0)
            {
                double step = 1.0 / (lipschitz * (1.0 + 1e-10));
                double l1Thresh = step * l1;
                const double tol = 1e-6;
                double t = 1.0;

                for (int iter = 0; iter < _maxIterations; iter++)
                {
                    double maxChange = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        int hRow = j * p;
                        double grad = -xty[j];
                        for (int k = 0; k < p; k++)
                            grad += hessian[hRow + k] * mom[k];

                        double v = mom[j] - step * grad;
                        double nv = v > l1Thresh ? (v - l1Thresh) : (v < -l1Thresh ? (v + l1Thresh) : 0.0);
                        next[j] = nv;
                        double ch = Math.Abs(nv - coef[j]);
                        if (ch > maxChange) maxChange = ch;
                    }

                    double tNext = 0.5 * (1.0 + Math.Sqrt(1.0 + 4.0 * t * t));
                    double beta = (t - 1.0) / tNext;
                    for (int j = 0; j < p; j++)
                    {
                        mom[j] = next[j] + beta * (next[j] - coef[j]);
                        coef[j] = next[j];
                    }
                    t = tNext;

                    if (maxChange < tol)
                    {
                        double maxRes = 0.0;
                        for (int j = 0; j < p; j++)
                        {
                            int hRow = j * p;
                            double grad = -xty[j];
                            for (int k = 0; k < p; k++)
                                grad += hessian[hRow + k] * coef[k];

                            double v = coef[j] - step * grad;
                            double pv = v > l1Thresh ? (v - l1Thresh) : (v < -l1Thresh ? (v + l1Thresh) : 0.0);
                            double r = Math.Abs(pv - coef[j]);
                            if (r > maxRes) maxRes = r;
                        }
                        if (maxRes < tol)
                            break;
                    }
                }
            }

            var coefVec = new Vector<T>(p);
            var coefSpan = coefVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = coef[j];
                    absScores[j] = Math.Abs(c);
                    Unsafe.Add(ref dstRef, j) = c;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = coef[j];
                    absScores[j] = Math.Abs(c);
                    Unsafe.Add(ref dstRef, j) = (float)c;
                }
            }

            _coefficients = coefVec;
            _selectedIndices = SelectTopKIndicesSorted(absScores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(xMeans);
            ArrayPool<double>.Shared.Return(xInvStds);
            ArrayPool<double>.Shared.Return(hessian);
            ArrayPool<double>.Shared.Return(xty);
            ArrayPool<double>.Shared.Return(coef);
            ArrayPool<double>.Shared.Return(mom);
            ArrayPool<double>.Shared.Return(next);
            ArrayPool<double>.Shared.Return(eigVec);
            ArrayPool<double>.Shared.Return(absScores);
        }
    }

    private static double EstimateLargestEigenvalue(double[] h, double[] v, double[] w, int p)
    {
        double invSqrtP = 1.0 / Math.Sqrt(p);
        for (int i = 0; i < p; i++)
            v[i] = invSqrtP;

        double prevLambda = 0.0;
        for (int iter = 0; iter < 80; iter++)
        {
            double normSq = 0.0;
            double rayleigh = 0.0;
            for (int i = 0; i < p; i++)
            {
                int row = i * p;
                double sum = 0.0;
                for (int k = 0; k < p; k++)
                    sum += h[row + k] * v[k];
                w[i] = sum;
                normSq += sum * sum;
                rayleigh += v[i] * sum;
            }

            double norm = Math.Sqrt(normSq);
            if (norm <= 1e-14)
                return 0.0;

            double invNorm = 1.0 / norm;
            for (int i = 0; i < p; i++)
                v[i] = w[i] * invNorm;

            if (iter > 4 && Math.Abs(rayleigh - prevLambda) <= 1e-12 * Math.Max(1.0, Math.Abs(rayleigh)))
                return rayleigh;
            prevLambda = rayleigh;
        }

        return prevLambda;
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
            throw new InvalidOperationException("ElasticNetSelector has not been fitted.");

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
        throw new NotSupportedException("ElasticNetSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ElasticNetSelector has not been fitted.");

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
