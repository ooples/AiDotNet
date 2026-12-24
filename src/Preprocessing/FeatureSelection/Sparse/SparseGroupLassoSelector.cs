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

namespace AiDotNet.Preprocessing.FeatureSelection.Sparse;

/// <summary>
/// Sparse Group Lasso Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines Lasso (individual feature sparsity) with Group Lasso (group sparsity)
/// to select features that are both individually and group-wise important.
/// </para>
/// <para><b>For Beginners:</b> Sometimes features naturally come in groups
/// (like one-hot encoded categories or polynomial terms). This method can select
/// entire groups together while also selecting individual features within groups,
/// giving you the best of both worlds.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SparseGroupLassoSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly double _groupRatio;
    private readonly int[]? _groupIndices;

    // Proximal-gradient limits for the sparse group lasso fit
    private const int MaxIterations = 1000;
    private const double Tolerance = 1e-6;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public double GroupRatio => _groupRatio;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SparseGroupLassoSelector(
        int nFeaturesToSelect = 10,
        double alpha = 0.01,
        double groupRatio = 0.5,
        int[]? groupIndices = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (groupRatio < 0 || groupRatio > 1)
            throw new ArgumentException("Group ratio must be between 0 and 1.", nameof(groupRatio));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _groupRatio = groupRatio;
        _groupIndices = groupIndices;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SparseGroupLassoSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 1 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        // Normalize features: centre and divide by the sample standard deviation plus 1e-10
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = Engine.TensorAddScalar(Engine.TensorSqrt(
            SelectorTensorOps.ColumnMeanOfSquares(centered, n - 1)), PreprocessingTensorOps.Tolerance<T>(1e-10));
        var x = Engine.TensorDivide(centered, Engine.Reshape(std, new[] { 1, p }));
        var y = SelectorTensorOps.CenteredColumn(target);

        // Create groups (default: each feature is its own group)
        var groups = CreateGroups(p);

        // Sparse group lasso (Simon et al., 2013):
        // (1/2n) ||y - X b||^2 + alpha (1 - groupRatio) ||b||_1 + alpha groupRatio sum_g sqrt(p_g) ||b_g||_2
        var coefficients = SparseRegressionOps.SparseGroupElasticNet(x, y, groups,
            _alpha * (1 - _groupRatio), 0, _alpha * _groupRatio, MaxIterations, Tolerance);
        _coefficients = coefficients.ToVector();

        // Features with non-zero coefficients (|b| > 1e-10) by decreasing |b|, padded with the largest of the rest
        var magnitude = Engine.TensorAbs(coefficients);
        int nonZero = PreprocessingTensorOps.CountNonZero(Engine.TensorGreaterThan(magnitude, PreprocessingTensorOps.Tolerance<T>(1e-10)));
        int numToSelect = Math.Min(_nFeaturesToSelect, Math.Max(nonZero, 1));
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(magnitude, numToSelect);
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] uniqueGroups = ArrayPool<int>.Shared.Rent(p);
        int[] groupMap = ArrayPool<int>.Shared.Rent(p);
        int[] groupCounts = ArrayPool<int>.Shared.Rent(p);
        double[] groupThresh = ArrayPool<double>.Shared.Rent(p);
        double[] groupNormSq = ArrayPool<double>.Shared.Rent(p);

        double[] xStd = ArrayPool<double>.Shared.Rent(n * p);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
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
            int nGroups;
            if (_groupIndices is null || _groupIndices.Length != p)
            {
                nGroups = p;
                for (int j = 0; j < p; j++)
                {
                    groupMap[j] = j;
                    groupCounts[j] = 1;
                }
            }
            else
            {
                for (int j = 0; j < p; j++)
                    uniqueGroups[j] = _groupIndices[j];
                Array.Sort(uniqueGroups, 0, p);
                nGroups = 0;
                for (int j = 0; j < p; j++)
                {
                    if (nGroups == 0 || uniqueGroups[j] != uniqueGroups[nGroups - 1])
                        uniqueGroups[nGroups++] = uniqueGroups[j];
                }
                Array.Clear(groupCounts, 0, nGroups);
                for (int j = 0; j < p; j++)
                {
                    int gid = Array.BinarySearch(uniqueGroups, 0, nGroups, _groupIndices[j]);
                    groupMap[j] = gid;
                    groupCounts[gid]++;
                }
            }

            Array.Clear(xMeans, 0, p);
            Array.Clear(xInvStds, 0, p);
            Array.Clear(hessian, 0, p * p);
            Array.Clear(xty, 0, p);
            Array.Clear(coef, 0, p);
            Array.Clear(mom, 0, p);

            double invN = 1.0 / n;
            double invNm1 = 1.0 / (n - 1);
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
                xInvStds[j] = 1.0 / (Math.Sqrt(xInvStds[j] * invNm1) + 1e-10);

            for (int i = 0; i < n; i++)
            {
                int rowBase = i * p;
                double yi = yCentered[i];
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

            for (int j = 0; j < p; j++)
            {
                xty[j] *= invN;
                int hRow = j * p;
                for (int k = j; k < p; k++)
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
                double l1Thresh = step * _alpha * (1.0 - _groupRatio);
                double grpAlpha = _alpha * _groupRatio;
                for (int g = 0; g < nGroups; g++)
                    groupThresh[g] = step * grpAlpha * Math.Sqrt(groupCounts[g]);

                double t = 1.0;
                for (int iter = 0; iter < MaxIterations; iter++)
                {
                    ApplySparseGroupProxStep(hessian, xty, mom, next, groupMap, groupThresh, groupNormSq, p, nGroups, step, l1Thresh);

                    double maxChange = 0.0;
                    double tNext = 0.5 * (1.0 + Math.Sqrt(1.0 + 4.0 * t * t));
                    double beta = (t - 1.0) / tNext;
                    for (int j = 0; j < p; j++)
                    {
                        double diff = next[j] - coef[j];
                        double ch = Math.Abs(diff);
                        if (ch > maxChange) maxChange = ch;
                        mom[j] = next[j] + beta * diff;
                        coef[j] = next[j];
                    }
                    t = tNext;

                    if (maxChange < Tolerance)
                    {
                        ApplySparseGroupProxStep(hessian, xty, coef, next, groupMap, groupThresh, groupNormSq, p, nGroups, step, l1Thresh);
                        double maxRes = 0.0;
                        for (int j = 0; j < p; j++)
                        {
                            double r = Math.Abs(next[j] - coef[j]);
                            if (r > maxRes) maxRes = r;
                        }
                        if (maxRes < Tolerance)
                            break;
                    }
                }
            }

            int nonZero = 0;
            var coefVec = new Vector<T>(p);
            var coefSpan = coefVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = coef[j];
                    double ac = Math.Abs(c);
                    absScores[j] = ac;
                    if (ac > 1e-10) nonZero++;
                    Unsafe.Add(ref dstRef, j) = c;
                }
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                {
                    double c = coef[j];
                    double ac = Math.Abs(c);
                    absScores[j] = ac;
                    if (ac > 1e-10) nonZero++;
                    Unsafe.Add(ref dstRef, j) = (float)c;
                }
            }

            _coefficients = coefVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, Math.Max(nonZero, 1));
            _selectedIndices = SelectTopKIndicesSorted(absScores, p, Math.Min(numToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(uniqueGroups);
            ArrayPool<int>.Shared.Return(groupMap);
            ArrayPool<int>.Shared.Return(groupCounts);
            ArrayPool<double>.Shared.Return(groupThresh);
            ArrayPool<double>.Shared.Return(groupNormSq);
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(yCentered);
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

    private static void ApplySparseGroupProxStep(
        double[] hessian, double[] xty, double[] point, double[] dst,
        int[] groupMap, double[] groupThresh, double[] groupNormSq, int p, int nGroups, double step, double l1Thresh)
    {
        Array.Clear(groupNormSq, 0, nGroups);
        for (int j = 0; j < p; j++)
        {
            int hRow = j * p;
            double grad = -xty[j];
            for (int k = 0; k < p; k++)
                grad += hessian[hRow + k] * point[k];

            double v = point[j] - step * grad;
            double s = v > l1Thresh ? (v - l1Thresh) : (v < -l1Thresh ? (v + l1Thresh) : 0.0);
            dst[j] = s;
            groupNormSq[groupMap[j]] += s * s;
        }

        for (int g = 0; g < nGroups; g++)
        {
            double norm = Math.Sqrt(groupNormSq[g]);
            if (norm > groupThresh[g] && norm > 0.0)
                groupNormSq[g] = 1.0 - groupThresh[g] / norm;
            else
                groupNormSq[g] = 0.0;
        }

        for (int j = 0; j < p; j++)
            dst[j] *= groupNormSq[groupMap[j]];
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

    private int[] CreateGroups(int p)
    {
        if (_groupIndices is not null && _groupIndices.Length == p)
            return _groupIndices;

        // Default: each feature is its own group
        return Enumerable.Range(0, p).ToArray();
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
            throw new InvalidOperationException("SparseGroupLassoSelector has not been fitted.");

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
        throw new NotSupportedException("SparseGroupLassoSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SparseGroupLassoSelector has not been fitted.");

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
