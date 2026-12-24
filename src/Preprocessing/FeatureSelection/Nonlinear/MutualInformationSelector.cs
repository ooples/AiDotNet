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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Nonlinear;

/// <summary>
/// Mutual Information based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their mutual information with the target,
/// capturing both linear and nonlinear dependencies.
/// </para>
/// <para><b>For Beginners:</b> Mutual information measures how much knowing
/// one variable tells you about another. Unlike correlation, it detects
/// any type of relationship - linear, nonlinear, or complex. High MI means
/// the feature is strongly related to the target in some way.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MutualInformationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nBins;

    private Vector<T>? _miValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NBins => _nBins;
    public Vector<T>? MIValues => _miValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MutualInformationSelector(
        int nFeaturesToSelect = 10,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MutualInformationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        if (n == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        // Discretize every feature and the target into nBins equal-width bins over [min, max]
        // (numpy.histogram bins: the maximum joins the last bin; a constant column is one bin)
        var xBins = FeatureSelectionInformationOps.EqualWidthBinsExactRange(Tensor<T>.FromMatrix(data), _nBins);
        var yBins = FeatureSelectionInformationOps.EqualWidthBinsExactRange(
            Engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }), _nBins);

        // MI = sum p(x,y) * log2(p(x,y) / (p(x) * p(y))), non-negative
        var mi = FeatureSelectionInformationOps.MutualInformationBits<T>(xBins, _nBins, yBins, _nBins);
        _miValues = mi.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(mi, numToSelect);

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        int nBins = _nBins;
        int lastBin = nBins - 1;
        int jointSize = nBins * nBins;

        int[] yBins = ArrayPool<int>.Shared.Rent(n);
        int[] yCounts = ArrayPool<int>.Shared.Rent(nBins);
        int[] xCounts = ArrayPool<int>.Shared.Rent(nBins);
        int[] jointCounts = ArrayPool<int>.Shared.Rent(jointSize);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(yCounts, 0, nBins);
            double invN = 1.0 / n;
            double invLog2 = 1.0 / Math.Log(2.0);
            var miVec = new Vector<T>(p);
            var miSpan = miVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMin = Unsafe.Add(ref yRef, 0);
                double yMax = yMin;
                for (int i = 1; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
                double yRange = yMax - yMin;
                if (yRange <= 1e-10)
                {
                    for (int i = 0; i < n; i++) yBins[i] = 0;
                    yCounts[0] = n;
                }
                else
                {
                    double yScale = nBins / yRange;
                    for (int i = 0; i < n; i++)
                    {
                        int b = (int)((Unsafe.Add(ref yRef, i) - yMin) * yScale);
                        if (b > lastBin) b = lastBin;
                        else if (b < 0) b = 0;
                        yBins[i] = b;
                        yCounts[b]++;
                    }
                }

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(miSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    double xMin = Unsafe.Add(ref xRef, idx);
                    double xMax = xMin;
                    idx += p;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        if (v < xMin) xMin = v;
                        if (v > xMax) xMax = v;
                        idx += p;
                    }

                    double xRange = xMax - xMin;
                    if (xRange <= 1e-10 || yRange <= 1e-10)
                    {
                        scores[j] = 0.0;
                        Unsafe.Add(ref dstRef, j) = 0.0;
                        continue;
                    }

                    Array.Clear(xCounts, 0, nBins);
                    Array.Clear(jointCounts, 0, jointSize);
                    double xScale = nBins / xRange;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        int xb = (int)((Unsafe.Add(ref xRef, idx) - xMin) * xScale);
                        if (xb > lastBin) xb = lastBin;
                        else if (xb < 0) xb = 0;
                        xCounts[xb]++;
                        jointCounts[xb * nBins + yBins[i]]++;
                        idx += p;
                    }

                    double mi = ComputeMutualInformationBits(jointCounts, xCounts, yCounts, nBins, n, invN, invLog2);
                    scores[j] = mi;
                    Unsafe.Add(ref dstRef, j) = mi;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMin = Unsafe.Add(ref yRef, 0);
                double yMax = yMin;
                for (int i = 1; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < yMin) yMin = v;
                    if (v > yMax) yMax = v;
                }
                double yRange = yMax - yMin;
                if ((float)yRange <= 1e-10f)
                {
                    for (int i = 0; i < n; i++) yBins[i] = 0;
                    yCounts[0] = n;
                }
                else
                {
                    double yScale = nBins / yRange;
                    for (int i = 0; i < n; i++)
                    {
                        int b = (int)((Unsafe.Add(ref yRef, i) - yMin) * yScale);
                        if (b > lastBin) b = lastBin;
                        else if (b < 0) b = 0;
                        yBins[i] = b;
                        yCounts[b]++;
                    }
                }

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(miSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    double xMin = Unsafe.Add(ref xRef, idx);
                    double xMax = xMin;
                    idx += p;
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, idx);
                        if (v < xMin) xMin = v;
                        if (v > xMax) xMax = v;
                        idx += p;
                    }

                    double xRange = xMax - xMin;
                    if ((float)xRange <= 1e-10f || (float)yRange <= 1e-10f)
                    {
                        scores[j] = 0.0;
                        Unsafe.Add(ref dstRef, j) = 0.0f;
                        continue;
                    }

                    Array.Clear(xCounts, 0, nBins);
                    Array.Clear(jointCounts, 0, jointSize);
                    double xScale = nBins / xRange;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        int xb = (int)((Unsafe.Add(ref xRef, idx) - xMin) * xScale);
                        if (xb > lastBin) xb = lastBin;
                        else if (xb < 0) xb = 0;
                        xCounts[xb]++;
                        jointCounts[xb * nBins + yBins[i]]++;
                        idx += p;
                    }

                    double mi = ComputeMutualInformationBits(jointCounts, xCounts, yCounts, nBins, n, invN, invLog2);
                    scores[j] = mi;
                    Unsafe.Add(ref dstRef, j) = (float)mi;
                }
            }

            _miValues = miVec;
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = SelectTopKIndicesSorted(scores, p, numToSelect);
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(yBins);
            ArrayPool<int>.Shared.Return(yCounts);
            ArrayPool<int>.Shared.Return(xCounts);
            ArrayPool<int>.Shared.Return(jointCounts);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static double ComputeMutualInformationBits(int[] jointCounts, int[] xCounts, int[] yCounts, int nBins, int n, double invN, double invLog2)
    {
        double mi = 0.0;
        double nd = n;
        for (int xb = 0; xb < nBins; xb++)
        {
            int cx = xCounts[xb];
            if (cx == 0) continue;
            int rowBase = xb * nBins;
            for (int yb = 0; yb < nBins; yb++)
            {
                int cxy = jointCounts[rowBase + yb];
                if (cxy == 0) continue;
                int cy = yCounts[yb];
                double pxy = cxy * invN;
                mi += pxy * Math.Log((cxy * nd) / ((double)cx * cy)) * invLog2;
            }
        }
        return mi > 0.0 ? mi : 0.0;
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
            throw new InvalidOperationException("MutualInformationSelector has not been fitted.");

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
        throw new NotSupportedException("MutualInformationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MutualInformationSelector has not been fitted.");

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
