using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Regression;

/// <summary>
/// Mutual Information for regression-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Mutual Information Regression estimates the mutual information between each
/// continuous feature and a continuous target. Unlike correlation, MI can capture
/// non-linear dependencies between variables.
/// </para>
/// <para><b>For Beginners:</b> While correlation only finds straight-line relationships,
/// mutual information can detect any pattern where knowing one value tells you about
/// another. This is useful for finding features with curved or complex relationships
/// to your target that linear methods would miss.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MutualInfoRegression<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nNeighbors;
    private readonly int? _randomState;

    private Vector<T>? _miScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NNeighbors => _nNeighbors;
    public Vector<T>? MIScores => _miScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MutualInfoRegression(
        int nFeaturesToSelect = 10,
        int nNeighbors = 3,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nNeighbors = nNeighbors;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MutualInfoRegression requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (!_randomState.HasValue
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        // Kraskov et al. (2004) estimator on unit-variance features and target, as
        // sklearn.feature_selection.mutual_info_regression; the random state seeds its tie-breaking noise (none
        // without one, which keeps the estimate deterministic)
        var scores = StatisticalTestHelper.MutualInfoRegression(data, target, _nNeighbors, _randomState);
        _miScores = scores;
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(
            FilterStatisticTensorOps.AsTensor(scores), Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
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
            throw new InvalidOperationException("MutualInfoRegression has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (n <= _nNeighbors || p == 0)
        {
            _miScores = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        const double EulerGamma = 0.57721566490153286060651209;
        bool isDouble = typeof(T) == typeof(double);
        int kNeighbors = _nNeighbors;

        double[] digamma = ArrayPool<double>.Shared.Rent(n);
        double[] ys = ArrayPool<double>.Shared.Rent(n);
        double[] xs = ArrayPool<double>.Shared.Rent(n);
        double[] topK = ArrayPool<double>.Shared.Rent(kNeighbors);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            double harmonic = 0.0;
            digamma[0] = -EulerGamma;
            for (int m = 1; m < n; m++)
            {
                harmonic += 1.0 / m;
                digamma[m] = harmonic - EulerGamma;
            }

            double constant = digamma[n - 1] + digamma[kNeighbors - 1];
            double invN = 1.0 / n;
            double sqrtN = Math.Sqrt(n);

            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++) ys[i] = ySpan[i];
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++) ys[i] = ySpan[i];
            }
            ScaleToUnitStdInPlace(ys, n, sqrtN);

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                for (int i = 0; i < n; i++)
                {
                    xs[i] = isDouble
                        ? Unsafe.Add(ref xRefD, i * p + j)
                        : Unsafe.Add(ref xRefF, i * p + j);
                }
                ScaleToUnitStdInPlace(xs, n, sqrtN);

                double meanPsi = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double xi = xs[i];
                    double yi = ys[i];

                    // topK is a bounded max-heap of the k smallest distances seen so far; its root is the k-th smallest.
                    for (int t = 0; t < kNeighbors; t++)
                        topK[t] = double.PositiveInfinity;

                    for (int m = 0; m < n; m++)
                    {
                        if (m == i) continue;
                        double dx = Math.Abs(xi - xs[m]);
                        double dy = Math.Abs(yi - ys[m]);
                        double dist = dx > dy ? dx : dy;
                        if (dist < topK[0])
                        {
                            ReplaceMaxHeapRoot(topK, kNeighbors, dist);
                        }
                    }

                    double radius = topK[0];
                    int nx = 0;
                    int ny = 0;
                    for (int m = 0; m < n; m++)
                    {
                        if (m == i) continue;
                        if (Math.Abs(xi - xs[m]) < radius) nx++;
                        if (Math.Abs(yi - ys[m]) < radius) ny++;
                    }

                    meanPsi += (digamma[nx] + digamma[ny]) * invN;
                }

                double mi = constant - meanPsi;
                scores[j] = mi > 0.0 ? mi : 0.0;
            }

            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = scores[j];
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++) dst[j] = (float)scores[j];
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++)
                selected[k] = order[k];
            Array.Sort(selected);

            _miScores = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(digamma);
            ArrayPool<double>.Shared.Return(ys);
            ArrayPool<double>.Shared.Return(xs);
            ArrayPool<double>.Shared.Return(topK);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static void ReplaceMaxHeapRoot(double[] heap, int count, double value)
    {
        int i = 0;
        while (true)
        {
            int left = 2 * i + 1;
            if (left >= count) break;
            int right = left + 1;
            int largest = right < count && heap[right] > heap[left] ? right : left;
            if (!(heap[largest] > value)) break;
            heap[i] = heap[largest];
            i = largest;
        }

        heap[i] = value;
    }

    private static void ScaleToUnitStdInPlace(double[] values, int n, double sqrtN)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += values[i];
        double mean = sum / n;

        double largest = 0.0;
        for (int i = 0; i < n; i++)
        {
            double a = Math.Abs(values[i] - mean);
            if (a > largest) largest = a;
        }

        if (!(largest > 0.0)) return;

        double invLargest = 1.0 / largest;
        double sumSq = 0.0;
        for (int i = 0; i < n; i++)
        {
            double u = (values[i] - mean) * invLargest;
            sumSq += u * u;
        }

        double std = largest * (Math.Sqrt(sumSq) / sqrtN);
        if (std > 0.0)
        {
            double invStd = 1.0 / std;
            for (int i = 0; i < n; i++) values[i] *= invStd;
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        for (int c = 0; c < k; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)p)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices), $"Column index {selectedIndices[c]} is out of range [0, {p}).");
        }

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MutualInfoRegression does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MutualInfoRegression has not been fitted.");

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
