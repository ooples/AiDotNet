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

namespace AiDotNet.Preprocessing.FeatureSelection.Robust;

/// <summary>
/// Trimmed Mean-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses trimmed statistics (removing extreme values) to compute robust feature
/// importance scores that are less affected by outliers.
/// </para>
/// <para><b>For Beginners:</b> When computing feature statistics, extreme values
/// (outliers) can skew results. Trimmed mean cuts off the highest and lowest
/// values before computing, giving you a more reliable picture of typical feature
/// behavior without outlier influence.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TrimmedMeanSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _trimProportion;

    private Vector<T>? _trimmedVariances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double TrimProportion => _trimProportion;
    public Vector<T>? TrimmedVariances => _trimmedVariances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public TrimmedMeanSelector(
        int nFeaturesToSelect = 10,
        double trimProportion = 0.1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (trimProportion < 0 || trimProportion >= 0.5)
            throw new ArgumentException("Trim proportion must be between 0 and 0.5.", nameof(trimProportion));

        _nFeaturesToSelect = nFeaturesToSelect;
        _trimProportion = trimProportion;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCoreCpuDirect(data, n, p);
            return;
        }

        int trimCount = (int)(n * _trimProportion);
        int trimmedN = n - 2 * trimCount;

        var engine = Engine;
        var variances = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        if (trimmedN > 1)
        {
            // Sample variance (n - 1) of the values left after trimming trimCount from each end of every column.
            var sorted = engine.TensorSort(Tensor<T>.FromMatrix(data), 0, false).Values;
            var kept = engine.TensorSlice(sorted, new[] { trimCount, 0 }, new[] { trimmedN, p });
            var centered = engine.TensorSubtract(kept, engine.ReduceMean(kept, new[] { 0 }, true));
            variances = engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, false),
                NumOps.FromDouble(trimmedN - 1));
        }

        _trimmedVariances = variances.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(variances, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCoreCpuDirect(Matrix<T> data, int n, int p)
    {
        int trimCount = (int)(n * _trimProportion);
        int trimmedN = n - 2 * trimCount;
        int endIdx = trimCount + trimmedN;

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var varVec = new Vector<T>(p);
            var varSpan = varVec.AsWritableSpan();

            if (trimmedN <= 1)
            {
                Array.Clear(scores, 0, p);
                varSpan.Clear();
            }
            else
            {
                var dataSpan = data.AsSpan();
                double invTrimmedN = 1.0 / trimmedN;
                double invDenom = 1.0 / (trimmedN - 1);

                if (typeof(T) == typeof(double))
                {
                    ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(varSpan));

                    for (int j = 0; j < p; j++)
                    {
                        int idx = j;
                        for (int i = 0; i < n; i++)
                        {
                            colBuf[i] = Unsafe.Add(ref srcRef, idx);
                            idx += p;
                        }

                        Array.Sort(colBuf, 0, n);
                        double sum = 0.0;
                        for (int i = trimCount; i < endIdx; i++)
                            sum += colBuf[i];
                        double mean = sum * invTrimmedN;

                        double sumSq = 0.0;
                        for (int i = trimCount; i < endIdx; i++)
                        {
                            double d = colBuf[i] - mean;
                            sumSq += d * d;
                        }

                        double v = sumSq * invDenom;
                        scores[j] = v;
                        Unsafe.Add(ref dstRef, j) = v;
                    }
                }
                else
                {
                    ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(varSpan));

                    for (int j = 0; j < p; j++)
                    {
                        int idx = j;
                        for (int i = 0; i < n; i++)
                        {
                            colBuf[i] = Unsafe.Add(ref srcRef, idx);
                            idx += p;
                        }

                        Array.Sort(colBuf, 0, n);
                        double sum = 0.0;
                        for (int i = trimCount; i < endIdx; i++)
                            sum += colBuf[i];
                        double mean = sum * invTrimmedN;

                        double sumSq = 0.0;
                        for (int i = trimCount; i < endIdx; i++)
                        {
                            double d = colBuf[i] - mean;
                            sumSq += d * d;
                        }

                        double v = sumSq * invDenom;
                        float vf = (float)v;
                        scores[j] = vf;
                        Unsafe.Add(ref dstRef, j) = vf;
                    }
                }
            }

            _trimmedVariances = varVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(scores);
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
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TrimmedMeanSelector has not been fitted.");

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
        throw new NotSupportedException("TrimmedMeanSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("TrimmedMeanSelector has not been fitted.");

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
