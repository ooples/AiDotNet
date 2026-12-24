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

namespace AiDotNet.Preprocessing.FeatureSelection.Statistical;

/// <summary>
/// ANOVA F-Test based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their ANOVA F-statistic, measuring the ratio of
/// between-group variance to within-group variance.
/// </para>
/// <para><b>For Beginners:</b> ANOVA checks if groups differ significantly. Features
/// with high F-scores have very different values across classes, making them
/// useful for classification. Higher F means more class separation.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ANOVASelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _fStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FStatistics => _fStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ANOVASelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ANOVASelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // scikit-learn f_classif: a feature with no within-class scatter but distinct class means scores +inf
        var scores = SelectorTensorOps.FClassif(Tensor<T>.FromMatrix(data), target, out _);
        _fStatistics = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        double[] uniqueVals = ArrayPool<double>.Shared.Rent(n);
        int[] classCounts = ArrayPool<int>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        double[]? classMeans = null;
        double[]? colMeans = null;
        double[]? ssWithin = null;

        try
        {
            int k = 0;
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double yv = Unsafe.Add(ref yRef, i);
                    int found = -1;
                    for (int c = 0; c < k; c++)
                    {
                        if (uniqueVals[c] == yv)
                        {
                            found = c;
                            break;
                        }
                    }
                    if (found < 0)
                    {
                        found = k;
                        uniqueVals[k] = yv;
                        classCounts[k] = 0;
                        k++;
                    }
                    classIndex[i] = found;
                    classCounts[found]++;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double yv = Unsafe.Add(ref yRef, i);
                    int found = -1;
                    for (int c = 0; c < k; c++)
                    {
                        if (uniqueVals[c] == yv)
                        {
                            found = c;
                            break;
                        }
                    }
                    if (found < 0)
                    {
                        found = k;
                        uniqueVals[k] = yv;
                        classCounts[k] = 0;
                        k++;
                    }
                    classIndex[i] = found;
                    classCounts[found]++;
                }
            }

            int dfBetween = k - 1;
            int dfWithin = n - k;
            var fVec = new Vector<T>(p);
            var fSpan = fVec.AsWritableSpan();

            if (dfBetween <= 0 || dfWithin <= 0)
            {
                Array.Clear(scores, 0, p);
                fSpan.Clear();
            }
            else
            {
                int kp = k * p;
                classMeans = ArrayPool<double>.Shared.Rent(kp);
                colMeans = ArrayPool<double>.Shared.Rent(p);
                ssWithin = ArrayPool<double>.Shared.Rent(p);
                Array.Clear(classMeans, 0, kp);
                Array.Clear(colMeans, 0, p);
                Array.Clear(ssWithin, 0, p);

                if (typeof(T) == typeof(double))
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cBase = classIndex[i] * p;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref xRef, rowBase + j);
                            classMeans[cBase + j] += v;
                            colMeans[j] += v;
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        colMeans[j] *= invN;

                    for (int c = 0; c < k; c++)
                    {
                        double invC = 1.0 / classCounts[c];
                        int cBase = c * p;
                        for (int j = 0; j < p; j++)
                            classMeans[cBase + j] *= invC;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int cBase = classIndex[i] * p;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref xRef, rowBase + j) - classMeans[cBase + j];
                            ssWithin[j] += d * d;
                        }
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        int cBase = classIndex[i] * p;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double v = Unsafe.Add(ref xRef, rowBase + j);
                            classMeans[cBase + j] += v;
                            colMeans[j] += v;
                        }
                    }

                    double invN = 1.0 / n;
                    for (int j = 0; j < p; j++)
                        colMeans[j] *= invN;

                    for (int c = 0; c < k; c++)
                    {
                        double invC = 1.0 / classCounts[c];
                        int cBase = c * p;
                        for (int j = 0; j < p; j++)
                            classMeans[cBase + j] *= invC;
                    }

                    for (int i = 0; i < n; i++)
                    {
                        int cBase = classIndex[i] * p;
                        int rowBase = i * p;
                        for (int j = 0; j < p; j++)
                        {
                            double d = Unsafe.Add(ref xRef, rowBase + j) - classMeans[cBase + j];
                            ssWithin[j] += d * d;
                        }
                    }
                }

                double invDfBetween = 1.0 / dfBetween;
                double invDfWithin = 1.0 / dfWithin;

                if (typeof(T) == typeof(double))
                {
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double ssB = 0.0;
                        double gm = colMeans[j];
                        for (int c = 0; c < k; c++)
                        {
                            double diff = classMeans[c * p + j] - gm;
                            ssB += classCounts[c] * diff * diff;
                        }
                        double msb = ssB * invDfBetween;
                        double msw = ssWithin[j] * invDfWithin;
                        double f = msw > 1e-10 ? (msb / msw) : (msb > 1e-10 ? double.PositiveInfinity : 0.0);
                        scores[j] = f;
                        Unsafe.Add(ref dstRef, j) = f;
                    }
                }
                else
                {
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fSpan));
                    for (int j = 0; j < p; j++)
                    {
                        double ssB = 0.0;
                        double gm = colMeans[j];
                        for (int c = 0; c < k; c++)
                        {
                            double diff = classMeans[c * p + j] - gm;
                            ssB += classCounts[c] * diff * diff;
                        }
                        double msb = ssB * invDfBetween;
                        double msw = ssWithin[j] * invDfWithin;
                        double f = msw > 1e-10 ? (msb / msw) : (msb > 1e-10 ? double.PositiveInfinity : 0.0);
                        scores[j] = f;
                        Unsafe.Add(ref dstRef, j) = (float)f;
                    }
                }
            }

            _fStatistics = fVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIndex);
            ArrayPool<double>.Shared.Return(uniqueVals);
            ArrayPool<int>.Shared.Return(classCounts);
            ArrayPool<double>.Shared.Return(scores);
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            if (colMeans is not null) ArrayPool<double>.Shared.Return(colMeans);
            if (ssWithin is not null) ArrayPool<double>.Shared.Return(ssWithin);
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
            throw new InvalidOperationException("ANOVASelector has not been fitted.");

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
        throw new NotSupportedException("ANOVASelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ANOVASelector has not been fitted.");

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
