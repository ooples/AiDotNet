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
/// Huber Correlation-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses Huber M-estimator for robust correlation computation, downweighting
/// the influence of outliers in the feature-target relationship.
/// </para>
/// <para><b>For Beginners:</b> Regular correlation can be strongly affected by
/// outliers. The Huber method treats moderate deviations normally but reduces
/// the influence of extreme values. This gives you feature-target correlations
/// that better reflect the typical relationship, not just outlier effects.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HuberCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _huberDelta;

    private Vector<T>? _robustCorrelations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double HuberDelta => _huberDelta;
    public Vector<T>? RobustCorrelations => _robustCorrelations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HuberCorrelationSelector(
        int nFeaturesToSelect = 10,
        double huberDelta = 1.35,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _huberDelta = huberDelta;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "HuberCorrelationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var engine = Engine;
        T delta = NumOps.FromDouble(_huberDelta);

        // Standardize x and y with median / (1.4826 * MAD) + 1e-10
        var xStd = SelectorTensorOps.RobustZScores(Tensor<T>.FromMatrix(data));
        var yStd = SelectorTensorOps.RobustZScores(engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 }));

        // Huber-weighted correlation
        var w = engine.TensorMultiply(
            SelectorTensorOps.HuberWeights(xStd, delta), SelectorTensorOps.HuberWeights(yStd, delta));
        var wx = engine.TensorMultiply(w, xStd);
        var sumWxy = engine.ReduceSum(engine.TensorMultiply(wx, yStd), new[] { 0 }, false);
        var sumWx2 = engine.ReduceSum(engine.TensorMultiply(wx, xStd), new[] { 0 }, false);
        var sumWy2 = engine.ReduceSum(engine.TensorMultiply(w, engine.TensorMultiply(yStd, yStd)), new[] { 0 }, false);
        var denom = engine.TensorSqrt(engine.TensorMultiply(sumWx2, sumWy2));
        var correlations = SelectorTensorOps.ZeroUnless(
            engine.TensorGreaterThan(denom, NumOps.FromDouble(1e-10)), engine.TensorAbs(engine.TensorDivide(sumWxy, denom)));

        _robustCorrelations = correlations.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(correlations, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] colBuf = ArrayPool<double>.Shared.Rent(n);
        double[] devBuf = ArrayPool<double>.Shared.Rent(n);
        double[] yStd = ArrayPool<double>.Shared.Rent(n);
        double[] yW = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            double medPos = 0.5 * (n - 1);
            int medLo = (int)medPos;
            int medHi = medLo + 1 < n ? medLo + 1 : medLo;
            double medFrac = medPos - medLo;
            double delta = _huberDelta;

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(colBuf, 0, n);
                double yMed = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);
                for (int i = 0; i < n; i++)
                    devBuf[i] = Math.Abs(Unsafe.Add(ref yRef, i) - yMed);
                Array.Sort(devBuf, 0, n);
                double yMad = devBuf[medLo] + medFrac * (devBuf[medHi] - devBuf[medLo]);
                double invYScale = 1.0 / (1.4826 * yMad + 1e-10);

                for (int i = 0; i < n; i++)
                {
                    double z = (Unsafe.Add(ref yRef, i) - yMed) * invYScale;
                    yStd[i] = z;
                    double az = Math.Abs(z);
                    yW[i] = az > delta ? (delta / az) : 1.0;
                }

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }
                    Array.Sort(colBuf, 0, n);
                    double xMed = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        devBuf[i] = Math.Abs(Unsafe.Add(ref xRef, idx) - xMed);
                        idx += p;
                    }
                    Array.Sort(devBuf, 0, n);
                    double xMad = devBuf[medLo] + medFrac * (devBuf[medHi] - devBuf[medLo]);
                    double invXScale = 1.0 / (1.4826 * xMad + 1e-10);

                    double sumWxy = 0.0;
                    double sumWx2 = 0.0;
                    double sumWy2 = 0.0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double zx = (Unsafe.Add(ref xRef, idx) - xMed) * invXScale;
                        double azx = Math.Abs(zx);
                        double wxWeight = (azx > delta ? (delta / azx) : 1.0) * yW[i];
                        double zy = yStd[i];
                        double wZx = wxWeight * zx;
                        sumWxy += wZx * zy;
                        sumWx2 += wZx * zx;
                        sumWy2 += wxWeight * zy * zy;
                        idx += p;
                    }

                    double denom = Math.Sqrt(sumWx2 * sumWy2);
                    double s = denom > 1e-10 ? Math.Abs(sumWxy / denom) : 0.0;
                    scores[j] = s;
                    Unsafe.Add(ref dstRef, j) = s;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    colBuf[i] = Unsafe.Add(ref yRef, i);
                Array.Sort(colBuf, 0, n);
                double yMed = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);
                for (int i = 0; i < n; i++)
                    devBuf[i] = Math.Abs(Unsafe.Add(ref yRef, i) - yMed);
                Array.Sort(devBuf, 0, n);
                double yMad = devBuf[medLo] + medFrac * (devBuf[medHi] - devBuf[medLo]);
                double invYScale = 1.0 / (1.4826 * yMad + 1e-10);

                for (int i = 0; i < n; i++)
                {
                    double z = (Unsafe.Add(ref yRef, i) - yMed) * invYScale;
                    yStd[i] = z;
                    double az = Math.Abs(z);
                    yW[i] = az > delta ? (delta / az) : 1.0;
                }

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));

                for (int j = 0; j < p; j++)
                {
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        colBuf[i] = Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }
                    Array.Sort(colBuf, 0, n);
                    double xMed = colBuf[medLo] + medFrac * (colBuf[medHi] - colBuf[medLo]);

                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        devBuf[i] = Math.Abs(Unsafe.Add(ref xRef, idx) - xMed);
                        idx += p;
                    }
                    Array.Sort(devBuf, 0, n);
                    double xMad = devBuf[medLo] + medFrac * (devBuf[medHi] - devBuf[medLo]);
                    double invXScale = 1.0 / (1.4826 * xMad + 1e-10);

                    double sumWxy = 0.0;
                    double sumWx2 = 0.0;
                    double sumWy2 = 0.0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double zx = (Unsafe.Add(ref xRef, idx) - xMed) * invXScale;
                        double azx = Math.Abs(zx);
                        double wxWeight = (azx > delta ? (delta / azx) : 1.0) * yW[i];
                        double zy = yStd[i];
                        double wZx = wxWeight * zx;
                        sumWxy += wZx * zy;
                        sumWx2 += wZx * zx;
                        sumWy2 += wxWeight * zy * zy;
                        idx += p;
                    }

                    double denom = Math.Sqrt(sumWx2 * sumWy2);
                    double s = denom > 1e-10 ? Math.Abs(sumWxy / denom) : 0.0;
                    float sf = (float)s;
                    scores[j] = sf;
                    Unsafe.Add(ref dstRef, j) = sf;
                }
            }

            _robustCorrelations = scoreVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colBuf);
            ArrayPool<double>.Shared.Return(devBuf);
            ArrayPool<double>.Shared.Return(yStd);
            ArrayPool<double>.Shared.Return(yW);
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
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HuberCorrelationSelector has not been fitted.");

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
        throw new NotSupportedException("HuberCorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HuberCorrelationSelector has not been fitted.");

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
