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

namespace AiDotNet.Preprocessing.FeatureSelection.Wavelet;

/// <summary>
/// Wavelet Coefficient based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on the magnitude and correlation of their wavelet
/// coefficients with the target variable across multiple decomposition levels.
/// </para>
/// <para><b>For Beginners:</b> This decomposes features into different frequency
/// bands and checks which features have strong relationships with the target
/// at various scales, helping identify features with multi-scale predictive power.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class WaveletCoefficientSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _decompositionLevel;

    private Vector<T>? _waveletScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int DecompositionLevel => _decompositionLevel;
    public Vector<T>? WaveletScores => _waveletScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public WaveletCoefficientSelector(
        int nFeaturesToSelect = 10,
        int decompositionLevel = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _decompositionLevel = decompositionLevel;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "WaveletCoefficientSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Decompose every feature and the target (last column) together with the Haar DWT; an odd-length signal is
        // extended by repeating its last sample (pywt's default "symmetric" mode), and the final approximation
        // counts as one more level. The score is the mean |Pearson r| between feature and target coefficients.
        var current = Engine.TensorConcatenate(new[]
        {
            Tensor<T>.FromMatrix(data), Engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 })
        }, 1);
        T sqrt2 = NumOps.FromDouble(Math.Sqrt(2));
        var totalScore = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        int levels = 0;

        for (int level = 0; level < _decompositionLevel && current.Shape[0] >= 2; level++)
        {
            int len = current.Shape[0];
            if (len % 2 == 1)
            {
                current = Engine.TensorConcatenate(new[]
                {
                    current, Engine.TensorSlice(current, new[] { len - 1, 0 }, new[] { 1, p + 1 })
                }, 0);
                len++;
            }

            var pairs = Engine.Reshape(current, new[] { len / 2, 2, p + 1 });
            var first = Engine.TensorSliceAxis(pairs, 1, 0);
            var second = Engine.TensorSliceAxis(pairs, 1, 1);
            var detail = Engine.TensorDivideScalar(Engine.TensorSubtract(first, second), sqrt2);
            totalScore = Engine.TensorAdd(totalScore, AbsTargetCorrelations(detail, p));
            levels++;
            current = Engine.TensorDivideScalar(Engine.TensorAdd(first, second), sqrt2);
        }

        totalScore = Engine.TensorAdd(totalScore, AbsTargetCorrelations(current, p));
        levels++;

        var scores = Engine.TensorDivideScalar(totalScore, NumOps.FromDouble(levels));
        _waveletScores = scores.ToVector();

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        int paddedN = (n % 2 == 1) ? n + 1 : n;
        int width = p + 1;
        double invSqrt2 = 1.0 / Math.Sqrt(2.0);

        // Column-major buffers: col j (0..p-1) = features, col p = target
        var curBuf = ArrayPool<double>.Shared.Rent(width * paddedN);
        var detBuf = ArrayPool<double>.Shared.Rent(width * (paddedN / 2 + 1));
        var totalScore = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(totalScore, 0, p);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            if (isDouble)
            {
                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * paddedN;
                    for (int i = 0; i < n; i++)
                        curBuf[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
                int yOff = p * paddedN;
                for (int i = 0; i < n; i++)
                    curBuf[yOff + i] = Unsafe.Add(ref ySpan, i);
            }
            else
            {
                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * paddedN;
                    for (int i = 0; i < n; i++)
                        curBuf[colOff + i] = Unsafe.Add(ref dSpan, i * p + j);
                }
                int yOff = p * paddedN;
                for (int i = 0; i < n; i++)
                    curBuf[yOff + i] = Unsafe.Add(ref ySpan, i);
            }

            int len = n;
            int levels = 0;
            int detStride = paddedN / 2 + 1;

            for (int level = 0; level < _decompositionLevel && len >= 2; level++)
            {
                if ((len & 1) == 1)
                {
                    for (int col = 0; col < width; col++)
                    {
                        int off = col * paddedN;
                        curBuf[off + len] = curBuf[off + len - 1];
                    }
                    len++;
                }

                int half = len >> 1;
                for (int col = 0; col < width; col++)
                {
                    int cOff = col * paddedN;
                    int dOff = col * detStride;
                    for (int i = 0; i < half; i++)
                    {
                        double a = curBuf[cOff + 2 * i];
                        double b = curBuf[cOff + 2 * i + 1];
                        detBuf[dOff + i] = (a - b) * invSqrt2;
                        curBuf[cOff + i] = (a + b) * invSqrt2;
                    }
                }

                AccumulateAbsTargetCorrelations(detBuf, detStride, half, p, eps, totalScore);
                levels++;
                len = half;
            }

            AccumulateAbsTargetCorrelations(curBuf, paddedN, len, p, eps, totalScore);
            levels++;

            double invLevels = 1.0 / levels;
            for (int j = 0; j < p; j++)
                totalScore[j] *= invLevels;

            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = totalScore[j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)totalScore[j];
            }
            _waveletScores = scoreVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = totalScore[b].CompareTo(totalScore[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(curBuf);
            ArrayPool<double>.Shared.Return(detBuf);
            ArrayPool<double>.Shared.Return(totalScore);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static void AccumulateAbsTargetCorrelations(
        double[] cols, int stride, int m, int p, double eps, double[] totalScore)
    {
        if (m < 2)
            return;

        double invM = 1.0 / m;
        int yOff = p * stride;
        double yMean = 0.0;
        for (int i = 0; i < m; i++)
            yMean += cols[yOff + i];
        yMean *= invM;

        double syy = 0.0;
        double yMaxAbs = 0.0;
        for (int i = 0; i < m; i++)
        {
            double dy = cols[yOff + i] - yMean;
            syy += dy * dy;
            double ady = Math.Abs(dy);
            if (ady > yMaxAbs) yMaxAbs = ady;
        }
        if (!(syy > eps) || !(yMaxAbs > 0.0))
            return;

        double yScaledSumSq = 0.0;
        for (int i = 0; i < m; i++)
        {
            double dys = (cols[yOff + i] - yMean) / yMaxAbs;
            yScaledSumSq += dys * dys;
        }
        double yScaledNorm = Math.Sqrt(yScaledSumSq);

        for (int j = 0; j < p; j++)
        {
            int xOff = j * stride;
            double xMean = 0.0;
            for (int i = 0; i < m; i++)
                xMean += cols[xOff + i];
            xMean *= invM;

            double sxx = 0.0;
            double xMaxAbs = 0.0;
            for (int i = 0; i < m; i++)
            {
                double dx = cols[xOff + i] - xMean;
                sxx += dx * dx;
                double adx = Math.Abs(dx);
                if (adx > xMaxAbs) xMaxAbs = adx;
            }
            if (sxx > eps && xMaxAbs > 0.0)
            {
                double xScaledSumSq = 0.0, sxyScaled = 0.0;
                for (int i = 0; i < m; i++)
                {
                    double dxs = (cols[xOff + i] - xMean) / xMaxAbs;
                    double dys = (cols[yOff + i] - yMean) / yMaxAbs;
                    xScaledSumSq += dxs * dxs;
                    sxyScaled += dxs * dys;
                }
                totalScore[j] += Math.Abs((sxyScaled / Math.Sqrt(xScaledSumSq)) / yScaledNorm);
            }
        }
    }

    /// <summary>
    /// |Pearson r| of the first <paramref name="p"/> columns of <paramref name="coefficients"/> ([m, p + 1]) with
    /// its last column, 0 when a column is constant or there are fewer than two coefficients, as [p].
    /// </summary>
    private Tensor<T> AbsTargetCorrelations(Tensor<T> coefficients, int p)
    {
        int m = coefficients.Shape[0];
        if (m < 2)
            return PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);

        var features = Engine.TensorSlice(coefficients, new[] { 0, 0 }, new[] { m, p });
        var target = Engine.Reshape(Engine.TensorSlice(coefficients, new[] { 0, p }, new[] { m, 1 }), new[] { m });
        return Engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(features, target));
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
            throw new InvalidOperationException("WaveletCoefficientSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("WaveletCoefficientSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("WaveletCoefficientSelector has not been fitted.");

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
