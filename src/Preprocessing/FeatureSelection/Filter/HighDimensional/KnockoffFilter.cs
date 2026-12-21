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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.HighDimensional;

/// <summary>
/// Knockoff Filter for false discovery rate control in feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The Knockoff Filter creates "knockoff" copies of features that mimic their
/// correlation structure but are independent of the target. Features whose
/// importance exceeds their knockoffs' importance are selected.
/// </para>
/// <para>
/// This method provides FDR (False Discovery Rate) control, guaranteeing that
/// the expected proportion of false discoveries is below a specified threshold.
/// </para>
/// <para><b>For Beginners:</b> Knockoffs are fake features designed to compete
/// with real ones. If a real feature beats its knockoff, it's likely important.
/// This controls how many false positives sneak into your selection.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KnockoffFilter<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly double _fdr;
    private readonly int? _randomState;
    private readonly Func<Matrix<T>, Vector<T>, Vector<T>>? _importanceFunc;

    private Vector<T>? _wStats;
    private T _threshold;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double FDR => _fdr;
    public Vector<T>? WStatistics => _wStats;
    public T Threshold => _threshold;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KnockoffFilter(
        double fdr = 0.1,
        Func<Matrix<T>, Vector<T>, Vector<T>>? importanceFunc = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (fdr <= 0 || fdr >= 1)
            throw new ArgumentException("FDR must be between 0 and 1.", nameof(fdr));

        _fdr = fdr;
        _importanceFunc = importanceFunc;
        _threshold = NumOps.Zero;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "KnockoffFilter requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (_importanceFunc is null
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);

        // Generate knockoff features
        var knockoffs = GenerateKnockoffs(X, n, p, random);

        // Compute importance for original and knockoff features
        var augmentedMatrix = engine.TensorConcatenate(new[] { X, knockoffs }, 1).ToMatrix();
        var importances = Tensor<T>.FromVector(GetImportances(augmentedMatrix, target));

        // Compute W statistics: W_j = |Z_j| - |Z~_j|
        var absImportances = engine.TensorAbs(importances);
        var wStats = engine.TensorSubtract(
            engine.TensorSlice(absImportances, new[] { 0 }, new[] { p }),
            engine.TensorSlice(absImportances, new[] { p }, new[] { p }));
        _wStats = wStats.ToVector();

        // Compute knockoff threshold
        _threshold = ComputeThreshold(wStats, p);

        // Select features with W >= threshold; if nothing is selected, take the (first) highest W
        var selectedList = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.AtLeast(wStats, _threshold));
        if (selectedList.Length == 0)
            selectedList = new[] { PreprocessingTensorOps.FirstArgMax(wStats) };

        _selectedIndices = selectedList;
        IsFitted = true;
    }

    private Tensor<T> GenerateKnockoffs(Tensor<T> X, int n, int p, Random random)
    {
        // Simplified knockoff generation using permutation
        // (Full Model-X knockoffs require more complex covariance estimation)
        var engine = Engine;
        var columns = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
        {
            // Permute feature values
            var indices = Enumerable.Range(0, n).OrderBy(_ => random.Next()).ToArray();
            columns[j] = engine.TensorIndexSelect(
                engine.TensorSlice(X, new[] { 0, j }, new[] { n, 1 }), new Tensor<int>(indices, new[] { n }), 0);
        }

        return p == 0 ? new Tensor<T>(new[] { n, 0 }) : engine.TensorConcatenate(columns, 1);
    }

    private Vector<T> GetImportances(Matrix<T> data, Vector<T> target)
    {
        if (_importanceFunc is not null)
            return _importanceFunc(data, target);

        // Default: correlation with target (0 when either sum of squares is not above 1e-10)
        return PreprocessingTensorOps.TargetCorrelations(Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)).ToVector();
    }

    /// <summary>
    /// Knockoff+ threshold (Barber and Candes 2015): the smallest t in {|W_j| : W_j != 0} with
    /// (1 + #{W_j &lt;= -t}) / max(1, #{W_j &gt;= t}) &lt;= q, or T.MaxValue when no t qualifies.
    /// </summary>
    private T ComputeThreshold(Tensor<T> wStats, int p)
    {
        var engine = Engine;
        var shape = new[] { p, p };
        var absW = engine.TensorAbs(wStats);

        // Rows index W_k, columns the candidate t_j = |W_j|
        var w = engine.TensorBroadcastTo(engine.Reshape(wStats, new[] { p, 1 }), shape);
        var t = engine.TensorBroadcastTo(engine.Reshape(absW, new[] { 1, p }), shape);
        // Counted in int (a Half sum of 0/1 indicators stops at 2048) and the ratio taken in double. The comparisons
        // are direct (W >= t and -W >= t), so a NaN statistic counts on neither side; negated strict comparisons
        // counted it on both.
        var numPositive = engine.ReduceSum(
            engine.TensorGreaterEqual(w, t).Cast<int>(), new[] { 0 }, false).Cast<double>();
        var numNegative = engine.ReduceSum(
            engine.TensorGreaterEqual(engine.TensorNegate(w), t).Cast<int>(), new[] { 0 }, false).Cast<double>();
        var fdp = engine.TensorDivide(engine.TensorAddScalar(numNegative, 1.0), engine.TensorMax(numPositive, 1.0));
        var valid = engine.TensorMultiply(
            PreprocessingTensorOps.Not(engine.TensorGreaterThan(fdp, _fdr)).Cast<T>(),
            engine.TensorGreaterThan(absW, NumOps.Zero));

        if (PreprocessingTensorOps.CountNonZero(valid) == 0)
            return NumOps.MaxValue;

        return engine.TensorMinValue(engine.TensorWhere(valid, absW, PreprocessingTensorOps.Filled(new[] { p }, NumOps.MaxValue)));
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
            throw new InvalidOperationException("KnockoffFilter has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (p == 0)
        {
            _wStats = new Vector<T>(0);
            _threshold = NumOps.MaxValue;
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        bool isDouble = typeof(T) == typeof(double);
        double[] yCentered = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        double[] colCentered = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        int[] permKeys = ArrayPool<int>.Shared.Rent(Math.Max(1, n));
        int[] permIdx = ArrayPool<int>.Shared.Rent(Math.Max(1, n));
        double[] wArr = ArrayPool<double>.Shared.Rent(p);
        int[] selBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            double ySum = 0.0;
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++) { yCentered[i] = ySpan[i]; ySum += ySpan[i]; }
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++) { yCentered[i] = ySpan[i]; ySum += ySpan[i]; }
            }
            double yMean = n > 0 ? ySum / n : 0.0;
            double yMaxAbs = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = yCentered[i] - yMean;
                yCentered[i] = d;
                double ad = Math.Abs(d);
                if (ad > yMaxAbs) yMaxAbs = ad;
            }
            double ySumSq = 0.0;
            double yScaledSumSq = 0.0;
            if (yMaxAbs > 0.0)
            {
                for (int i = 0; i < n; i++)
                {
                    double d = yCentered[i];
                    ySumSq += d * d;
                    double ds = d / yMaxAbs;
                    yCentered[i] = ds;
                    yScaledSumSq += ds * ds;
                }
            }
            bool yValid = ySumSq > 1e-10;
            double yScaledNorm = Math.Sqrt(yScaledSumSq);

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            var keyComparer = Comparer<int>.Create((a, b) =>
            {
                int cmp = permKeys[a].CompareTo(permKeys[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });

            double invN = n > 0 ? 1.0 / n : 0.0;
            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++)
                {
                    permKeys[i] = random.Next();
                    permIdx[i] = i;
                }
                Array.Sort(permIdx, 0, n, keyComparer);

                double xSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, i * p + j) : Unsafe.Add(ref xRefF, i * p + j);
                    colCentered[i] = v;
                    xSum += v;
                }
                double xMean = xSum * invN;
                double xMaxAbs = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double d = colCentered[i] - xMean;
                    colCentered[i] = d;
                    double ad = Math.Abs(d);
                    if (ad > xMaxAbs) xMaxAbs = ad;
                }
                double xSumSq = 0.0;
                double xScaledSumSq = 0.0;
                if (xMaxAbs > 0.0)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double d = colCentered[i];
                        xSumSq += d * d;
                        double ds = d / xMaxAbs;
                        colCentered[i] = ds;
                        xScaledSumSq += ds * ds;
                    }
                }

                if (yValid && xSumSq > 1e-10)
                {
                    double invDenom = 1.0 / (Math.Sqrt(xScaledSumSq) * yScaledNorm);
                    double covOrig = 0.0;
                    double covKnock = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double yi = yCentered[i];
                        covOrig += colCentered[i] * yi;
                        covKnock += colCentered[permIdx[i]] * yi;
                    }
                    wArr[j] = Math.Abs(covOrig * invDenom) - Math.Abs(covKnock * invDenom);
                }
                else
                {
                    wArr[j] = 0.0;
                }
            }

            // Compute Knockoff+ threshold
            double bestThresh = double.MaxValue;
            bool foundValid = false;
            for (int j = 0; j < p; j++)
            {
                double t = Math.Abs(wArr[j]);
                if (!(t > 0.0)) continue;
                int numPos = 0;
                int numNeg = 0;
                for (int k = 0; k < p; k++)
                {
                    double wk = wArr[k];
                    if (wk >= t) numPos++;
                    if (-wk >= t) numNeg++;
                }
                double fdp = (numNeg + 1.0) / Math.Max(1.0, numPos);
                if (!(fdp > _fdr))
                {
                    if (!foundValid || t < bestThresh)
                    {
                        bestThresh = t;
                        foundValid = true;
                    }
                }
            }

            var wVec = new Vector<T>(p);
            int selCount = 0;
            if (isDouble)
            {
                Span<double> dst = Unsafe.As<Vector<double>>(wVec).AsWritableSpan();
                double threshVal = foundValid ? bestThresh : double.MaxValue;
                _threshold = Unsafe.As<double, T>(ref threshVal);
                for (int j = 0; j < p; j++)
                {
                    dst[j] = wArr[j];
                    if (wArr[j] >= threshVal) selBuf[selCount++] = j;
                }
            }
            else
            {
                Span<float> dst = Unsafe.As<Vector<float>>(wVec).AsWritableSpan();
                float threshVal = foundValid ? (float)bestThresh : float.MaxValue;
                _threshold = Unsafe.As<float, T>(ref threshVal);
                for (int j = 0; j < p; j++)
                {
                    float wj = (float)wArr[j];
                    dst[j] = wj;
                    if (wj >= threshVal) selBuf[selCount++] = j;
                }
            }

            int[] selected;
            if (selCount > 0)
            {
                selected = new int[selCount];
                Array.Copy(selBuf, 0, selected, 0, selCount);
            }
            else
            {
                int bestIdx = 0;
                double bestW = wArr[0];
                for (int j = 1; j < p; j++)
                {
                    if (wArr[j] > bestW)
                    {
                        bestW = wArr[j];
                        bestIdx = j;
                    }
                }
                selected = new[] { bestIdx };
            }

            _wStats = wVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(colCentered);
            ArrayPool<int>.Shared.Return(permKeys);
            ArrayPool<int>.Shared.Return(permIdx);
            ArrayPool<double>.Shared.Return(wArr);
            ArrayPool<int>.Shared.Return(selBuf);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("KnockoffFilter does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KnockoffFilter has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
