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

namespace AiDotNet.Preprocessing.FeatureSelection.Unsupervised;

/// <summary>
/// Variance Threshold for removing low-variance features.
/// </summary>
/// <remarks>
/// <para>
/// Removes features with variance below a specified threshold. Features with
/// very low variance carry little information and are often constant or
/// near-constant.
/// </para>
/// <para><b>For Beginners:</b> If a feature has the same value for almost all
/// samples, it can't help distinguish between them. This method removes such
/// uninformative features automatically.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class VarianceThreshold<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFeatureSelector<T>
{
    private readonly double _threshold;

    private Vector<T>? _variances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public double Threshold => _threshold;
    public Vector<T>? Variances => _variances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public VarianceThreshold(double threshold = 0.0, int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold < 0)
            throw new ArgumentException("Threshold must be non-negative.", nameof(threshold));

        _threshold = threshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int p = data.Columns;
        int n = data.Rows;

        if (typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && n > 0 && p > 0)
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            int simdWidth = System.Numerics.Vector<double>.Count;
            double[] means = ArrayPool<double>.Shared.Rent(p);
            var varVec = new Vector<T>(p);
            try
            {
                Array.Clear(means, 0, p);
                ref double mRef = ref means[0];
                ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(varVec.AsWritableSpan()));

                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    int j = 0;
                    for (; j <= p - simdWidth; j += simdWidth)
                    {
                        var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                        var mv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)), mv + xv);
                    }
                    for (; j < p; j++)
                    {
                        Unsafe.Add(ref mRef, j) += Unsafe.Add(ref src, rowOff + j);
                    }
                }

                double invN = 1.0 / n;
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref mRef, j) *= invN;
                }

                for (int r = 0; r < n; r++)
                {
                    int rowOff = r * p;
                    int j = 0;
                    for (; j <= p - simdWidth; j += simdWidth)
                    {
                        var xv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                        var mv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                        var d = xv - mv;
                        var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref vRef, j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref vRef, j)), vv + d * d);
                    }
                    for (; j < p; j++)
                    {
                        double d = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref mRef, j);
                        Unsafe.Add(ref vRef, j) += d * d;
                    }
                }

                int count = 0;
                int bestIdx = 0;
                double bestVal = double.NegativeInfinity;
                for (int j = 0; j < p; j++)
                {
                    double v = Unsafe.Add(ref vRef, j) * invN;
                    Unsafe.Add(ref vRef, j) = v;
                    if (v > _threshold) count++;
                    if (v > bestVal)
                    {
                        bestVal = v;
                        bestIdx = j;
                    }
                }

                _variances = varVec;
                if (count == 0)
                {
                    _selectedIndices = new[] { bestIdx };
                }
                else
                {
                    var selected = new int[count];
                    int pos = 0;
                    for (int j = 0; j < p; j++)
                    {
                        if (Unsafe.Add(ref vRef, j) > _threshold)
                        {
                            selected[pos++] = j;
                        }
                    }
                    _selectedIndices = selected;
                }

                IsFitted = true;
                return;
            }
            finally
            {
                ArrayPool<double>.Shared.Return(means);
            }
        }

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, data.Rows, p);
            return;
        }

        // Population variance of every column
        var variances = SelectorTensorOps.ColumnVariance(Tensor<T>.FromMatrix(data));
        _variances = variances.ToVector();

        // Select features above threshold
        _selectedIndices = PreprocessingTensorOps.MaskPositions(
            Engine.TensorGreaterThan(variances, NumOps.FromDouble(_threshold)));

        // If nothing selected, keep highest variance
        if (_selectedIndices.Length == 0)
            _selectedIndices = new[] { PreprocessingTensorOps.FirstArgMax(variances) };

        IsFitted = true;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        FitCore(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VarianceThreshold has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        if (n == 0 || p == 0)
        {
            _variances = new Vector<T>(p);
            _selectedIndices = p > 0 ? new[] { 0 } : Array.Empty<int>();
            IsFitted = true;
            return;
        }

        bool isDouble = typeof(T) == typeof(double);
        double[] sums = ArrayPool<double>.Shared.Rent(p);
        double[] sumSq = ArrayPool<double>.Shared.Rent(p);
        int[] selBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(sums, 0, p);
            Array.Clear(sumSq, 0, p);
            double invN = 1.0 / n;

            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                ref double srcRef = ref MemoryMarshal.GetReference(src);
                ref double sumsRef = ref MemoryMarshal.GetReference(sums.AsSpan());
                ref double sumSqRef = ref MemoryMarshal.GetReference(sumSq.AsSpan());
                int simdWidth = System.Numerics.Vector<double>.Count;
                int vecLimit = p - simdWidth;

                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    int j = 0;
                    if (p >= simdWidth)
                    {
                        for (; j <= vecLimit; j += simdWidth)
                        {
                            var vSrc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcRef, row + j)));
                            var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumsRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumsRef, j)), vAcc + vSrc);
                        }
                    }
                    for (; j < p; j++)
                        Unsafe.Add(ref sumsRef, j) += Unsafe.Add(ref srcRef, row + j);
                }

                {
                    int j = 0;
                    if (p >= simdWidth)
                    {
                        var vInvN = new System.Numerics.Vector<double>(invN);
                        for (; j <= vecLimit; j += simdWidth)
                        {
                            var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumsRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumsRef, j)), vAcc * vInvN);
                        }
                    }
                    for (; j < p; j++)
                        Unsafe.Add(ref sumsRef, j) *= invN;
                }

                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    int j = 0;
                    if (p >= simdWidth)
                    {
                        for (; j <= vecLimit; j += simdWidth)
                        {
                            var vSrc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcRef, row + j)));
                            var vMean = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumsRef, j)));
                            var vDiff = vSrc - vMean;
                            var vSqAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumSqRef, j)));
                            Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sumSqRef, j)), vSqAcc + vDiff * vDiff);
                        }
                    }
                    for (; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - Unsafe.Add(ref sumsRef, j);
                        Unsafe.Add(ref sumSqRef, j) += d * d;
                    }
                }

                var varVec = new Vector<T>(p);
                Span<double> dst = Unsafe.As<Vector<double>>(varVec).AsWritableSpan();
                int selCount = 0;
                int bestIdx = 0;
                double bestVal = double.NegativeInfinity;
                for (int j = 0; j < p; j++)
                {
                    double v = Unsafe.Add(ref sumSqRef, j) * invN;
                    dst[j] = v;
                    if (v > bestVal) { bestVal = v; bestIdx = j; }
                    if (v > _threshold) selBuf[selCount++] = j;
                }

                _variances = varVec;
                if (selCount == 0)
                {
                    _selectedIndices = new[] { bestIdx };
                }
                else
                {
                    var selected = new int[selCount];
                    Array.Copy(selBuf, 0, selected, 0, selCount);
                    _selectedIndices = selected;
                }
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                ref float srcRef = ref MemoryMarshal.GetReference(src);
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                        sums[j] += Unsafe.Add(ref srcRef, row + j);
                }

                for (int j = 0; j < p; j++) sums[j] *= invN;

                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref srcRef, row + j) - sums[j];
                        sumSq[j] += d * d;
                    }
                }

                var varVec = new Vector<T>(p);
                Span<float> dst = Unsafe.As<Vector<float>>(varVec).AsWritableSpan();
                float threshF = (float)_threshold;
                int selCount = 0;
                int bestIdx = 0;
                float bestVal = float.NegativeInfinity;
                for (int j = 0; j < p; j++)
                {
                    float v = (float)(sumSq[j] * invN);
                    dst[j] = v;
                    if (v > bestVal) { bestVal = v; bestIdx = j; }
                    if (v > threshF) selBuf[selCount++] = j;
                }

                _variances = varVec;
                if (selCount == 0)
                {
                    _selectedIndices = new[] { bestIdx };
                }
                else
                {
                    var selected = new int[selCount];
                    Array.Copy(selBuf, 0, selected, 0, selCount);
                    _selectedIndices = selected;
                }
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sums);
            ArrayPool<double>.Shared.Return(sumSq);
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

        bool isIdentity = k == p;
        for (int c = 0; c < k; c++)
        {
            int column = selectedIndices[c];
            if ((uint)column >= (uint)p)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices));
            if (isIdentity && column != c)
                isIdentity = false;
        }

        if (n == 0)
            return result;

        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        if (isIdentity)
        {
            srcSpan.CopyTo(dstSpan);
            return result;
        }

        ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
        ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

        for (int r = 0; r < n; r++)
        {
            int srcRow = r * p;
            int dstRow = r * k;
            for (int c = 0; c < k; c++)
                Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + selectedIndices[c]);
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("VarianceThreshold does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VarianceThreshold has not been fitted.");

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
