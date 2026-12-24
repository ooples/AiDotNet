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

namespace AiDotNet.Preprocessing.FeatureSelection.Kernel;

/// <summary>
/// Polynomial Kernel based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their importance in a polynomial kernel space,
/// capturing polynomial relationships with the target.
/// </para>
/// <para><b>For Beginners:</b> The polynomial kernel can detect relationships
/// that are polynomial in nature (like x^2, x*y, etc.). This selector finds
/// features that have strong polynomial relationships with the target.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PolynomialKernelSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _degree;
    private readonly double _coef0;

    private Vector<T>? _kernelScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int Degree => _degree;
    public double Coef0 => _coef0;
    public Vector<T>? KernelScores => _kernelScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PolynomialKernelSelector(
        int nFeaturesToSelect = 10,
        int degree = 3,
        double coef0 = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _degree = degree;
        _coef0 = coef0;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "PolynomialKernelSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var standardized = FeatureSelectionTensorOps.StandardizeColumnsOrKeep(Tensor<T>.FromMatrix(data));

        // Target similarity of each pair i < j: 1 - |y_i - y_j| / (1 + |y_i - y_j|)
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
        var targetGap = engine.TensorAbs(engine.TensorSubtract(
            engine.TensorBroadcastTo(y, new[] { n, n }), engine.TensorBroadcastTo(engine.TensorTranspose(y), new[] { n, n })));
        var similarity = PreprocessingTensorOps.OneMinus(
            engine.TensorDivide(targetGap, engine.TensorAddScalar(targetGap, NumOps.One)));
        var upper = FeatureSelectionTensorOps.StrictUpperMask<T>(n);

        // Kernel-target alignment of each feature's polynomial kernel k(a, b) = (a b + coef0)^degree
        T coef0 = NumOps.FromDouble(_coef0);
        var sums = FeatureSelectionTensorOps.KernelWeightedSums(
            standardized,
            column => FeatureSelectionTensorOps.IntegerPower(
                engine.TensorAddScalar(engine.TensorMatMul(column, engine.TensorTranspose(column)), coef0), _degree),
            new[] { engine.TensorMultiply(upper, similarity) },
            new[] { upper });
        var numerator = engine.Reshape(engine.TensorSlice(sums, new[] { 0, 0 }, new[] { p, 1 }), new[] { p });
        var denominator = engine.Reshape(engine.TensorSlice(sums, new[] { 0, 1 }, new[] { p, 1 }), new[] { p });
        var defined = engine.TensorGreaterThan(denominator, NumOps.FromDouble(1e-10));
        var safeDenominator = engine.TensorWhere(defined, denominator, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        var scores = engine.TensorWhere(defined, engine.TensorDivide(numerator, engine.TensorSqrt(safeDenominator)), new Tensor<T>(new[] { p }));
        _kernelScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0 || _degree < 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        if (n < 2)
        {
            scoresArr.Clear();
            _kernelScores = scoresVec;
            _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
            return true;
        }

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        int nPairs = n * (n - 1) / 2;
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] simUpper = ArrayPool<double>.Shared.Rent(nPairs);
        double[] colBuf = ArrayPool<double>.Shared.Rent(n);

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref tRef, i);
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref tRef, i);
            }

            int pairIdx = 0;
            for (int i = 0; i < n - 1; i++)
            {
                double yi = yVals[i];
                for (int k = i + 1; k < n; k++)
                {
                    double gap = Math.Abs(yi - yVals[k]);
                    simUpper[pairIdx++] = 1.0 - gap / (1.0 + gap);
                }
            }

            double invN = 1.0 / n;
            double coef0 = _coef0;
            int degree = _degree;

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        colBuf[i] = v;
                        sum += v;
                    }

                    double mean = sum * invN;
                    double ss = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = colBuf[i] - mean;
                        ss += dx * dx;
                    }

                    double std = Math.Sqrt(ss * invN);
                    if (std > 1e-10)
                    {
                        double invStd = 1.0 / std;
                        for (int i = 0; i < n; i++)
                        {
                            colBuf[i] = (colBuf[i] - mean) * invStd;
                        }
                    }

                    double num = 0.0;
                    double den = 0.0;
                    int idx = 0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double xi = colBuf[i];
                        for (int k = i + 1; k < n; k++)
                        {
                            double kv = IntPow(xi * colBuf[k] + coef0, degree);
                            num += kv * simUpper[idx++];
                            den += kv * kv;
                        }
                    }

                    Unsafe.Add(ref sRef, j) = den > 1e-10 ? num / Math.Sqrt(den) : 0.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + j);
                        colBuf[i] = v;
                        sum += v;
                    }

                    double mean = sum * invN;
                    double ss = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = colBuf[i] - mean;
                        ss += dx * dx;
                    }

                    double std = Math.Sqrt(ss * invN);
                    if (std > 1e-10)
                    {
                        double invStd = 1.0 / std;
                        for (int i = 0; i < n; i++)
                        {
                            colBuf[i] = (colBuf[i] - mean) * invStd;
                        }
                    }

                    double num = 0.0;
                    double den = 0.0;
                    int idx = 0;
                    for (int i = 0; i < n - 1; i++)
                    {
                        double xi = colBuf[i];
                        for (int k = i + 1; k < n; k++)
                        {
                            double kv = IntPow(xi * colBuf[k] + coef0, degree);
                            num += kv * simUpper[idx++];
                            den += kv * kv;
                        }
                    }

                    Unsafe.Add(ref sRef, j) = den > 1e-10 ? (float)(num / Math.Sqrt(den)) : 0f;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(simUpper);
            ArrayPool<double>.Shared.Return(colBuf);
        }

        _kernelScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double IntPow(double x, int exp)
    {
        if (exp == 0) return 1.0;
        if (exp == 1) return x;
        if (exp == 2) return x * x;
        if (exp == 3) return x * x * x;
        double res = 1.0;
        double b = x;
        int e = exp;
        while (e > 0)
        {
            if ((e & 1) != 0) res *= b;
            b *= b;
            e >>= 1;
        }

        return res;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
        }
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
            throw new InvalidOperationException("PolynomialKernelSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("PolynomialKernelSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PolynomialKernelSelector has not been fitted.");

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
