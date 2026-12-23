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

namespace AiDotNet.Preprocessing.FeatureSelection.Distribution;

/// <summary>
/// Gaussianity (Normality) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on how closely their distributions match a Gaussian
/// (normal) distribution, using the Jarque-Bera test statistic.
/// </para>
/// <para><b>For Beginners:</b> Many statistical methods assume data follows a
/// bell curve (normal distribution). This selector measures how "normal" each
/// feature is. You can select features that are most normal (for parametric methods)
/// or least normal (to find interesting non-standard patterns).
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GaussianitySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _preferGaussian;

    private Vector<T>? _jbStatistics;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool PreferGaussian => _preferGaussian;
    public Vector<T>? JBStatistics => _jbStatistics;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GaussianitySelector(
        int nFeaturesToSelect = 10,
        bool preferGaussian = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _preferGaussian = preferGaussian;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var engine = Engine;
        var jb = JarqueBera(Tensor<T>.FromMatrix(data));
        _jbStatistics = jb.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        if (_preferGaussian)
        {
            // Prefer features with low JB statistic (more Gaussian)
            _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(jb, numToSelect);
        }
        else
        {
            // Prefer features with high JB statistic (less Gaussian), excluding constant features
            var isConstant = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
                PreprocessingTensorOps.Not(engine.TensorLessThan(jb, NumOps.MaxValue))));
            _selectedIndices = PreprocessingTensorOps.StableOrder(jb, descending: true)
                .Where(j => !isConstant.Contains(j))
                .Take(numToSelect)
                .OrderBy(x => x)
                .ToArray();
        }
        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        double[] mean = ArrayPool<double>.Shared.Rent(p);
        double[] varSum = ArrayPool<double>.Shared.Rent(p);
        double[] m3 = ArrayPool<double>.Shared.Rent(p);
        double[] m4 = ArrayPool<double>.Shared.Rent(p);
        double[] jb = ArrayPool<double>.Shared.Rent(p);
        bool[] isConst = ArrayPool<bool>.Shared.Rent(p);

        try
        {
            Array.Clear(mean, 0, p);
            Array.Clear(varSum, 0, p);
            Array.Clear(m3, 0, p);
            Array.Clear(m4, 0, p);

            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                        mean[j] += Unsafe.Add(ref dData, rowOff + j);
                }
                else
                {
                    for (int j = 0; j < p; j++)
                        mean[j] += Unsafe.Add(ref fData, rowOff + j);
                }
            }

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
                mean[j] *= invN;

            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref dData, rowOff + j) - mean[j];
                        varSum[j] += d * d;
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++)
                    {
                        double d = Unsafe.Add(ref fData, rowOff + j) - mean[j];
                        varSum[j] += d * d;
                    }
                }
            }

            for (int j = 0; j < p; j++)
            {
                double std = Math.Sqrt(varSum[j] * invN);
                varSum[j] = std;
                isConst[j] = std < 1e-10;
            }

            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                if (isDouble)
                {
                    for (int j = 0; j < p; j++)
                    {
                        if (isConst[j]) continue;
                        double z = (Unsafe.Add(ref dData, rowOff + j) - mean[j]) / varSum[j];
                        double z2 = z * z;
                        m3[j] += z2 * z;
                        m4[j] += z2 * z2;
                    }
                }
                else
                {
                    for (int j = 0; j < p; j++)
                    {
                        if (isConst[j]) continue;
                        double z = (Unsafe.Add(ref fData, rowOff + j) - mean[j]) / varSum[j];
                        double z2 = z * z;
                        m3[j] += z2 * z;
                        m4[j] += z2 * z2;
                    }
                }
            }

            double nOver6 = n / 6.0;
            double maxSentinel = isDouble ? double.MaxValue : float.MaxValue;
            for (int j = 0; j < p; j++)
            {
                if (isConst[j])
                {
                    jb[j] = maxSentinel;
                }
                else
                {
                    double skew = m3[j] * invN;
                    double kurt = m4[j] * invN - 3.0;
                    jb[j] = nOver6 * (skew * skew + 0.25 * kurt * kurt);
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = jb[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)jb[j];
            }
            _jbStatistics = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                if (_preferGaussian)
                {
                    for (int j = 0; j < p; j++) order[j] = j;
                    Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                    {
                        bool aNaN = double.IsNaN(jb[aIdx]);
                        bool bNaN = double.IsNaN(jb[bIdx]);
                        int cmp = aNaN != bNaN
                            ? (aNaN ? 1 : -1)
                            : jb[aIdx].CompareTo(jb[bIdx]);
                        return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                    }));
                    var selected = new int[numToSelect];
                    Array.Copy(order, 0, selected, 0, numToSelect);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                else
                {
                    int nonConstCount = 0;
                    for (int j = 0; j < p; j++)
                    {
                        if (jb[j] < maxSentinel)
                            order[nonConstCount++] = j;
                    }
                    Array.Sort(order, 0, nonConstCount, Comparer<int>.Create((aIdx, bIdx) =>
                    {
                        int cmp = jb[bIdx].CompareTo(jb[aIdx]);
                        return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                    }));
                    int take = Math.Min(numToSelect, nonConstCount);
                    var selected = new int[take];
                    Array.Copy(order, 0, selected, 0, take);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(mean);
            ArrayPool<double>.Shared.Return(varSum);
            ArrayPool<double>.Shared.Return(m3);
            ArrayPool<double>.Shared.Return(m4);
            ArrayPool<double>.Shared.Return(jb);
            ArrayPool<bool>.Shared.Return(isConst);
        }
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <summary>
    /// Jarque-Bera statistic of every column, JB = n/6 * (S² + K²/4) from population moments; lower is more
    /// Gaussian and a constant column gets the maximum value. Half widens to double for the moments, since
    /// squared deviations pass 65504 for representable data, and only the statistic is cast back.
    /// </summary>
    internal static Tensor<T> JarqueBera(Tensor<T> x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            var wideEngine = AiDotNetEngine.Current;
            var wide = GaussianitySelector<double>.JarqueBera(x.Cast<double>());
            // Constant columns carry double.MaxValue and map to T's maximum; every real statistic stays below that
            // maximum so the constant-column sentinel remains distinguishable after the cast.
            var constantColumns = PreprocessingTensorOps.Not(wideEngine.TensorLessThan(wide, double.MaxValue)).Cast<T>();
            var below = wideEngine.TensorMin(wide, ops.ToDouble(ops.MaxValue) * (1 - 1.0 / 64)).Cast<T>();
            return wideEngine.TensorWhere(
                constantColumns, PreprocessingTensorOps.Filled(new[] { wide.Length }, ops.MaxValue), below);
        }

        var engine = AiDotNetEngine.Current;
        int n = x.Shape[0];
        int p = x.Shape[1];
        var shape = new[] { n, p };

        // Population moments of every feature
        var centered = engine.TensorSubtract(x, engine.TensorBroadcastTo(engine.ReduceMean(x, new[] { 0 }, true), shape));
        var std = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(centered), new[] { 0 }, true));
        var z = engine.TensorDivide(centered, engine.TensorBroadcastTo(std, shape));
        var zSquared = engine.TensorSquare(z);

        // Compute skewness
        var skewness = engine.ReduceMean(engine.TensorMultiply(zSquared, z), new[] { 0 }, false);

        // Compute excess kurtosis
        var kurtosis = engine.TensorSubtractScalar(
            engine.ReduceMean(engine.TensorSquare(zSquared), new[] { 0 }, false), ops.FromDouble(3));

        // Jarque-Bera test statistic: JB = n/6 * (S² + K²/4)
        // Lower JB = more Gaussian; a constant feature gets the maximum value (very non-normal)
        var jb = engine.TensorMultiplyScalar(
            engine.TensorAdd(engine.TensorSquare(skewness), engine.TensorDivideScalar(engine.TensorSquare(kurtosis), ops.FromDouble(4.0))),
            ops.FromDouble(n / 6.0));
        var constant = engine.TensorLessThan(engine.Reshape(std, new[] { p }), PreprocessingTensorOps.Tolerance<T>(1e-10));
        return engine.TensorWhere(constant, PreprocessingTensorOps.Filled(new[] { p }, ops.MaxValue), jb);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GaussianitySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("GaussianitySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GaussianitySelector has not been fitted.");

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
