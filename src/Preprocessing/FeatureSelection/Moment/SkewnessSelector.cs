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

namespace AiDotNet.Preprocessing.FeatureSelection.Moment;

/// <summary>
/// Skewness based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their skewness values, identifying features
/// with asymmetric distributions that may capture important patterns.
/// </para>
/// <para><b>For Beginners:</b> Skewness measures how lopsided a distribution is.
/// Positive skewness means a long right tail, negative skewness means a long
/// left tail. Features with moderate skewness often contain useful information.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SkewnessSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _preferHighSkewness;

    private Vector<T>? _skewnessValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool PreferHighSkewness => _preferHighSkewness;
    public Vector<T>? SkewnessValues => _skewnessValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SkewnessSelector(
        int nFeaturesToSelect = 10,
        bool preferHighSkewness = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _preferHighSkewness = preferHighSkewness;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n == 0)
            throw new InvalidOperationException("At least one sample is required to compute skewness.");

        if (TryFitDirectCpu(data, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = FeatureSelectionTensorOps.CenteredColumnStd(centered);

        // Constant columns (std < 1e-10) get 0; the others get the skewness E[(X-μ)³] / σ³
        // (scipy.stats.skew(bias=True)).
        var constant = engine.TensorLessThan(std, NumOps.FromDouble(1e-10));
        var safeStd = engine.TensorWhere(constant, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), std);
        var z = engine.TensorDivide(centered, engine.Reshape(safeStd, new[] { 1, p }));
        var moment3 = engine.ReduceMean(engine.TensorMultiply(engine.TensorSquare(z), z), new[] { 0 }, false);
        var skewness = engine.TensorWhere(constant, new Tensor<T>(new[] { p }), moment3);
        _skewnessValues = skewness.ToVector();

        // Select features based on preference: high absolute skewness, or low skewness (more symmetric)
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var magnitude = engine.TensorAbs(skewness);
        _selectedIndices = _preferHighSkewness
            ? PreprocessingTensorOps.TopKIndicesSorted(magnitude, numToSelect)
            : PreprocessingTensorOps.BottomKIndicesSorted(magnitude, numToSelect);

        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, int n, int p)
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

        var scoresVec = new Vector<T>(p);
        if (p == 0)
        {
            _skewnessValues = scoresVec;
            _selectedIndices = Array.Empty<int>();
            return true;
        }

        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        double[] absVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        double invN = 1.0 / n;

        try
        {
            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++) sum += Unsafe.Add(ref dRef, i * p + j);
                    double mean = sum * invN;
                    double m2 = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - mean;
                        m2 += dx * dx;
                    }

                    m2 *= invN;
                    double std = Math.Sqrt(m2);
                    double skew = 0.0;
                    if (!(std < 1e-10))
                    {
                        for (int i = 0; i < n; i++)
                        {
                            double z = (Unsafe.Add(ref dRef, i * p + j) - mean) / std;
                            skew += z * z * z;
                        }
                        skew *= invN;
                    }
                    Unsafe.Add(ref sRef, j) = skew;
                    absVals[j] = Math.Abs(skew);
                    order[j] = j;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++) sum += Unsafe.Add(ref dRef, i * p + j);
                    double mean = sum * invN;
                    double m2 = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - mean;
                        m2 += dx * dx;
                    }

                    m2 *= invN;
                    double std = Math.Sqrt(m2);
                    float skew = 0f;
                    if (!(std < 1e-10))
                    {
                        double standardizedMoment3 = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double z = (Unsafe.Add(ref dRef, i * p + j) - mean) / std;
                            standardizedMoment3 += z * z * z;
                        }
                        skew = (float)(standardizedMoment3 * invN);
                    }
                    Unsafe.Add(ref sRef, j) = skew;
                    absVals[j] = Math.Abs((double)skew);
                    order[j] = j;
                }
            }

            if (_preferHighSkewness)
            {
                Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = absVals[b].CompareTo(absVals[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
            }
            else
            {
                Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = absVals[a].CompareTo(absVals[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            Array.Copy(order, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(absVals);
            ArrayPool<int>.Shared.Return(order);
        }

        _skewnessValues = scoresVec;
        return true;
    }

    public new Matrix<T> FitTransform(Matrix<T> data)
    {
        Fit(data);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SkewnessSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            for (int k = 0; k < dstCols; k++)
            {
                if ((uint)_selectedIndices[k] >= (uint)srcCols)
                    throw new ArgumentOutOfRangeException(nameof(data), $"Column index {_selectedIndices[k]} is out of range [0, {srcCols}).");
            }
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
        throw new NotSupportedException("SkewnessSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SkewnessSelector has not been fitted.");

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
