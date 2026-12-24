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
/// Kurtosis based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their kurtosis values, identifying features
/// with unusual tail behavior in their distributions.
/// </para>
/// <para><b>For Beginners:</b> Kurtosis measures how heavy the tails of a distribution
/// are. High kurtosis means more extreme values (outliers), while low kurtosis means
/// fewer extremes. Features with interesting kurtosis often capture important patterns.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class KurtosisSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _preferHighKurtosis;

    private Vector<T>? _kurtosisValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool PreferHighKurtosis => _preferHighKurtosis;
    public Vector<T>? KurtosisValues => _kurtosisValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public KurtosisSelector(
        int nFeaturesToSelect = 10,
        bool preferHighKurtosis = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _preferHighKurtosis = preferHighKurtosis;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n == 0)
            throw new InvalidOperationException("At least one sample is required to compute kurtosis.");

        if (TryFitDirectCpu(data, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = FeatureSelectionTensorOps.CenteredColumnStd(centered);

        // Constant columns (std < 1e-10) get 0; the others get the excess kurtosis E[(X-μ)⁴] / σ⁴ - 3
        // (Fisher's definition, scipy.stats.kurtosis(fisher=True, bias=True)).
        var constant = engine.TensorLessThan(std, NumOps.FromDouble(1e-10));
        var safeStd = engine.TensorWhere(constant, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), std);
        var z = engine.TensorDivide(centered, engine.Reshape(safeStd, new[] { 1, p }));
        var moment4 = engine.ReduceMean(engine.TensorSquare(engine.TensorSquare(z)), new[] { 0 }, false);
        var excess = engine.TensorSubtractScalar(moment4, NumOps.FromDouble(3));
        var kurtosis = engine.TensorWhere(constant, new Tensor<T>(new[] { p }), excess);
        _kurtosisValues = kurtosis.ToVector();

        // Select features based on preference: high absolute excess kurtosis, or kurtosis close to normal
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var magnitude = engine.TensorAbs(kurtosis);
        _selectedIndices = _preferHighKurtosis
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
            _kurtosisValues = scoresVec;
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
                    double kurt = 0.0;
                    if (!(std < 1e-10))
                    {
                        double standardizedMoment4 = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double z = (Unsafe.Add(ref dRef, i * p + j) - mean) / std;
                            double z2 = z * z;
                            standardizedMoment4 += z2 * z2;
                        }
                        kurt = standardizedMoment4 * invN - 3.0;
                    }
                    Unsafe.Add(ref sRef, j) = kurt;
                    absVals[j] = Math.Abs(kurt);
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
                    float kurt = 0f;
                    if (!(std < 1e-10))
                    {
                        double standardizedMoment4 = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double z = (Unsafe.Add(ref dRef, i * p + j) - mean) / std;
                            double z2 = z * z;
                            standardizedMoment4 += z2 * z2;
                        }
                        kurt = (float)(standardizedMoment4 * invN - 3.0);
                    }
                    Unsafe.Add(ref sRef, j) = kurt;
                    absVals[j] = Math.Abs((double)kurt);
                    order[j] = j;
                }
            }

            if (_preferHighKurtosis)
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

        _kurtosisValues = scoresVec;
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
            throw new InvalidOperationException("KurtosisSelector has not been fitted.");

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
        throw new NotSupportedException("KurtosisSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("KurtosisSelector has not been fitted.");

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
