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
/// Coefficient of Variation based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their coefficient of variation (CV), which measures
/// the relative variability compared to the mean.
/// </para>
/// <para><b>For Beginners:</b> CV is the ratio of standard deviation to the mean.
/// Features with higher CV have more relative variability, which often indicates
/// they carry useful information for distinguishing between samples.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CoefOfVariationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _preferHighCV;

    private Vector<T>? _cvValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool PreferHighCV => _preferHighCV;
    public Vector<T>? CVValues => _cvValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CoefOfVariationSelector(
        int nFeaturesToSelect = 10,
        bool preferHighCV = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _preferHighCV = preferHighCV;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n == 0)
            throw new InvalidOperationException("At least one sample is required to compute the coefficient of variation.");

        if (TryFitDirectCpu(data, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);
        var mean = FilterStatisticTensorOps.ColumnMeans(x);
        var std = FeatureSelectionTensorOps.CenteredColumnStd(FilterStatisticTensorOps.CenterColumns(x));

        // CV = std / |mean| (absolute mean handles negative values); 0 where |mean| <= 1e-10
        var absMean = engine.TensorAbs(engine.Reshape(mean, new[] { p }));
        var defined = engine.TensorGreaterThan(absMean, NumOps.FromDouble(1e-10));
        var safeMean = engine.TensorWhere(defined, absMean, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        var cv = engine.TensorWhere(defined, engine.TensorDivide(std, safeMean), new Tensor<T>(new[] { p }));
        _cvValues = cv.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        if (_preferHighCV)
        {
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(cv, numToSelect);
        }
        else
        {
            // Lowest CV among the features whose CV is above 1e-10; the others rank last and are never taken
            var candidates = engine.TensorGreaterThan(cv, NumOps.FromDouble(1e-10));
            int candidateCount = PreprocessingTensorOps.CountNonZero(candidates);
            T beyond = p == 0 ? NumOps.One : NumOps.Add(engine.TensorMaxValue(cv), NumOps.One);
            var ranked = engine.TensorWhere(candidates, cv, PreprocessingTensorOps.Filled(new[] { p }, beyond));
            _selectedIndices = PreprocessingTensorOps.BottomKIndicesSorted(ranked, Math.Min(numToSelect, candidateCount));
        }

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
            _cvValues = scoresVec;
            _selectedIndices = Array.Empty<int>();
            return true;
        }

        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        double[] cvVals = ArrayPool<double>.Shared.Rent(p);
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
                    double absMean = Math.Abs(mean);
                    double cv = 0.0;
                    if (absMean > 1e-10)
                    {
                        double ss = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = Unsafe.Add(ref dRef, i * p + j) - mean;
                            ss += dx * dx;
                        }

                        cv = Math.Sqrt(ss * invN) / absMean;
                    }

                    Unsafe.Add(ref sRef, j) = cv;
                    cvVals[j] = cv;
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
                    double absMean = Math.Abs(mean);
                    float cv = 0f;
                    if (absMean > 1e-10)
                    {
                        double ss = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = Unsafe.Add(ref dRef, i * p + j) - mean;
                            ss += dx * dx;
                        }

                        cv = (float)(Math.Sqrt(ss * invN) / absMean);
                    }

                    Unsafe.Add(ref sRef, j) = cv;
                    cvVals[j] = cv;
                    order[j] = j;
                }
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            if (_preferHighCV)
            {
                Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = cvVals[b].CompareTo(cvVals[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));

                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            else
            {
                int candCount = 0;
                for (int j = 0; j < p; j++)
                {
                    if (cvVals[j] > 1e-10)
                    {
                        order[candCount++] = j;
                    }
                }

                Array.Sort(order, 0, candCount, Comparer<int>.Create((a, b) =>
                {
                    int cmp = cvVals[a].CompareTo(cvVals[b]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));

                int take = Math.Min(numToSelect, candCount);
                var selected = new int[take];
                Array.Copy(order, 0, selected, 0, take);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(cvVals);
            ArrayPool<int>.Shared.Return(order);
        }

        _cvValues = scoresVec;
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
            throw new InvalidOperationException("CoefOfVariationSelector has not been fitted.");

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
        throw new NotSupportedException("CoefOfVariationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CoefOfVariationSelector has not been fitted.");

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
