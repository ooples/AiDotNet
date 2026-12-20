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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Coefficient of Variation (CV) for unsupervised feature selection.
/// </summary>
/// <remarks>
/// <para>
/// The coefficient of variation is the ratio of standard deviation to mean,
/// expressed as a percentage. Features with low CV have relatively little
/// variation and may not be informative.
/// </para>
/// <para><b>For Beginners:</b> Some features barely change across samples (low CV),
/// while others vary a lot (high CV). Features that don't change much probably
/// can't distinguish between different outcomes. CV is useful when features are
/// on different scales, because it measures relative variation.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CoefficientOfVariation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minCV;

    private Vector<T>? _cvValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? CVValues => _cvValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CoefficientOfVariation(
        int nFeaturesToSelect = 10,
        double minCV = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minCV = minCV;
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
            FitCoreCpuFast(data, n, p);
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);

        // Coefficient of variation std / |mean| (population std; 0 for a near-zero mean)
        var absMeans = engine.TensorAbs(engine.ReduceMean(X, new[] { 0 }, false));
        var usable = engine.TensorGreaterThan(absMeans, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var cvValues = engine.TensorWhere(usable, engine.TensorDivide(FeatureScoringTensorOps.ColumnStd(X),
            engine.TensorWhere(usable, absMeans, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One))),
            new Tensor<T>(new[] { p }));
        _cvValues = cvValues.ToVector();

        // Select features above threshold or top by CV
        var candidates = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            PreprocessingTensorOps.AtLeast(cvValues, NumOps.FromDouble(_minCV))));

        if (candidates.Count >= _nFeaturesToSelect)
        {
            _selectedIndices = PreprocessingTensorOps.StableOrder(cvValues, descending: true)
                .Where(j => candidates.Contains(j))
                .Take(_nFeaturesToSelect)
                .OrderBy(x => x)
                .ToArray();
        }
        else
        {
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(cvValues, Math.Min(_nFeaturesToSelect, p));
        }

        IsFitted = true;
    }

    private void FitCoreCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        double[] cvArr = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            ref T xBase = ref MemoryMarshal.GetReference(data.AsSpan());
            for (int j = 0; j < p; j++)
            {
                double sum = 0.0;
                if (isDouble)
                {
                    ref double xRef = ref Unsafe.As<T, double>(ref xBase);
                    for (int i = 0; i < n; i++)
                        sum += Unsafe.Add(ref xRef, i * p + j);
                    double mean = sum * invN;
                    double absMean = Math.Abs(mean);
                    if (absMean > 1e-10)
                    {
                        double ss = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double d = Unsafe.Add(ref xRef, i * p + j) - mean;
                            ss += d * d;
                        }
                        cvArr[j] = Math.Sqrt(ss * invN) / absMean;
                    }
                    else
                    {
                        cvArr[j] = 0.0;
                    }
                }
                else
                {
                    ref float xRef = ref Unsafe.As<T, float>(ref xBase);
                    for (int i = 0; i < n; i++)
                        sum += Unsafe.Add(ref xRef, i * p + j);
                    double mean = sum * invN;
                    double absMean = Math.Abs((float)mean);
                    if (absMean > 1e-10f)
                    {
                        double ss = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double d = Unsafe.Add(ref xRef, i * p + j) - mean;
                            ss += d * d;
                        }
                        cvArr[j] = Math.Sqrt(ss * invN) / absMean;
                    }
                    else
                    {
                        cvArr[j] = 0.0;
                    }
                }
            }

            var cvVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cvVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = cvArr[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cvVec.AsWritableSpan()));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)cvArr[j];
            }
            _cvValues = cvVec;

            int topK = Math.Min(_nFeaturesToSelect, p);
            double minCv = isDouble ? _minCV : (float)_minCV;
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                double val = isDouble ? cvArr[j] : (float)cvArr[j];
                if (!double.IsNaN(val) && val >= minCv)
                    order[candCount++] = j;
            }

            int sortLen;
            if (candCount >= _nFeaturesToSelect)
            {
                sortLen = candCount;
            }
            else
            {
                for (int j = 0; j < p; j++)
                    order[j] = j;
                sortLen = p;
            }

            Array.Sort(order, 0, sortLen, Comparer<int>.Create((a, b) =>
            {
                double va = isDouble ? cvArr[a] : (float)cvArr[a];
                double vb = isDouble ? cvArr[b] : (float)cvArr[b];
                if (double.IsNaN(va)) return double.IsNaN(vb) ? a.CompareTo(b) : 1;
                if (double.IsNaN(vb)) return -1;
                int cmp = vb.CompareTo(va);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[topK];
            Array.Copy(order, 0, selected, 0, topK);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(cvArr);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CoefficientOfVariation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int cols = data.Columns;
            int outCols = _selectedIndices.Length;
            for (int c = 0; c < outCols; c++)
            {
                if ((uint)_selectedIndices[c] >= (uint)cols)
                    throw new ArgumentOutOfRangeException(nameof(data),
                        $"Selected column index {_selectedIndices[c]} is out of range for input with {cols} columns.");
            }
            var result = new Matrix<T>(rows, outCols);
            if (rows > 0 && outCols > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
                    }
                }
                else
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                    ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int srcRow = r * cols;
                        int dstRow = r * outCols;
                        for (int c = 0; c < outCols; c++)
                            Unsafe.Add(ref dst, dstRow + c) = Unsafe.Add(ref src, srcRow + _selectedIndices[c]);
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
        throw new NotSupportedException("CoefficientOfVariation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CoefficientOfVariation has not been fitted.");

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
