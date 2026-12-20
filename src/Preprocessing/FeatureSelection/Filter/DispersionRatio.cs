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
/// Dispersion Ratio for comparing within-class to between-class variation.
/// </summary>
/// <remarks>
/// <para>
/// The dispersion ratio measures the ratio of between-class variance to within-class
/// variance. Features with high dispersion ratios have well-separated class means
/// relative to the variation within each class.
/// </para>
/// <para><b>For Beginners:</b> A good feature for classification should have class
/// groups that are far apart (high between-class variance) and tight clusters
/// (low within-class variance). The dispersion ratio captures this by dividing
/// the separation by the spread. High values mean easy-to-separate classes.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DispersionRatio<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _minRatio;

    private Vector<T>? _dispersionRatios;
    private Vector<T>? _betweenClassVariances;
    private Vector<T>? _withinClassVariances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DispersionRatios => _dispersionRatios;
    public Vector<T>? BetweenClassVariances => _betweenClassVariances;
    public Vector<T>? WithinClassVariances => _withinClassVariances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DispersionRatio(
        int nFeaturesToSelect = 10,
        double minRatio = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _minRatio = minRatio;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "DispersionRatio requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        var X = Tensor<T>.FromMatrix(data);

        // Group samples by class (rounded target values)
        PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        int k = classes.Length;
        if (k < 2)
            throw new ArgumentException("At least 2 classes are required.");

        // Between-class variance sum_c n_c (mean_c - mean)^2 / n and within-class variance sum (x - mean_class)^2 / n
        T count = NumOps.FromDouble(n);
        var classMeans = FeatureScoringTensorOps.GroupMeans(PreprocessingTensorOps.ClassOneHot<T>(classIndex, k), X, out var classCounts);
        var overallMean = engine.TensorBroadcastTo(engine.ReduceMean(X, new[] { 0 }, true), new[] { k, p });
        var betweenVar = engine.TensorDivideScalar(engine.ReduceSum(engine.TensorMultiply(
            engine.TensorSquare(engine.TensorSubtract(classMeans, overallMean)),
            engine.TensorBroadcastTo(engine.Reshape(classCounts, new[] { k, 1 }), new[] { k, p })), new[] { 0 }, false), count);
        var withinVar = engine.TensorDivideScalar(engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(X,
            engine.TensorIndexSelect(classMeans, new Tensor<int>(classIndex, new[] { n }), 0))), new[] { 0 }, false), count);
        _betweenClassVariances = betweenVar.ToVector();
        _withinClassVariances = withinVar.ToVector();

        // Dispersion ratio (0 when the within-class variance is not above 1e-10)
        var usable = engine.TensorGreaterThan(withinVar, PreprocessingTensorOps.Tolerance<T>(1e-10));
        var dispersionRatios = engine.TensorWhere(usable, engine.TensorDivide(betweenVar,
            engine.TensorWhere(usable, withinVar, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One))), new Tensor<T>(new[] { p }));
        _dispersionRatios = dispersionRatios.ToVector();

        // Select features above threshold or top by ratio
        var candidates = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            PreprocessingTensorOps.AtLeast(dispersionRatios, NumOps.FromDouble(_minRatio))));

        if (candidates.Count >= _nFeaturesToSelect)
        {
            _selectedIndices = PreprocessingTensorOps.StableOrder(dispersionRatios, descending: true)
                .Where(j => candidates.Contains(j))
                .Take(_nFeaturesToSelect)
                .OrderBy(x => x)
                .ToArray();
        }
        else
        {
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(dispersionRatios, Math.Min(_nFeaturesToSelect, p));
        }

        IsFitted = true;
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
            throw new InvalidOperationException("DispersionRatio has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int[] rawLabels = ArrayPool<int>.Shared.Rent(n);
        int[] sortedLabels = ArrayPool<int>.Shared.Rent(n);
        int[] classIndex = ArrayPool<int>.Shared.Rent(n);
        int[]? classCounts = null;
        double[]? classMeans = null;
        double[] overallMean = ArrayPool<double>.Shared.Rent(p);
        double[] betweenVar = ArrayPool<double>.Shared.Rent(p);
        double[] withinVar = ArrayPool<double>.Shared.Rent(p);
        double[] ratios = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    int lbl = (int)Math.Round(Unsafe.Add(ref yRef, i));
                    rawLabels[i] = lbl;
                    sortedLabels[i] = lbl;
                }
            }

            Array.Sort(sortedLabels, 0, n);
            int k = 0;
            for (int i = 0; i < n; i++)
            {
                if (i == 0 || sortedLabels[i] != sortedLabels[i - 1])
                    sortedLabels[k++] = sortedLabels[i];
            }

            if (k < 2)
                throw new ArgumentException("At least 2 classes are required.");

            classCounts = ArrayPool<int>.Shared.Rent(k);
            Array.Clear(classCounts, 0, k);
            for (int i = 0; i < n; i++)
            {
                int c = Array.BinarySearch(sortedLabels, 0, k, rawLabels[i]);
                classIndex[i] = c;
                classCounts[c]++;
            }

            classMeans = ArrayPool<double>.Shared.Rent(k * p);
            Array.Clear(classMeans, 0, k * p);
            Array.Clear(overallMean, 0, p);
            Array.Clear(betweenVar, 0, p);
            Array.Clear(withinVar, 0, p);

            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            double invN = 1.0 / n;

            if (isDouble)
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double v = Unsafe.Add(ref dRef, rowOff + f);
                        overallMean[f] += v;
                        classMeans[cOff + f] += v;
                    }
                }
                for (int f = 0; f < p; f++) overallMean[f] *= invN;
                for (int c = 0; c < k; c++)
                {
                    double invCc = 1.0 / classCounts[c];
                    int cOff = c * p;
                    for (int f = 0; f < p; f++) classMeans[cOff + f] *= invCc;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - classMeans[cOff + f];
                        withinVar[f] += diff * diff;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double v = Unsafe.Add(ref dRef, rowOff + f);
                        overallMean[f] += v;
                        classMeans[cOff + f] += v;
                    }
                }
                for (int f = 0; f < p; f++) overallMean[f] *= invN;
                for (int c = 0; c < k; c++)
                {
                    double invCc = 1.0 / classCounts[c];
                    int cOff = c * p;
                    for (int f = 0; f < p; f++) classMeans[cOff + f] *= invCc;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    int cOff = classIndex[i] * p;
                    for (int f = 0; f < p; f++)
                    {
                        double diff = Unsafe.Add(ref dRef, rowOff + f) - classMeans[cOff + f];
                        withinVar[f] += diff * diff;
                    }
                }
            }

            for (int c = 0; c < k; c++)
            {
                int cc = classCounts[c];
                int cOff = c * p;
                for (int f = 0; f < p; f++)
                {
                    double diff = classMeans[cOff + f] - overallMean[f];
                    betweenVar[f] += cc * diff * diff;
                }
            }

            double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
            double minRatio = isDouble ? _minRatio : (float)_minRatio;
            int candCount = 0;
            for (int f = 0; f < p; f++)
            {
                double bv = betweenVar[f] * invN;
                double wv = withinVar[f] * invN;
                if (!isDouble)
                {
                    bv = (float)bv;
                    wv = (float)wv;
                }
                betweenVar[f] = bv;
                withinVar[f] = wv;
                double r = wv > tol ? (isDouble ? bv / wv : (float)((float)bv / (float)wv)) : 0.0;
                ratios[f] = r;
                if (r >= minRatio) candCount++;
            }

            var bvVec = new Vector<T>(p);
            var wvVec = new Vector<T>(p);
            var rVec = new Vector<T>(p);
            if (isDouble)
            {
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bvVec.AsWritableSpan()));
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(wvVec.AsWritableSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref bRef, f) = betweenVar[f];
                    Unsafe.Add(ref wRef, f) = withinVar[f];
                    Unsafe.Add(ref rRef, f) = ratios[f];
                }
            }
            else
            {
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bvVec.AsWritableSpan()));
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(wvVec.AsWritableSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rVec.AsWritableSpan()));
                for (int f = 0; f < p; f++)
                {
                    Unsafe.Add(ref bRef, f) = (float)betweenVar[f];
                    Unsafe.Add(ref wRef, f) = (float)withinVar[f];
                    Unsafe.Add(ref rRef, f) = (float)ratios[f];
                }
            }

            _betweenClassVariances = bvVec;
            _withinClassVariances = wvVec;
            _dispersionRatios = rVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            if (candCount >= _nFeaturesToSelect)
            {
                int[] order = ArrayPool<int>.Shared.Rent(candCount);
                try
                {
                    int idx = 0;
                    for (int f = 0; f < p; f++)
                        if (ratios[f] >= minRatio) order[idx++] = f;
                    Array.Sort(order, 0, candCount, Comparer<int>.Create((a, b) =>
                    {
                        int cmp = ratios[b].CompareTo(ratios[a]);
                        return cmp != 0 ? cmp : a.CompareTo(b);
                    }));
                    var selected = new int[numToSelect];
                    Array.Copy(order, 0, selected, 0, numToSelect);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                }
            }
            else
            {
                _selectedIndices = SelectTopKIndicesSorted(ratios, p, numToSelect);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rawLabels);
            ArrayPool<int>.Shared.Return(sortedLabels);
            ArrayPool<int>.Shared.Return(classIndex);
            if (classCounts is not null) ArrayPool<int>.Shared.Return(classCounts);
            if (classMeans is not null) ArrayPool<double>.Shared.Return(classMeans);
            ArrayPool<double>.Shared.Return(overallMean);
            ArrayPool<double>.Shared.Return(betweenVar);
            ArrayPool<double>.Shared.Return(withinVar);
            ArrayPool<double>.Shared.Return(ratios);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k)
    {
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < p; i++) order[i] = i;
            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[k];
            Array.Copy(order, 0, selected, 0, k);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DispersionRatio does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DispersionRatio has not been fitted.");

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
