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

namespace AiDotNet.Preprocessing.FeatureSelection.Stability;

/// <summary>
/// Jackknife based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their stability under jackknife resampling,
/// which systematically leaves out one sample at a time.
/// </para>
/// <para><b>For Beginners:</b> Jackknife is a resampling method that removes one
/// data point at a time and recalculates statistics. Features with consistent
/// importance scores across all jackknife samples are more reliable.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class JackknifeSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _maxJackknifeIterations;

    private Vector<T>? _meanImportance;
    private Vector<T>? _importanceVariance;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MeanImportance => _meanImportance;
    public Vector<T>? ImportanceVariance => _importanceVariance;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public JackknifeSelector(
        int nFeaturesToSelect = 10,
        int maxJackknifeIterations = 100,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _maxJackknifeIterations = maxJackknifeIterations;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "JackknifeSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var x = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);
        int nIterations = Math.Min(n, _maxJackknifeIterations);
        var allImportance = new Tensor<T>[nIterations];

        // Jackknife: leave one out at a time
        for (int leave = 0; leave < nIterations; leave++)
        {
            // Compute feature importance (|correlation| with target) on the leave-one-out rows
            int left = leave;
            var kept = Enumerable.Range(0, n).Where(i => i != left).ToArray();
            var rows = new Tensor<int>(kept, new[] { n - 1 });
            allImportance[leave] = n - 1 < 2
                ? PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero)
                : Engine.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(
                    Engine.TensorIndexSelect(x, rows, 0), Engine.TensorIndexSelect(y, rows, 0)));
        }

        // Mean and jackknife variance (Efron and Stein, 1981: (m - 1) / m sum_i (theta_i - mean)^2) of the importance
        var stacked = Engine.TensorStack(allImportance, 0);
        var mean = Engine.ReduceMean(stacked, new[] { 0 }, false);
        var variance = Engine.TensorMultiplyScalar(
            SelectorTensorOps.ColumnSumOfSquares(FilterStatisticTensorOps.CenterColumns(stacked)),
            NumOps.FromDouble((nIterations - 1) / (double)nIterations));
        _meanImportance = mean.ToVector();
        _importanceVariance = variance.ToVector();

        // Select features with high mean importance and low variance (stable): mean / (std + 1e-6)
        var stabilityScores = Engine.TensorDivide(mean,
            Engine.TensorAddScalar(Engine.TensorSqrt(variance), PreprocessingTensorOps.Tolerance<T>(1e-6)));

        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(stabilityScores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double eps = isDouble ? 1e-10 : (double)1e-10f;
        double stabEps = isDouble ? 1e-6 : (double)1e-6f;
        int nIter = Math.Min(n, _maxJackknifeIterations);
        double invN = 1.0 / n;

        var yRaw = ArrayPool<double>.Shared.Rent(n);
        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var xColRaw = ArrayPool<double>.Shared.Rent(n);
        var xColCentered = ArrayPool<double>.Shared.Rent(n);
        var looCorrs = ArrayPool<double>.Shared.Rent(Math.Max(nIter, 1));
        var meanImp = ArrayPool<double>.Shared.Rent(p);
        var varImp = ArrayPool<double>.Shared.Rent(p);
        var stability = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            double yMean = 0.0;
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double yv = Unsafe.Add(ref ySpan, i);
                    yRaw[i] = yv;
                    yMean += yv;
                }
                yMean *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = yRaw[i] - yMean;
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double yv = Unsafe.Add(ref ySpan, i);
                    yRaw[i] = yv;
                    yMean += yv;
                }
                yMean *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = yRaw[i] - yMean;
            }

            double syyFull = 0.0;
            for (int i = 0; i < n; i++) syyFull += yCentered[i] * yCentered[i];

            double looScale = n > 1 ? (double)n / (n - 1) : 0.0;
            double invIter = nIter > 0 ? 1.0 / nIter : 0.0;
            double jackVarFactor = nIter > 0 ? (nIter - 1.0) / nIter : 0.0;

            for (int j = 0; j < p; j++)
            {
                if (n - 1 < 2)
                {
                    meanImp[j] = 0.0;
                    varImp[j] = 0.0;
                    stability[j] = 0.0;
                    continue;
                }

                double xMean = 0.0;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double val = Unsafe.Add(ref dSpan, i * p + j);
                        xColRaw[i] = val;
                        xMean += val;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double val = Unsafe.Add(ref dSpan, i * p + j);
                        xColRaw[i] = val;
                        xMean += val;
                    }
                }
                xMean *= invN;

                double sxxFull = 0.0, sxyFull = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double xc = xColRaw[i] - xMean;
                    xColCentered[i] = xc;
                    sxxFull += xc * xc;
                    sxyFull += xc * yCentered[i];
                }

                // O(1) exact shifted-by-mean leave-one-out Pearson |r| for each leave = 0..nIter-1,
                // falling back to direct retained-row centering when an omitted outlier cancels variation
                double sumR = 0.0;
                for (int leave = 0; leave < nIter; leave++)
                {
                    double xc = xColCentered[leave];
                    double yc = yCentered[leave];
                    double sxxLoo = sxxFull - looScale * xc * xc;
                    double syyLoo = syyFull - looScale * yc * yc;
                    double sxyLoo = sxyFull - looScale * xc * yc;
                    double r;
                    if ((sxxFull > 0.0 && sxxLoo <= sxxFull * 1e-6) || (syyFull > 0.0 && syyLoo <= syyFull * 1e-6))
                    {
                        r = ComputeLooAbsCorrDirect(xColRaw, yRaw, n, leave, eps);
                    }
                    else
                    {
                        double denom = Math.Sqrt((sxxLoo > 0.0 ? sxxLoo : 0.0) * (syyLoo > 0.0 ? syyLoo : 0.0));
                        r = denom > eps ? Math.Abs(sxyLoo / denom) : 0.0;
                    }
                    looCorrs[leave] = r;
                    sumR += r;
                }

                double m = sumR * invIter;
                double sqDiff = 0.0;
                for (int leave = 0; leave < nIter; leave++)
                {
                    double d = looCorrs[leave] - m;
                    sqDiff += d * d;
                }
                double v = sqDiff * jackVarFactor;
                meanImp[j] = m;
                varImp[j] = v;
                stability[j] = m / (Math.Sqrt(v) + stabEps);
            }

            var mVec = new Vector<T>(p);
            var vVec = new Vector<T>(p);
            var mvSpan = mVec.AsWritableSpan();
            var vvSpan = vVec.AsWritableSpan();
            if (isDouble)
            {
                ref double mvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mvSpan));
                ref double vvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref mvD, j) = meanImp[j];
                    Unsafe.Add(ref vvD, j) = varImp[j];
                }
            }
            else
            {
                ref float mvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mvSpan));
                ref float vvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref mvF, j) = (float)meanImp[j];
                    Unsafe.Add(ref vvF, j) = (float)varImp[j];
                }
            }
            _meanImportance = mVec;
            _importanceVariance = vVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = stability[b].CompareTo(stability[a]);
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
            ArrayPool<double>.Shared.Return(yRaw);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xColRaw);
            ArrayPool<double>.Shared.Return(xColCentered);
            ArrayPool<double>.Shared.Return(looCorrs);
            ArrayPool<double>.Shared.Return(meanImp);
            ArrayPool<double>.Shared.Return(varImp);
            ArrayPool<double>.Shared.Return(stability);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static double ComputeLooAbsCorrDirect(double[] xRaw, double[] yRaw, int n, int leave, double eps)
    {
        int m = n - 1;
        if (m < 2) return 0.0;
        double invM = 1.0 / m;
        double xMean = 0.0, yMean = 0.0;
        for (int i = 0; i < n; i++)
        {
            if (i == leave) continue;
            xMean += xRaw[i];
            yMean += yRaw[i];
        }
        xMean *= invM;
        yMean *= invM;

        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (int i = 0; i < n; i++)
        {
            if (i == leave) continue;
            double dx = xRaw[i] - xMean;
            double dy = yRaw[i] - yMean;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        double denom = Math.Sqrt(sxx * syy);
        return denom > eps ? Math.Abs(sxy / denom) : 0.0;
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
            throw new InvalidOperationException("JackknifeSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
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
        throw new NotSupportedException("JackknifeSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("JackknifeSelector has not been fitted.");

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
