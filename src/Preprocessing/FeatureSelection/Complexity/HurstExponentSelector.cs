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

namespace AiDotNet.Preprocessing.FeatureSelection.Complexity;

/// <summary>
/// Hurst Exponent based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their Hurst exponent, which measures
/// long-range dependence and self-similarity in time series.
/// </para>
/// <para><b>For Beginners:</b> The Hurst exponent H indicates trend behavior:
/// H &gt; 0.5 means trending (persistent) - ups followed by ups, downs by downs;
/// H &lt; 0.5 means mean-reverting (anti-persistent) - ups followed by downs;
/// H = 0.5 means random walk (no memory). Financial time series with H ≠ 0.5
/// may contain exploitable patterns.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HurstExponentSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _preferTrending;

    private Vector<T>? _hurstValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool PreferTrending => _preferTrending;
    public Vector<T>? HurstValues => _hurstValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HurstExponentSelector(
        int nFeaturesToSelect = 10,
        bool preferTrending = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _preferTrending = preferTrending;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n < 20)
            throw new ArgumentException("Need at least 20 samples for Hurst exponent estimation.");

        if (p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        // Half and BFloat16 run in float and the exponents are cast back once: squared deviations pass Half's 65504
        // once a value is 256 from its subseries mean, giving an infinite standard deviation and R/S = 0
        var hurst = PreprocessingTensorOps.IsNarrowFloat<T>()
            ? ComputeHurstRS(X.Cast<float>(), n, p).Cast<T>()
            : ComputeHurstRS(X, n, p);
        _hurstValues = hurst.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        if (_preferTrending)
        {
            // Prefer features with H > 0.5 (trending/persistent)
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(hurst, numToSelect);
        }
        else
        {
            // Prefer features with H furthest from 0.5 (strong memory either way)
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(
                engine.TensorAbs(engine.TensorSubtractScalar(hurst, NumOps.FromDouble(0.5))), numToSelect);
        }

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));

        // Count lag sizes: 10, 15, 22, ... <= n/2
        int maxLags = 0;
        for (int lag = 10; lag <= n / 2; lag = (int)(lag * 1.5))
            maxLags++;

        int[] lags = ArrayPool<int>.Shared.Rent(Math.Max(1, maxLags));
        double[] logLags = ArrayPool<double>.Shared.Rent(Math.Max(1, maxLags));
        double[] logRS = ArrayPool<double>.Shared.Rent(Math.Max(1, maxLags));
        bool[] validLag = ArrayPool<bool>.Shared.Rent(Math.Max(1, maxLags));
        double[] col = ArrayPool<double>.Shared.Rent(n);
        double[] hurstArr = ArrayPool<double>.Shared.Rent(p);

        try
        {
            int lagIdx = 0;
            for (int lag = 10; lag <= n / 2; lag = (int)(lag * 1.5))
            {
                lags[lagIdx] = lag;
                logLags[lagIdx] = Math.Log(lag);
                lagIdx++;
            }

            for (int j = 0; j < p; j++)
            {
                if (maxLags == 0)
                {
                    hurstArr[j] = 0.5;
                    continue;
                }

                // Copy column contiguously for cache-friendly subseries scans
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                        col[i] = Unsafe.Add(ref dData, i * p + j);
                }
                else
                {
                    for (int i = 0; i < n; i++)
                        col[i] = Unsafe.Add(ref fData, i * p + j);
                }

                int validCount = 0;
                double sumX = 0.0;
                double sumY = 0.0;

                for (int li = 0; li < maxLags; li++)
                {
                    int lag = lags[li];
                    int numSub = n / lag;
                    double invLag = 1.0 / lag;
                    double rsSum = 0.0;
                    int usableCount = 0;

                    for (int s = 0; s < numSub; s++)
                    {
                        int baseIdx = s * lag;
                        double mean = 0.0;
                        for (int t = 0; t < lag; t++)
                            mean += col[baseIdx + t];
                        mean *= invLag;

                        double cum = 0.0;
                        double minCum = double.PositiveInfinity;
                        double maxCum = double.NegativeInfinity;
                        double varSum = 0.0;
                        for (int t = 0; t < lag; t++)
                        {
                            double dev = col[baseIdx + t] - mean;
                            cum += dev;
                            if (cum < minCum) minCum = cum;
                            if (cum > maxCum) maxCum = cum;
                            varSum += dev * dev;
                        }

                        double std = Math.Sqrt(varSum * invLag);
                        if (std > 1e-10)
                        {
                            rsSum += (maxCum - minCum) / std;
                            usableCount++;
                        }
                    }

                    if (usableCount > 0)
                    {
                        double avgRS = rsSum / usableCount;
                        double lrs = Math.Log(avgRS);
                        logRS[li] = lrs;
                        validLag[li] = true;
                        validCount++;
                        sumX += logLags[li];
                        sumY += lrs;
                    }
                    else
                    {
                        validLag[li] = false;
                    }
                }

                double hVal = 0.5;
                if (validCount >= 2)
                {
                    double meanX = sumX / validCount;
                    double meanY = sumY / validCount;
                    double num = 0.0;
                    double den = 0.0;
                    for (int li = 0; li < maxLags; li++)
                    {
                        if (!validLag[li]) continue;
                        double dx = logLags[li] - meanX;
                        double dy = logRS[li] - meanY;
                        num += dx * dy;
                        den += dx * dx;
                    }
                    if (den >= 1e-10)
                    {
                        double slope = num / den;
                        if (slope < 0.0) slope = 0.0;
                        else if (slope > 1.0) slope = 1.0;
                        hVal = slope;
                    }
                }
                hurstArr[j] = hVal;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = hurstArr[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)hurstArr[j];
            }
            _hurstValues = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            double[] rankKey = ArrayPool<double>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    rankKey[j] = _preferTrending ? hurstArr[j] : Math.Abs(hurstArr[j] - 0.5);
                }
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = rankKey[bIdx].CompareTo(rankKey[aIdx]);
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
                ArrayPool<double>.Shared.Return(rankKey);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(lags);
            ArrayPool<double>.Shared.Return(logLags);
            ArrayPool<double>.Shared.Return(logRS);
            ArrayPool<bool>.Shared.Return(validLag);
            ArrayPool<double>.Shared.Return(col);
            ArrayPool<double>.Shared.Return(hurstArr);
        }
    }

    private static Tensor<TC> ComputeHurstRS<TC>(Tensor<TC> X, int n, int p)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();

        // Use rescaled range (R/S) method, for every feature at once
        var lagSizes = new List<int>();
        var rsValues = new List<Tensor<TC>>();
        var validValues = new List<Tensor<TC>>();
        TC stdFloor = PreprocessingTensorOps.Tolerance<TC>(1e-10);
        TC zero = ops.Zero;

        // Choose lag sizes from 10 to n/2
        for (int lag = 10; lag <= n / 2; lag = (int)(lag * 1.5))
        {
            // Divide series into subseries: [numSubseries, lag, p]
            int numSubseries = n / lag;
            var subseries = engine.Reshape(
                engine.TensorSlice(X, new[] { 0, 0 }, new[] { numSubseries * lag, p }), new[] { numSubseries, lag, p });
            var deviations = engine.TensorSubtract(subseries, engine.TensorBroadcastTo(
                engine.ReduceMean(subseries, new[] { 1 }, true), new[] { numSubseries, lag, p }));

            // Range of the cumulative deviations
            var cumDev = engine.TensorCumSum(deviations, 1);
            var range = engine.TensorSubtract(
                engine.ReduceMax(cumDev, new[] { 1 }, false),
                engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(cumDev), new[] { 1 }, false)));

            // Standard deviation (population)
            var std = engine.TensorSqrt(engine.ReduceMean(engine.TensorSquare(deviations), new[] { 1 }, false));

            // Average R/S over the subseries whose standard deviation is above 1e-10
            var usable = engine.TensorGreaterThan(std, stdFloor);
            var rs = engine.TensorWhere(usable, engine.TensorDivide(range, std), new Tensor<TC>(new[] { numSubseries, p }));
            // Counted in int: a Half sum of the 0/1 mask stops at 2048
            var usableCount = engine.ReduceSum(usable.Cast<int>(), new[] { 0 }, false).Cast<TC>();
            rsValues.Add(engine.TensorDivide(engine.ReduceSum(rs, new[] { 0 }, false), usableCount));
            validValues.Add(engine.TensorGreaterThan(usableCount, zero));
            lagSizes.Add(lag);
        }

        var randomWalk = PreprocessingTensorOps.Filled(new[] { p }, ops.FromDouble(0.5));
        if (lagSizes.Count == 0)
            return randomWalk;

        // Linear regression of log(R/S) vs log(lag): H = slope, over each feature's usable lags
        int count = lagSizes.Count;
        var valid = engine.TensorStack(validValues.ToArray(), 0);
        var logRS = engine.TensorWhere(valid, engine.TensorLog(engine.TensorStack(rsValues.ToArray(), 0)), new Tensor<TC>(new[] { count, p }));
        var logLag = engine.TensorLog(new Tensor<int>(lagSizes.ToArray(), new[] { count }).Cast<TC>());
        var slope = FeatureScoringTensorOps.MaskedSlope(logLag, logRS, valid, 1e-10, out var fitted);

        // Clamp to valid range [0, 1]; too few lags or a flat log(lag) gives 0.5 (random walk)
        return engine.TensorWhere(fitted, engine.TensorClamp(slope, ops.Zero, ops.One), randomWalk);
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
            throw new InvalidOperationException("HurstExponentSelector has not been fitted.");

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
        throw new NotSupportedException("HurstExponentSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HurstExponentSelector has not been fitted.");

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
