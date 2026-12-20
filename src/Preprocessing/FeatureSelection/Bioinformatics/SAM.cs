using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;

/// <summary>
/// Significance Analysis of Microarrays (SAM) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SAM uses a modified t-statistic with a fudge factor to identify significantly
/// differentially expressed genes. It controls the false discovery rate (FDR)
/// using permutation-based estimation.
/// </para>
/// <para><b>For Beginners:</b> SAM was designed for gene expression data where we
/// want to find genes that behave differently between conditions (e.g., healthy vs
/// disease). It uses permutation testing to estimate how many "significant" genes
/// we'd find just by chance, helping control false positives.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SAM<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nPermutations;
    private readonly double _fdrThreshold;
    private readonly double _s0Percentile;
    private readonly int? _randomState;

    private Vector<T>? _dStatistics;
    private Vector<T>? _fdr;
    private Vector<T>? _qValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DStatistics => _dStatistics;
    public Vector<T>? FDR => _fdr;
    public Vector<T>? QValues => _qValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SAM(
        int nFeaturesToSelect = 100,
        int nPermutations = 100,
        double fdrThreshold = 0.05,
        double s0Percentile = 0.5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nPermutations < 10)
            throw new ArgumentException("Number of permutations must be at least 10.", nameof(nPermutations));
        if (fdrThreshold <= 0 || fdrThreshold >= 1)
            throw new ArgumentException("FDR threshold must be between 0 and 1.", nameof(fdrThreshold));
        if (s0Percentile < 0 || s0Percentile > 1)
            throw new ArgumentOutOfRangeException(nameof(s0Percentile), "s0Percentile must be in range [0, 1].");

        _nFeaturesToSelect = nFeaturesToSelect;
        _nPermutations = nPermutations;
        _fdrThreshold = fdrThreshold;
        _s0Percentile = s0Percentile;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SAM requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);

        // Identify two-class labels; the first label is the one that appears first
        if (engine.TensorUnique(y).Length != 2)
            throw new ArgumentException("SAM requires exactly two distinct class labels.");

        var class0 = engine.TensorEquals(y, y.GetFlat(0));
        var class1 = PreprocessingTensorOps.Not(class0);
        int n0 = PreprocessingTensorOps.CountNonZero(class0);
        int n1 = n - n0;

        if (n0 < 2 || n1 < 2)
            throw new ArgumentException("SAM requires at least 2 samples in each class.");

        // Half and BFloat16 are analysed in float and the statistics cast back once: within-class squared deviations
        // pass Half's 65504 (300^2 = 90000), giving inf, and 0 * inf = NaN in the masked sums
        var dStatistics = PreprocessingTensorOps.IsNarrowFloat<T>()
            ? Analyze(X.Cast<float>(), class0.Cast<float>(), class1.Cast<float>(), n0, n1, random, out var fdrRatios).Cast<T>()
            : Analyze(X, class0, class1, n0, n1, random, out fdrRatios);
        _dStatistics = dStatistics.ToVector();
        var absD = engine.TensorAbs(dStatistics);
        var fdr = new Tensor<double>(fdrRatios, new[] { p }).Cast<T>();

        _fdr = fdr.ToVector();
        _qValues = fdr.ToVector();

        // Select significant features
        var significant = PreprocessingTensorOps.Not(engine.TensorGreaterThan(fdr, NumOps.FromDouble(_fdrThreshold)));
        if (PreprocessingTensorOps.CountNonZero(significant) >= _nFeaturesToSelect)
        {
            var ranked = engine.TensorWhere(significant, absD, PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(-1.0)));
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(ranked, _nFeaturesToSelect);
        }
        else
        {
            // Fall back to top by |d|
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(absD, _nFeaturesToSelect);
        }

        IsFitted = true;
    }

    /// <summary>
    /// The d statistic (difference of class means over the pooled standard error plus the s0 fudge factor) of every
    /// column of <paramref name="X"/> ([n, p]) and, in <paramref name="fdrRatios"/>, its permutation FDR estimate.
    /// </summary>
    private Tensor<TC> Analyze<TC>(
        Tensor<TC> X, Tensor<TC> class0, Tensor<TC> class1, int n0, int n1, Random random, out double[] fdrRatios)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int n = X.Shape[0];
        int p = X.Shape[1];
        int nPermutations = _nPermutations;
        double s0Percentile = _s0Percentile;

        TC count0 = ops.FromDouble(n0);
        TC count1 = ops.FromDouble(n1);
        var class0Row = engine.Reshape(class0, new[] { 1, n });
        var class1Row = engine.Reshape(class1, new[] { 1, n });
        var mean0 = engine.TensorDivideScalar(engine.TensorMatMul(class0Row, X), count0); // [1, p]
        var mean1 = engine.TensorDivideScalar(engine.TensorMatMul(class1Row, X), count1);

        // Standard errors from the pooled within-class variance
        var ss0 = engine.TensorMatMul(class0Row, engine.TensorSquare(engine.TensorSubtract(X, mean0)));
        var ss1 = engine.TensorMatMul(class1Row, engine.TensorSquare(engine.TensorSubtract(X, mean1)));
        var pooledVar = engine.TensorDivideScalar(engine.TensorAdd(ss0, ss1), ops.FromDouble(n0 + n1 - 2));
        var standardErrors = engine.Reshape(
            engine.TensorSqrt(engine.TensorMultiplyScalar(pooledVar, ops.FromDouble(1.0 / n0 + 1.0 / n1))), new[] { p });

        // s0 (fudge factor) is the percentile of standard errors
        var (sortedSE, _) = engine.TensorSort(standardErrors, 0, false);
        TC s0 = sortedSE.GetFlat((int)(s0Percentile * (p - 1)));
        if (!ops.GreaterThan(s0, ops.Zero))
            s0 = PreprocessingTensorOps.Tolerance<TC>(1e-12);
        var denominator = engine.TensorAddScalar(standardErrors, s0);

        // d-statistics
        var dStatistics = engine.TensorDivide(engine.Reshape(engine.TensorSubtract(mean1, mean0), new[] { p }), denominator);

        // Permutation test: the first n0 shuffled rows form class 0
        var columnTotals = engine.ReduceSum(X, new[] { 0 }, true);
        var ones = PreprocessingTensorOps.Filled(new[] { n }, ops.One);
        var zeros = new Tensor<TC>(new[] { n });
        var indices = Enumerable.Range(0, n).ToArray();
        var inClass0 = new bool[n];
        var permutedD = new Tensor<TC>[nPermutations];

        for (int perm = 0; perm < nPermutations; perm++)
        {
            // Shuffle indices
            for (int i = n - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                int temp = indices[i];
                indices[i] = indices[j];
                indices[j] = temp;
            }

            Array.Clear(inClass0, 0, n);
            for (int i = 0; i < n0; i++)
                inClass0[indices[i]] = true;

            var sum0 = engine.TensorMatMul(engine.Reshape(engine.TensorWhere(inClass0, ones, zeros), new[] { 1, n }), X);
            var permMean0 = engine.TensorDivideScalar(sum0, count0);
            var permMean1 = engine.TensorDivideScalar(engine.TensorSubtract(columnTotals, sum0), count1);
            permutedD[perm] = engine.TensorDivide(
                engine.Reshape(engine.TensorSubtract(permMean1, permMean0), new[] { p }), denominator);
        }

        // q-values (FDR-adjusted p-values): expected false positives (permuted |d| at or above the observed |d|,
        // per permutation) over the observed d-values at or above it
        // A NaN |d| never compares >= anything (as in master), so NaNs become -1, below every |d| >= 0. The counts
        // are int insertion indices and the ratio is formed from them in double: in T, nPermutations * p (and the
        // counts themselves) overflow Half (max 65504) and stop being exact past 2048.
        var absD = engine.TensorAbs(dStatistics);
        var minusOne = PreprocessingTensorOps.Filled(new[] { p }, ops.FromDouble(-1.0));
        var observedIsNumber = engine.TensorEquals(absD, absD);
        var observed = engine.TensorWhere(observedIsNumber, absD, minusOne);
        var (sortedObserved, _) = engine.TensorSort(observed, 0, false);
        var observedBelow = engine.TensorSearchSorted(sortedObserved, observed, false).AsSpan().ToArray();

        // nPermutations is at least 10 (validated in the constructor)
        int permutedCount = nPermutations * p;
        var permutedAbs = engine.Reshape(engine.TensorAbs(engine.TensorStack(permutedD, 0)), new[] { permutedCount });
        var permuted = engine.TensorWhere(engine.TensorEquals(permutedAbs, permutedAbs), permutedAbs,
            PreprocessingTensorOps.Filled(new[] { permutedCount }, ops.FromDouble(-1.0)));
        var (sortedPermuted, _) = engine.TensorSort(permuted, 0, false);
        var permutedBelow = engine.TensorSearchSorted(sortedPermuted, observed, false).AsSpan().ToArray();
        var isNumber = observedIsNumber.Cast<int>().AsSpan().ToArray();

        // FDR = (false positives / nPermutations) / true positives, capped at 1; 1 when there is no true positive.
        // The ratio of the int counts is formed in double and converted to T in one cast.
        fdrRatios = new double[p];
        for (int j = 0; j < p; j++)
        {
            int truePositives = isNumber[j] != 0 ? p - observedBelow[j] : 0;
            double expectedFalsePositives = (double)(permutedCount - permutedBelow[j]) / nPermutations;
            fdrRatios[j] = truePositives > 0 ? Math.Min(expectedFalsePositives / truePositives, 1.0) : 1.0;
        }

        return dStatistics;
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
            throw new InvalidOperationException("SAM has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (n == 0)
            throw new ArgumentException("SAM requires exactly two distinct class labels.");

        bool isDouble = typeof(T) == typeof(double);
        ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
        ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;

        double firstLabel = isDouble ? ySpanD[0] : ySpanF[0];
        bool hasSecond = false;
        double secondLabel = 0.0;
        for (int i = 1; i < n; i++)
        {
            double yv = isDouble ? ySpanD[i] : ySpanF[i];
            if (yv == firstLabel) continue;
            if (!hasSecond)
            {
                secondLabel = yv;
                hasSecond = true;
            }
            else if (yv != secondLabel)
            {
                throw new ArgumentException("SAM requires exactly two distinct class labels.");
            }
        }

        if (!hasSecond)
            throw new ArgumentException("SAM requires exactly two distinct class labels.");

        bool[] isClass0 = ArrayPool<bool>.Shared.Rent(n);
        int n0 = 0;
        for (int i = 0; i < n; i++)
        {
            double yv = isDouble ? ySpanD[i] : ySpanF[i];
            bool c0 = yv == firstLabel;
            isClass0[i] = c0;
            if (c0) n0++;
        }
        int n1 = n - n0;
        if (n0 < 2 || n1 < 2)
        {
            ArrayPool<bool>.Shared.Return(isClass0);
            throw new ArgumentException("SAM requires at least 2 samples in each class.");
        }

        if (p == 0)
        {
            ArrayPool<bool>.Shared.Return(isClass0);
            _dStatistics = new Vector<T>(0);
            _fdr = new Vector<T>(0);
            _qValues = new Vector<T>(0);
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int nPerms = _nPermutations;
        int permTotal = nPerms * p;
        double[] xBuf = ArrayPool<double>.Shared.Rent(n * p);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] colTotals = ArrayPool<double>.Shared.Rent(p);
        double[] ss = ArrayPool<double>.Shared.Rent(p);
        double[] se = ArrayPool<double>.Shared.Rent(p);
        double[] sortedSE = ArrayPool<double>.Shared.Rent(p);
        double[] denom = ArrayPool<double>.Shared.Rent(p);
        double[] dStats = ArrayPool<double>.Shared.Rent(p);
        double[] obsAbs = ArrayPool<double>.Shared.Rent(p);
        double[] sortedObs = ArrayPool<double>.Shared.Rent(p);
        double[] permSum0 = ArrayPool<double>.Shared.Rent(p);
        double[] permAbs = ArrayPool<double>.Shared.Rent(permTotal);
        double[] fdrArr = ArrayPool<double>.Shared.Rent(p);
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            if (isDouble)
            {
                ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
                src.CopyTo(xBuf.AsSpan(0, n * p));
            }
            else
            {
                ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
                for (int i = 0; i < n * p; i++) xBuf[i] = src[i];
            }

            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(ss, 0, p);

            for (int i = 0; i < n; i++)
            {
                int row = i * p;
                double[] targetM = isClass0[i] ? mean0 : mean1;
                for (int j = 0; j < p; j++)
                    targetM[j] += xBuf[row + j];
            }

            double invN0 = 1.0 / n0;
            double invN1 = 1.0 / n1;
            for (int j = 0; j < p; j++)
            {
                colTotals[j] = mean0[j] + mean1[j];
                mean0[j] *= invN0;
                mean1[j] *= invN1;
            }

            for (int i = 0; i < n; i++)
            {
                int row = i * p;
                double[] targetM = isClass0[i] ? mean0 : mean1;
                for (int j = 0; j < p; j++)
                {
                    double diff = xBuf[row + j] - targetM[j];
                    ss[j] += diff * diff;
                }
            }

            double seScale = (invN0 + invN1) / (n0 + n1 - 2);
            for (int j = 0; j < p; j++)
            {
                double s = Math.Sqrt(ss[j] * seScale);
                se[j] = s;
                sortedSE[j] = s;
            }

            Array.Sort(sortedSE, 0, p);
            double s0 = sortedSE[(int)(_s0Percentile * (p - 1))];
            if (!(s0 > 0.0))
                s0 = isDouble ? 1e-12 : 1e-6;

            for (int j = 0; j < p; j++)
            {
                double den = se[j] + s0;
                denom[j] = den;
                double d = (mean1[j] - mean0[j]) / den;
                dStats[j] = d;
                double ad = Math.Abs(d);
                double safeAd = double.IsNaN(ad) ? -1.0 : ad;
                obsAbs[j] = safeAd;
                sortedObs[j] = safeAd;
            }

            for (int i = 0; i < n; i++) indices[i] = i;

            for (int perm = 0; perm < nPerms; perm++)
            {
                for (int i = n - 1; i > 0; i--)
                {
                    int j = random.Next(i + 1);
                    int temp = indices[i];
                    indices[i] = indices[j];
                    indices[j] = temp;
                }

                Array.Clear(permSum0, 0, p);
                for (int i = 0; i < n0; i++)
                {
                    int row = indices[i] * p;
                    for (int j = 0; j < p; j++)
                        permSum0[j] += xBuf[row + j];
                }

                int pOff = perm * p;
                for (int j = 0; j < p; j++)
                {
                    double s0Sum = permSum0[j];
                    double pm0 = s0Sum * invN0;
                    double pm1 = (colTotals[j] - s0Sum) * invN1;
                    double pd = Math.Abs((pm1 - pm0) / denom[j]);
                    permAbs[pOff + j] = double.IsNaN(pd) ? -1.0 : pd;
                }
            }

            Array.Sort(sortedObs, 0, p);
            Array.Sort(permAbs, 0, permTotal);

            for (int j = 0; j < p; j++)
            {
                double val = obsAbs[j];
                bool isNum = !double.IsNaN(dStats[j]);
                int obsBelow = LowerBound(sortedObs, p, val);
                int permBelow = LowerBound(permAbs, permTotal, val);
                int truePos = isNum ? p - obsBelow : 0;
                double expFalsePos = (double)(permTotal - permBelow) / nPerms;
                fdrArr[j] = truePos > 0 ? Math.Min(expFalsePos / truePos, 1.0) : 1.0;
            }

            var dVec = new Vector<T>(p);
            var fdrVec = new Vector<T>(p);
            var qVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> dDst = Unsafe.As<Vector<double>>(dVec).AsWritableSpan();
                Span<double> fDst = Unsafe.As<Vector<double>>(fdrVec).AsWritableSpan();
                Span<double> qDst = Unsafe.As<Vector<double>>(qVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    dDst[j] = dStats[j];
                    fDst[j] = fdrArr[j];
                    qDst[j] = fdrArr[j];
                }
            }
            else
            {
                Span<float> dDst = Unsafe.As<Vector<float>>(dVec).AsWritableSpan();
                Span<float> fDst = Unsafe.As<Vector<float>>(fdrVec).AsWritableSpan();
                Span<float> qDst = Unsafe.As<Vector<float>>(qVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    dDst[j] = (float)dStats[j];
                    float fv = (float)fdrArr[j];
                    fDst[j] = fv;
                    qDst[j] = fv;
                }
            }

            int sigCount = 0;
            for (int j = 0; j < p; j++)
            {
                if (!(fdrArr[j] > _fdrThreshold))
                    sigCount++;
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            if (sigCount >= _nFeaturesToSelect)
            {
                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    if (fdrArr[j] > _fdrThreshold)
                        obsAbs[j] = -1.0;
                }
            }
            else
            {
                for (int j = 0; j < p; j++) order[j] = j;
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = obsAbs[i2].CompareTo(obsAbs[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++) selected[k] = order[k];
            Array.Sort(selected);

            _dStatistics = dVec;
            _fdr = fdrVec;
            _qValues = qVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isClass0);
            ArrayPool<double>.Shared.Return(xBuf);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(colTotals);
            ArrayPool<double>.Shared.Return(ss);
            ArrayPool<double>.Shared.Return(se);
            ArrayPool<double>.Shared.Return(sortedSE);
            ArrayPool<double>.Shared.Return(denom);
            ArrayPool<double>.Shared.Return(dStats);
            ArrayPool<double>.Shared.Return(obsAbs);
            ArrayPool<double>.Shared.Return(sortedObs);
            ArrayPool<double>.Shared.Return(permSum0);
            ArrayPool<double>.Shared.Return(permAbs);
            ArrayPool<double>.Shared.Return(fdrArr);
            ArrayPool<int>.Shared.Return(indices);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static int LowerBound(double[] sorted, int length, double value)
    {
        int lo = 0;
        int hi = length;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (sorted[mid] < value)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0)
            return result;

        if (typeof(T) == typeof(double))
        {
            ReadOnlySpan<double> src = Unsafe.As<Matrix<double>>(data).AsSpan();
            Span<double> dst = Unsafe.As<Matrix<double>>(result).AsWritableSpan();
            ref double srcRef = ref MemoryMarshal.GetReference(src);
            ref double dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }
        else
        {
            ReadOnlySpan<float> src = Unsafe.As<Matrix<float>>(data).AsSpan();
            Span<float> dst = Unsafe.As<Matrix<float>>(result).AsWritableSpan();
            ref float srcRef = ref MemoryMarshal.GetReference(src);
            ref float dstRef = ref MemoryMarshal.GetReference(dst);
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dRow + c) = Unsafe.Add(ref srcRef, sRow + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SAM does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SAM has not been fitted.");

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
