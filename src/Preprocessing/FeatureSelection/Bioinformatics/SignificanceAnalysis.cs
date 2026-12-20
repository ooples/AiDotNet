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
/// Significance Analysis of Microarrays (SAM) for bioinformatics feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SAM uses a modified t-statistic that includes a small constant (fudge factor) in
/// the denominator to avoid false positives from genes with very low variance. It
/// estimates false discovery rate (FDR) using permutation testing.
/// </para>
/// <para><b>For Beginners:</b> When analyzing gene expression data, some genes have
/// very small changes but even smaller variance, making them appear significant by
/// chance. SAM adds a small buffer to prevent these false alarms. It also uses
/// shuffling to estimate how many of our "discoveries" might be false.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SignificanceAnalysis<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nPermutations;
    private readonly double _fdrThreshold;
    private readonly int? _randomState;

    private Vector<T>? _samScores;
    private Vector<T>? _qValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NPermutations => _nPermutations;
    public double FDRThreshold => _fdrThreshold;
    public Vector<T>? SAMScores => _samScores;
    public Vector<T>? QValues => _qValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SignificanceAnalysis(
        int nFeaturesToSelect = 10,
        int nPermutations = 100,
        double fdrThreshold = 0.05,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nPermutations < 1)
            throw new ArgumentException("Number of permutations must be at least 1.", nameof(nPermutations));
        if (double.IsNaN(fdrThreshold) || fdrThreshold < 0.0 || fdrThreshold > 1.0)
            throw new ArgumentException("FDR threshold must be between 0 and 1.", nameof(fdrThreshold));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nPermutations = nPermutations;
        _fdrThreshold = fdrThreshold;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SignificanceAnalysis requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Separate samples by class (binary labels required); class 0 is the smaller label
        if (engine.TensorUnique(y).Length != 2)
            throw new ArgumentException("SignificanceAnalysis requires exactly two distinct target labels.", nameof(target));

        var class0 = engine.TensorEquals(y, engine.TensorMinValue(y));
        var class1 = PreprocessingTensorOps.Not(class0);
        int n0 = PreprocessingTensorOps.CountNonZero(class0);
        int n1 = n - n0;

        if (n0 < 2 || n1 < 2)
        {
            // Not enough samples in each class
            _samScores = new Vector<T>(p);
            _qValues = new Vector<T>(p);
            _selectedIndices = Enumerable.Range(0, Math.Min(_nFeaturesToSelect, p)).ToArray();
            IsFitted = true;
            return;
        }

        // Half and BFloat16 are analysed in float and the scores cast back once: within-class squared deviations
        // pass Half's 65504 (300^2 = 90000), giving inf and NaN scores that no permutation exceeds
        var scores = PreprocessingTensorOps.IsNarrowFloat<T>()
            ? Analyze(X.Cast<float>(), class0.Cast<float>(), class1.Cast<float>(), n0, n1, random, out var exceedCounts).Cast<T>()
            : Analyze(X, class0, class1, n0, n1, random, out exceedCounts);
        _samScores = scores.ToVector();
        var absScores = engine.TensorAbs(scores);

        // Estimate q-values (FDR): the ratio of the int counts is formed in double before one cast (70,000
        // permutations are inf in Half, and inf / inf is NaN)
        var qValues = engine.TensorDivideScalar(exceedCounts.Cast<double>(), (double)_nPermutations);
        _qValues = qValues.Cast<T>().ToVector();

        // Select features passing the FDR threshold, by |score|; none passing falls back to the top scores
        var candidates = PreprocessingTensorOps.Not(engine.TensorGreaterThan(qValues, _fdrThreshold));
        int numToSelect = Math.Min(_nFeaturesToSelect, PreprocessingTensorOps.CountNonZero(candidates));
        if (numToSelect == 0)
        {
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(absScores, Math.Min(_nFeaturesToSelect, p));
        }
        else
        {
            // Rank only the candidates (master ordered the passing features alone): a non-candidate given a -1 score
            // would still outrank a candidate whose score is NaN, which ranks below every number
            var candidateIndices = PreprocessingTensorOps.MaskPositions(candidates);
            var candidateScores = engine.TensorIndexSelect(
                absScores, new Tensor<int>(candidateIndices, new[] { candidateIndices.Length }), 0);
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(candidateScores, numToSelect)
                .Select(i => candidateIndices[i])
                .OrderBy(i => i)
                .ToArray();
        }

        IsFitted = true;
    }

    /// <summary>
    /// The SAM statistic d (difference of class means over the pooled standard deviation plus the s0 fudge factor)
    /// of every column of <paramref name="X"/> ([n, p]) and, in <paramref name="exceedCounts"/>, the number of label
    /// permutations whose |d| is at or above the observed |d|.
    /// </summary>
    private Tensor<TC> Analyze<TC>(
        Tensor<TC> X, Tensor<TC> class0, Tensor<TC> class1, int n0, int n1, Random random, out Tensor<int> exceedCounts)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int n = X.Shape[0];
        int p = X.Shape[1];
        int nPermutations = _nPermutations;

        TC count0 = ops.FromDouble(n0);
        TC count1 = ops.FromDouble(n1);
        var class0Row = engine.Reshape(class0, new[] { 1, n });
        var class1Row = engine.Reshape(class1, new[] { 1, n });
        var mean0 = engine.TensorDivideScalar(engine.TensorMatMul(class0Row, X), count0); // [1, p]
        var mean1 = engine.TensorDivideScalar(engine.TensorMatMul(class1Row, X), count1);

        // Pooled standard deviations; s0 (fudge factor) is their median
        var ss0 = engine.TensorMatMul(class0Row, engine.TensorSquare(engine.TensorSubtract(X, mean0)));
        var ss1 = engine.TensorMatMul(class1Row, engine.TensorSquare(engine.TensorSubtract(X, mean1)));
        var pooledVar = engine.TensorDivideScalar(engine.TensorAdd(ss0, ss1), ops.FromDouble(n0 + n1 - 2));
        var pooledStds = engine.Reshape(
            engine.TensorSqrt(engine.TensorMultiplyScalar(pooledVar, ops.FromDouble(1.0 / n0 + 1.0 / n1))), new[] { p });

        var (sortedStds, _) = engine.TensorSort(pooledStds, 0, false);
        TC s0 = sortedStds.GetFlat(p / 2);
        if (ops.IsNaN(s0) || !ops.GreaterThan(s0, ops.Zero))
            s0 = PreprocessingTensorOps.Tolerance<TC>(1e-12);
        var denominator = engine.TensorAddScalar(pooledStds, s0);

        // d_i (SAM statistic)
        var scores = engine.TensorDivide(engine.Reshape(engine.TensorSubtract(mean1, mean0), new[] { p }), denominator);

        // Permutation testing for FDR estimation: the first n0 shuffled rows form class 0
        var columnTotals = engine.ReduceSum(X, new[] { 0 }, true);
        var ones = PreprocessingTensorOps.Filled(new[] { n }, ops.One);
        var zeros = new Tensor<TC>(new[] { n });
        var allIndices = Enumerable.Range(0, n).ToArray();
        var inClass0 = new bool[n];
        // Counted as int: a sum of 0/1 masks in T stops counting at 2048 for Half (2048 + 1 rounds back to 2048)
        exceedCounts = new Tensor<int>(new[] { p });

        for (int perm = 0; perm < nPermutations; perm++)
        {
            // Shuffle labels
            var shuffled = allIndices.OrderBy(_ => random.Next()).ToArray();
            Array.Clear(inClass0, 0, n);
            for (int i = 0; i < n0; i++)
                inClass0[shuffled[i]] = true;

            var sum0 = engine.TensorMatMul(engine.Reshape(engine.TensorWhere(inClass0, ones, zeros), new[] { 1, n }), X);
            var permMean0 = engine.TensorDivideScalar(sum0, count0);
            var permMean1 = engine.TensorDivideScalar(engine.TensorSubtract(columnTotals, sum0), count1);
            var permScores = engine.TensorAbs(engine.TensorDivide(
                engine.Reshape(engine.TensorSubtract(permMean1, permMean0), new[] { p }), denominator));

            // Permuted scores at or above the observed score (a NaN score is never at or above anything, as in master)
            exceedCounts = engine.TensorAdd(exceedCounts, engine.TensorGreaterEqual(permScores, engine.TensorAbs(scores)).Cast<int>());
        }

        return scores;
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
            throw new InvalidOperationException("SignificanceAnalysis has not been fitted.");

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
            throw new ArgumentException("SignificanceAnalysis requires exactly two distinct target labels.", nameof(target));

        bool isDouble = typeof(T) == typeof(double);
        ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
        ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;

        double c0 = isDouble ? ySpanD[0] : ySpanF[0];
        bool hasSecond = false;
        double c1 = 0.0;
        for (int i = 1; i < n; i++)
        {
            double yv = isDouble ? ySpanD[i] : ySpanF[i];
            if (yv == c0) continue;
            if (!hasSecond)
            {
                c1 = yv;
                hasSecond = true;
            }
            else if (yv != c1)
            {
                throw new ArgumentException("SignificanceAnalysis requires exactly two distinct target labels.", nameof(target));
            }
        }

        if (!hasSecond)
            throw new ArgumentException("SignificanceAnalysis requires exactly two distinct target labels.", nameof(target));

        double minLabel = c0 < c1 ? c0 : c1;
        bool[] isClass0 = ArrayPool<bool>.Shared.Rent(n);
        int n0 = 0;
        for (int i = 0; i < n; i++)
        {
            double yv = isDouble ? ySpanD[i] : ySpanF[i];
            bool isC0 = yv == minLabel;
            isClass0[i] = isC0;
            if (isC0) n0++;
        }
        int n1 = n - n0;

        if (n0 < 2 || n1 < 2 || p == 0)
        {
            ArrayPool<bool>.Shared.Return(isClass0);
            _samScores = new Vector<T>(p);
            _qValues = new Vector<T>(p);
            int numSel = Math.Min(_nFeaturesToSelect, p);
            var sel = new int[numSel];
            for (int k = 0; k < numSel; k++) sel[k] = k;
            _selectedIndices = sel;
            IsFitted = true;
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] xBuf = ArrayPool<double>.Shared.Rent(n * p);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] colTotals = ArrayPool<double>.Shared.Rent(p);
        double[] ss = ArrayPool<double>.Shared.Rent(p);
        double[] pooledStds = ArrayPool<double>.Shared.Rent(p);
        double[] sortedStds = ArrayPool<double>.Shared.Rent(p);
        double[] denom = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        double[] absScores = ArrayPool<double>.Shared.Rent(p);
        double[] permSum0 = ArrayPool<double>.Shared.Rent(p);
        double[] qVals = ArrayPool<double>.Shared.Rent(p);
        int[] exceedCounts = ArrayPool<int>.Shared.Rent(p);
        int[] permKeys = ArrayPool<int>.Shared.Rent(n);
        int[] permIdx = ArrayPool<int>.Shared.Rent(n);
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
            Array.Clear(exceedCounts, 0, p);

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
                pooledStds[j] = s;
                sortedStds[j] = s;
            }

            Array.Sort(sortedStds, 0, p);
            double s0 = sortedStds[p / 2];
            if (double.IsNaN(s0) || !(s0 > 0.0))
                s0 = isDouble ? 1e-12 : 1e-6;

            for (int j = 0; j < p; j++)
            {
                double den = pooledStds[j] + s0;
                denom[j] = den;
                double sc = (mean1[j] - mean0[j]) / den;
                scores[j] = sc;
                absScores[j] = Math.Abs(sc);
            }

            int nPerms = _nPermutations;
            var keyComparer = Comparer<int>.Create((a, b) =>
            {
                int cmp = permKeys[a].CompareTo(permKeys[b]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });

            for (int perm = 0; perm < nPerms; perm++)
            {
                for (int i = 0; i < n; i++)
                {
                    permKeys[i] = random.Next();
                    permIdx[i] = i;
                }
                Array.Sort(permIdx, 0, n, keyComparer);

                Array.Clear(permSum0, 0, p);
                for (int i = 0; i < n0; i++)
                {
                    int row = permIdx[i] * p;
                    for (int j = 0; j < p; j++)
                        permSum0[j] += xBuf[row + j];
                }

                for (int j = 0; j < p; j++)
                {
                    double s0Sum = permSum0[j];
                    double pm0 = s0Sum * invN0;
                    double pm1 = (colTotals[j] - s0Sum) * invN1;
                    double ps = Math.Abs((pm1 - pm0) / denom[j]);
                    if (ps >= absScores[j])
                        exceedCounts[j]++;
                }
            }

            double invPerms = 1.0 / nPerms;
            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                double qv = exceedCounts[j] * invPerms;
                qVals[j] = qv;
                if (!(qv > _fdrThreshold))
                    order[candCount++] = j;
            }

            var scoreVec = new Vector<T>(p);
            var qVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> sDst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                Span<double> qDst = Unsafe.As<Vector<double>>(qVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    sDst[j] = scores[j];
                    qDst[j] = qVals[j];
                }
            }
            else
            {
                Span<float> sDst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                Span<float> qDst = Unsafe.As<Vector<float>>(qVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    sDst[j] = (float)scores[j];
                    qDst[j] = (float)qVals[j];
                }
            }

            int[] selected;
            if (candCount == 0)
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = absScores[i2].CompareTo(absScores[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                int take = Math.Min(_nFeaturesToSelect, p);
                selected = new int[take];
                for (int k = 0; k < take; k++) selected[k] = order[k];
                Array.Sort(selected);
            }
            else
            {
                Array.Sort(order, 0, candCount, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = absScores[i2].CompareTo(absScores[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                int take = Math.Min(_nFeaturesToSelect, candCount);
                selected = new int[take];
                for (int k = 0; k < take; k++) selected[k] = order[k];
                Array.Sort(selected);
            }

            _samScores = scoreVec;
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
            ArrayPool<double>.Shared.Return(pooledStds);
            ArrayPool<double>.Shared.Return(sortedStds);
            ArrayPool<double>.Shared.Return(denom);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<double>.Shared.Return(absScores);
            ArrayPool<double>.Shared.Return(permSum0);
            ArrayPool<double>.Shared.Return(qVals);
            ArrayPool<int>.Shared.Return(exceedCounts);
            ArrayPool<int>.Shared.Return(permKeys);
            ArrayPool<int>.Shared.Return(permIdx);
            ArrayPool<int>.Shared.Return(order);
        }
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
        throw new NotSupportedException("SignificanceAnalysis does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SignificanceAnalysis has not been fitted.");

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
