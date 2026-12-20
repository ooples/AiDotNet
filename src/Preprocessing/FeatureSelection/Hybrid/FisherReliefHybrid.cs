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

namespace AiDotNet.Preprocessing.FeatureSelection.Hybrid;

/// <summary>
/// Fisher-Relief Hybrid feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines Fisher Score (parametric, class separability) with ReliefF
/// (instance-based, neighbor relationships) to leverage both perspectives.
/// </para>
/// <para><b>For Beginners:</b> Fisher Score looks at class averages while
/// ReliefF looks at individual sample relationships. Combining them gives
/// you features that work well from both viewpoints - good class separation
/// AND good at distinguishing similar vs different samples.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FisherReliefHybrid<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _fisherWeight;
    private readonly int _nNeighbors;

    private Vector<T>? _fisherScores;
    private Vector<T>? _reliefScores;
    private Vector<T>? _hybridScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double FisherWeight => _fisherWeight;
    public Vector<T>? FisherScores => _fisherScores;
    public Vector<T>? ReliefScores => _reliefScores;
    public Vector<T>? HybridScores => _hybridScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FisherReliefHybrid(
        int nFeaturesToSelect = 10,
        double fisherWeight = 0.5,
        int nNeighbors = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (fisherWeight < 0 || fisherWeight > 1)
            throw new ArgumentException("Fisher weight must be between 0 and 1.", nameof(fisherWeight));
        if (nNeighbors < 1)
            throw new ArgumentException("Number of neighbors must be at least 1.", nameof(nNeighbors));

        _nFeaturesToSelect = nFeaturesToSelect;
        _fisherWeight = fisherWeight;
        _nNeighbors = nNeighbors;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FisherReliefHybrid requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        if (p == 0)
            throw new InvalidOperationException("Sequence contains no elements");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var y = Tensor<T>.FromVector(target);

        // Compute Fisher Scores
        var fisher = ComputeFisherScores(X, y, n, p);

        // Compute ReliefF Scores
        var relief = ComputeReliefScores(X, y, n, p);

        // Normalize both score arrays and combine them
        var hybrid = engine.TensorAdd(
            engine.TensorMultiplyScalar(Normalize(fisher), NumOps.FromDouble(_fisherWeight)),
            engine.TensorMultiplyScalar(Normalize(relief), NumOps.FromDouble(1 - _fisherWeight)));

        _fisherScores = fisher.ToVector();
        _reliefScores = relief.ToVector();
        _hybridScores = hybrid.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(hybrid, numToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// Two-class Fisher criterion per feature, (mean0 - mean1)^2 / (var0 + var1) with population variances; the
    /// classes are target &lt; 0.5 and target &gt;= 0.5, and every score is 0 when a class has fewer than 2 samples.
    /// </summary>
    private Tensor<T> ComputeFisherScores(Tensor<T> X, Tensor<T> y, int n, int p)
    {
        var engine = Engine;
        var class0 = engine.TensorLessThan(y, NumOps.FromDouble(0.5));
        var class1 = PreprocessingTensorOps.OneMinus(class0);
        int count0 = PreprocessingTensorOps.CountNonZero(class0);
        int count1 = n - count0;
        if (count0 < 2 || count1 < 2)
            return new Tensor<T>(new[] { p });

        var mean0 = ClassMean(X, class0, count0, n);
        var mean1 = ClassMean(X, class1, count1, n);
        var var0 = ClassMean(engine.TensorSquare(engine.TensorSubtract(X, mean0)), class0, count0, n);
        var var1 = ClassMean(engine.TensorSquare(engine.TensorSubtract(X, mean1)), class1, count1, n);
        var denom = engine.Reshape(engine.TensorAdd(var0, var1), new[] { p });
        var numerator = engine.Reshape(engine.TensorSquare(engine.TensorSubtract(mean0, mean1)), new[] { p });
        var defined = engine.TensorGreaterThan(denom, NumOps.FromDouble(1e-10));
        var safeDenom = engine.TensorWhere(defined, denom, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One));
        return engine.TensorWhere(defined, engine.TensorDivide(numerator, safeDenom), new Tensor<T>(new[] { p }));
    }

    /// <summary>Column means ([1, p]) over the rows of one class (a 0/1 mask of length n).</summary>
    private Tensor<T> ClassMean(Tensor<T> X, Tensor<T> mask, int count, int n)
    {
        var engine = Engine;
        var sums = engine.TensorMatMul(engine.Reshape(mask, new[] { 1, n }), X);
        return engine.TensorDivideScalar(sums, FeatureSelectionTensorOps.Count<T>(count));
    }

    /// <summary>
    /// ReliefF (Kononenko 1994) over m = min(50, n) evenly spaced instances: per-feature differences are scaled by
    /// the feature range, neighbours are the k nearest by the sum of those differences (Manhattan), and the misses
    /// of every other class C are weighted by P(C) / (1 - P(class of the instance)).
    /// </summary>
    private Tensor<T> ComputeReliefScores(Tensor<T> X, Tensor<T> y, int n, int p)
    {
        var engine = Engine;
        var scores = new Tensor<T>(new[] { 1, p });
        int sampleSize = Math.Min(50, n);
        if (sampleSize == 0)
            return engine.Reshape(scores, new[] { p });

        // diff(A, I1, I2) = |I1[A] - I2[A]| / (max(A) - min(A)); a constant feature never differs
        var range = engine.Reshape(engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(X), PreprocessingTensorOps.ColumnMin(X)), new[] { 1, p });
        var safeRange = engine.TensorWhere(engine.TensorGreaterThan(range, NumOps.Zero), range, PreprocessingTensorOps.Filled(new[] { 1, p }, NumOps.One));
        var scaled = engine.TensorDivide(X, safeRange);

        var classIds = FeatureSelectionInformationOps.ClassIndices(y, out int classCount);
        var classOf = classIds.AsSpan().ToArray();
        var membership = engine.TensorOneHot<T>(classIds, classCount); // [n, C]
        var priors = engine.ReduceMean(membership, new[] { 0 }, false); // [C]

        // weight[c_R, C] = P(C) / (1 - P(c_R)) for C != c_R
        var notOwn = PreprocessingTensorOps.OneMinus(engine.TensorEye<T>(classCount));
        var rest = engine.TensorBroadcastTo(engine.Reshape(PreprocessingTensorOps.OneMinus(priors), new[] { classCount, 1 }), new[] { classCount, classCount });
        var safeRest = engine.TensorWhere(engine.TensorGreaterThan(rest, NumOps.Zero), rest, PreprocessingTensorOps.Filled(new[] { classCount, classCount }, NumOps.One));
        var missWeights = engine.TensorMultiply(
            engine.TensorDivide(engine.TensorBroadcastTo(engine.Reshape(priors, new[] { 1, classCount }), new[] { classCount, classCount }), safeRest), notOwn);

        T perUpdate = NumOps.Multiply(FeatureSelectionTensorOps.Count<T>(sampleSize), FeatureSelectionTensorOps.Count<T>(_nNeighbors));
        var everyRow = PreprocessingTensorOps.Filled(new[] { n }, NumOps.One);

        for (int s = 0; s < sampleSize; s++)
        {
            int idx = s * n / sampleSize;
            var instance = engine.TensorSlice(scaled, new[] { idx, 0 }, new[] { 1, p });
            var differences = engine.TensorAbs(engine.TensorSubtract(scaled, engine.TensorBroadcastTo(instance, new[] { n, p }))); // [n, p]
            var closeness = engine.TensorNegate(engine.ReduceSum(differences, new[] { 1 }, false)); // [n], larger = nearer
            var notSelf = engine.TensorSubtract(everyRow, FeatureSelectionTensorOps.OneHot<T>(idx, n));

            int own = classOf[idx];
            for (int c = 0; c < classCount; c++)
            {
                var candidates = engine.TensorMultiply(notSelf, engine.Reshape(engine.TensorSlice(membership, new[] { 0, c }, new[] { n, 1 }), new[] { n }));
                var nearest = FeatureSelectionTensorOps.TopKWhere(closeness, candidates, _nNeighbors);
                if (nearest.Length == 0)
                    continue;

                var neighbourDiffs = engine.ReduceSum(
                    engine.TensorIndexSelect(differences, new Tensor<int>(nearest, new[] { nearest.Length }), 0), new[] { 0 }, true); // [1, p]
                if (c == own)
                {
                    scores = engine.TensorSubtract(scores, engine.TensorDivideScalar(neighbourDiffs, perUpdate));
                }
                else
                {
                    var weight = engine.TensorBroadcastTo(engine.TensorSlice(missWeights, new[] { own, c }, new[] { 1, 1 }), new[] { 1, p });
                    scores = engine.TensorAdd(scores, engine.TensorDivideScalar(engine.TensorMultiply(neighbourDiffs, weight), perUpdate));
                }
            }
        }

        return engine.Reshape(scores, new[] { p });
    }

    /// <summary>Min-max scaling to [0, 1]; every score becomes 0.5 when the range is below 1e-10.</summary>
    private Tensor<T> Normalize(Tensor<T> scores)
    {
        var engine = Engine;
        T min = engine.TensorMinValue(scores);
        T range = NumOps.Subtract(engine.TensorMaxValue(scores), min);
        if (NumOps.LessThan(range, NumOps.FromDouble(1e-10)))
            return PreprocessingTensorOps.Filled(scores.Shape.ToArray(), NumOps.FromDouble(0.5));

        return engine.TensorDivideScalar(engine.TensorSubtractScalar(scores, min), range);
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
            throw new InvalidOperationException("FisherReliefHybrid has not been fitted.");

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
        bool isDouble = typeof(T) == typeof(double);
        int kNbrs = _nNeighbors;

        double[] xBuf = ArrayPool<double>.Shared.Rent(Math.Max(1, n * p));
        double[] scaled = ArrayPool<double>.Shared.Rent(Math.Max(1, n * p));
        double[] fisher = ArrayPool<double>.Shared.Rent(p);
        double[] relief = ArrayPool<double>.Shared.Rent(p);
        double[] hybrid = ArrayPool<double>.Shared.Rent(p);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] var0 = ArrayPool<double>.Shared.Rent(p);
        double[] var1 = ArrayPool<double>.Shared.Rent(p);
        bool[] isClass0 = ArrayPool<bool>.Shared.Rent(Math.Max(1, n));
        int[] classOf = ArrayPool<int>.Shared.Rent(Math.Max(1, n));
        double[] distBuf = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        double[] topDists = ArrayPool<double>.Shared.Rent(kNbrs);
        int[] topIdx = ArrayPool<int>.Shared.Rent(kNbrs);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            if (n > 0)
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
            }

            // 1. Fisher scores
            Array.Clear(fisher, 0, p);
            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(var0, 0, p);
            Array.Clear(var1, 0, p);

            var classMap = new Dictionary<double, int>();
            int classCount = 0;
            int n0 = 0;
            ReadOnlySpan<double> ySpanD = isDouble ? Unsafe.As<Vector<double>>(target).AsSpan() : default;
            ReadOnlySpan<float> ySpanF = !isDouble ? Unsafe.As<Vector<float>>(target).AsSpan() : default;

            for (int i = 0; i < n; i++)
            {
                double yv = isDouble ? ySpanD[i] : ySpanF[i];
                bool c0 = yv < 0.5;
                isClass0[i] = c0;
                if (c0) n0++;

                if (!classMap.TryGetValue(yv, out int cid))
                {
                    cid = classCount++;
                    classMap[yv] = cid;
                }
                classOf[i] = cid;
            }
            int n1 = n - n0;

            if (n0 >= 2 && n1 >= 2)
            {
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
                    mean0[j] *= invN0;
                    mean1[j] *= invN1;
                }
                for (int i = 0; i < n; i++)
                {
                    int row = i * p;
                    bool c0 = isClass0[i];
                    double[] targetM = c0 ? mean0 : mean1;
                    double[] targetV = c0 ? var0 : var1;
                    for (int j = 0; j < p; j++)
                    {
                        double d = xBuf[row + j] - targetM[j];
                        targetV[j] += d * d;
                    }
                }
                for (int j = 0; j < p; j++)
                {
                    double denom = var0[j] * invN0 + var1[j] * invN1;
                    if (denom > 1e-10)
                    {
                        double dm = mean0[j] - mean1[j];
                        fisher[j] = (dm * dm) / denom;
                    }
                }
            }

            // 2. ReliefF scores
            Array.Clear(relief, 0, p);
            int sampleSize = Math.Min(50, n);
            if (sampleSize > 0 && classCount > 0)
            {
                for (int j = 0; j < p; j++)
                {
                    double mn = xBuf[j];
                    double mx = mn;
                    for (int i = 1; i < n; i++)
                    {
                        double v = xBuf[i * p + j];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    double range = mx - mn;
                    double invRange = range > 0.0 ? 1.0 / range : 1.0;
                    for (int i = 0; i < n; i++)
                        scaled[i * p + j] = xBuf[i * p + j] * invRange;
                }

                int[] classCounts = ArrayPool<int>.Shared.Rent(classCount);
                double[] priors = ArrayPool<double>.Shared.Rent(classCount);
                try
                {
                    Array.Clear(classCounts, 0, classCount);
                    for (int i = 0; i < n; i++) classCounts[classOf[i]]++;
                    double invN = 1.0 / n;
                    for (int c = 0; c < classCount; c++) priors[c] = classCounts[c] * invN;

                    double invPerUpdate = 1.0 / ((double)sampleSize * kNbrs);
                    for (int s = 0; s < sampleSize; s++)
                    {
                        int idx = s * n / sampleSize;
                        int idxRow = idx * p;
                        for (int m = 0; m < n; m++)
                        {
                            if (m == idx)
                            {
                                distBuf[m] = double.PositiveInfinity;
                                continue;
                            }
                            int mRow = m * p;
                            double dSum = 0.0;
                            for (int j = 0; j < p; j++)
                                dSum += Math.Abs(scaled[mRow + j] - scaled[idxRow + j]);
                            distBuf[m] = dSum;
                        }

                        int own = classOf[idx];
                        double rest = 1.0 - priors[own];
                        double invRest = rest > 0.0 ? 1.0 / rest : 1.0;

                        for (int c = 0; c < classCount; c++)
                        {
                            int found = 0;
                            for (int m = 0; m < n; m++)
                            {
                                if (m == idx || classOf[m] != c) continue;
                                double d = distBuf[m];
                                if (found < kNbrs)
                                {
                                    int pos = found++;
                                    while (pos > 0 && (d < topDists[pos - 1] || (d == topDists[pos - 1] && m < topIdx[pos - 1])))
                                    {
                                        topDists[pos] = topDists[pos - 1];
                                        topIdx[pos] = topIdx[pos - 1];
                                        pos--;
                                    }
                                    topDists[pos] = d;
                                    topIdx[pos] = m;
                                }
                                else if (d < topDists[kNbrs - 1] || (d == topDists[kNbrs - 1] && m < topIdx[kNbrs - 1]))
                                {
                                    int pos = kNbrs - 1;
                                    while (pos > 0 && (d < topDists[pos - 1] || (d == topDists[pos - 1] && m < topIdx[pos - 1])))
                                    {
                                        topDists[pos] = topDists[pos - 1];
                                        topIdx[pos] = topIdx[pos - 1];
                                        pos--;
                                    }
                                    topDists[pos] = d;
                                    topIdx[pos] = m;
                                }
                            }

                            if (found == 0) continue;
                            double factor = c == own ? -invPerUpdate : (priors[c] * invRest) * invPerUpdate;
                            for (int t = 0; t < found; t++)
                            {
                                int nbRow = topIdx[t] * p;
                                for (int j = 0; j < p; j++)
                                    relief[j] += Math.Abs(scaled[nbRow + j] - scaled[idxRow + j]) * factor;
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(classCounts);
                    ArrayPool<double>.Shared.Return(priors);
                }
            }

            // 3. Normalize and combine
            double fMin = fisher[0], fMax = fisher[0];
            double rMin = relief[0], rMax = relief[0];
            for (int j = 1; j < p; j++)
            {
                if (fisher[j] < fMin) fMin = fisher[j];
                if (fisher[j] > fMax) fMax = fisher[j];
                if (relief[j] < rMin) rMin = relief[j];
                if (relief[j] > rMax) rMax = relief[j];
            }
            double fRange = fMax - fMin;
            double rRange = rMax - rMin;
            double wF = _fisherWeight;
            double wR = 1.0 - wF;
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                double nf = fRange < 1e-10 ? 0.5 : (fisher[j] - fMin) / fRange;
                double nr = rRange < 1e-10 ? 0.5 : (relief[j] - rMin) / rRange;
                hybrid[j] = nf * wF + nr * wR;
            }

            var fVec = new Vector<T>(p);
            var rVec = new Vector<T>(p);
            var hVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> fDst = Unsafe.As<Vector<double>>(fVec).AsWritableSpan();
                Span<double> rDst = Unsafe.As<Vector<double>>(rVec).AsWritableSpan();
                Span<double> hDst = Unsafe.As<Vector<double>>(hVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    fDst[j] = fisher[j];
                    rDst[j] = relief[j];
                    hDst[j] = hybrid[j];
                }
            }
            else
            {
                Span<float> fDst = Unsafe.As<Vector<float>>(fVec).AsWritableSpan();
                Span<float> rDst = Unsafe.As<Vector<float>>(rVec).AsWritableSpan();
                Span<float> hDst = Unsafe.As<Vector<float>>(hVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    fDst[j] = (float)fisher[j];
                    rDst[j] = (float)relief[j];
                    hDst[j] = (float)hybrid[j];
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = hybrid[i2].CompareTo(hybrid[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++) selected[k] = order[k];
            Array.Sort(selected);

            _fisherScores = fVec;
            _reliefScores = rVec;
            _hybridScores = hVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xBuf);
            ArrayPool<double>.Shared.Return(scaled);
            ArrayPool<double>.Shared.Return(fisher);
            ArrayPool<double>.Shared.Return(relief);
            ArrayPool<double>.Shared.Return(hybrid);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(var0);
            ArrayPool<double>.Shared.Return(var1);
            ArrayPool<bool>.Shared.Return(isClass0);
            ArrayPool<int>.Shared.Return(classOf);
            ArrayPool<double>.Shared.Return(distBuf);
            ArrayPool<double>.Shared.Return(topDists);
            ArrayPool<int>.Shared.Return(topIdx);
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
        throw new NotSupportedException("FisherReliefHybrid does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FisherReliefHybrid has not been fitted.");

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
