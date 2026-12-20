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

namespace AiDotNet.Preprocessing.FeatureSelection.DomainSpecific;

/// <summary>
/// Feature selection for genomic/bioinformatics data.
/// </summary>
/// <remarks>
/// <para>
/// GenomicFeatureSelector is designed for high-dimensional genomic data such as
/// gene expression profiles, SNPs, or methylation data. It addresses the "large p,
/// small n" problem common in genomics and can incorporate gene grouping.
/// </para>
/// <para><b>For Beginners:</b> Genomic data often has millions of features (genes)
/// but only a few hundred samples (patients). This selector uses techniques
/// specifically designed for this challenging scenario, finding the few genes
/// that truly matter for distinguishing between conditions.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GenomicFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _variancePercentile;
    private readonly bool _useFoldChangeFilter;
    private readonly double _foldChangeThreshold;

    private Vector<T>? _featureScores;
    private Vector<T>? _foldChanges;
    private Vector<T>? _variances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double VariancePercentile => _variancePercentile;
    public bool UseFoldChangeFilter => _useFoldChangeFilter;
    public double FoldChangeThreshold => _foldChangeThreshold;
    public Vector<T>? FeatureScores => _featureScores;
    public Vector<T>? FoldChanges => _foldChanges;
    public Vector<T>? Variances => _variances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GenomicFeatureSelector(
        int nFeaturesToSelect = 100,
        double variancePercentile = 0.5,
        bool useFoldChangeFilter = true,
        double foldChangeThreshold = 1.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (variancePercentile < 0 || variancePercentile > 1)
            throw new ArgumentException("Variance percentile must be between 0 and 1.", nameof(variancePercentile));
        if (foldChangeThreshold < 0)
            throw new ArgumentException("Fold change threshold must be non-negative.", nameof(foldChangeThreshold));

        _nFeaturesToSelect = nFeaturesToSelect;
        _variancePercentile = variancePercentile;
        _useFoldChangeFilter = useFoldChangeFilter;
        _foldChangeThreshold = foldChangeThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GenomicFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");
        if (data.Rows == 0 || data.Columns == 0)
            throw new ArgumentException("Data must contain at least one row and one column.", nameof(data));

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

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var zeros = new Tensor<T>(new[] { p });

        // Split samples by class
        var class1Mask = PreprocessingTensorOps.Not(engine.TensorLessThan(Tensor<T>.FromVector(target), NumOps.FromDouble(0.5)));
        var class0Mask = PreprocessingTensorOps.Not(class1Mask);
        int class1Count = PreprocessingTensorOps.CountNonZero(class1Mask);
        int class0Count = n - class1Count;

        // Step 1: Compute variances and filter by percentile
        var variances = engine.TensorDivideScalar(FeatureScoringTensorOps.ColumnSumSquaredDeviations(X), NumOps.FromDouble(n));
        _variances = variances.ToVector();

        int varianceIndex = (int)(p * _variancePercentile);
        if (varianceIndex >= p) varianceIndex = p - 1;
        if (varianceIndex < 0) varianceIndex = 0;
        var varianceThreshold = PreprocessingTensorOps.ColumnOrderStatistic(engine.Reshape(variances, new[] { p, 1 }), varianceIndex);
        var candidateMask = engine.TensorGreaterEqual(variances, engine.TensorBroadcastTo(varianceThreshold, new[] { p }));

        // Class means of every feature
        var mean0 = ClassMeans(X, class0Mask, class0Count, n, p);
        var mean1 = ClassMeans(X, class1Mask, class1Count, n, p);

        // Step 2: Compute fold changes if binary classification
        var foldChanges = zeros;
        if (class0Count > 0 && class1Count > 0 && _useFoldChangeFilter)
        {
            // Fold change (use log2 fold change); a high value of 10 when only one class mean is positive
            var positive0 = engine.TensorGreaterThan(mean0, epsilon);
            var positive1 = engine.TensorGreaterThan(mean1, epsilon);
            var logFold = engine.TensorAbs(engine.TensorDivideScalar(
                engine.TensorLog(engine.TensorDivide(mean1, mean0)), NumOps.FromDouble(Math.Log(2))));
            var onePositive = engine.TensorWhere(engine.TensorAdd(positive0, positive1),
                PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(10)), zeros);
            foldChanges = engine.TensorWhere(engine.TensorMultiply(positive0, positive1), logFold, onePositive);

            // Filter by fold change
            candidateMask = engine.TensorMultiply(candidateMask, engine.TensorGreaterEqual(foldChanges,
                PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(Math.Log(_foldChangeThreshold) / Math.Log(2)))));
        }

        _foldChanges = foldChanges.ToVector();

        // Step 3: Compute t-statistic (Welch) for remaining candidates
        Tensor<T> scores;
        if (class0Count >= 2 && class1Count >= 2)
        {
            var var0 = ClassSampleVariances(X, class0Mask, mean0, class0Count, n, p);
            var var1 = ClassSampleVariances(X, class1Mask, mean1, class1Count, n, p);
            var se = engine.TensorSqrt(engine.TensorAdd(
                engine.TensorDivideScalar(var0, NumOps.FromDouble(class0Count)),
                engine.TensorDivideScalar(var1, NumOps.FromDouble(class1Count))));
            scores = engine.TensorWhere(engine.TensorGreaterThan(se, epsilon),
                engine.TensorDivide(engine.TensorAbs(engine.TensorSubtract(mean0, mean1)), se), zeros);
        }
        else
        {
            scores = variances;
        }

        scores = engine.TensorWhere(candidateMask, scores, zeros);
        _featureScores = scores.ToVector();
        var candidates = PreprocessingTensorOps.MaskPositions(candidateMask);
        var candidateSet = new HashSet<int>(candidates);
        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, candidates.Length);
        _selectedIndices = PreprocessingTensorOps.StableOrder(scores, descending: true)
            .Where(j => candidateSet.Contains(j))
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        // If not enough candidates, add high-variance features
        if (_selectedIndices.Length < _nFeaturesToSelect)
        {
            var remaining = PreprocessingTensorOps.StableOrder(variances, descending: true)
                .Where(j => !candidateSet.Contains(j))
                .Take(_nFeaturesToSelect - _selectedIndices.Length);

            _selectedIndices = _selectedIndices.Concat(remaining).OrderBy(x => x).ToArray();
        }

        IsFitted = true;
    }

    private Tensor<T> ClassMeans(Tensor<T> X, Tensor<T> rowMask, int count, int n, int p)
    {
        if (count == 0)
            return new Tensor<T>(new[] { p });

        // Summed in double by GroupMeans: a Half class sum stalls past 2048 times the values' spacing and
        // overflows at 65504
        var engine = Engine;
        return engine.Reshape(FeatureScoringTensorOps.GroupMeans(engine.Reshape(rowMask, new[] { n, 1 }), X, out _), new[] { p });
    }

    private Tensor<T> ClassSampleVariances(Tensor<T> X, Tensor<T> rowMask, Tensor<T> mean, int count, int n, int p)
    {
        var engine = Engine;
        var shape = new[] { n, p };
        // Other-class rows are selected away (not multiplied by 0, which turns an overflowed square into NaN) and
        // the squares are averaged in double by GroupMeans, then rescaled from 1/count to 1/(count - 1)
        var membership = engine.Reshape(rowMask, new[] { n, 1 });
        var deviations = engine.TensorWhere(engine.TensorBroadcastTo(membership, shape),
            engine.TensorSubtract(X, engine.TensorBroadcastTo(engine.Reshape(mean, new[] { 1, p }), shape)),
            new Tensor<T>(shape));
        var meanSquares = engine.Reshape(
            FeatureScoringTensorOps.GroupMeans(membership, engine.TensorSquare(deviations), out _), new[] { p });
        return engine.TensorMultiplyScalar(meanSquares, NumOps.FromDouble(count / (count - 1.0)));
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
            throw new InvalidOperationException("GenomicFeatureSelector has not been fitted.");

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
        double eps = isDouble ? 1e-10 : 1e-6;

        bool[] isClass1 = ArrayPool<bool>.Shared.Rent(n);
        double[] meanAll = ArrayPool<double>.Shared.Rent(p);
        double[] varAll = ArrayPool<double>.Shared.Rent(p);
        double[] sortedVars = ArrayPool<double>.Shared.Rent(p);
        double[] mean0 = ArrayPool<double>.Shared.Rent(p);
        double[] mean1 = ArrayPool<double>.Shared.Rent(p);
        double[] var0 = ArrayPool<double>.Shared.Rent(p);
        double[] var1 = ArrayPool<double>.Shared.Rent(p);
        double[] foldChanges = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        bool[] isCandidate = ArrayPool<bool>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            int c1Count = 0;
            if (isDouble)
            {
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                for (int i = 0; i < n; i++)
                {
                    bool c1 = !(ySpan[i] < 0.5);
                    isClass1[i] = c1;
                    if (c1) c1Count++;
                }
            }
            else
            {
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                for (int i = 0; i < n; i++)
                {
                    bool c1 = !(ySpan[i] < 0.5f);
                    isClass1[i] = c1;
                    if (c1) c1Count++;
                }
            }
            int c0Count = n - c1Count;

            Array.Clear(meanAll, 0, p);
            Array.Clear(varAll, 0, p);
            Array.Clear(mean0, 0, p);
            Array.Clear(mean1, 0, p);
            Array.Clear(var0, 0, p);
            Array.Clear(var1, 0, p);

            ReadOnlySpan<double> xSpanD = isDouble ? Unsafe.As<Matrix<double>>(data).AsSpan() : default;
            ReadOnlySpan<float> xSpanF = !isDouble ? Unsafe.As<Matrix<float>>(data).AsSpan() : default;
            ref double xRefD = ref (isDouble ? ref MemoryMarshal.GetReference(xSpanD) : ref Unsafe.NullRef<double>());
            ref float xRefF = ref (!isDouble ? ref MemoryMarshal.GetReference(xSpanF) : ref Unsafe.NullRef<float>());

            for (int i = 0; i < n; i++)
            {
                int row = i * p;
                double[] clsMean = isClass1[i] ? mean1 : mean0;
                for (int j = 0; j < p; j++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, row + j) : Unsafe.Add(ref xRefF, row + j);
                    meanAll[j] += v;
                    clsMean[j] += v;
                }
            }

            double invN = 1.0 / n;
            double invC0 = c0Count > 0 ? 1.0 / c0Count : 0.0;
            double invC1 = c1Count > 0 ? 1.0 / c1Count : 0.0;
            for (int j = 0; j < p; j++)
            {
                meanAll[j] *= invN;
                mean0[j] *= invC0;
                mean1[j] *= invC1;
            }

            bool computeWelch = c0Count >= 2 && c1Count >= 2;
            for (int i = 0; i < n; i++)
            {
                int row = i * p;
                bool c1 = isClass1[i];
                double[] clsMean = c1 ? mean1 : mean0;
                double[] clsVar = c1 ? var1 : var0;
                for (int j = 0; j < p; j++)
                {
                    double v = isDouble ? Unsafe.Add(ref xRefD, row + j) : Unsafe.Add(ref xRefF, row + j);
                    double da = v - meanAll[j];
                    varAll[j] += da * da;
                    if (computeWelch)
                    {
                        double dc = v - clsMean[j];
                        clsVar[j] += dc * dc;
                    }
                }
            }

            for (int j = 0; j < p; j++)
            {
                double v = varAll[j] * invN;
                varAll[j] = v;
                sortedVars[j] = v;
            }

            Array.Sort(sortedVars, 0, p);
            int varIdx = (int)(p * _variancePercentile);
            if (varIdx >= p) varIdx = p - 1;
            if (varIdx < 0) varIdx = 0;
            double varThresh = sortedVars[varIdx];

            double invLog2 = 1.0 / Math.Log(2.0);
            double log2FcThresh = Math.Log(_foldChangeThreshold) * invLog2;
            bool doFoldFilter = c0Count > 0 && c1Count > 0 && _useFoldChangeFilter;
            double invC0m1 = computeWelch ? 1.0 / (c0Count - 1) : 0.0;
            double invC1m1 = computeWelch ? 1.0 / (c1Count - 1) : 0.0;

            int candCount = 0;
            for (int j = 0; j < p; j++)
            {
                bool cand = varAll[j] >= varThresh;
                double fc = 0.0;
                if (doFoldFilter)
                {
                    bool pos0 = mean0[j] > eps;
                    bool pos1 = mean1[j] > eps;
                    if (pos0 && pos1)
                        fc = Math.Abs(Math.Log(mean1[j] / mean0[j]) * invLog2);
                    else if (pos0 || pos1)
                        fc = 10.0;
                    cand = cand && (fc >= log2FcThresh);
                }
                foldChanges[j] = fc;
                isCandidate[j] = cand;

                double sc;
                if (!cand)
                {
                    sc = 0.0;
                }
                else if (computeWelch)
                {
                    double v0 = var0[j] * invC0m1;
                    double v1 = var1[j] * invC1m1;
                    double se = Math.Sqrt(v0 * invC0 + v1 * invC1);
                    sc = se > eps ? Math.Abs(mean0[j] - mean1[j]) / se : 0.0;
                }
                else
                {
                    sc = varAll[j];
                }
                scores[j] = sc;
                if (cand) order[candCount++] = j;
            }

            var varVec = new Vector<T>(p);
            var fcVec = new Vector<T>(p);
            var scoreVec = new Vector<T>(p);
            if (isDouble)
            {
                Span<double> vDst = Unsafe.As<Vector<double>>(varVec).AsWritableSpan();
                Span<double> fDst = Unsafe.As<Vector<double>>(fcVec).AsWritableSpan();
                Span<double> sDst = Unsafe.As<Vector<double>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    vDst[j] = varAll[j];
                    fDst[j] = foldChanges[j];
                    sDst[j] = scores[j];
                }
            }
            else
            {
                Span<float> vDst = Unsafe.As<Vector<float>>(varVec).AsWritableSpan();
                Span<float> fDst = Unsafe.As<Vector<float>>(fcVec).AsWritableSpan();
                Span<float> sDst = Unsafe.As<Vector<float>>(scoreVec).AsWritableSpan();
                for (int j = 0; j < p; j++)
                {
                    vDst[j] = (float)varAll[j];
                    fDst[j] = (float)foldChanges[j];
                    sDst[j] = (float)scores[j];
                }
            }

            Array.Sort(order, 0, candCount, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = scores[i2].CompareTo(scores[i1]);
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int fromCands = Math.Min(_nFeaturesToSelect, candCount);
            int totalSel = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[totalSel];
            for (int k = 0; k < fromCands; k++)
                selected[k] = order[k];

            if (fromCands < totalSel)
            {
                int remCount = 0;
                for (int j = 0; j < p; j++)
                {
                    if (!isCandidate[j])
                        order[remCount++] = j;
                }
                Array.Sort(order, 0, remCount, Comparer<int>.Create((i1, i2) =>
                {
                    int cmp = varAll[i2].CompareTo(varAll[i1]);
                    return cmp != 0 ? cmp : i1.CompareTo(i2);
                }));
                int need = totalSel - fromCands;
                for (int k = 0; k < need; k++)
                    selected[fromCands + k] = order[k];
            }

            Array.Sort(selected);

            _variances = varVec;
            _foldChanges = fcVec;
            _featureScores = scoreVec;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isClass1);
            ArrayPool<double>.Shared.Return(meanAll);
            ArrayPool<double>.Shared.Return(varAll);
            ArrayPool<double>.Shared.Return(sortedVars);
            ArrayPool<double>.Shared.Return(mean0);
            ArrayPool<double>.Shared.Return(mean1);
            ArrayPool<double>.Shared.Return(var0);
            ArrayPool<double>.Shared.Return(var1);
            ArrayPool<double>.Shared.Return(foldChanges);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<bool>.Shared.Return(isCandidate);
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
        throw new NotSupportedException("GenomicFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GenomicFeatureSelector has not been fitted.");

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
            return _selectedIndices.Select(i => $"Gene{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
