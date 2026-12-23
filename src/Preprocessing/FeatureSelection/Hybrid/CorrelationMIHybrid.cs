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

namespace AiDotNet.Preprocessing.FeatureSelection.Hybrid;

/// <summary>
/// Correlation-Mutual Information Hybrid feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines linear correlation (Pearson) with mutual information (non-linear)
/// to capture both types of feature-target relationships.
/// </para>
/// <para><b>For Beginners:</b> Correlation finds straight-line relationships
/// while mutual information finds any type of pattern. A feature might be
/// strongly related to the target in a curved way that correlation misses.
/// This hybrid catches both types of useful features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CorrelationMIHybrid<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _correlationWeight;
    private readonly int _nBins;

    private Vector<T>? _correlationScores;
    private Vector<T>? _miScores;
    private Vector<T>? _hybridScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double CorrelationWeight => _correlationWeight;
    public Vector<T>? CorrelationScores => _correlationScores;
    public Vector<T>? MIScores => _miScores;
    public Vector<T>? HybridScores => _hybridScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CorrelationMIHybrid(
        int nFeaturesToSelect = 10,
        double correlationWeight = 0.5,
        int nBins = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (correlationWeight < 0 || correlationWeight > 1)
            throw new ArgumentException("Correlation weight must be between 0 and 1.", nameof(correlationWeight));
        if (nBins < 2)
            throw new ArgumentException("Number of bins must be at least 2.", nameof(nBins));

        _nFeaturesToSelect = nFeaturesToSelect;
        _correlationWeight = correlationWeight;
        _nBins = nBins;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CorrelationMIHybrid requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && data.Rows > 0 && p > 0)
        {
            FitCpuFast(data, target, data.Rows, p);
            return;
        }

        var x = FilterStatisticTensorOps.AsTensor(data);

        // |Pearson r|, 0 when the feature or the target is constant
        var correlation = FeatureScoringTensorOps.AbsoluteCorrelation(x, FilterStatisticTensorOps.AsTensor(target));

        // plug-in mutual information of the binned feature with the target classes
        var mi = DiscreteInformation<T>.ForTarget(FeatureScoringTensorOps.RangeBins(x, _nBins), _nBins, target).Relevance();
        _correlationScores = correlation.ToVector();
        _miScores = mi.ToVector();

        T weight = NumOps.FromDouble(_correlationWeight);
        var hybrid = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(MinMaxScaled(correlation), weight),
            Engine.TensorMultiplyScalar(MinMaxScaled(mi), NumOps.Subtract(NumOps.One, weight)));
        _hybridScores = hybrid.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(hybrid, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        int nBins = _nBins;
        int lastBin = nBins - 1;

        int[] classIndex = FilterStatisticTensorOps.ClassIndex(target, out int nClasses);
        var yVals = ArrayPool<double>.Shared.Rent(n);
        var corr = ArrayPool<double>.Shared.Rent(p);
        var mi = ArrayPool<double>.Shared.Rent(p);
        var hybrid = ArrayPool<double>.Shared.Rent(p);
        var binCounts = ArrayPool<int>.Shared.Rent(nBins);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var targetSpan = target.AsSpan();
            double yMean = 0.0;

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    yVals[i] = v;
                    yMean += v;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref ySpan, i);
                    yVals[i] = v;
                    yMean += v;
                }
            }

            yMean *= invN;
            double yMaxAbs = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dy = yVals[i] - yMean;
                yVals[i] = dy;
                double a = Math.Abs(dy);
                if (a > yMaxAbs) yMaxAbs = a;
            }
            double syy = 0.0;
            if (yMaxAbs > 0.0)
            {
                for (int i = 0; i < n; i++)
                {
                    double sy = yVals[i] / yMaxAbs;
                    yVals[i] = sy;
                    syy += sy * sy;
                }
            }

            var classCounts = ArrayPool<int>.Shared.Rent(nClasses);
            var jointCounts = ArrayPool<int>.Shared.Rent(nBins * nClasses);
            try
            {
                Array.Clear(classCounts, 0, nClasses);
                for (int i = 0; i < n; i++) classCounts[classIndex[i]]++;

                var dataSpan = data.AsSpan();
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    double min = double.PositiveInfinity;
                    double max = double.NegativeInfinity;
                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dSpan, i * p + j);
                            xMean += v;
                            if (v < min) min = v;
                            if (v > max) max = v;
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dSpan, i * p + j);
                            xMean += v;
                            if (v < min) min = v;
                            if (v > max) max = v;
                        }
                    }

                    xMean *= invN;
                    double range = max - min;
                    bool varying = range > 1e-10;
                    double xMaxAbs = Math.Max(Math.Abs(max - xMean), Math.Abs(min - xMean));
                    bool canCorr = xMaxAbs > 0.0 && yMaxAbs > 0.0;
                    double sxx = 0.0, sxy = 0.0;
                    Array.Clear(binCounts, 0, nBins);
                    Array.Clear(jointCounts, 0, nBins * nClasses);

                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dSpan, i * p + j);
                            if (canCorr)
                            {
                                double dx = (v - xMean) / xMaxAbs;
                                sxx += dx * dx;
                                sxy += dx * yVals[i];
                            }

                            int bin = varying ? (int)((v - min) / range * lastBin) : 0;
                            if (bin < 0) bin = 0;
                            else if (bin > lastBin) bin = lastBin;
                            binCounts[bin]++;
                            jointCounts[bin * nClasses + classIndex[i]]++;
                        }
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dSpan, i * p + j);
                            if (canCorr)
                            {
                                double dx = (v - xMean) / xMaxAbs;
                                sxx += dx * dx;
                                sxy += dx * yVals[i];
                            }

                            int bin = varying ? (int)((v - min) / range * lastBin) : 0;
                            if (bin < 0) bin = 0;
                            else if (bin > lastBin) bin = lastBin;
                            binCounts[bin]++;
                            jointCounts[bin * nClasses + classIndex[i]]++;
                        }
                    }

                    corr[j] = (canCorr && sxx > 0.0 && syy > 0.0) ? Math.Abs(sxy / (Math.Sqrt(sxx) * Math.Sqrt(syy))) : 0.0;

                    double miVal = 0.0;
                    for (int b = 0; b < nBins; b++)
                    {
                        int bc = binCounts[b];
                        if (bc == 0) continue;
                        double pb = bc * invN;
                        int bOff = b * nClasses;
                        for (int c = 0; c < nClasses; c++)
                        {
                            int jc = jointCounts[bOff + c];
                            if (jc > 0)
                            {
                                double pxy = jc * invN;
                                double py = classCounts[c] * invN;
                                miVal += pxy * Math.Log(pxy / (pb * py));
                            }
                        }
                    }
                    mi[j] = miVal > 0.0 ? miVal : 0.0;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<int>.Shared.Return(jointCounts);
            }

            // Min-max scale corr and mi, combine with _correlationWeight
            double cMin = corr[0], cMax = corr[0];
            double mMin = mi[0], mMax = mi[0];
            for (int j = 1; j < p; j++)
            {
                if (corr[j] < cMin) cMin = corr[j];
                if (corr[j] > cMax) cMax = corr[j];
                if (mi[j] < mMin) mMin = mi[j];
                if (mi[j] > mMax) mMax = mi[j];
            }
            double cRange = cMax - cMin;
            double mRange = mMax - mMin;
            double w = _correlationWeight;
            double wMi = 1.0 - w;

            for (int j = 0; j < p; j++)
            {
                double cs = cRange < 1e-10 ? 0.5 : (corr[j] - cMin) / cRange;
                double ms = mRange < 1e-10 ? 0.5 : (mi[j] - mMin) / mRange;
                hybrid[j] = cs * w + ms * wMi;
            }

            var cVec = new Vector<T>(p);
            var mVec = new Vector<T>(p);
            var hVec = new Vector<T>(p);
            var cvSpan = cVec.AsWritableSpan();
            var mvSpan = mVec.AsWritableSpan();
            var hvSpan = hVec.AsWritableSpan();
            if (isDouble)
            {
                ref double cvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cvSpan));
                ref double mvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mvSpan));
                ref double hvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(hvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref cvD, j) = corr[j];
                    Unsafe.Add(ref mvD, j) = mi[j];
                    Unsafe.Add(ref hvD, j) = hybrid[j];
                }
            }
            else
            {
                ref float cvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cvSpan));
                ref float mvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mvSpan));
                ref float hvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(hvSpan));
                for (int j = 0; j < p; j++)
                {
                    Unsafe.Add(ref cvF, j) = (float)corr[j];
                    Unsafe.Add(ref mvF, j) = (float)mi[j];
                    Unsafe.Add(ref hvF, j) = (float)hybrid[j];
                }
            }
            _correlationScores = cVec;
            _miScores = mVec;
            _hybridScores = hVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = hybrid[b].CompareTo(hybrid[a]);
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
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<double>.Shared.Return(mi);
            ArrayPool<double>.Shared.Return(hybrid);
            ArrayPool<int>.Shared.Return(binCounts);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    // (s - min) / (max - min), or 0.5 everywhere when the range is below 1e-10
    private Tensor<T> MinMaxScaled(Tensor<T> scores)
    {
        if (scores.Length == 0)
            return scores;
        var asColumn = Engine.Reshape(scores, new[] { scores.Length, 1 });
        var range = Engine.TensorSubtract(PreprocessingTensorOps.ColumnMax(asColumn), PreprocessingTensorOps.ColumnMin(asColumn));
        if (NumOps.LessThan(range.ToArray()[0], NumOps.FromDouble(1e-10)))
            return FilterStatisticTensorOps.FilledLike(scores, NumOps.FromDouble(0.5));
        return Engine.Reshape(FeatureScoringTensorOps.RangeScaled(asColumn), new[] { scores.Length });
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
            throw new InvalidOperationException("CorrelationMIHybrid has not been fitted.");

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

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("CorrelationMIHybrid does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationMIHybrid has not been fitted.");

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
