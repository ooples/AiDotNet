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

namespace AiDotNet.Preprocessing.FeatureSelection.GameTheory;

/// <summary>
/// Banzhaf Power Index-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the Banzhaf power index from game theory to measure feature importance
/// based on the probability of being a swing voter (decisive feature).
/// </para>
/// <para><b>For Beginners:</b> The Banzhaf index measures how often adding a
/// feature changes the outcome (makes a coalition successful). Unlike Shapley,
/// it treats all coalition sizes equally. Features with high Banzhaf values are
/// "swing voters" that often make the difference.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BanzhafFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nSamples;
    private readonly double _threshold;
    private readonly int? _randomState;

    private Vector<T>? _banzhafIndices;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Threshold => _threshold;
    public Vector<T>? BanzhafIndices => _banzhafIndices;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BanzhafFeatureSelector(
        int nFeaturesToSelect = 10,
        int nSamples = 100,
        double threshold = 0.5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nSamples = nSamples;
        _threshold = threshold;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BanzhafFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Random coalitions (each feature included with 50% probability), drawn sample by sample
        var membership = new int[_nSamples * p];
        for (int k = 0; k < membership.Length; k++)
            membership[k] = rand.NextDouble() < 0.5 ? 1 : 0;

        // a coalition scores the mean absolute correlation of its features with the target (0 when empty)
        var correlation = FeatureScoringTensorOps.AbsoluteCorrelation(FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target));
        var memberCodes = new Tensor<int>(membership, new[] { _nSamples, p });
        var inCoalition = memberCodes.Cast<T>();
        var shape = new[] { _nSamples, p };
        var sums = Engine.TensorBroadcastTo(
            Engine.TensorMatMul(inCoalition, Engine.Reshape(correlation, new[] { p, 1 })), shape);
        // coalition sizes counted in int (a 0/1 sum in T stops counting at 2048 for Half)
        var counts = Engine.TensorBroadcastTo(Engine.ReduceSum(memberCodes, new[] { 1 }, true).Cast<T>(), shape);
        T threshold = NumOps.FromDouble(_threshold);
        var wins = OneMinusBelow(CoalitionScore(sums, counts), threshold);

        // flipping feature j: add it (+c_j, +1) when absent, remove it (-c_j, -1) when present
        var direction = Engine.TensorSubtract(
            FilterStatisticTensorOps.FilledLike(inCoalition, NumOps.One), Engine.TensorMultiplyScalar(inCoalition, NumOps.FromDouble(2)));
        var flippedSums = Engine.TensorAdd(sums, Engine.TensorMultiply(direction, FilterStatisticTensorOps.RowBroadcast(correlation, _nSamples)));
        var flippedWins = OneMinusBelow(CoalitionScore(flippedSums, Engine.TensorAdd(counts, direction)), threshold);

        // Banzhaf index: the share of sampled coalitions in which the feature is a swing voter. The swings are counted
        // in int and divided in double before the cast to T: a 0/1 sum in Half stops counting at 2048, which capped the
        // index of a feature that swings every one of 3000 coalitions at 2048 / 3000
        var swings = Engine.ReduceSum(Engine.TensorNotEquals(wins, flippedWins).Cast<int>(), new[] { 0 }, false);
        var indices = Engine.TensorDivideScalar(swings.Cast<double>(), (double)Math.Max(_nSamples, 1)).Cast<T>();
        _banzhafIndices = indices.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(indices, Math.Min(_nFeaturesToSelect, p));
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var corr = ArrayPool<double>.Shared.Rent(p);
        var rowMask = ArrayPool<bool>.Shared.Rent(p);
        var swings = ArrayPool<int>.Shared.Rent(p);
        var indices = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(swings, 0, p);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;

            var yScaled = ArrayPool<double>.Shared.Rent(n);
            try
            {
                if (isDouble)
                {
                    ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                    double yMin = Unsafe.Add(ref ySpan, 0);
                    double yMax = yMin;
                    double ySum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double yv = Unsafe.Add(ref ySpan, i);
                        if (yv < yMin) yMin = yv;
                        if (yv > yMax) yMax = yv;
                        ySum += yv;
                    }
                    double yMean = ySum * invN;
                    double yMaxAbs = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        yScaled[i] = dy;
                        double ady = Math.Abs(dy);
                        if (ady > yMaxAbs) yMaxAbs = ady;
                    }
                    if (yMax == yMin || yMaxAbs == 0.0)
                    {
                        Array.Clear(corr, 0, p);
                    }
                    else
                    {
                        double invYScale = 1.0 / yMaxAbs;
                        double syy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double vy = yScaled[i] * invYScale;
                            yScaled[i] = vy;
                            syy += vy * vy;
                        }
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int j = 0; j < p; j++)
                        {
                            double xMin = Unsafe.Add(ref dSpan, j);
                            double xMax = xMin;
                            double xSum = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double xv = Unsafe.Add(ref dSpan, i * p + j);
                                if (xv < xMin) xMin = xv;
                                if (xv > xMax) xMax = xv;
                                xSum += xv;
                            }
                            if (xMax == xMin)
                            {
                                corr[j] = 0.0;
                                continue;
                            }
                            double xMean = xSum * invN;
                            double xMaxAbs = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double adx = Math.Abs(Unsafe.Add(ref dSpan, i * p + j) - xMean);
                                if (adx > xMaxAbs) xMaxAbs = adx;
                            }
                            if (xMaxAbs == 0.0)
                            {
                                corr[j] = 0.0;
                                continue;
                            }
                            double invXScale = 1.0 / xMaxAbs;
                            double sxx = 0.0, sxy = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double ux = (Unsafe.Add(ref dSpan, i * p + j) - xMean) * invXScale;
                                sxx += ux * ux;
                                sxy += ux * yScaled[i];
                            }
                            double denom = Math.Sqrt(sxx * syy);
                            corr[j] = denom > 0.0 ? Math.Abs(sxy / denom) : 0.0;
                        }
                    }
                }
                else
                {
                    ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                    float yMin = Unsafe.Add(ref ySpan, 0);
                    float yMax = yMin;
                    double ySum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        float yv = Unsafe.Add(ref ySpan, i);
                        if (yv < yMin) yMin = yv;
                        if (yv > yMax) yMax = yv;
                        ySum += yv;
                    }
                    double yMean = ySum * invN;
                    double yMaxAbs = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dy = Unsafe.Add(ref ySpan, i) - yMean;
                        yScaled[i] = dy;
                        double ady = Math.Abs(dy);
                        if (ady > yMaxAbs) yMaxAbs = ady;
                    }
                    if (yMax == yMin || yMaxAbs == 0.0)
                    {
                        Array.Clear(corr, 0, p);
                    }
                    else
                    {
                        double invYScale = 1.0 / yMaxAbs;
                        double syy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double vy = yScaled[i] * invYScale;
                            yScaled[i] = vy;
                            syy += vy * vy;
                        }
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int j = 0; j < p; j++)
                        {
                            float xMin = Unsafe.Add(ref dSpan, j);
                            float xMax = xMin;
                            double xSum = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                float xv = Unsafe.Add(ref dSpan, i * p + j);
                                if (xv < xMin) xMin = xv;
                                if (xv > xMax) xMax = xv;
                                xSum += xv;
                            }
                            if (xMax == xMin)
                            {
                                corr[j] = 0.0;
                                continue;
                            }
                            double xMean = xSum * invN;
                            double xMaxAbs = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double adx = Math.Abs(Unsafe.Add(ref dSpan, i * p + j) - xMean);
                                if (adx > xMaxAbs) xMaxAbs = adx;
                            }
                            if (xMaxAbs == 0.0)
                            {
                                corr[j] = 0.0;
                                continue;
                            }
                            double invXScale = 1.0 / xMaxAbs;
                            double sxx = 0.0, sxy = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double ux = (Unsafe.Add(ref dSpan, i * p + j) - xMean) * invXScale;
                                sxx += ux * ux;
                                sxy += ux * yScaled[i];
                            }
                            double denom = Math.Sqrt(sxx * syy);
                            corr[j] = denom > 0.0 ? Math.Abs(sxy / denom) : 0.0;
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(yScaled);
            }

            double thresh = _threshold;
            for (int s = 0; s < _nSamples; s++)
            {
                double sum = 0.0;
                int count = 0;
                for (int j = 0; j < p; j++)
                {
                    bool inC = rand.NextDouble() < 0.5;
                    rowMask[j] = inC;
                    if (inC)
                    {
                        sum += corr[j];
                        count++;
                    }
                }

                double score = count > 0 ? sum / count : 0.0;
                bool wins = score >= thresh;

                for (int j = 0; j < p; j++)
                {
                    double flippedSum;
                    int flippedCount;
                    if (rowMask[j])
                    {
                        flippedSum = sum - corr[j];
                        flippedCount = count - 1;
                    }
                    else
                    {
                        flippedSum = sum + corr[j];
                        flippedCount = count + 1;
                    }
                    double flippedScore = flippedCount > 0 ? flippedSum / flippedCount : 0.0;
                    bool flippedWins = flippedScore >= thresh;
                    if (wins != flippedWins)
                        swings[j]++;
                }
            }

            double invSamples = 1.0 / Math.Max(_nSamples, 1);
            for (int j = 0; j < p; j++)
                indices[j] = swings[j] * invSamples;

            var idxVec = new Vector<T>(p);
            var ivSpan = idxVec.AsWritableSpan();
            if (isDouble)
            {
                ref double ivD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ivSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref ivD, j) = indices[j];
            }
            else
            {
                ref float ivF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ivSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref ivF, j) = (float)indices[j];
            }
            _banzhafIndices = idxVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = indices[b].CompareTo(indices[a]);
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
            ArrayPool<double>.Shared.Return(corr);
            ArrayPool<bool>.Shared.Return(rowMask);
            ArrayPool<int>.Shared.Return(swings);
            ArrayPool<double>.Shared.Return(indices);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    // mean of the member correlations: sum / count, 0 for an empty coalition
    private static Tensor<T> CoalitionScore(Tensor<T> sums, Tensor<T> counts) =>
        FilterStatisticTensorOps.GuardedDivide(sums, counts, 0.5, MathHelper.GetNumericOperations<T>().Zero);

    // 1 where the value reaches the threshold, else 0
    private Tensor<T> OneMinusBelow(Tensor<T> values, T threshold) =>
        PreprocessingTensorOps.OneMinus(Engine.TensorLessThan(values, threshold));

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
            throw new InvalidOperationException("BanzhafFeatureSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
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
        throw new NotSupportedException("BanzhafFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BanzhafFeatureSelector has not been fitted.");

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
