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

namespace AiDotNet.Preprocessing.FeatureSelection.Unsupervised;

/// <summary>
/// Minimal Redundancy feature selection for unsupervised learning.
/// </summary>
/// <remarks>
/// <para>
/// Minimal Redundancy selects a diverse set of features that are not highly
/// correlated with each other. This ensures the selected features provide
/// complementary rather than overlapping information.
/// </para>
/// <para><b>For Beginners:</b> If two features are almost identical (highly
/// correlated), keeping both is wasteful. This method picks features that are
/// as different from each other as possible, giving you maximum diversity.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MinimalRedundancy<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _correlationThreshold;

    private Matrix<T>? _correlationMatrix;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double CorrelationThreshold => _correlationThreshold;
    public Matrix<T>? CorrelationMatrix => _correlationMatrix;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MinimalRedundancy(
        int nFeaturesToSelect = 10,
        double correlationThreshold = 0.9,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _correlationThreshold = correlationThreshold;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, n, p);
            return;
        }

        // Population variances; the correlation divides by the standard deviation (1 for a constant column)
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var variances = SelectorTensorOps.ColumnMeanOfSquares(centered, n);
        var stds = Engine.TensorSqrt(variances);
        stds = Engine.TensorWhere(Engine.TensorLessThan(stds, PreprocessingTensorOps.Tolerance<T>(1e-10)),
            PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), stds);

        // Compute correlation matrix (unit diagonal)
        var covariance = SelectorTensorOps.CenteredCovariance(centered);
        var correlation = Engine.TensorWhere(Engine.TensorEye<T>(p), PreprocessingTensorOps.Filled(new[] { p, p }, NumOps.One),
            Engine.TensorDivide(covariance, Engine.TensorOuter(stds, stds)));
        _correlationMatrix = correlation.ToMatrix();
        var absCorrelation = Engine.TensorAbs(correlation);
        var tooCorrelated = Engine.TensorGreaterThan(absCorrelation, NumOps.FromDouble(_correlationThreshold));

        // Greedy selection: pick features with high variance and low redundancy
        // (score = variance - mean |correlation| with the selected features; the first best wins ties)
        var selected = new List<int>();
        var available = new SortedSet<int>(Enumerable.Range(0, p));
        var redundancySum = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);

        while (selected.Count < _nFeaturesToSelect && available.Count > 0)
        {
            var candidates = available.ToArray();
            var score = selected.Count == 0
                ? variances
                : Engine.TensorSubtract(variances,
                    Engine.TensorDivideScalar(redundancySum, PreprocessingTensorOps.CountAsScalar<T>(selected.Count)));
            int bestFeature = candidates[PreprocessingTensorOps.FirstArgMax(
                Engine.TensorIndexSelect(score, new Tensor<int>(candidates, new[] { candidates.Length }), 0))];

            selected.Add(bestFeature);
            available.Remove(bestFeature);
            redundancySum = Engine.TensorAdd(redundancySum, PreprocessingTensorOps.RowVector(absCorrelation, bestFeature));

            // Remove features too correlated with the newly selected one
            foreach (int j in PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.RowVector(tooCorrelated, bestFeature)))
                available.Remove(j);
        }

        _selectedIndices = selected.OrderBy(x => x).ToArray();

        // If not enough selected, add remaining by variance
        if (_selectedIndices.Length < _nFeaturesToSelect)
        {
            var chosen = new HashSet<int>(_selectedIndices);
            var remaining = PreprocessingTensorOps.StableOrder(variances, descending: true)
                .Where(j => !chosen.Contains(j))
                .Take(_nFeaturesToSelect - _selectedIndices.Length);

            _selectedIndices = _selectedIndices.Concat(remaining).OrderBy(x => x).ToArray();
        }

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        const double eps = 1e-10;
        double invN = 1.0 / n;

        var centeredCols = ArrayPool<double>.Shared.Rent(p * n);
        var variances = ArrayPool<double>.Shared.Rent(p);
        var invStds = ArrayPool<double>.Shared.Rent(p);
        var absCorr = ArrayPool<double>.Shared.Rent(p * p);
        var redundancySum = ArrayPool<double>.Shared.Rent(p);
        var available = ArrayPool<bool>.Shared.Rent(p);
        var chosen = ArrayPool<bool>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            Array.Clear(redundancySum, 0, p);
            Array.Clear(chosen, 0, p);
            for (int j = 0; j < p; j++) available[j] = true;

            var dataSpan = data.AsSpan();
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double mean = 0.0;
                if (isDouble)
                {
                    ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        centeredCols[colOff + i] = v;
                        mean += v;
                    }
                }
                else
                {
                    ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        centeredCols[colOff + i] = v;
                        mean += v;
                    }
                }
                mean *= invN;
                double sumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = centeredCols[colOff + i] - mean;
                    centeredCols[colOff + i] = c;
                    sumSq += c * c;
                }
                double varJ = sumSq * invN;
                variances[j] = varJ;
                double stdJ = Math.Sqrt(varJ);
                invStds[j] = stdJ < eps ? 1.0 : 1.0 / stdJ;
            }

            var corrMat = new Matrix<T>(p, p);
            var cSpan = corrMat.AsWritableSpan();
            if (isDouble)
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cSpan));
                for (int i = 0; i < p; i++)
                {
                    Unsafe.Add(ref cRef, i * p + i) = 1.0;
                    absCorr[i * p + i] = 1.0;
                    int offI = i * n;
                    double invSi = invStds[i];
                    for (int j = i + 1; j < p; j++)
                    {
                        int offJ = j * n;
                        double dot = 0.0;
                        for (int r = 0; r < n; r++)
                            dot += centeredCols[offI + r] * centeredCols[offJ + r];
                        double corr = (dot * invN) * invSi * invStds[j];
                        Unsafe.Add(ref cRef, i * p + j) = corr;
                        Unsafe.Add(ref cRef, j * p + i) = corr;
                        double ac = Math.Abs(corr);
                        absCorr[i * p + j] = ac;
                        absCorr[j * p + i] = ac;
                    }
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cSpan));
                for (int i = 0; i < p; i++)
                {
                    Unsafe.Add(ref cRef, i * p + i) = 1.0f;
                    absCorr[i * p + i] = 1.0;
                    int offI = i * n;
                    double invSi = invStds[i];
                    for (int j = i + 1; j < p; j++)
                    {
                        int offJ = j * n;
                        double dot = 0.0;
                        for (int r = 0; r < n; r++)
                            dot += centeredCols[offI + r] * centeredCols[offJ + r];
                        double corr = (dot * invN) * invSi * invStds[j];
                        Unsafe.Add(ref cRef, i * p + j) = (float)corr;
                        Unsafe.Add(ref cRef, j * p + i) = (float)corr;
                        double ac = Math.Abs(corr);
                        absCorr[i * p + j] = ac;
                        absCorr[j * p + i] = ac;
                    }
                }
            }
            _correlationMatrix = corrMat;

            int selCount = 0;
            int availCount = p;
            while (selCount < _nFeaturesToSelect && availCount > 0)
            {
                int bestFeature = -1;
                double bestScore = double.NegativeInfinity;
                double invSel = selCount > 0 ? 1.0 / selCount : 0.0;

                for (int j = 0; j < p; j++)
                {
                    if (!available[j]) continue;
                    double sc = selCount == 0 ? variances[j] : variances[j] - redundancySum[j] * invSel;
                    if (sc > bestScore)
                    {
                        bestScore = sc;
                        bestFeature = j;
                    }
                }

                if (bestFeature < 0) break;

                chosen[bestFeature] = true;
                selCount++;
                available[bestFeature] = false;
                availCount--;

                int rowOff = bestFeature * p;
                for (int j = 0; j < p; j++)
                {
                    double ac = absCorr[rowOff + j];
                    redundancySum[j] += ac;
                    if (available[j] && ac > _correlationThreshold)
                    {
                        available[j] = false;
                        availCount--;
                    }
                }
            }

            int targetCount = Math.Min(_nFeaturesToSelect, p);
            if (selCount < targetCount)
            {
                for (int j = 0; j < p; j++) idxBuf[j] = j;
                Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
                {
                    int cmp = variances[b].CompareTo(variances[a]);
                    return cmp != 0 ? cmp : a.CompareTo(b);
                }));
                for (int r = 0; r < p && selCount < targetCount; r++)
                {
                    int cand = idxBuf[r];
                    if (!chosen[cand])
                    {
                        chosen[cand] = true;
                        selCount++;
                    }
                }
            }

            var selected = new int[selCount];
            int pos = 0;
            for (int j = 0; j < p; j++)
                if (chosen[j]) selected[pos++] = j;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(centeredCols);
            ArrayPool<double>.Shared.Return(variances);
            ArrayPool<double>.Shared.Return(invStds);
            ArrayPool<double>.Shared.Return(absCorr);
            ArrayPool<double>.Shared.Return(redundancySum);
            ArrayPool<bool>.Shared.Return(available);
            ArrayPool<bool>.Shared.Return(chosen);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MinimalRedundancy has not been fitted.");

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
        throw new NotSupportedException("MinimalRedundancy does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MinimalRedundancy has not been fitted.");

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
