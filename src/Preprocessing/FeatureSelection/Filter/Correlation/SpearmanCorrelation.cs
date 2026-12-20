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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;

/// <summary>
/// Spearman Rank Correlation-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Spearman Correlation measures the monotonic relationship between features
/// and target using ranks instead of raw values. It can capture non-linear
/// monotonic relationships that Pearson correlation would miss.
/// </para>
/// <para><b>For Beginners:</b> Instead of measuring how well a straight line fits,
/// Spearman correlation checks if the feature and target increase together (or one
/// increases while the other decreases). It works with rankings, so it's robust to
/// outliers and can detect curved relationships that are still consistently going
/// up or down.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SpearmanCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _correlationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? CorrelationScores => _correlationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SpearmanCorrelation(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SpearmanCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        if (n > 0 && p > 0 && engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitFastDouble(data, target, n, p);
                IsFitted = true;
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitFastFloat(data, target, n, p);
                IsFitted = true;
                return;
            }
        }

        // Absolute Pearson correlation of the average ranks (0 when either rank vector is constant)
        var targetRanks = engine.Reshape(FeatureScoringTensorOps.AverageRanks(
            engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 })), new[] { n });
        var featureRanks = FeatureScoringTensorOps.AverageRanks(Tensor<T>.FromMatrix(data));
        var correlationScores = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(featureRanks, targetRanks));
        _correlationScores = correlationScores.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(correlationScores, numToSelect);

        IsFitted = true;
    }

    private void FitFastDouble(Matrix<T> data, Vector<T> target, int n, int p)
    {
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double srcY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));

        double[] vals = ArrayPool<double>.Shared.Rent(n);
        double[] sorted = ArrayPool<double>.Shared.Rent(n);
        double[] yRanks = ArrayPool<double>.Shared.Rent(n);
        double[] xRanks = ArrayPool<double>.Shared.Rent(n);
        double[] scoreArr = ArrayPool<double>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < n; i++) vals[i] = Unsafe.Add(ref srcY, i);
            ComputeAverageRanks(vals, sorted, yRanks, n, IsFloat);
            double yMean = RankMean(yRanks, n);
            double syy = 0.0;
            for (int i = 0; i < n; i++) { double dy = yRanks[i] - yMean; syy += dy * dy; }

            var scoresVec = new Vector<T>(p);
            ref double dstScores = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresVec.AsWritableSpan()));

            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++) vals[i] = Unsafe.Add(ref srcX, i * p + j);
                ComputeAverageRanks(vals, sorted, xRanks, n, IsFloat);
                double xMean = RankMean(xRanks, n);
                double sxy = 0.0;
                double sxx = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dx = xRanks[i] - xMean;
                    double dy = yRanks[i] - yMean;
                    sxy += dx * dy;
                    sxx += dx * dx;
                }
                double corr = (sxx > 1e-10 && syy > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                Unsafe.Add(ref dstScores, j) = corr;
                scoreArr[j] = corr;
            }

            _correlationScores = scoresVec;
            _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(vals);
            ArrayPool<double>.Shared.Return(sorted);
            ArrayPool<double>.Shared.Return(yRanks);
            ArrayPool<double>.Shared.Return(xRanks);
            ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private void FitFastFloat(Matrix<T> data, Vector<T> target, int n, int p)
    {
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float srcY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        double[] vals = ArrayPool<double>.Shared.Rent(n);
        double[] sorted = ArrayPool<double>.Shared.Rent(n);
        double[] yRanks = ArrayPool<double>.Shared.Rent(n);
        double[] xRanks = ArrayPool<double>.Shared.Rent(n);
        double[] scoreArr = ArrayPool<double>.Shared.Rent(p);
        try
        {
            for (int i = 0; i < n; i++) vals[i] = Unsafe.Add(ref srcY, i);
            ComputeAverageRanks(vals, sorted, yRanks, n, IsFloat);
            double yMean = RankMean(yRanks, n);
            double syy = 0.0;
            for (int i = 0; i < n; i++) { double dy = yRanks[i] - yMean; syy += dy * dy; }

            var scoresVec = new Vector<T>(p);
            ref float dstScores = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresVec.AsWritableSpan()));

            for (int j = 0; j < p; j++)
            {
                for (int i = 0; i < n; i++) vals[i] = Unsafe.Add(ref srcX, i * p + j);
                ComputeAverageRanks(vals, sorted, xRanks, n, IsFloat);
                double xMean = RankMean(xRanks, n);
                double sxy = 0.0;
                double sxx = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dx = xRanks[i] - xMean;
                    double dy = yRanks[i] - yMean;
                    sxy += dx * dy;
                    sxx += dx * dx;
                }
                double corr = (sxx > 1e-10 && syy > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * syy)) : 0.0;
                Unsafe.Add(ref dstScores, j) = (float)corr;
                scoreArr[j] = corr;
            }

            _correlationScores = scoresVec;
            _selectedIndices = SelectTopKIndices(scoreArr, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(vals);
            ArrayPool<double>.Shared.Return(sorted);
            ArrayPool<double>.Shared.Return(yRanks);
            ArrayPool<double>.Shared.Return(xRanks);
            ArrayPool<double>.Shared.Return(scoreArr);
        }
    }

    private static readonly bool IsFloat = typeof(T) == typeof(float);

    // Average ranks with the reference tolerance (FeatureScoringTensorOps.AverageRanks): with
    // below = #{v <= x - tol} and upTo = #{v < x + tol}, rank = (below + upTo + 1) / 2, where x -/+ tol are
    // evaluated in T (float for float input). Values within 1e-10 of each other therefore share their rank
    // bounds exactly as on the tensor path, without chaining adjacent near-ties into one group.
    private static void ComputeAverageRanks(double[] vals, double[] sorted, double[] ranks, int n, bool isFloat)
    {
        Array.Copy(vals, sorted, n);
        Array.Sort(sorted, 0, n);
        const double tol = 1e-10;
        float tolF = (float)tol;
        for (int i = 0; i < n; i++)
        {
            double x = vals[i];
            double lo, hi;
            if (isFloat)
            {
                float xf = (float)x;
                lo = (float)(xf - tolF);
                hi = (float)(xf + tolF);
            }
            else
            {
                lo = x - tol;
                hi = x + tol;
            }

            int below = CountAtMost(sorted, n, lo);
            int upTo = CountBelow(sorted, n, hi);
            ranks[i] = (below + upTo + 1) * 0.5;
        }
    }

    // #{v <= value} in an ascending array (searchsorted, right side)
    private static int CountAtMost(double[] sorted, int n, double value)
    {
        int lo = 0, hi = n;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (sorted[mid] <= value) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    // #{v < value} in an ascending array (searchsorted, left side)
    private static int CountBelow(double[] sorted, int n, double value)
    {
        int lo = 0, hi = n;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (sorted[mid] < value) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    private static double RankMean(double[] ranks, int n)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += ranks[i];
        return sum / n;
    }

    private static int[] SelectTopKIndices(double[] scores, int p, int k) =>
        FilterFastPathOps.TopKIndicesSorted<T>(scores, p, k);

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
            throw new InvalidOperationException("SpearmanCorrelation has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int numRows = data.Rows;
            int numCols = _selectedIndices.Length;
            var outMat = new Matrix<T>(numRows, numCols);
            if (numRows == 0 || numCols == 0) return outMat;
            int srcCols = data.Columns;
            FilterFastPathOps.ValidateSelectedColumns(_selectedIndices, srcCols);
            var srcSpan = data.AsSpan();
            var dstSpan = outMat.AsWritableSpan();
            var sel = _selectedIndices;
            for (int i = 0; i < numRows; i++)
            {
                int sRow = i * srcCols;
                int dRow = i * numCols;
                for (int j = 0; j < numCols; j++)
                    dstSpan[dRow + j] = srcSpan[sRow + sel[j]];
            }
            return outMat;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SpearmanCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SpearmanCorrelation has not been fitted.");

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
