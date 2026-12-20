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
/// Pearson Correlation-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Pearson Correlation measures the linear relationship between each feature
/// and the target variable. Features with higher absolute correlation are
/// considered more predictive.
/// </para>
/// <para><b>For Beginners:</b> Pearson correlation measures how well a straight line
/// fits the relationship between a feature and the target. A value of 1 means perfect
/// positive linear relationship, -1 means perfect negative, and 0 means no linear
/// relationship. Good for finding features with linear dependencies.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PearsonCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly bool _useAbsoluteValue;

    private double[]? _correlationScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public bool UseAbsoluteValue => _useAbsoluteValue;
    public double[]? CorrelationScores => _correlationScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PearsonCorrelation(
        int nFeaturesToSelect = 10,
        bool useAbsoluteValue = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _useAbsoluteValue = useAbsoluteValue;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "PearsonCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        _correlationScores = new double[p];

        if (n > 0 && p > 0 && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitDouble(data, target, n, p, _correlationScores);
                SelectTopFeatures(p);
                IsFitted = true;
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitFloat(data, target, n, p, _correlationScores);
                SelectTopFeatures(p);
                IsFitted = true;
                return;
            }
        }

        // Compute target statistics
        double yMean = 0;
        for (int i = 0; i < n; i++)
            yMean += NumOps.ToDouble(target[i]);
        yMean /= n;

        double syy = 0;
        for (int i = 0; i < n; i++)
        {
            double yDiff = NumOps.ToDouble(target[i]) - yMean;
            syy += yDiff * yDiff;
        }

        for (int j = 0; j < p; j++)
        {
            double xMean = 0;
            for (int i = 0; i < n; i++)
                xMean += NumOps.ToDouble(data[i, j]);
            xMean /= n;

            double sxy = 0, sxx = 0;
            for (int i = 0; i < n; i++)
            {
                double xDiff = NumOps.ToDouble(data[i, j]) - xMean;
                double yDiff = NumOps.ToDouble(target[i]) - yMean;
                sxy += xDiff * yDiff;
                sxx += xDiff * xDiff;
            }

            double correlation = (sxx > 1e-10 && syy > 1e-10)
                ? sxy / Math.Sqrt(sxx * syy)
                : 0;

            _correlationScores[j] = _useAbsoluteValue ? Math.Abs(correlation) : correlation;
        }

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => _useAbsoluteValue ? _correlationScores[j] : Math.Abs(_correlationScores[j]))
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private void FitDouble(Matrix<T> data, Vector<T> target, int n, int p, double[] scores)
    {
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double srcY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));

        double ySum = 0.0;
        for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref srcY, i);
        double yMean = ySum / n;

        double syy = 0.0;
        for (int i = 0; i < n; i++)
        {
            double dy = Unsafe.Add(ref srcY, i) - yMean;
            syy += dy * dy;
        }

        bool useAbs = _useAbsoluteValue;
        for (int j = 0; j < p; j++)
        {
            double xSum = 0.0;
            for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref srcX, i * p + j);
            double xMean = xSum / n;

            double sxy = 0.0;
            double sxx = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dx = Unsafe.Add(ref srcX, i * p + j) - xMean;
                double dy = Unsafe.Add(ref srcY, i) - yMean;
                sxy += dx * dy;
                sxx += dx * dx;
            }

            double corr = (sxx > 1e-10 && syy > 1e-10) ? sxy / Math.Sqrt(sxx * syy) : 0.0;
            scores[j] = useAbs ? Math.Abs(corr) : corr;
        }
    }

    private void FitFloat(Matrix<T> data, Vector<T> target, int n, int p, double[] scores)
    {
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float srcY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));

        double ySum = 0.0;
        for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref srcY, i);
        double yMean = ySum / n;

        double syy = 0.0;
        for (int i = 0; i < n; i++)
        {
            double dy = Unsafe.Add(ref srcY, i) - yMean;
            syy += dy * dy;
        }

        bool useAbs = _useAbsoluteValue;
        for (int j = 0; j < p; j++)
        {
            double xSum = 0.0;
            for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref srcX, i * p + j);
            double xMean = xSum / n;

            double sxy = 0.0;
            double sxx = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dx = Unsafe.Add(ref srcX, i * p + j) - xMean;
                double dy = Unsafe.Add(ref srcY, i) - yMean;
                sxy += dx * dy;
                sxx += dx * dx;
            }

            double corr = (sxx > 1e-10 && syy > 1e-10) ? sxy / Math.Sqrt(sxx * syy) : 0.0;
            scores[j] = useAbs ? Math.Abs(corr) : corr;
        }
    }

    private void SelectTopFeatures(int p)
    {
        var scores = _correlationScores;
        if (scores is null) return;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        try
        {
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, 0, p, new ScoreDescComparer(scores, _useAbsoluteValue));
            var selected = new int[numToSelect];
            Array.Copy(order, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private sealed class ScoreDescComparer : IComparer<int>
    {
        private readonly double[] _scores;
        private readonly bool _alreadyAbs;

        public ScoreDescComparer(double[] scores, bool alreadyAbs)
        {
            _scores = scores;
            _alreadyAbs = alreadyAbs;
        }

        public int Compare(int a, int b)
        {
            double sa = _alreadyAbs ? _scores[a] : Math.Abs(_scores[a]);
            double sb = _alreadyAbs ? _scores[b] : Math.Abs(_scores[b]);
            int cmp = sb.CompareTo(sa);
            return cmp != 0 ? cmp : a.CompareTo(b);
        }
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
            throw new InvalidOperationException("PearsonCorrelation has not been fitted.");

        int numRows = data.Rows;
        int numCols = _selectedIndices.Length;
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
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

        var result = new T[numRows, numCols];

        for (int i = 0; i < numRows; i++)
            for (int j = 0; j < numCols; j++)
                result[i, j] = data[i, _selectedIndices[j]];

        return new Matrix<T>(result);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("PearsonCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PearsonCorrelation has not been fitted.");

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
