using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Wrapper;

/// <summary>
/// Direction for sequential feature selection.
/// </summary>
public enum SelectionDirection
{
    /// <summary>Start with no features and add one at a time.</summary>
    Forward,
    /// <summary>Start with all features and remove one at a time.</summary>
    Backward
}

/// <summary>
/// Sequential Feature Selector using greedy forward or backward selection.
/// </summary>
/// <remarks>
/// <para>
/// Sequential Feature Selection (SFS) is a wrapper method that evaluates feature subsets
/// using a model's cross-validation score. Forward selection starts empty and adds features;
/// backward selection starts full and removes features.
/// </para>
/// <para><b>For Beginners:</b> Think of forward selection like building a team: you start
/// with no players and add the best candidate one at a time until you have enough.
/// Backward selection is the opposite: start with everyone and cut the worst performer
/// one at a time. The "best" is determined by how well a model performs with those features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SequentialFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly SelectionDirection _direction;
    private readonly Func<Matrix<T>, Vector<T>, int[], double>? _scorer;
    private readonly int _nFolds;
    private readonly int? _randomState;

    private double[]? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public SelectionDirection Direction => _direction;
    public double[]? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SequentialFeatureSelector(
        int nFeaturesToSelect = 5,
        SelectionDirection direction = SelectionDirection.Forward,
        Func<Matrix<T>, Vector<T>, int[], double>? scorer = null,
        int nFolds = 5,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _direction = direction;
        _scorer = scorer;
        _nFolds = nFolds;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SequentialFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        int n = data.Rows;
        int p = data.Columns;

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var featureScores = new double[p];
        var scorer = _scorer ?? DefaultScorer;

        var selectedIndices = _direction == SelectionDirection.Forward
            ? ForwardSelection(data, target, p, scorer, featureScores)
            : BackwardSelection(data, target, p, scorer, featureScores);

        BuildCancellation.ThrowIfRequested();
        _nInputFeatures = p;
        _featureScores = featureScores;
        _selectedIndices = selectedIndices;
        IsFitted = true;
    }

    private int[] ForwardSelection(Matrix<T> data, Vector<T> target, int p,
        Func<Matrix<T>, Vector<T>, int[], double> scorer, double[] featureScores)
    {
        var selected = new List<int>();
        var remaining = Enumerable.Range(0, p).ToHashSet();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        while (selected.Count < numToSelect && remaining.Count > 0)
        {
            BuildCancellation.ThrowIfRequested();
            double bestScore = double.NegativeInfinity;
            int bestFeature = -1;

            foreach (int candidate in remaining)
            {
                BuildCancellation.ThrowIfRequested();
                var testSet = selected.Concat([candidate]).ToArray();
                double score = scorer(data, target, testSet);

                if (score > bestScore)
                {
                    bestScore = score;
                    bestFeature = candidate;
                }
            }

            if (bestFeature >= 0)
            {
                selected.Add(bestFeature);
                remaining.Remove(bestFeature);
                featureScores[bestFeature] = bestScore;
            }
            else
            {
                break;
            }
        }

        return selected.OrderBy(x => x).ToArray();
    }

    private int[] BackwardSelection(Matrix<T> data, Vector<T> target, int p,
        Func<Matrix<T>, Vector<T>, int[], double> scorer, double[] featureScores)
    {
        var remaining = Enumerable.Range(0, p).ToList();
        int numToRemove = p - Math.Min(_nFeaturesToSelect, p);

        for (int iteration = 0; iteration < numToRemove && remaining.Count > 1; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            double bestScore = double.NegativeInfinity;
            int worstFeature = -1;

            foreach (int candidate in remaining)
            {
                BuildCancellation.ThrowIfRequested();
                var testSet = remaining.Where(f => f != candidate).ToArray();
                double score = scorer(data, target, testSet);

                if (score > bestScore)
                {
                    bestScore = score;
                    worstFeature = candidate;
                }
            }

            if (worstFeature >= 0)
            {
                featureScores[worstFeature] = -bestScore; // Lower score = worse feature
                remaining.Remove(worstFeature);
            }
            else
            {
                break;
            }
        }

        // Set positive scores for remaining features
        BuildCancellation.ThrowIfRequested();
        double finalScore = DefaultScorer(data, target, remaining.ToArray());
        foreach (int idx in remaining)
            featureScores[idx] = finalScore;

        return remaining.OrderBy(x => x).ToArray();
    }

    private double DefaultScorer(Matrix<T> data, Vector<T> target, int[] featureIndices)
    {
        // Simple cross-validated R² score using linear regression
        if (featureIndices.Length == 0 || data.Rows == 0 || _nFolds <= 0)
            return double.NegativeInfinity;

        for (int j = 0; j < featureIndices.Length; j++)
        {
            if ((uint)featureIndices[j] >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(
                    nameof(featureIndices),
                    $"Feature index {featureIndices[j]} is outside the input columns [0, {data.Columns}).");
        }

        int n = data.Rows;
        int nFeatures = featureIndices.Length;
        var subset = PreprocessingTensorOps.SelectColumns(data, featureIndices);
        double[] xSub = ConversionsHelper.ToDoubles<T>(subset.AsSpan());
        double[] yAll = ConversionsHelper.ToDoubles<T>(target.AsSpan());

        int foldSize = n / _nFolds;
        double totalScore = 0;

        for (int fold = 0; fold < _nFolds; fold++)
        {
            int testStart = fold * foldSize;
            int testEnd = fold == _nFolds - 1 ? n : (fold + 1) * foldSize;

            // Fit simple linear regression
            double score = ComputeR2Score(xSub, yAll, n, nFeatures, testStart, testEnd);
            totalScore += score;
        }

        return totalScore / _nFolds;
    }

    private static double ComputeR2Score(
        double[] xSub, double[] yAll, int n, int nFeatures, int testStart, int testEnd)
    {
        int nTest = testEnd - testStart;
        int nTrain = n - nTest;
        if (nTrain == 0 || nTest == 0)
            return double.NegativeInfinity;

        // Compute means on training split
        double yMean = 0;
        for (int i = 0; i < n; i++)
        {
            if (i < testStart || i >= testEnd)
                yMean += yAll[i];
        }
        yMean /= nTrain;

        var xMeans = new double[nFeatures];
        for (int i = 0; i < n; i++)
        {
            if (i >= testStart && i < testEnd) continue;
            int rowOff = i * nFeatures;
            for (int j = 0; j < nFeatures; j++)
                xMeans[j] += xSub[rowOff + j];
        }
        for (int j = 0; j < nFeatures; j++)
            xMeans[j] /= nTrain;

        double syy = 0;
        for (int i = 0; i < n; i++)
        {
            if (i < testStart || i >= testEnd)
            {
                double yDiff = yAll[i] - yMean;
                syy += yDiff * yDiff;
            }
        }
        double yStd = Math.Sqrt(syy / nTrain);

        // Simple multivariate linear regression using correlation-weighted average prediction
        var correlations = new double[nFeatures];
        var xStds = new double[nFeatures];
        var sxyArr = new double[nFeatures];
        var sxxArr = new double[nFeatures];

        for (int i = 0; i < n; i++)
        {
            if (i >= testStart && i < testEnd) continue;
            double yDiff = yAll[i] - yMean;
            int rowOff = i * nFeatures;
            for (int j = 0; j < nFeatures; j++)
            {
                double xDiff = xSub[rowOff + j] - xMeans[j];
                sxyArr[j] += xDiff * yDiff;
                sxxArr[j] += xDiff * xDiff;
            }
        }

        double maxCorr = double.NegativeInfinity;
        for (int j = 0; j < nFeatures; j++)
        {
            double sxx = sxxArr[j];
            xStds[j] = Math.Sqrt(sxx / nTrain);
            double corr = (sxx > 1e-10 && syy > 1e-10) ? sxyArr[j] / Math.Sqrt(sxx * syy) : 0.0;
            correlations[j] = corr;
            if (j == 0 || corr > maxCorr)
                maxCorr = corr;
        }
        double absMaxCorr = Math.Abs(maxCorr);

        // Predict on test set using correlation-weighted features
        double testYMean = 0;
        for (int i = testStart; i < testEnd; i++)
            testYMean += yAll[i];
        testYMean /= nTest;

        double ssTot = 0, ssRes = 0;
        for (int i = testStart; i < testEnd; i++)
        {
            double pred = yMean;
            double corrSum = 0;
            int rowOff = i * nFeatures;
            for (int j = 0; j < nFeatures; j++)
            {
                if (xStds[j] > 1e-10)
                {
                    double zScore = (xSub[rowOff + j] - xMeans[j]) / xStds[j];
                    pred += correlations[j] * zScore * yStd;
                    corrSum += Math.Abs(correlations[j]);
                }
            }
            if (corrSum > 0 && nFeatures > 1)
                pred = yMean + (pred - yMean) / corrSum * absMaxCorr;

            double residual = yAll[i] - pred;
            ssRes += residual * residual;
            double testDiff = yAll[i] - testYMean;
            ssTot += testDiff * testDiff;
        }

        return ssTot > 1e-10 ? 1 - ssRes / ssTot : 0;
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
            throw new InvalidOperationException("SequentialFeatureSelector has not been fitted.");

        for (int j = 0; j < _selectedIndices.Length; j++)
        {
            if ((uint)_selectedIndices[j] >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(
                    nameof(data),
                    $"Selected feature index {_selectedIndices[j]} is outside the input columns [0, {data.Columns}).");
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SequentialFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SequentialFeatureSelector has not been fitted.");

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
