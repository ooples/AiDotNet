using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Ensemble;

/// <summary>
/// Voting-based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines multiple feature selection methods using voting. Each method casts
/// votes for its top features, and features with the most votes are selected.
/// </para>
/// <para><b>For Beginners:</b> Instead of trusting just one method to pick
/// features, this approach asks multiple methods to vote. Features that are
/// chosen by many different methods are more likely to be truly important,
/// giving you more confident selections.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class VotingFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _votesPerMethod;

    private int[]? _voteCounts;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int[]? VoteCounts => _voteCounts;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public VotingFeatureSelector(
        int nFeaturesToSelect = 10,
        int votesPerMethod = 20,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _votesPerMethod = votesPerMethod;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "VotingFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        {
            _voteCounts = Array.Empty<int>();
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        _voteCounts = new int[p];
        if (n == 0)
        {
            int emptySelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = Enumerable.Range(0, emptySelect).ToArray();
            IsFitted = true;
            return;
        }

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        double[] y = ConversionsHelper.ToDoubles<T>(target.AsSpan());

        int votesPerMethod = Math.Min(_votesPerMethod, p);

        // Method 1 & 2: Correlation and Variance (vectorized in double precision)
        ComputeCorrelationAndVariance(xFlat, y, n, p, out double[] corrScores, out double[] varScores);
        foreach (int j in TopK(corrScores, votesPerMethod))
            _voteCounts[j]++;

        foreach (int j in TopK(varScores, votesPerMethod))
            _voteCounts[j]++;

        // Method 3: Fisher score
        var fisherScores = ComputeFisherScore(xFlat, y, n, p);
        foreach (int j in TopK(fisherScores, votesPerMethod))
            _voteCounts[j]++;

        // Method 4: Chi-squared approximation
        var chiScores = ComputeChiSquared(xFlat, y, n, p);
        foreach (int j in TopK(chiScores, votesPerMethod))
            _voteCounts[j]++;

        // Method 5: Gini importance
        var giniScores = ComputeGiniImportance(xFlat, y, n, p);
        foreach (int j in TopK(giniScores, votesPerMethod))
            _voteCounts[j]++;

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => _voteCounts[j])
            .ThenByDescending(j => corrScores[j]) // Tiebreaker
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private int[] TopK(double[] scores, int k)
    {
        return Enumerable.Range(0, scores.Length)
            .OrderByDescending(j => scores[j])
            .Take(k)
            .ToArray();
    }

    private void ComputeCorrelationAndVariance(
        double[] xFlat, double[] y, int n, int p,
        out double[] corrScores, out double[] varScores)
    {
        corrScores = new double[p];
        varScores = new double[p];

        using (new NoGradScope<double>())
        {
            var xTensor = new Tensor<double>(xFlat, new[] { n, p });
            var yTensor = new Tensor<double>(y, new[] { n, 1 });

            var xMean = Engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
            var xCentered = Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(xMean, new[] { n, p }));
            var yMean = Engine.ReduceMean(yTensor, new[] { 0 }, keepDims: true);
            var yCentered = Engine.TensorSubtract(yTensor, Engine.TensorBroadcastTo(yMean, new[] { n, 1 }));

            var sxxTensor = Engine.ReduceSum(Engine.TensorMultiply(xCentered, xCentered), new[] { 0 }, keepDims: false);
            var syyTensor = Engine.ReduceSum(Engine.TensorMultiply(yCentered, yCentered), new[] { 0 }, keepDims: false);
            var sxyTensor = Engine.TensorMatMul(Engine.TensorTranspose(xCentered), yCentered);

            var sxxSpan = sxxTensor.AsSpan();
            var sxySpan = sxyTensor.AsSpan();
            double syy = syyTensor.AsSpan()[0];

            for (int j = 0; j < p; j++)
            {
                double sxx = sxxSpan[j];
                varScores[j] = n > 1 ? sxx / (n - 1) : 0.0;
                corrScores[j] = (sxx > 1e-10 && syy > 1e-10)
                    ? Math.Abs(sxySpan[j] / Math.Sqrt(sxx * syy))
                    : 0.0;
            }
        }
    }

    private double[] ComputeFisherScore(double[] xFlat, double[] y, int n, int p)
    {
        var scores = new double[p];
        var classes = y.Distinct().ToList();
        var classRowLists = new List<int>[classes.Count];
        for (int cIdx = 0; cIdx < classes.Count; cIdx++)
        {
            double cVal = classes[cIdx];
            var indices = new List<int>();
            for (int i = 0; i < n; i++)
            {
                if (Math.Abs(y[i] - cVal) < 1e-10)
                    indices.Add(i);
            }
            classRowLists[cIdx] = indices;
        }

        for (int j = 0; j < p; j++)
        {
            double overallMean = 0;
            for (int i = 0; i < n; i++) overallMean += xFlat[i * p + j];
            overallMean /= n;

            double betweenVar = 0, withinVar = 0;
            for (int cIdx = 0; cIdx < classRowLists.Length; cIdx++)
            {
                var indices = classRowLists[cIdx];
                if (indices.Count == 0) continue;

                double classSum = 0;
                for (int k = 0; k < indices.Count; k++)
                    classSum += xFlat[indices[k] * p + j];
                double classMean = classSum / indices.Count;
                betweenVar += indices.Count * (classMean - overallMean) * (classMean - overallMean);

                for (int k = 0; k < indices.Count; k++)
                {
                    double diff = xFlat[indices[k] * p + j] - classMean;
                    withinVar += diff * diff;
                }
            }

            scores[j] = withinVar > 1e-10 ? betweenVar / withinVar : 0;
        }
        return scores;
    }

    private double[] ComputeChiSquared(double[] xFlat, double[] y, int n, int p)
    {
        var scores = new double[p];
        int nBins = Math.Min(10, (int)Math.Sqrt(n) + 1);
        var classes = y.Distinct().ToList();
        int nClasses = classes.Count;
        var rowClassIdx = new int[n];
        for (int i = 0; i < n; i++)
            rowClassIdx[i] = classes.IndexOf(y[i]);

        for (int j = 0; j < p; j++)
        {
            double xMin = double.PositiveInfinity, xMax = double.NegativeInfinity;
            bool hasValid = false;
            for (int i = 0; i < n; i++)
            {
                double val = xFlat[i * p + j];
                if (double.IsNaN(val)) continue;
                hasValid = true;
                if (val < xMin) xMin = val;
                if (val > xMax) xMax = val;
            }
            if (!hasValid) continue;

            double binWidth = (xMax - xMin) / nBins + 1e-10;
            if (double.IsNaN(binWidth) || double.IsInfinity(binWidth)) continue;

            var observed = new int[nBins, nClasses];
            var rowSums = new int[nBins];
            var colSums = new int[nClasses];
            int validCount = 0;

            for (int i = 0; i < n; i++)
            {
                double val = xFlat[i * p + j];
                if (double.IsNaN(val)) continue;
                int classIdx = rowClassIdx[i];
                if (classIdx < 0) continue;

                int bin = (int)((val - xMin) / binWidth);
                if (bin < 0) bin = 0;
                else if (bin >= nBins) bin = nBins - 1;
                observed[bin, classIdx]++;
                rowSums[bin]++;
                colSums[classIdx]++;
                validCount++;
            }

            if (validCount == 0) continue;

            double chi2 = 0;
            for (int b = 0; b < nBins; b++)
            {
                for (int c = 0; c < nClasses; c++)
                {
                    double expected = (double)rowSums[b] * colSums[c] / validCount;
                    if (expected > 0)
                        chi2 += (observed[b, c] - expected) * (observed[b, c] - expected) / expected;
                }
            }
            scores[j] = chi2;
        }
        return scores;
    }

    private double[] ComputeGiniImportance(double[] xFlat, double[] y, int n, int p)
    {
        var scores = new double[p];
        var classes = y.Distinct().ToList();

        double giniParent = ComputeGini(y, classes, n);

        for (int j = 0; j < p; j++)
        {
            double threshold = 0;
            for (int i = 0; i < n; i++) threshold += xFlat[i * p + j];
            threshold /= n;

            var leftY = new List<double>();
            var rightY = new List<double>();
            for (int i = 0; i < n; i++)
            {
                if (xFlat[i * p + j] <= threshold)
                    leftY.Add(y[i]);
                else
                    rightY.Add(y[i]);
            }

            if (leftY.Count > 0 && rightY.Count > 0)
            {
                double giniLeft = ComputeGini(leftY.ToArray(), classes, leftY.Count);
                double giniRight = ComputeGini(rightY.ToArray(), classes, rightY.Count);
                double weightedGini = (double)leftY.Count / n * giniLeft + (double)rightY.Count / n * giniRight;
                scores[j] = giniParent - weightedGini;
            }
        }
        return scores;
    }

    private double ComputeGini(double[] y, List<double> classes, int n)
    {
        double gini = 1.0;
        foreach (var c in classes)
        {
            double p = (double)y.Count(yi => Math.Abs(yi - c) < 1e-10) / n;
            gini -= p * p;
        }
        return gini;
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
            throw new InvalidOperationException("VotingFeatureSelector has not been fitted.");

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
        throw new NotSupportedException("VotingFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("VotingFeatureSelector has not been fitted.");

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
