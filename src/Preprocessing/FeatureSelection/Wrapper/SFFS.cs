using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Wrapper;

/// <summary>
/// Sequential Floating Forward Selection (SFFS) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SFFS is an advanced sequential search that combines forward selection with
/// conditional backward steps. After adding a feature, it tries removing previously
/// added features to see if removing them improves performance. This allows
/// correction of earlier suboptimal decisions.
/// </para>
/// <para><b>For Beginners:</b> Regular forward selection adds features one at a time
/// without looking back. SFFS is smarter - after adding a new feature, it reconsiders
/// whether any previously added features are now redundant. It's like building a team
/// and periodically reconsidering earlier hires as the team evolves.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SFFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly Func<Matrix<T>, Vector<T>, double>? _scorer;

    private double[]? _featureImportances;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double[]? FeatureImportances => _featureImportances;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SFFS(
        int nFeaturesToSelect = 10,
        Func<Matrix<T>, Vector<T>, double>? scorer = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _scorer = scorer;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SFFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var scorer = _scorer ?? DefaultScorer;

        var selected = new HashSet<int>();
        var remaining = new HashSet<int>(Enumerable.Range(0, p));

        // The best score seen for each subset size. A feature is dropped only for a new best at the smaller size (Pudil
        // et al. 1994); comparing scores across sizes could add and drop the same features for ever.
        var bestScores = new double[p + 1];
        for (int size = 0; size <= p; size++) bestScores[size] = double.NegativeInfinity;

        _featureImportances = new double[p];

        while (selected.Count < _nFeaturesToSelect && remaining.Count > 0)
        {
            // Step 1: Forward - find best feature to add
            int bestToAdd = -1;
            double bestAddScore = double.NegativeInfinity;

            foreach (int j in remaining)
            {
                var testSet = selected.Union([j]).ToList();
                double score = EvaluateSubset(data, target, testSet, scorer);

                if (score > bestAddScore)
                {
                    bestAddScore = score;
                    bestToAdd = j;
                }
            }

            if (bestToAdd < 0) break;

            // Add the best feature
            selected.Add(bestToAdd);
            remaining.Remove(bestToAdd);
            bestScores[selected.Count] = Math.Max(bestScores[selected.Count], bestAddScore);
            _featureImportances[bestToAdd] = bestAddScore;

            // Step 2: Backward - try removing each selected feature (except the one just added)
            bool improved = true;
            while (improved && selected.Count > 1)
            {
                improved = false;
                int bestToRemove = -1;
                double bestRemoveScore = bestScores[selected.Count - 1];

                foreach (int j in selected)
                {
                    if (j == bestToAdd) continue; // Don't immediately remove what we just added

                    var testSet = selected.Except([j]).ToList();
                    double score = EvaluateSubset(data, target, testSet, scorer);

                    if (score > bestRemoveScore)
                    {
                        bestRemoveScore = score;
                        bestToRemove = j;
                    }
                }

                if (bestToRemove >= 0)
                {
                    selected.Remove(bestToRemove);
                    remaining.Add(bestToRemove);
                    bestScores[selected.Count] = bestRemoveScore;
                    improved = true;
                }
            }
        }

        _selectedIndices = [.. selected.OrderBy(x => x)];
        IsFitted = true;
    }

    private double EvaluateSubset(Matrix<T> data, Vector<T> target, List<int> subset, Func<Matrix<T>, Vector<T>, double> scorer)
    {
        if (subset.Count == 0) return double.NegativeInfinity;

        return scorer(FeatureSelectionEngineOps.SelectColumns(Engine, data, subset), target);
    }

    private double DefaultScorer(Matrix<T> data, Vector<T> target)
    {
        int p = data.Columns;
        if (p == 0)
            return double.NegativeInfinity;

        double[] correlations = FeatureSelectionEngineOps.ComputePearsonCorrelations(
            Engine, NumOps, data, target, useAbsoluteValue: true);
        double totalCorr = 0;
        for (int j = 0; j < p; j++)
            totalCorr += correlations[j];

        return totalCorr / p;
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
            throw new InvalidOperationException("SFFS has not been fitted.");

        return FeatureSelectionEngineOps.SelectColumns(Engine, data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SFFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SFFS has not been fitted.");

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
