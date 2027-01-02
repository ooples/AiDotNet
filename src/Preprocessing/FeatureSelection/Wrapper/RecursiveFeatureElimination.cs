using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Wrapper;

/// <summary>
/// Recursive Feature Elimination (RFE) for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// RFE recursively removes the least important features based on model weights or
/// feature importances. At each step, a model is trained and the feature with the
/// lowest importance is eliminated until the desired number of features remains.
/// </para>
/// <para><b>For Beginners:</b> RFE works like an elimination tournament. It trains
/// a model, finds the weakest feature, removes it, and repeats. This continues until
/// only the strongest features remain. It's more thorough than one-shot methods
/// because feature importance changes as features are removed.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class RecursiveFeatureElimination<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _step;
    private readonly Func<Matrix<T>, Vector<T>, double[]>? _getImportances;
    private readonly int? _randomState;

    private double[]? _ranking;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int Step => _step;
    public double[]? Ranking => _ranking;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public RecursiveFeatureElimination(
        int nFeaturesToSelect = 10,
        int step = 1,
        Func<Matrix<T>, Vector<T>, double[]>? getImportances = null,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (step < 1)
            throw new ArgumentException("Step must be at least 1.", nameof(step));

        _nFeaturesToSelect = nFeaturesToSelect;
        _step = step;
        _getImportances = getImportances;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "RecursiveFeatureElimination requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        int n = data.Rows;
        int p = data.Columns;

        var getImportances = _getImportances ?? DefaultGetImportances;

        // Track remaining features
        var remaining = Enumerable.Range(0, p).ToList();
        var ranking = new double[p];

        int currentRank = p;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        while (remaining.Count > numToSelect)
        {
            BuildCancellation.ThrowIfRequested();
            // Get subset of data with remaining features
            var subsetData = ExtractColumns(data, remaining);

            // Get importances for remaining features
            var importances = getImportances(subsetData, target);

            // Find features to eliminate (lowest importance)
            int numToEliminate = Math.Min(_step, remaining.Count - numToSelect);

            var ranked = importances
                .Select((imp, idx) => (Importance: imp, LocalIdx: idx))
                .OrderBy(x => x.Importance)
                .Take(numToEliminate)
                .Select(x => x.LocalIdx)
                .OrderByDescending(x => x) // Remove from end first
                .ToList();

            foreach (int localIdx in ranked)
            {
                int globalIdx = remaining[localIdx];
                ranking[globalIdx] = currentRank--;
                remaining.RemoveAt(localIdx);
            }
        }

        // Assign top ranks to remaining features
        foreach (int idx in remaining)
            ranking[idx] = currentRank--;

        BuildCancellation.ThrowIfRequested();
        _ranking = ranking;
        _nInputFeatures = p;
        _selectedIndices = remaining.OrderBy(x => x).ToArray();

        IsFitted = true;
    }

    private double[] DefaultGetImportances(Matrix<T> data, Vector<T> target)
    {
        return FeatureSelectionEngineOps.ComputePearsonCorrelations(
            Engine, NumOps, data, target, useAbsoluteValue: true);
    }

    private Matrix<T> ExtractColumns(Matrix<T> data, List<int> indices)
    {
        return FeatureSelectionEngineOps.SelectColumns(Engine, data, indices);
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
            throw new InvalidOperationException("RecursiveFeatureElimination has not been fitted.");

        return FeatureSelectionEngineOps.SelectColumns(Engine, data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("RecursiveFeatureElimination does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("RecursiveFeatureElimination has not been fitted.");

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
