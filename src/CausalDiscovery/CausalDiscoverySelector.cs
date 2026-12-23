using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Feature selector that uses any causal discovery algorithm to select features based on causal relationships.
/// </summary>
/// <remarks>
/// <para>
/// This wrapper allows any <see cref="ICausalDiscoveryAlgorithm{T}"/> to be used as a feature selector
/// within the preprocessing pipeline. It discovers the causal graph, then selects the top features
/// that have the strongest causal connections to the target variable.
/// </para>
/// <para>
/// <b>For Beginners:</b> Instead of selecting features by correlation or mutual information, this
/// selector uses causal discovery to find features that actually CAUSE the target variable (or are
/// caused by it). This often leads to better, more robust models because causal features remain
/// predictive even when the data distribution changes.
/// </para>
/// <para>
/// <b>Usage:</b>
/// <code>
/// var selector = new CausalDiscoverySelector&lt;double&gt;(
///     CausalDiscoveryAlgorithmType.NOTEARSLinear, maxFeatures: 10);
/// selector.Fit(data, target);
/// var selectedData = selector.Transform(data);
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Review of Causal Discovery Methods Based on Graphical Models", "https://doi.org/10.3389/fgene.2019.00524")]
public class CausalDiscoverySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    // The settings are kept rather than the algorithm made from them, so that they can be saved.
    private readonly CausalDiscoveryAlgorithmType _algorithmType;
    private readonly CausalDiscoveryOptions? _options;
    private readonly ICausalDiscoveryAlgorithm<T>? _customAlgorithm;
    private readonly int _maxFeatures;
    private readonly double _edgeThreshold;

    private int[]? _selectedIndices;
    private double[]? _connectionStrengths;
    private CausalGraph<T>? _causalGraph;
    private int _nInputFeatures;


    /// <summary>
    /// Gets the discovered causal graph from the most recent Fit() call.
    /// </summary>
    public CausalGraph<T>? CausalGraph => _causalGraph;

    /// <summary>
    /// Gets the selected feature indices.
    /// </summary>
    public int[]? SelectedIndices => _selectedIndices;

    /// <summary>
    /// Gets the connection strengths of each feature to the target.
    /// </summary>
    public double[]? ConnectionStrengths => _connectionStrengths;

    /// <inheritdoc/>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new CausalDiscoverySelector using the specified algorithm type.
    /// </summary>
    /// <param name="algorithmType">The causal discovery algorithm to use.</param>
    /// <param name="maxFeatures">Maximum number of features to select. Default: 20.</param>
    /// <param name="edgeThreshold">Minimum edge weight to consider a causal connection. Default: 0.1.</param>
    /// <param name="options">Optional algorithm configuration.</param>
    /// <param name="columnIndices">Optional column indices to restrict analysis to.</param>
    public CausalDiscoverySelector(
        CausalDiscoveryAlgorithmType algorithmType = CausalDiscoveryAlgorithmType.NOTEARSLinear,
        int maxFeatures = 20,
        double edgeThreshold = 0.1,
        CausalDiscoveryOptions? options = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _ = CausalDiscoveryAlgorithmFactory<T>.Create(algorithmType, options); // refuses bad settings here, not in Fit
        _algorithmType = algorithmType;
        _options = options is null ? null : new CausalDiscoveryOptions(options);
        _maxFeatures = maxFeatures;
        _edgeThreshold = edgeThreshold;
    }

    /// <summary>
    /// Creates a new CausalDiscoverySelector using a pre-created algorithm instance.
    /// </summary>
    /// <param name="algorithm">The causal discovery algorithm to use.</param>
    /// <param name="maxFeatures">Maximum number of features to select.</param>
    /// <param name="edgeThreshold">Minimum edge weight to consider a causal connection.</param>
    /// <param name="columnIndices">Optional column indices to restrict analysis to.</param>
    public CausalDiscoverySelector(
        ICausalDiscoveryAlgorithm<T> algorithm,
        int maxFeatures = 20,
        double edgeThreshold = 0.1,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        Guard.NotNull(algorithm);
        Guard.Positive(maxFeatures);
        Guard.NonNegative(edgeThreshold);
        _customAlgorithm = algorithm;
        _maxFeatures = maxFeatures;
        _edgeThreshold = edgeThreshold;
    }

    /// <inheritdoc/>
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CausalDiscoverySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <summary>
    /// Fits the selector by discovering the causal graph and selecting features connected to the target.
    /// </summary>
    /// <param name="data">Data matrix [n_samples, n_features].</param>
    /// <param name="target">Target variable vector.</param>
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;

        // Honor ColumnIndices: only analyze the specified columns
        var activeIndices = GetColumnsToProcess(data.Columns);
        int p = activeIndices.Length;

        // Create augmented matrix with selected columns + target as last column
        var engine = AiDotNetEngine.Current;
        var selectedColumns = engine.TensorIndexSelect(Tensor<T>.FromMatrix(data),
            new Tensor<int>((int[])activeIndices.Clone(), new[] { p }), 1);
        var augmented = engine.TensorConcatenate(
            new[] { selectedColumns, Tensor<T>.FromVector(target).Reshape(new[] { n, 1 }) }, 1).ToMatrix();

        // Generate feature names
        var featureNames = new string[p + 1];
        for (int j = 0; j < p; j++)
            featureNames[j] = $"Feature{j}";
        featureNames[p] = "Target";

        // Discover causal structure
        _causalGraph = (_customAlgorithm ?? CausalDiscoveryAlgorithmFactory<T>.Create(_algorithmType, _options))
            .DiscoverStructure(augmented, featureNames);

        // Compute connection strengths to target (index p)
        // Consider both directions: feature→target and target→feature
        int targetIdx = p;
        var adjacency = Tensor<T>.FromMatrix(_causalGraph.AdjacencyMatrix);
        var toTarget = engine.TensorSlice(engine.TensorSliceAxis(adjacency, 1, targetIdx), new[] { 0 }, new[] { p });
        var fromTarget = engine.TensorSlice(engine.TensorSliceAxis(adjacency, 0, targetIdx), new[] { 0 }, new[] { p });
        _connectionStrengths = engine.TensorMax(engine.TensorAbs(toTarget), engine.TensorAbs(fromTarget))
            .Cast<double>().ToArray();

        // Select top features above threshold
        int numToSelect = Math.Min(_maxFeatures, p);
        var localSelected = Enumerable.Range(0, p)
            .Where(j => _connectionStrengths[j] >= _edgeThreshold)
            .OrderByDescending(j => _connectionStrengths[j])
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        // If no features pass the threshold, take the top N by strength
        if (localSelected.Length == 0)
        {
            localSelected = Enumerable.Range(0, p)
                .OrderByDescending(j => _connectionStrengths[j])
                .Take(numToSelect)
                .OrderBy(x => x)
                .ToArray();
        }

        // Map local indices back to original column indices
        _selectedIndices = localSelected.Select(j => activeIndices[j]).ToArray();

        IsFitted = true;
    }

    /// <summary>
    /// Fits the selector and transforms the data in one step.
    /// </summary>
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc/>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CausalDiscoverySelector has not been fitted.");

        int numCols = _selectedIndices.Length;
        return AiDotNetEngine.Current.TensorIndexSelect(Tensor<T>.FromMatrix(data),
            new Tensor<int>((int[])_selectedIndices.Clone(), new[] { numCols }), 1).ToMatrix();
    }

    /// <summary>
    /// Gets a boolean mask indicating which input features are selected.
    /// </summary>
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CausalDiscoverySelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc/>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CausalDiscoverySelector has not been fitted.");

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices.Select(i => inputFeatureNames[i]).ToArray();
    }
}
