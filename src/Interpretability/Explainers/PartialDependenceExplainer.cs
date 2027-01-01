using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;
using AiDotNet.Interpretability.Helpers;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Model-agnostic Partial Dependence Plot (PDP) explainer with Individual Conditional Expectation (ICE) curves.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Partial Dependence Plots (PDPs) show how a feature affects predictions
/// on average, while holding all other features constant.
///
/// Imagine you want to know "How does Age affect loan approval probability?"
/// - PDP: Shows the average effect of Age across all applicants
/// - ICE: Shows individual curves for each applicant (revealing if the effect varies)
///
/// Key insights:
/// - Upward slope = feature increases predictions
/// - Downward slope = feature decreases predictions
/// - Flat line = feature has little effect
/// - If ICE curves are parallel = consistent effect for everyone
/// - If ICE curves cross = the effect depends on other features (interaction)
///
/// PDPs are great for understanding global feature effects, but can be misleading
/// when features are correlated. Use ALE (Accumulated Local Effects) for correlated features.
/// </para>
/// </remarks>
public class PartialDependenceExplainer<T> : IGlobalExplainer<T, PartialDependenceResult<T>>
{
    private readonly Func<Matrix<T>, Vector<T>> _predictFunction;
    private readonly Matrix<T> _backgroundData;
    private readonly int _gridResolution;
    private readonly bool _computeIce;
    private readonly string[]? _featureNames;

    /// <inheritdoc/>
    public string MethodName => "PartialDependence";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => false;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => true;

    /// <summary>
    /// Initializes a new Partial Dependence explainer.
    /// </summary>
    /// <param name="predictFunction">A function that takes input data and returns predictions.</param>
    /// <param name="backgroundData">Representative data used for computing marginal effects.</param>
    /// <param name="gridResolution">Number of points in the feature grid (default: 20).</param>
    /// <param name="computeIce">Whether to compute Individual Conditional Expectation curves (default: true).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - <b>backgroundData</b>: A sample of your data used to estimate average effects
    /// - <b>gridResolution</b>: How many points to evaluate (more = smoother curves but slower)
    /// - <b>computeIce</b>: Set to true to see individual variation, false for faster computation
    /// </para>
    /// </remarks>
    public PartialDependenceExplainer(
        Func<Matrix<T>, Vector<T>> predictFunction,
        Matrix<T> backgroundData,
        int gridResolution = 20,
        bool computeIce = true,
        string[]? featureNames = null)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;
        Guard.NotNull(backgroundData);
        _backgroundData = backgroundData;

        if (backgroundData.Rows == 0)
            throw new ArgumentException("Background data must have at least one row.", nameof(backgroundData));
        if (gridResolution < 2)
            throw new ArgumentException("Grid resolution must be at least 2.", nameof(gridResolution));
        if (featureNames != null && featureNames.Length != backgroundData.Columns)
            throw new ArgumentException($"featureNames length ({featureNames.Length}) must match backgroundData.Columns ({backgroundData.Columns}).", nameof(featureNames));

        _gridResolution = gridResolution;
        _computeIce = computeIce;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Computes partial dependence for a single feature.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to analyze.</param>
    /// <returns>Partial dependence result for the feature.</returns>
    public PartialDependenceResult<T> ComputeForFeature(int featureIndex)
    {
        return ComputeForFeatures(new[] { featureIndex });
    }

    /// <summary>
    /// Computes partial dependence for multiple features.
    /// </summary>
    /// <param name="featureIndices">The indices of features to analyze.</param>
    /// <returns>Partial dependence result for all specified features.</returns>
    public PartialDependenceResult<T> ComputeForFeatures(int[] featureIndices)
    {
        if (featureIndices == null || featureIndices.Length == 0)
            throw new ArgumentException("At least one feature index is required.", nameof(featureIndices));

        int numFeatures = _backgroundData.Columns;
        foreach (var idx in featureIndices)
        {
            if (idx < 0 || idx >= numFeatures)
                throw new ArgumentOutOfRangeException(nameof(featureIndices), $"Feature index {idx} is out of range [0, {numFeatures}).");
        }

        var result = new PartialDependenceResult<T>
        {
            FeatureIndices = featureIndices,
            FeatureNames = featureIndices.Select(i => _featureNames?[i] ?? $"Feature {i}").ToArray(),
            GridValues = new Dictionary<int, T[]>(),
            PartialDependence = new Dictionary<int, T[]>(),
            IceCurves = _computeIce ? new Dictionary<int, Matrix<T>>() : null
        };

        foreach (var featureIndex in featureIndices)
        {
            ComputeSingleFeaturePD(featureIndex, result);
        }

        return result;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Note: This method computes PDP using the background data provided in the constructor, not the passed data parameter.
    /// The data parameter is used only to determine the number of features to analyze.
    /// To compute PDP on different data, create a new explainer instance with that data.
    /// </remarks>
    public PartialDependenceResult<T> ExplainGlobal(Matrix<T> data)
    {
        if (data == null)
            throw new ArgumentNullException(nameof(data));

        if (data.Columns != _backgroundData.Columns)
            throw new ArgumentException(
                $"Data has {data.Columns} features but explainer was initialized with {_backgroundData.Columns} features. " +
                "PDP computation uses the background data provided in the constructor.",
                nameof(data));

        // Compute PDP for all features using the constructor-provided background data
        var allFeatureIndices = Enumerable.Range(0, _backgroundData.Columns).ToArray();
        return ComputeForFeatures(allFeatureIndices);
    }

    /// <summary>
    /// Computes partial dependence for a single feature.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Updates a single column in-place on a reusable Matrix<T> and writes ICE curves directly without per-grid-point matrix clones or transposes.")]
    private void ComputeSingleFeaturePD(int featureIndex, PartialDependenceResult<T> result)
    {
        int n = _backgroundData.Rows;
        var engine = AiDotNetEngine.Current;

        // Create grid over the range of the feature
        var gridValues = FeatureGrid(featureIndex);
        var gridArray = gridValues.ToArray();
        result.GridValues[featureIndex] = gridArray;

        // Reuse a single cloned matrix across all grid points
        var modifiedData = _backgroundData.Clone();
        var pdValues = new T[_gridResolution];
        Matrix<T>? iceValues = _computeIce ? new Matrix<T>(n, _gridResolution) : null;

        for (int g = 0; g < _gridResolution; g++)
        {
            T gridValue = gridArray[g];
            for (int row = 0; row < n; row++)
            {
                modifiedData[row, featureIndex] = gridValue;
            }

            // Get predictions with the feature set to the grid value
            var predictions = _predictFunction(modifiedData);

            // Validate prediction vector length matches number of samples
            if (predictions.Length != n)
                throw new InvalidOperationException($"Prediction function returned {predictions.Length} values but expected {n} (one per sample).");

            pdValues[g] = engine.Mean(predictions);
            if (iceValues != null)
            {
                for (int row = 0; row < n; row++)
                {
                    iceValues[row, g] = predictions[row];
                }
            }
        }

        result.PartialDependence[featureIndex] = pdValues;

        if (_computeIce)
        {
            (result.IceCurves ?? throw new InvalidOperationException("IceCurves has not been initialized."))[featureIndex] = iceValues!;
        }
    }

    /// <summary>
    /// <see cref="_gridResolution"/> evenly spaced values from the minimum to the maximum of a feature.
    /// </summary>
    private Vector<T> FeatureGrid(int featureIndex)
    {
        var engine = AiDotNetEngine.Current;
        var column = _backgroundData.GetColumn(featureIndex).AsTensor();
        return engine.TensorLinspace(engine.TensorMinValue(column), engine.TensorMaxValue(column), _gridResolution).ToVector();
    }

    /// <summary>
    /// A copy of the background data with one feature column set to a constant.
    /// </summary>
    private Matrix<T> WithPinnedColumns(int column, T value)
    {
        var modifiedData = _backgroundData.Clone();
        AiDotNetEngine.Current.SetColumn(modifiedData, column, AiDotNetEngine.Current.Fill(_backgroundData.Rows, value));
        return modifiedData;
    }

    /// <summary>
    /// A copy of the background data with two feature columns set to constants.
    /// </summary>
    private Matrix<T> WithPinnedColumns(int column1, T value1, int column2, T value2)
    {
        var modifiedData = WithPinnedColumns(column1, value1);
        AiDotNetEngine.Current.SetColumn(modifiedData, column2, AiDotNetEngine.Current.Fill(_backgroundData.Rows, value2));
        return modifiedData;
    }

    /// <summary>
    /// Computes 2D partial dependence for feature interactions.
    /// </summary>
    /// <param name="feature1Index">Index of the first feature.</param>
    /// <param name="feature2Index">Index of the second feature.</param>
    /// <returns>2D partial dependence result.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> 2D PDP shows how two features interact.
    /// The result is a heatmap where each cell shows the average prediction
    /// when both features are set to specific values.
    ///
    /// If the heatmap shows simple gradients, features act independently.
    /// If you see complex patterns, the features interact (their combined effect
    /// is different from their individual effects).
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Updates two columns in-place on a reusable Matrix<T> across the 2D grid without gridResolution^2 matrix clones.")]
    public PartialDependence2DResult<T> ComputeInteraction(int feature1Index, int feature2Index)
    {
        int n = _backgroundData.Rows;
        int numFeatures = _backgroundData.Columns;

        if (feature1Index < 0 || feature1Index >= numFeatures)
            throw new ArgumentOutOfRangeException(nameof(feature1Index));
        if (feature2Index < 0 || feature2Index >= numFeatures)
            throw new ArgumentOutOfRangeException(nameof(feature2Index));

        // Compute grids for both features
        var grid1 = FeatureGrid(feature1Index).ToArray();
        var grid2 = FeatureGrid(feature2Index).ToArray();

        // Compute 2D PDP reusing a single cloned matrix
        var engine = AiDotNetEngine.Current;
        var modifiedData = _backgroundData.Clone();
        var pd2D = new Matrix<T>(_gridResolution, _gridResolution);

        for (int i = 0; i < _gridResolution; i++)
        {
            T value1 = grid1[i];
            for (int row = 0; row < n; row++)
            {
                modifiedData[row, feature1Index] = value1;
            }

            for (int j = 0; j < _gridResolution; j++)
            {
                T value2 = grid2[j];
                for (int row = 0; row < n; row++)
                {
                    modifiedData[row, feature2Index] = value2;
                }

                var predictions = _predictFunction(modifiedData);
                var slice = predictions.Length == n ? predictions : predictions.GetSubVector(0, n);
                pd2D[i, j] = engine.Mean(slice);
            }
        }

        return new PartialDependence2DResult<T>
        {
            Feature1Index = feature1Index,
            Feature2Index = feature2Index,
            Feature1Name = _featureNames?[feature1Index] ?? $"Feature {feature1Index}",
            Feature2Name = _featureNames?[feature2Index] ?? $"Feature {feature2Index}",
            Grid1Values = grid1,
            Grid2Values = grid2,
            PartialDependence2D = pd2D
        };
    }
}

/// <summary>
/// Represents the result of a partial dependence analysis.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class PartialDependenceResult<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets or sets the feature indices analyzed.
    /// </summary>
    public int[] FeatureIndices { get; set; } = Array.Empty<int>();

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[] FeatureNames { get; set; } = Array.Empty<string>();

    /// <summary>
    /// Gets or sets the grid values for each feature (feature index -> grid values).
    /// </summary>
    public Dictionary<int, T[]> GridValues { get; set; } = new();

    /// <summary>
    /// Gets or sets the partial dependence values for each feature (feature index -> PD values).
    /// </summary>
    public Dictionary<int, T[]> PartialDependence { get; set; } = new();

    /// <summary>
    /// Gets or sets the ICE curves for each feature (feature index -> [sample, grid point]).
    /// </summary>
    public Dictionary<int, Matrix<T>>? IceCurves { get; set; }

    /// <summary>
    /// Gets the grid resolution.
    /// </summary>
    public int GridResolution => GridValues.Count > 0 ? GridValues.Values.First().Length : 0;

    /// <summary>
    /// Returns a human-readable summary.
    /// </summary>
    public override string ToString()
    {
        var lines = new List<string> { "Partial Dependence Analysis:" };

        foreach (var featureIndex in FeatureIndices)
        {
            var pdValues = new Vector<T>(PartialDependence[featureIndex]).AsTensor();
            var engine = AiDotNetEngine.Current;
            T minPd = engine.TensorMinValue(pdValues);
            T maxPd = engine.TensorMaxValue(pdValues);
            T range = NumOps.Subtract(maxPd, minPd);

            string featureName = FeatureNames[Array.IndexOf(FeatureIndices, featureIndex)];
            lines.Add($"  {featureName}: PD range = {range:F4} (min={minPd:F4}, max={maxPd:F4})");
        }

        return string.Join(Environment.NewLine, lines);
    }
}

/// <summary>
/// Represents the result of a 2D partial dependence analysis (feature interaction).
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class PartialDependence2DResult<T>
{
    /// <summary>
    /// Gets or sets the first feature index.
    /// </summary>
    public int Feature1Index { get; set; }

    /// <summary>
    /// Gets or sets the second feature index.
    /// </summary>
    public int Feature2Index { get; set; }

    /// <summary>
    /// Gets or sets the first feature name.
    /// </summary>
    public string Feature1Name { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the second feature name.
    /// </summary>
    public string Feature2Name { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the grid values for the first feature.
    /// </summary>
    public T[] Grid1Values { get; set; } = Array.Empty<T>();

    /// <summary>
    /// Gets or sets the grid values for the second feature.
    /// </summary>
    public T[] Grid2Values { get; set; } = Array.Empty<T>();

    /// <summary>
    /// Gets or sets the 2D partial dependence values [grid1, grid2].
    /// </summary>
    public Matrix<T> PartialDependence2D { get; set; } = new Matrix<T>(0, 0);
}
