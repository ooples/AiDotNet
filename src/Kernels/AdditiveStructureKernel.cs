using AiDotNet.Validation;

namespace AiDotNet.Kernels;

/// <summary>
/// Additive Structure Kernel that decomposes the function into additive components.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Additive Structure Kernel assumes that the target function
/// can be decomposed into a sum of lower-dimensional components:
///
/// f(x) = f₁(x₁) + f₂(x₂) + ... + fₘ(x_groupₘ)
///
/// Where each fᵢ depends only on a subset of input features (a "group").
///
/// This is useful because:
/// 1. **Interpretability**: You can understand how each feature (or group) contributes
/// 2. **Efficiency**: Additive structure can reduce computational complexity
/// 3. **Generalization**: Simpler models often generalize better
///
/// Example: Predicting house prices might be additive:
/// price = location_effect(lat, lon) + size_effect(sqft) + age_effect(year_built)
///
/// The kernel for additive structure is:
/// k(x, x') = Σᵢ kᵢ(x_groupᵢ, x'_groupᵢ)
///
/// Each component can have its own kernel (e.g., RBF for smooth components,
/// periodic for cyclical features).
/// </para>
/// <para>
/// Applications:
/// - Feature importance analysis
/// - Structured time series (trend + seasonality)
/// - Scientific modeling with known additive structure
/// - High-dimensional problems where full interactions are intractable
/// </para>
/// </remarks>
public class AdditiveStructureKernel<T> : ITrainableKernel<T>, IColumnKernel<T>
{
    private readonly KernelParts<T> _parts;

    /// <summary>
    /// The component kernels.
    /// </summary>
    private readonly IKernelFunction<T>[] _componentKernels;

    /// <summary>
    /// The feature indices for each component.
    /// </summary>
    private readonly int[][] _featureGroups;

    /// <summary>
    /// The weights for each component.
    /// </summary>
    private readonly Vector<T> _weights;

    /// <summary>
    /// Number of components.
    /// </summary>
    private readonly int _numComponents;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes an Additive Structure Kernel with specified components.
    /// </summary>
    /// <param name="componentKernels">Kernel for each component.</param>
    /// <param name="featureGroups">Feature indices for each component.</param>
    /// <param name="weights">Weight for each component. If null, all weights are 1.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates an additive kernel with explicit groupings.
    ///
    /// Example:
    /// // Assume features are [x0, x1, x2, x3]
    /// // We want: f(x) = f1(x0, x1) + f2(x2) + f3(x3)
    /// var rbf = new GaussianKernel&lt;double&gt;(1.0);
    /// var kernels = new[] { rbf, rbf, rbf };
    /// var groups = new[] {
    ///     new[] { 0, 1 },  // First component uses features 0 and 1
    ///     new[] { 2 },     // Second component uses feature 2
    ///     new[] { 3 }      // Third component uses feature 3
    /// };
    /// var additive = new AdditiveStructureKernel&lt;double&gt;(kernels, groups);
    /// </para>
    /// </remarks>
    public AdditiveStructureKernel(IKernelFunction<T>[] componentKernels, int[][] featureGroups)
        : this(componentKernels, featureGroups, null)
    {
    }

    /// <summary>
    /// Initializes an additive kernel from component kernels, their feature groups and component weights.
    /// </summary>
    /// <param name="componentKernels">One kernel per feature group.</param>
    /// <param name="featureGroups">The feature indices each component kernel sees.</param>
    /// <param name="weights">Per-component weights; <c>null</c> weights every component equally.</param>
    public AdditiveStructureKernel(
        IKernelFunction<T>[] componentKernels,
        int[][] featureGroups,
        Vector<T>? weights)
    {
        if (componentKernels is null) throw new ArgumentNullException(nameof(componentKernels));
        if (featureGroups is null) throw new ArgumentNullException(nameof(featureGroups));
        if (componentKernels.Length == 0)
            throw new ArgumentException("Must have at least one component.", nameof(componentKernels));
        if (componentKernels.Length != featureGroups.Length)
            throw new ArgumentException("Number of kernels must match number of feature groups.");

        _numComponents = componentKernels.Length;
        _componentKernels = new IKernelFunction<T>[_numComponents];
        _featureGroups = new int[_numComponents][];

        for (int i = 0; i < _numComponents; i++)
        {
            Guard.NotNull(componentKernels[i], $"componentKernels[{i}]");
            Guard.NotNull(featureGroups[i], $"featureGroups[{i}]");
            _componentKernels[i] = componentKernels[i];
            _featureGroups[i] = featureGroups[i];
            if (_featureGroups[i].Length == 0)
                throw new ArgumentException($"Feature group {i} cannot be empty.");
        }

        _numOps = MathHelper.GetNumericOperations<T>();
        _parts = new KernelParts<T>(_componentKernels);
        _weights = CreateValidatedWeights(weights, _numComponents, "Weights length must match number of components.", _numOps);
    }

    /// <summary>
    /// Initializes an Additive Structure Kernel with one kernel per feature (fully additive).
    /// </summary>
    /// <param name="numFeatures">Total number of input features.</param>
    /// <param name="baseKernel">Base kernel to use for all features.</param>
    /// <param name="weights">Weight for each feature. If null, all weights are 1.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a fully additive model where each feature has
    /// its own independent effect:
    ///
    /// f(x) = f₁(x₁) + f₂(x₂) + ... + f_d(x_d)
    ///
    /// This is the simplest additive structure - no interactions between features.
    /// </para>
    /// </remarks>
    public AdditiveStructureKernel(int numFeatures, IKernelFunction<T> baseKernel)
        : this(numFeatures, baseKernel, null)
    {
    }

    /// <summary>
    /// Creates a fully additive kernel with one component per feature and the given component weights.
    /// </summary>
    /// <param name="numFeatures">The number of input features.</param>
    /// <param name="baseKernel">The kernel applied to each feature.</param>
    /// <param name="weights">The weight of each component, or null for equal weights.</param>
    public AdditiveStructureKernel(int numFeatures, IKernelFunction<T> baseKernel, Vector<T>? weights)
    {
        if (numFeatures < 1)
            throw new ArgumentException("Must have at least one feature.", nameof(numFeatures));
        if (baseKernel is null) throw new ArgumentNullException(nameof(baseKernel));

        _numComponents = numFeatures;
        _componentKernels = new IKernelFunction<T>[_numComponents];
        _featureGroups = new int[_numComponents][];

        for (int i = 0; i < _numComponents; i++)
        {
            _componentKernels[i] = baseKernel;
            _featureGroups[i] = new[] { i };
        }

        _numOps = MathHelper.GetNumericOperations<T>();
        _parts = new KernelParts<T>(_componentKernels);
        _weights = CreateValidatedWeights(weights, _numComponents, "Weights length must match number of features.", _numOps);
    }

    /// <summary>
    /// Copies the component weights (all ones when none are given) after checking that they are
    /// non-negative and finite, which keeps the weighted sum positive semi-definite.
    /// </summary>
    private static Vector<T> CreateValidatedWeights(Vector<T>? weights, int numComponents, string lengthMessage, INumericOperations<T> numOps)
    {
        if (weights is null)
            return Vector<T>.CreateDefault(numComponents, numOps.One);

        if (weights.Length != numComponents)
            throw new ArgumentException(lengthMessage);

        var engine = AiDotNetEngine.Current;
        var weightTensor = weights.AsTensor();
        if (numOps.LessThan(engine.TensorMinValue(weightTensor), numOps.Zero))
            throw new ArgumentException("Weights must be non-negative to preserve kernel PSD property.", nameof(weights));

        var ones = Tensor<T>.CreateDefault(new[] { numComponents }, numOps.One);
        var zeros = Tensor<T>.CreateDefault(new[] { numComponents }, numOps.Zero);
        T nonFiniteCount = engine.TensorSum(engine.TensorWhere(engine.TensorIsFinite(weightTensor), zeros, ones));
        if (numOps.GreaterThan(nonFiniteCount, numOps.Zero))
            throw new ArgumentException("Weights must be finite real numbers.", nameof(weights));

        return weights.Clone();
    }

    /// <summary>
    /// Gets the number of additive components.
    /// </summary>
    public int NumComponents => _numComponents;

    /// <summary>
    /// Gets the feature group for a component.
    /// </summary>
    /// <param name="componentIndex">Index of the component.</param>
    /// <returns>Array of feature indices for that component.</returns>
    public int[] GetFeatureGroup(int componentIndex)
    {
        if (componentIndex < 0 || componentIndex >= _numComponents)
            throw new ArgumentOutOfRangeException(nameof(componentIndex));
        return (int[])_featureGroups[componentIndex].Clone();
    }

    /// <summary>
    /// Gets the weight for a component.
    /// </summary>
    /// <param name="componentIndex">Index of the component.</param>
    /// <returns>The weight for that component.</returns>
    public T GetWeight(int componentIndex)
    {
        if (componentIndex < 0 || componentIndex >= _numComponents)
            throw new ArgumentOutOfRangeException(nameof(componentIndex));
        return _weights[componentIndex];
    }

    /// <inheritdoc/>
    IKernelFunction<T> IColumnKernel<T>.SelectColumns(int[] active, int inputFeatures)
    {
        var groups = _featureGroups
            .Select(group => KernelColumnSelection.SelectGroup(this, group, active, inputFeatures)).ToArray();
        int[] left = Enumerable.Range(0, groups.Length).Where(i => groups[i].Columns.Length > 0).ToArray();
        if (left.Length == 0) throw KernelColumnSelection.NothingLeft(this);
        return new AdditiveStructureKernel<T>(
            Array.ConvertAll(left, i => _componentKernels[i].SelectColumns(groups[i].Members, _featureGroups[i].Length)),
            Array.ConvertAll(left, i => groups[i].Columns),
            _weights.GetElements(left));
    }

    /// <summary>
    /// Calculates the additive kernel value.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The sum of component kernel values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Computes the kernel by summing component contributions:
    /// k(x, x') = Σᵢ wᵢ × kᵢ(x_groupᵢ, x'_groupᵢ)
    ///
    /// Each component only "sees" its assigned features.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        // Component kernel values k_c(x1[group_c], x2[group_c]), then their weighted sum.
        var componentValues = new Vector<T>(Enumerable.Range(0, _numComponents)
            .Select(c => _componentKernels[c].Calculate(ExtractFeatures(x1, _featureGroups[c]), ExtractFeatures(x2, _featureGroups[c]))));

        return AiDotNetEngine.Current.DotProduct(_weights, componentValues);
    }

    /// <summary>
    /// Calculates the kernel value for a specific component only.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <param name="componentIndex">Index of the component.</param>
    /// <returns>The component's contribution to the kernel.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Computes just one component's contribution.
    /// Useful for understanding how much each component (feature group) contributes.
    /// </para>
    /// </remarks>
    public T CalculateComponent(Vector<T> x1, Vector<T> x2, int componentIndex)
    {
        if (componentIndex < 0 || componentIndex >= _numComponents)
            throw new ArgumentOutOfRangeException(nameof(componentIndex));

        var subX1 = ExtractFeatures(x1, _featureGroups[componentIndex]);
        var subX2 = ExtractFeatures(x2, _featureGroups[componentIndex]);

        return _numOps.Multiply(_weights[componentIndex],
            _componentKernels[componentIndex].Calculate(subX1, subX2));
    }

    /// <summary>
    /// Extracts specified features from a vector.
    /// </summary>
    private Vector<T> ExtractFeatures(Vector<T> x, int[] indices)
    {
        return x.GetElements(indices);
    }

    /// <summary>
    /// Computes the importance of each component based on its kernel value at the origin.
    /// </summary>
    /// <param name="x">A reference point to evaluate component importance.</param>
    /// <returns>Array of component importances (normalized to sum to 1).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This gives a rough estimate of how important each component is
    /// by looking at its variance contribution (the kernel evaluated at k(x, x)).
    ///
    /// Higher values indicate the component explains more variance.
    /// </para>
    /// </remarks>
    public Vector<T> GetComponentImportances(Vector<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var importances = new Vector<T>(Enumerable.Range(0, _numComponents).Select(c => CalculateComponent(x, x, c)));
        T total = engine.Sum(importances);

        if (_numOps.GreaterThan(total, _numOps.FromDouble(1e-10)))
        {
            importances = engine.Divide(importances, total);
        }

        return importances;
    }

    /// <summary>
    /// Creates a simple additive kernel with RBF components.
    /// </summary>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="lengthScale">Length scale for all components.</param>
    /// <returns>A fully additive RBF kernel.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates the simplest additive GP model with RBF kernels.
    /// Good starting point for additive modeling.
    /// </para>
    /// </remarks>
    public static AdditiveStructureKernel<T> WithRBF(int numFeatures, double lengthScale = 1.0)
    {
        var rbf = new GaussianKernel<T>(lengthScale);
        return new AdditiveStructureKernel<T>(numFeatures, rbf);
    }

    /// <inheritdoc/>
    public IReadOnlyList<KernelParameter> Parameters => _parts.Parameters().ToArray();

    /// <inheritdoc/>
    public ITrainableKernel<T> WithParameters(IReadOnlyList<double> values)
    {
        KernelArguments.RequireValues(values, _parts.Count);
        return new AdditiveStructureKernel<T>(_parts.With(values, 0), _featureGroups, _weights);
    }

    /// <inheritdoc/>
    public void AddGradients(Vector<T> x1, Vector<T> x2, T weight, double[] gradients)
    {
        KernelArguments.RequirePair(x1, x2, gradients, _parts.Count);
        for (int i = 0; i < _numComponents; i++)
        {
            _parts.AddGradients(i, ExtractFeatures(x1, _featureGroups[i]), ExtractFeatures(x2, _featureGroups[i]),
                _numOps.ToDouble(weight) * _numOps.ToDouble(_weights[i]), gradients, 0);
        }
    }
}
