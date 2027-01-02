using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// DeepLIFT (Deep Learning Important FeaTures) explainer for neural networks.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DeepLIFT is a method for explaining neural network predictions
/// by comparing activations to a reference/baseline.
///
/// How it differs from gradients:
/// - Gradients: "How would the output change if I slightly changed the input?"
/// - DeepLIFT: "How much does each input contribute compared to a baseline?"
///
/// Key concepts:
/// 1. <b>Reference/Baseline</b>: A neutral input (like zeros or average input)
/// 2. <b>Difference from reference</b>: Compares actual activations to reference activations
/// 3. <b>Multipliers</b>: How much each neuron's difference-from-reference contributes
///
/// DeepLIFT variants:
/// - <b>Rescale</b>: Distributes contribution proportionally
/// - <b>RevealCancel</b>: Handles positive and negative contributions separately
///
/// Advantages over gradients:
/// - More stable than gradients (no saturation issues)
/// - Handles non-linearities better (ReLU, etc.)
/// - Contributions sum to the difference between output and baseline output
///
/// Example: For a spam classifier:
/// - Reference: Average email or neutral text
/// - DeepLIFT shows which words made the email MORE or LESS likely to be spam
///   compared to the reference
/// </para>
/// </remarks>
public partial class DeepLIFTExplainer<T> : ILocalExplainer<T, DeepLIFTExplanation<T>>, IGlobalAttributionExplainer<T>, IGPUAcceleratedExplainer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Vector<T>, Vector<T>> _predictFunction;
    private readonly Func<Vector<T>, Vector<T>>? _getActivations;
    private readonly Func<Vector<T>, Vector<T>, Vector<T>>? _computeMultipliers;
    private readonly InputGradientHelper<T>? _gradientHelper;
    private readonly int _numFeatures;
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T>? _baseline;
    private readonly string[]? _featureNames;
    private readonly DeepLIFTRule _rule;
    private GPUExplainerHelper<T>? _gpuHelper;

    /// <inheritdoc/>
    public string MethodName => "DeepLIFT";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => true;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => false;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, DeepLIFT computations
    /// are parallelized for faster attribution computation.
    /// </para>
    /// </remarks>
    public bool IsGPUAccelerated => _gpuHelper?.IsGPUEnabled ?? false;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this method to enable GPU acceleration.
    /// </para>
    /// </remarks>
    public void SetGPUHelper(GPUExplainerHelper<T>? helper)
    {
        _gpuHelper = helper;
    }

    /// <summary>
    /// Initializes a new DeepLIFT explainer.
    /// </summary>
    /// <param name="predictFunction">Function that makes predictions.</param>
    /// <param name="getActivations">Optional function to get intermediate activations.</param>
    /// <param name="computeMultipliers">Optional function to compute DeepLIFT multipliers.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="baseline">Reference input (default: zeros).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="rule">DeepLIFT rule to use (default: Rescale).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - <b>baseline</b>: What counts as "neutral"? Zeros work for images, but for
    ///   other data you might use the average of your training data.
    /// - <b>rule</b>: Rescale is simpler and works well in most cases.
    ///   RevealCancel is better when you need to separate positive/negative contributions.
    /// </para>
    /// </remarks>
    public DeepLIFTExplainer(
        Func<Vector<T>, Vector<T>> predictFunction,
        Func<Vector<T>, Vector<T>>? getActivations = null,
        Func<Vector<T>, Vector<T>, Vector<T>>? computeMultipliers = null,
        int numFeatures = 0,
        Vector<T>? baseline = null,
        string[]? featureNames = null,
        DeepLIFTRule rule = DeepLIFTRule.Rescale)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;
        _getActivations = getActivations;
        _computeMultipliers = computeMultipliers;

        if (numFeatures < 0)
            throw new ArgumentException("Number of features cannot be negative.", nameof(numFeatures));

        _numFeatures = numFeatures;
        _baseline = baseline;
        _featureNames = featureNames;
        _rule = rule;
    }

    /// <summary>
    /// Initializes a new DeepLIFT explainer from a neural network model.
    /// </summary>
    /// <param name="neuralNetwork">The neural network model with backpropagation support.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="baseline">Reference input (default: zeros).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="rule">DeepLIFT rule to use (default: Rescale).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the preferred constructor when you have a neural network model.
    /// It automatically uses the network's built-in backpropagation to compute gradients,
    /// which enables more accurate DeepLIFT attributions than numerical approximations.
    ///
    /// DeepLIFT with backpropagation:
    /// - Uses the network's gradient flow to trace how input differences propagate
    /// - More faithful to the actual computation happening in the network
    /// - Produces attributions that sum to the prediction difference (completeness)
    ///
    /// Note: True DeepLIFT requires access to intermediate layer activations and uses
    /// specialized reference-difference propagation rules. This constructor provides an
    /// approximation using gradient-based attribution with the rescale rule to ensure
    /// completeness. For full DeepLIFT functionality, provide custom computeMultipliers
    /// and getActivations functions in the other constructor.
    /// </para>
    /// </remarks>
    public DeepLIFTExplainer(
        INeuralNetwork<T> neuralNetwork,
        int numFeatures,
        Vector<T>? baseline = null,
        string[]? featureNames = null,
        DeepLIFTRule rule = DeepLIFTRule.Rescale)
    {
        if (neuralNetwork == null)
            throw new ArgumentNullException(nameof(neuralNetwork));
        if (numFeatures < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(numFeatures));

        // Create gradient helper for backpropagation-based gradients
        _gradientHelper = new InputGradientHelper<T>(neuralNetwork);

        // Create predict function wrapper
        _predictFunction = input =>
        {
            var output = neuralNetwork.Predict(ExplainerTensorOps<T>.RowTensor(input));
            return output.ToVector();
        };

        _numFeatures = numFeatures;
        _baseline = baseline;
        _featureNames = featureNames;
        _rule = rule;
    }

    /// <summary>
    /// Computes DeepLIFT attributions for an input.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <returns>DeepLIFT explanation with feature attributions.</returns>
    public DeepLIFTExplanation<T> Explain(Vector<T> instance)
    {
        return Explain(instance, outputIndex: 0);
    }

    /// <summary>
    /// Computes DeepLIFT attributions for a specific output.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="outputIndex">Index of the output to explain.</param>
    /// <returns>DeepLIFT explanation with feature attributions.</returns>
    public DeepLIFTExplanation<T> Explain(Vector<T> instance, int outputIndex)
    {
        int numFeatures = instance.Length;
        var baseline = _baseline ?? new Vector<T>(numFeatures);

        // Get predictions
        var inputPred = _predictFunction(instance);
        var baselinePred = _predictFunction(baseline);

        T inputVal = OutputOrZero(inputPred, outputIndex);
        T baselineVal = OutputOrZero(baselinePred, outputIndex);
        T deltaOutput = NumOps.Subtract(inputVal, baselineVal);

        Vector<T> attributions;

        if (_computeMultipliers != null)
        {
            // Use provided multiplier computation
            var multipliers = _computeMultipliers(instance, baseline);
            attributions = ComputeAttributionsFromMultipliers(instance, baseline, multipliers);
        }
        else
        {
            // Approximate DeepLIFT using gradient approximation with rescale rule
            attributions = ComputeApproximateAttributions(instance, baseline, outputIndex);
        }

        // Verify sum property (attributions should sum to delta output)
        T attrSum = AiDotNetEngine.Current.Sum(attributions);
        T completenessError = NumOps.Abs(NumOps.Subtract(attrSum, deltaOutput));

        return new DeepLIFTExplanation<T>
        {
            Attributions = attributions,
            Baseline = baseline,
            Input = instance,
            BaselinePrediction = baselineVal,
            InputPrediction = inputVal,
            DeltaOutput = deltaOutput,
            CompletenessError = completenessError,
            FeatureNames = _featureNames ?? Enumerable.Range(0, numFeatures).Select(i => $"Feature {i}").ToArray(),
            OutputIndex = outputIndex,
            Rule = _rule
        };
    }

    /// <inheritdoc/>
    /// <inheritdoc />
    public Vector<T> ComputeGlobalAttributions(Matrix<T> data)
        => AttributionAggregation.MeanAbsolute<T>(ExplainBatch(data));

    /// <inheritdoc />
    public DeepLIFTExplanation<T>[] ExplainBatch(Matrix<T> instances)
    {
        var explanations = new DeepLIFTExplanation<T>[instances.Rows];
        for (int i = 0; i < instances.Rows; i++)
        {
            explanations[i] = Explain(instances.GetRow(i));
        }
        return explanations;
    }

    /// <summary>
    /// Computes attributions from multipliers.
    /// </summary>
    private Vector<T> ComputeAttributionsFromMultipliers(Vector<T> input, Vector<T> baseline, Vector<T> multipliers)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Multiply(engine.Subtract(input, baseline), multipliers.GetSubVector(0, input.Length));
    }

    /// <summary>
    /// Computes approximate DeepLIFT attributions using path integration.
    /// This approximation follows the rescale rule.
    /// </summary>
    private Vector<T> ComputeApproximateAttributions(Vector<T> input, Vector<T> baseline, int outputIndex)
    {
        int n = input.Length;
        var engine = AiDotNetEngine.Current;
        var deltaInput = engine.Subtract(input, baseline);

        // Compute delta outputs for perturbed inputs
        // Using a path approximation similar to integrated gradients but with rescale rule
        if (_rule == DeepLIFTRule.Rescale)
        {
            // Rescale rule: contribution proportional to delta_input * (delta_output / sum(delta_inputs))
            var inputPred = _predictFunction(input);
            var baselinePred = _predictFunction(baseline);
            T outputDiff = NumOps.Subtract(OutputOrZero(inputPred, outputIndex), OutputOrZero(baselinePred, outputIndex));

            // Compute contributions using gradient scaling
            var gradients = ComputeNumericalGradient(input, outputIndex);
            var rawContrib = engine.Multiply(deltaInput, gradients.GetSubVector(0, n));
            T totalGradContrib = engine.Sum(rawContrib);

            // Rescale so the attributions sum to the output difference (DeepLIFT summation-to-delta). The signed sum
            // is the divisor: dividing by the sum of magnitudes breaks completeness and flips attributions whenever
            // the output moves against the net contribution.
            if (NumOps.GreaterThan(NumOps.Abs(totalGradContrib), ExplainerTensorOps<T>.Tolerance(1e-10)))
            {
                return engine.Divide(engine.Multiply(rawContrib, outputDiff), totalGradContrib);
            }

            return engine.Fill(n, NumOps.Divide(outputDiff, NumOps.FromDouble(n)));
        }

        // RevealCancel rule: average the gradients at the input and at the midpoint. The positive and
        // negative contributions are kept apart and recombined, which is delta_input * avgGrad itself.
        var gradientsAtInput = ComputeNumericalGradient(input, outputIndex);
        T two = NumOps.FromDouble(2);
        var midpoint = engine.Divide(engine.Add(input, baseline), two);
        var midGradients = ComputeNumericalGradient(midpoint, outputIndex);
        var avgGrad = engine.Divide(engine.Add(gradientsAtInput.GetSubVector(0, n), midGradients.GetSubVector(0, n)), two);
        return engine.Multiply(deltaInput, avgGrad);
    }

    /// <summary>
    /// The prediction's value at <paramref name="outputIndex"/>, or zero when the prediction is shorter.
    /// </summary>
    private static T OutputOrZero(Vector<T> prediction, int outputIndex)
    {
        return outputIndex < prediction.Length ? prediction[outputIndex] : NumOps.Zero;
    }

    /// <summary>
    /// Computes gradient using backpropagation (if available) or numerical approximation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method computes the gradient of the output with respect
    /// to the input. If a neural network was provided during construction, it uses efficient
    /// backpropagation. Otherwise, it falls back to numerical differentiation.
    ///
    /// Backpropagation is preferred because it:
    /// - Is exact (no approximation error)
    /// - Is faster (O(1) passes vs O(n) for numerical)
    /// - Works better with deep networks
    /// </para>
    /// </remarks>
    private Vector<T> ComputeNumericalGradient(Vector<T> input, int outputIndex)
    {
        // Use backpropagation if available
        if (_gradientHelper != null)
        {
            return _gradientHelper.ComputeGradient(input, outputIndex);
        }

        // Fall back to numerical gradient approximation
        return ExplainerTensorOps<T>.CentralDifferenceGradient(
            _predictFunction, input, outputIndex, 1e-4, input.Length, outOfRangeIsZero: true);
    }
}

/// <summary>
/// DeepLIFT attribution rules.
/// </summary>
public enum DeepLIFTRule
{
    /// <summary>
    /// Rescale rule: distributes contribution proportionally.
    /// </summary>
    Rescale,

    /// <summary>
    /// RevealCancel rule: separates positive and negative contributions.
    /// Better for understanding opposing effects.
    /// </summary>
    RevealCancel
}

/// <summary>
/// Represents the result of a DeepLIFT analysis.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class DeepLIFTExplanation<T> : AiDotNet.Interpretability.IFeatureAttribution<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets or sets the feature attributions.
    /// </summary>
    public Vector<T> Attributions { get; set; } = new Vector<T>(0);

    /// <inheritdoc />
    public Vector<T> GetFeatureAttributions() => Attributions;

    /// <summary>
    /// Gets or sets the baseline used.
    /// </summary>
    public Vector<T> Baseline { get; set; } = new Vector<T>(0);

    /// <summary>
    /// Gets or sets the input instance.
    /// </summary>
    public Vector<T> Input { get; set; } = new Vector<T>(0);

    /// <summary>
    /// Gets or sets the prediction at the baseline.
    /// </summary>
    public required T BaselinePrediction { get; set; }

    /// <summary>
    /// Gets or sets the prediction at the input.
    /// </summary>
    public required T InputPrediction { get; set; }

    /// <summary>
    /// Gets or sets the difference between input and baseline predictions.
    /// </summary>
    public required T DeltaOutput { get; set; }

    /// <summary>
    /// Gets or sets the completeness error (difference between sum of attributions and delta output).
    /// A small error indicates the attributions properly explain the prediction change.
    /// </summary>
    public required T CompletenessError { get; set; }

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[] FeatureNames { get; set; } = Array.Empty<string>();

    /// <summary>
    /// Gets or sets the output index that was explained.
    /// </summary>
    public int OutputIndex { get; set; }

    /// <summary>
    /// Gets or sets the DeepLIFT rule used.
    /// </summary>
    public DeepLIFTRule Rule { get; set; }

    /// <summary>
    /// Gets attributions sorted by absolute value (most important first).
    /// </summary>
    public List<(string name, T attribution)> GetSortedAttributions()
    {
        var values = Attributions.ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(
            AiDotNetEngine.Current.TensorAbs(Tensor<T>.FromVector(Attributions)));
        var result = new List<(string, T)>(order.Length);
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            result.Add((FeatureNames[idx], values[idx]));
        }
        return result;
    }

    /// <summary>
    /// Gets positive contributions (features that increased prediction).
    /// </summary>
    public List<(string name, T attribution)> GetPositiveContributions()
    {
        var values = Attributions.ToArray();
        var tensor = Tensor<T>.FromVector(Attributions);
        var doubles = AiDotNetEngine.Current.TensorCast<T, double>(tensor).ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(AiDotNetEngine.Current.TensorAbs(tensor));
        var result = new List<(string, T)>();
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (doubles[idx] > 0)
                result.Add((FeatureNames[idx], values[idx]));
        }
        return result;
    }

    /// <summary>
    /// Gets negative contributions (features that decreased prediction).
    /// </summary>
    public List<(string name, T attribution)> GetNegativeContributions()
    {
        var values = Attributions.ToArray();
        var tensor = Tensor<T>.FromVector(Attributions);
        var doubles = AiDotNetEngine.Current.TensorCast<T, double>(tensor).ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(AiDotNetEngine.Current.TensorAbs(tensor));
        var result = new List<(string, T)>();
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (doubles[idx] < 0)
                result.Add((FeatureNames[idx], values[idx]));
        }
        return result;
    }

    /// <summary>
    /// Returns a human-readable summary.
    /// </summary>
    public override string ToString()
    {
        var lines = new List<string>
        {
            $"DeepLIFT Explanation (Rule: {Rule}):",
            $"  Baseline prediction: {BaselinePrediction:F4}",
            $"  Input prediction: {InputPrediction:F4}",
            $"  Delta output: {DeltaOutput:F4}",
            $"  Completeness error: {CompletenessError:F6}",
            "",
            "Top Positive Contributions:"
        };

        var positive = GetPositiveContributions().Take(5);
        foreach (var (name, attr) in positive)
        {
            lines.Add($"  {name}: +{attr:F4}");
        }

        lines.Add("");
        lines.Add("Top Negative Contributions:");

        var negative = GetNegativeContributions().Take(5);
        foreach (var (name, attr) in negative)
        {
            lines.Add($"  {name}: {attr:F4}");
        }

        return string.Join(Environment.NewLine, lines);
    }
}
