using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;
using AiDotNet.Interpretability.Helpers;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Model-agnostic Anchor explainer that provides rule-based explanations.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Anchors are "if-then" rules that explain predictions.
/// Unlike SHAP or LIME which give feature weights, Anchors give you rules like:
/// "IF Age > 30 AND Income > 50000 THEN the model predicts 'Approved'"
///
/// Key concepts:
/// - <b>Precision</b>: How often the rule correctly predicts the same outcome (e.g., 95% of the time)
/// - <b>Coverage</b>: What fraction of all instances the rule applies to
///
/// Anchors are great when you need to explain to non-technical stakeholders
/// because rules are intuitive and easy to understand.
///
/// Example output: "The loan was approved because Age >= 25 AND CreditScore >= 700"
/// This rule holds for 95% of similar applicants (precision) and covers 30% of all applicants (coverage).
/// </para>
/// </remarks>
public class AnchorExplainer<T> : ILocalExplainer<T, AnchorExplanation<T>>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Matrix<T>, Vector<T>> _predictFunction;
    private readonly int _numFeatures;
    private readonly T _precisionThreshold;
    private readonly int _maxAnchorSize;
    private readonly int _beamWidth;
    private readonly int _nSamples;
    private readonly int? _randomState;
    private readonly string[]? _featureNames;
    private readonly T[]? _featureMins;
    private readonly T[]? _featureMaxs;

    /// <inheritdoc/>
    public string MethodName => "Anchors";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => true;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => false;

    /// <summary>
    /// Initializes a new Anchor explainer.
    /// </summary>
    /// <param name="predictFunction">A function that takes input data and returns predictions.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="precisionThreshold">Minimum precision required for an anchor (default: 0.95).</param>
    /// <param name="maxAnchorSize">Maximum number of features in an anchor (default: 6).</param>
    /// <param name="beamWidth">Beam search width (default: 4).</param>
    /// <param name="nSamples">Number of samples for precision estimation (default: 1000).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="featureMins">Optional minimum values for each feature (for sampling).</param>
    /// <param name="featureMaxs">Optional maximum values for each feature (for sampling).</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - <b>precisionThreshold</b>: How accurate the rule must be (0.95 = 95% accurate)
    /// - <b>maxAnchorSize</b>: Maximum conditions in the rule (e.g., 3 means at most 3 "AND" conditions)
    /// - <b>beamWidth</b>: How many candidate rules to explore at each step (higher = better but slower)
    /// </para>
    /// </remarks>
    public AnchorExplainer(
        Func<Matrix<T>, Vector<T>> predictFunction,
        int numFeatures,
        double precisionThreshold = 0.95,
        int maxAnchorSize = 6,
        int beamWidth = 4,
        int nSamples = 1000,
        string[]? featureNames = null,
        T[]? featureMins = null,
        T[]? featureMaxs = null,
        int? randomState = null)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;

        if (numFeatures < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(numFeatures));
        if (precisionThreshold <= 0 || precisionThreshold > 1)
            throw new ArgumentOutOfRangeException(nameof(precisionThreshold), "Precision threshold must be in (0, 1].");
        if (maxAnchorSize < 1)
            throw new ArgumentOutOfRangeException(nameof(maxAnchorSize), "Max anchor size must be at least 1.");
        if (beamWidth < 1)
            throw new ArgumentOutOfRangeException(nameof(beamWidth), "Beam width must be at least 1.");
        if (nSamples < 1)
            throw new ArgumentOutOfRangeException(nameof(nSamples), "Number of samples must be at least 1.");
        if (featureNames != null && featureNames.Length != numFeatures)
            throw new ArgumentException($"featureNames length ({featureNames.Length}) must match numFeatures ({numFeatures}).", nameof(featureNames));
        if (featureMins != null && featureMins.Length != numFeatures)
            throw new ArgumentException($"featureMins length ({featureMins.Length}) must match numFeatures ({numFeatures}).", nameof(featureMins));
        if (featureMaxs != null && featureMaxs.Length != numFeatures)
            throw new ArgumentException($"featureMaxs length ({featureMaxs.Length}) must match numFeatures ({numFeatures}).", nameof(featureMaxs));

        _numFeatures = numFeatures;
        _precisionThreshold = NumOps.FromDouble(precisionThreshold);
        _maxAnchorSize = maxAnchorSize;
        _beamWidth = beamWidth;
        _nSamples = nSamples;
        _featureNames = featureNames;
        _featureMins = featureMins;
        _featureMaxs = featureMaxs;
        _randomState = randomState;
    }

    /// <inheritdoc/>
    public AnchorExplanation<T> Explain(Vector<T> instance)
    {
        if (instance.Length != _numFeatures)
            throw new ArgumentException($"Instance has {instance.Length} features but expected {_numFeatures}.");

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Get the prediction for this instance
        var instanceMatrix = ExplainerTensorOps<T>.RowMatrix(instance);
        var originalPred = _predictFunction(instanceMatrix)[0];
        var originalClass = NumOps.ToInt32(NumOps.Round(originalPred));

        // Initialize beam search with empty anchor
        var beam = new List<(HashSet<int> features, Dictionary<int, (T min, T max)> rules, T precision, T coverage)>
        {
            (new HashSet<int>(), new Dictionary<int, (T min, T max)>(), NumOps.One, NumOps.One)
        };

        AnchorExplanation<T>? bestAnchor = null;
        var featureRules = CreateFeatureRules(instance);

        var engine = AiDotNetEngine.Current;
        double precisionThreshold = NumOps.ToDouble(_precisionThreshold);
        double bestCoverageVal = double.NegativeInfinity;

        for (int size = 1; size <= _maxAnchorSize; size++)
        {
            var candidates = new List<(HashSet<int> features, Dictionary<int, (T min, T max)> rules, T precision, T coverage)>();

            foreach (var (anchorFeatures, anchorRules, _, _) in beam)
            {
                // Try adding each unused feature
                for (int f = 0; f < _numFeatures; f++)
                {
                    if (anchorFeatures.Contains(f))
                        continue;

                    var newFeatures = new HashSet<int>(anchorFeatures) { f };
                    var newRules = new Dictionary<int, (T min, T max)>(anchorRules);

                    // Create rule for this feature based on instance value
                    newRules[f] = featureRules[f];

                    // Estimate precision and coverage
                    var (precision, coverage) = EstimatePrecisionAndCoverage(
                        instance, newRules, originalClass, rand);

                    candidates.Add((newFeatures, newRules, precision, coverage));
                }
            }

            if (candidates.Count == 0)
                break;

            var candPrecArr = new T[candidates.Count];
            var candCovArr = new T[candidates.Count];
            for (int c = 0; c < candidates.Count; c++)
            {
                candPrecArr[c] = candidates[c].precision;
                candCovArr[c] = candidates[c].coverage;
            }
            var candPrecD = engine.TensorCast<T, double>(new Tensor<T>(candPrecArr, new[] { candidates.Count })).ToArray();
            var candCovD = engine.TensorCast<T, double>(new Tensor<T>(candCovArr, new[] { candidates.Count })).ToArray();

            // Sort by precision (descending), then coverage (descending)
            var order = new int[candidates.Count];
            for (int c = 0; c < candidates.Count; c++)
                order[c] = c;
            Array.Sort(order, (a, b) =>
            {
                int precCompare = candPrecD[b].CompareTo(candPrecD[a]);
                if (precCompare != 0) return precCompare;
                return candCovD[b].CompareTo(candCovD[a]);
            });

            // Keep top beam_width candidates
            int takeCount = Math.Min(_beamWidth, order.Length);
            beam = new List<(HashSet<int> features, Dictionary<int, (T min, T max)> rules, T precision, T coverage)>(takeCount);
            bool allMeetThreshold = true;
            for (int i = 0; i < takeCount; i++)
            {
                int idx = order[i];
                var cand = candidates[idx];
                beam.Add(cand);

                double precVal = candPrecD[idx];
                double covVal = candCovD[idx];
                if (precVal >= precisionThreshold)
                {
                    if (bestAnchor == null ||
                        covVal > bestCoverageVal ||
                        (covVal == bestCoverageVal &&
                         cand.features.Count < bestAnchor.AnchorFeatures.Count))
                    {
                        bestAnchor = CreateExplanation(cand.features, cand.rules, cand.precision, cand.coverage);
                        bestCoverageVal = covVal;
                    }
                }
                else
                {
                    allMeetThreshold = false;
                }
            }

            if (bestAnchor is not null && allMeetThreshold)
                break;
        }

        // If no anchor meets threshold, return the best we found
        if (bestAnchor == null && beam.Count > 0)
        {
            var beamPrecArr = new T[beam.Count];
            for (int i = 0; i < beam.Count; i++)
                beamPrecArr[i] = beam[i].precision;
            var bestOrder = ExplainerTensorOps<T>.StableDescendingOrder(new Tensor<T>(beamPrecArr, new[] { beam.Count }));
            var best = beam[bestOrder[0]];
            bestAnchor = CreateExplanation(best.features, best.rules, best.precision, best.coverage);
        }

        return bestAnchor ?? new AnchorExplanation<T>
        {
            Precision = NumOps.Zero,
            Coverage = NumOps.Zero,
            Threshold = _precisionThreshold,
            Description = "No anchor found"
        };
    }

    /// <inheritdoc/>
    public AnchorExplanation<T>[] ExplainBatch(Matrix<T> instances)
    {
        var explanations = new AnchorExplanation<T>[instances.Rows];
        for (int i = 0; i < instances.Rows; i++)
        {
            explanations[i] = Explain(instances.GetRow(i));
        }
        return explanations;
    }

    /// <summary>
    /// Creates the rule (min, max) of every feature based on the instance values.
    /// </summary>
    private (T min, T max)[] CreateFeatureRules(Vector<T> instance)
    {
        var engine = AiDotNetEngine.Current;

        // Use provided bounds or estimate from value: value -/+ (|value| * 0.5 + 1)
        var halfMagnitudePlusOne = engine.Add(engine.Multiply(engine.Abs(instance), NumOps.FromDouble(0.5)),
            engine.Fill(instance.Length, NumOps.One));
        var featureMin = _featureMins != null ? new Vector<T>(_featureMins) : engine.Subtract(instance, halfMagnitudePlusOne);
        var featureMax = _featureMaxs != null ? new Vector<T>(_featureMaxs) : engine.Add(instance, halfMagnitudePlusOne);

        // Create a rule that includes the instance value with some margin
        var margin = engine.Multiply(engine.Subtract(featureMax.GetSubVector(0, instance.Length), featureMin.GetSubVector(0, instance.Length)),
            NumOps.FromDouble(0.1)); // 10% margin

        var ruleMin = engine.Subtract(instance, margin);
        var ruleMax = engine.Add(instance, margin);
        return Enumerable.Zip(ruleMin, ruleMax, (min, max) => (min, max)).ToArray();
    }

    /// <summary>
    /// Estimates precision and coverage of an anchor rule.
    /// </summary>
    private (T precision, T coverage) EstimatePrecisionAndCoverage(
        Vector<T> instance,
        Dictionary<int, (T min, T max)> rules,
        int originalClass,
        Random rand)
    {
        // Generate the random samples (in the same draw order as sampling and checking one at a time)
        var samples = new List<Vector<T>>(_nSamples);
        for (int i = 0; i < _nSamples; i++)
        {
            samples.Add(GenerateRandomSample(instance, rules, rand));
        }

        if (_nSamples == 0)
        {
            return (NumOps.Zero, NumOps.Zero);
        }

        // Check which samples are covered by the anchor: min <= value <= max for every rule
        var engine = AiDotNetEngine.Current;
        var sampleMatrix = ExplainerTensorOps<T>.Stack(samples);
        var coveredMask = engine.TensorFullLike(new Tensor<T>(new[] { _nSamples }), NumOps.One);
        foreach (var (featureIdx, (min, max)) in rules)
        {
            var values = engine.TensorSliceAxis(sampleMatrix, 1, featureIdx);
            var inRange = engine.TensorMultiply(
                engine.TensorGreaterEqual(values, engine.TensorFullLike(values, min)),
                engine.TensorLessEqual(values, engine.TensorFullLike(values, max)));
            coveredMask = engine.TensorMultiply(coveredMask, inRange);
        }

        var coveredRows = coveredMask.ToVector().NonZeroIndices().ToList();
        int covered = coveredRows.Count;
        int correct = 0;
        if (covered > 0)
        {
            // Check if predictions match the original class
            var predictions = coveredRows
                .Select(row => _predictFunction(ExplainerTensorOps<T>.RowMatrix(samples[row])).GetSubVector(0, 1))
                .ToList();
            var predictedClasses = engine.TensorRound(ExplainerTensorOps<T>.Stack(predictions));
            // Counted in int: a 0/1 sum in Half stops at 2048
            correct = engine.TensorCountNonzero(engine.TensorEquals(predictedClasses, NumOps.FromDouble(originalClass)));
        }

        // Ratios of int counts (a count above 2048 is not exact in Half)
        T precision = covered > 0 ? NumOps.FromDouble((double)correct / covered) : NumOps.Zero;
        T coverage = NumOps.FromDouble((double)covered / _nSamples);

        return (precision, coverage);
    }

    /// <summary>
    /// Generates a random sample, keeping anchor features fixed.
    /// </summary>
    private Vector<T> GenerateRandomSample(Vector<T> instance, Dictionary<int, (T min, T max)> rules, Random rand)
    {
        var engine = AiDotNetEngine.Current;
        var instDoubles = engine.TensorCast<T, double>(Tensor<T>.FromVector(instance)).ToArray();
        double[]? minsDoubles = _featureMins is not null
            ? engine.TensorCast<T, double>(new Tensor<T>(_featureMins, new[] { _featureMins.Length })).ToArray()
            : null;
        double[]? maxsDoubles = _featureMaxs is not null
            ? engine.TensorCast<T, double>(new Tensor<T>(_featureMaxs, new[] { _featureMaxs.Length })).ToArray()
            : null;

        var ruleBounds = new Dictionary<int, (double min, double max)>(rules.Count);
        if (rules.Count > 0)
        {
            var ruleEntries = rules.ToArray();
            var rMins = new T[ruleEntries.Length];
            var rMaxs = new T[ruleEntries.Length];
            for (int i = 0; i < ruleEntries.Length; i++)
            {
                rMins[i] = ruleEntries[i].Value.min;
                rMaxs[i] = ruleEntries[i].Value.max;
            }
            var rMinsD = engine.TensorCast<T, double>(new Tensor<T>(rMins, new[] { rMins.Length })).ToArray();
            var rMaxsD = engine.TensorCast<T, double>(new Tensor<T>(rMaxs, new[] { rMaxs.Length })).ToArray();
            for (int i = 0; i < ruleEntries.Length; i++)
            {
                ruleBounds[ruleEntries[i].Key] = (rMinsD[i], rMaxsD[i]);
            }
        }

        var sampleDoubles = new double[_numFeatures];
        for (int f = 0; f < _numFeatures; f++)
        {
            if (ruleBounds.TryGetValue(f, out var bounds))
            {
                // Keep anchor feature within rule bounds
                sampleDoubles[f] = bounds.min + rand.NextDouble() * (bounds.max - bounds.min);
            }
            else
            {
                // Randomize non-anchor features
                double instVal = instDoubles[f];
                double featureMin = minsDoubles is not null ? minsDoubles[f] : instVal - Math.Abs(instVal) * 2 - 1;
                double featureMax = maxsDoubles is not null ? maxsDoubles[f] : instVal + Math.Abs(instVal) * 2 + 1;
                sampleDoubles[f] = featureMin + rand.NextDouble() * (featureMax - featureMin);
            }
        }

        return engine.TensorCast<double, T>(new Tensor<double>(sampleDoubles, new[] { _numFeatures })).ToVector();
    }

    /// <summary>
    /// Creates an AnchorExplanation from the found anchor.
    /// </summary>
    private AnchorExplanation<T> CreateExplanation(
        HashSet<int> features,
        Dictionary<int, (T min, T max)> rules,
        T precision,
        T coverage)
    {
        var explanation = new AnchorExplanation<T>
        {
            AnchorFeatures = features.OrderBy(f => f).ToList(),
            AnchorRules = rules,
            Precision = precision,
            Coverage = coverage,
            Threshold = _precisionThreshold
        };

        // Build human-readable description
        var conditions = new List<string>();
        foreach (var f in explanation.AnchorFeatures)
        {
            var (min, max) = rules[f];
            string featureName = _featureNames?[f] ?? $"Feature {f}";
            conditions.Add($"{min:F2} <= {featureName} <= {max:F2}");
        }

        explanation.Description = conditions.Count > 0
            ? "IF " + string.Join(" AND ", conditions)
            : "No conditions";

        return explanation;
    }

}
