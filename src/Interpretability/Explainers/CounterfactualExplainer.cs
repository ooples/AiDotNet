using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Model-agnostic Counterfactual explainer that finds minimal changes needed for a different prediction.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Counterfactual explanations answer the question:
/// "What would need to change for the model to give a different prediction?"
///
/// Example: If a loan application was denied, a counterfactual might say:
/// "If your income was $5,000 higher, the loan would have been approved."
///
/// Key features:
/// - Shows the MINIMUM changes needed (fewest features changed)
/// - Changes should be realistic and actionable
/// - Helps users understand what they can do to get a different outcome
///
/// This is especially useful for:
/// - Credit decisions (what to improve for approval)
/// - Medical diagnoses (what tests would change the diagnosis)
/// - Any scenario where users want to know "what if"
/// </para>
/// </remarks>
public class CounterfactualExplainer<T> : ILocalExplainer<T, CounterfactualExplanation<T>>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Matrix<T>, Vector<T>> _predictFunction;
    private readonly int _numFeatures;
    private readonly int _maxIterations;
    private readonly double _stepSize;
    private readonly int _maxChanges;
    private readonly int? _randomState;
    private readonly string[]? _featureNames;
    private readonly T[]? _featureMins;
    private readonly T[]? _featureMaxs;
    private readonly bool[]? _featuresMutable;
    private readonly double _targetThreshold;

    /// <inheritdoc/>
    public string MethodName => "Counterfactual";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => true;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => false;

    /// <summary>
    /// Initializes a new Counterfactual explainer.
    /// </summary>
    /// <param name="predictFunction">A function that takes input data and returns predictions.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="maxIterations">Maximum optimization iterations (default: 1000).</param>
    /// <param name="stepSize">Step size for optimization (default: 0.1).</param>
    /// <param name="maxChanges">Maximum number of features to change (default: 5).</param>
    /// <param name="targetThreshold">Threshold for considering prediction changed (default: 0.5).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="featureMins">Optional minimum values for each feature.</param>
    /// <param name="featureMaxs">Optional maximum values for each feature.</param>
    /// <param name="featuresMutable">Optional flags indicating which features can be changed.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - <b>maxChanges</b>: Limits how many features can change (simpler explanations)
    /// - <b>featuresMutable</b>: Some features can't change (e.g., can't change someone's age in the past)
    /// - <b>targetThreshold</b>: For classification, how confident the new prediction should be
    /// </para>
    /// </remarks>
    public CounterfactualExplainer(
        Func<Matrix<T>, Vector<T>> predictFunction,
        int numFeatures,
        int maxIterations = 1000,
        double stepSize = 0.1,
        int maxChanges = 5,
        double targetThreshold = 0.5,
        string[]? featureNames = null,
        T[]? featureMins = null,
        T[]? featureMaxs = null,
        bool[]? featuresMutable = null,
        int? randomState = null)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;

        if (numFeatures < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(numFeatures));
        if (maxIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(maxIterations), "Max iterations must be at least 1.");
        if (stepSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(stepSize), "Step size must be positive.");
        if (maxChanges < 1)
            throw new ArgumentOutOfRangeException(nameof(maxChanges), "Max changes must be at least 1.");
        if (targetThreshold <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetThreshold), "Target threshold must be positive.");
        if (featureNames != null && featureNames.Length != numFeatures)
            throw new ArgumentException($"featureNames length ({featureNames.Length}) must match numFeatures ({numFeatures}).", nameof(featureNames));
        if (featureMins != null && featureMins.Length != numFeatures)
            throw new ArgumentException($"featureMins length ({featureMins.Length}) must match numFeatures ({numFeatures}).", nameof(featureMins));
        if (featureMaxs != null && featureMaxs.Length != numFeatures)
            throw new ArgumentException($"featureMaxs length ({featureMaxs.Length}) must match numFeatures ({numFeatures}).", nameof(featureMaxs));
        if (featuresMutable != null && featuresMutable.Length != numFeatures)
            throw new ArgumentException($"featuresMutable length ({featuresMutable.Length}) must match numFeatures ({numFeatures}).", nameof(featuresMutable));

        _numFeatures = numFeatures;
        _maxIterations = maxIterations;
        _stepSize = stepSize;
        _maxChanges = maxChanges;
        _targetThreshold = targetThreshold;
        _featureNames = featureNames;
        _featureMins = featureMins;
        _featureMaxs = featureMaxs;
        _featuresMutable = featuresMutable;
        _randomState = randomState;
    }

    /// <summary>
    /// Finds a counterfactual explanation for the given instance.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <returns>A counterfactual explanation showing minimal changes for a different prediction.</returns>
    public CounterfactualExplanation<T> Explain(Vector<T> instance)
    {
        // Use default target: flip the binary prediction
        var instanceMatrix = CreateSingleRowMatrix(instance);
        var originalPred = _predictFunction(instanceMatrix)[0];
        double originalValue = NumOps.ToDouble(originalPred);

        // Target is the opposite class
        double targetValue = originalValue >= _targetThreshold ? 0.0 : 1.0;
        var target = new Vector<T>(new[] { NumOps.FromDouble(targetValue) });

        return Explain(instance, target);
    }

    /// <summary>
    /// Finds a counterfactual explanation to achieve a specific target prediction.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="targetPrediction">The desired prediction value.</param>
    /// <returns>A counterfactual explanation showing minimal changes to achieve the target.</returns>
    public CounterfactualExplanation<T> Explain(Vector<T> instance, Vector<T> targetPrediction)
    {
        if (instance.Length != _numFeatures)
            throw new ArgumentException($"Instance has {instance.Length} features but expected {_numFeatures}.");
        if (targetPrediction.Length == 0)
            throw new ArgumentException("Target prediction vector cannot be empty.", nameof(targetPrediction));

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Get original prediction
        var instanceMatrix = CreateSingleRowMatrix(instance);
        var originalPred = _predictFunction(instanceMatrix);
        double targetValue = NumOps.ToDouble(targetPrediction[0]);

        // Initialize counterfactual as copy of instance
        T[] instanceArr = instance.ToArray();
        double[] instanceDoubles = instance.AsTensor().Cast<double>().ToArray();
        var counterfactual = new T[_numFeatures];
        var cfDoubles = new double[_numFeatures];
        Array.Copy(instanceArr, counterfactual, _numFeatures);
        Array.Copy(instanceDoubles, cfDoubles, _numFeatures);

        CounterfactualExplanation<T>? bestResult = null;
        double bestDistance = double.MaxValue;

        // The closest failed attempt across restarts: the one whose prediction got furthest toward the target, then
        // the nearest to the instance. It is returned, marked invalid, when no restart reaches the target.
        T[]? bestAttempt = null;
        double bestAttemptProgress = double.NegativeInfinity, bestAttemptDistance = double.MaxValue;
        bool targetIsHigh = targetValue >= _targetThreshold;

        // Try multiple random restarts with different feature subsets
        int numRestarts = Math.Min(10, (int)Math.Pow(2, Math.Min(_numFeatures, 5)));

        for (int restart = 0; restart < numRestarts; restart++)
        {
            // Reset counterfactual
            Array.Copy(instanceArr, counterfactual, _numFeatures);
            Array.Copy(instanceDoubles, cfDoubles, _numFeatures);

            // Select which features to modify (up to maxChanges)
            var mutableFeatures = SelectMutableFeatures(rand);

            // Optimization loop
            bool reached = false;
            for (int iter = 0; iter < _maxIterations; iter++)
            {
                var (currentPred, currentValue) = PredictFirstScalar(counterfactual);

                // Check if we reached the target
                bool reachedTarget = (targetValue >= _targetThreshold && currentValue >= _targetThreshold) ||
                                     (targetValue < _targetThreshold && currentValue < _targetThreshold);

                if (reachedTarget)
                {
                    double distance = ComputeDistance(instance, new Vector<T>(counterfactual));
                    if (distance < bestDistance)
                    {
                        bestDistance = distance;
                        bestResult = CreateExplanation(instance, new Vector<T>(counterfactual), originalPred,
                            new Vector<T>(new[] { currentPred }), isValid: true);
                    }
                    reached = true;
                    break;
                }

                // Gradient-free coordinate search: step each feature both ways and keep the direction that moves the
                // prediction toward the target. The direction has to come from the feature's effect, not from the
                // target class alone: a feature with a negative effect must decrease to raise the prediction.
                foreach (int f in mutableFeatures)
                {
                    double originalVal = cfDoubles[f];
                    T originalT = counterfactual[f];
                    double delta = _stepSize * (1 + rand.NextDouble());
                    double bestVal = originalVal, bestValue = currentValue, bestImprovement = 0;
                    T bestT = originalT;

                    double posVal = ClipToRange(originalVal + delta, f);
                    double negVal = ClipToRange(originalVal - delta, f);
                    T[] pairT = new Tensor<double>(new[] { posVal, negVal }, new[] { 2 }).Cast<T>().ToArray();

                    counterfactual[f] = pairT[0];
                    double posPred = PredictFirstOutput(counterfactual);
                    double posImprovement = targetIsHigh ? posPred - currentValue : currentValue - posPred;
                    if (posImprovement > bestImprovement)
                    {
                        bestImprovement = posImprovement;
                        bestVal = posVal;
                        bestValue = posPred;
                        bestT = pairT[0];
                    }

                    counterfactual[f] = pairT[1];
                    double negPred = PredictFirstOutput(counterfactual);
                    double negImprovement = targetIsHigh ? negPred - currentValue : currentValue - negPred;
                    if (negImprovement > bestImprovement)
                    {
                        bestImprovement = negImprovement;
                        bestVal = negVal;
                        bestValue = negPred;
                        bestT = pairT[1];
                    }

                    // Keep the better step, or revert when neither direction helps.
                    counterfactual[f] = bestT;
                    cfDoubles[f] = bestVal;
                    currentValue = bestValue;

                    // Stop as soon as this coordinate reaches the target, so no further feature is changed than needed.
                    if (ReachesTarget(targetValue, currentValue))
                    {
                        RecordIfCloser(instance, counterfactual, originalPred, ref bestDistance, ref bestResult);
                        reached = true;
                        break;
                    }
                }

                if (reached) break;
            }

            if (!reached && bestResult is null)
            {
                double finalValue = PredictFirstOutput(counterfactual);
                double progress = targetIsHigh ? finalValue : -finalValue;
                double distance = ComputeDistance(instance, new Vector<T>(counterfactual));
                if (progress > bestAttemptProgress || (progress == bestAttemptProgress && distance < bestAttemptDistance))
                {
                    bestAttemptProgress = progress;
                    bestAttemptDistance = distance;
                    bestAttempt = (T[])counterfactual.Clone();
                }
            }
        }

        if (bestResult is not null) return bestResult;

        // No restart flipped the prediction: return the closest attempt, marked invalid.
        var attempt = new Vector<T>(bestAttempt ?? counterfactual);
        return CreateExplanation(instance, attempt, originalPred,
            _predictFunction(CreateSingleRowMatrix(attempt)), isValid: false);
    }

    /// <inheritdoc/>
    public CounterfactualExplanation<T>[] ExplainBatch(Matrix<T> instances)
    {
        var explanations = new CounterfactualExplanation<T>[instances.Rows];
        for (int i = 0; i < instances.Rows; i++)
        {
            explanations[i] = Explain(instances.GetRow(i));
        }
        return explanations;
    }

    /// <summary>
    /// Selects which features can be modified.
    /// </summary>
    private List<int> SelectMutableFeatures(Random rand)
    {
        var candidates = new List<int>();

        for (int f = 0; f < _numFeatures; f++)
        {
            if (_featuresMutable == null || _featuresMutable[f])
                candidates.Add(f);
        }

        // Shuffle and take up to maxChanges
        for (int i = candidates.Count - 1; i > 0; i--)
        {
            int j = rand.Next(i + 1);
            (candidates[i], candidates[j]) = (candidates[j], candidates[i]);
        }

        return candidates.Take(_maxChanges).ToList();
    }

    /// <summary>
    /// Clips a value to the valid range for a feature.
    /// </summary>
    private double ClipToRange(double value, int featureIndex)
    {
        double min = _featureMins != null ? NumOps.ToDouble(_featureMins[featureIndex]) : double.MinValue;
        double max = _featureMaxs != null ? NumOps.ToDouble(_featureMaxs[featureIndex]) : double.MaxValue;
        return Math.Max(min, Math.Min(max, value));
    }

    /// <summary>
    /// Computes the distance between original and counterfactual.
    /// </summary>
    private double ComputeDistance(Vector<T> original, Vector<T> counterfactual)
    {
        return NumOps.ToDouble(VectorHelper.EuclideanDistance(original, counterfactual));
    }

    /// <summary>
    /// Creates a CounterfactualExplanation from the results.
    /// </summary>
    private CounterfactualExplanation<T> CreateExplanation(
        Vector<T> original,
        Vector<T> counterfactual,
        Vector<T> originalPred,
        Vector<T> counterfactualPred,
        bool isValid)
    {
        // Features whose value moved by more than 1e-6, with the signed change.
        var engine = AiDotNetEngine.Current;
        var changes = engine.Subtract(counterfactual.GetSubVector(0, _numFeatures), original.GetSubVector(0, _numFeatures));
        var changed = engine.TensorGreaterThan(engine.Abs(changes).AsTensor(), ExplainerTensorOps<T>.Tolerance(1e-6)).ToVector()
            .NonZeroIndices().ToList();
        var featureChanges = changed
            .Zip(changes.GetElements(changed), (index, change) => (index, change))
            .ToDictionary(entry => entry.index, entry => entry.change);

        return new CounterfactualExplanation<T>
        {
            OriginalInput = Tensor<T>.FromVector(original, new[] { original.Length }),
            CounterfactualInput = Tensor<T>.FromVector(counterfactual, new[] { counterfactual.Length }),
            OriginalPrediction = Tensor<T>.FromVector(originalPred, new[] { originalPred.Length }),
            CounterfactualPrediction = Tensor<T>.FromVector(counterfactualPred, new[] { counterfactualPred.Length }),
            FeatureChanges = featureChanges,
            Distance = VectorHelper.EuclideanDistance(original, counterfactual),
            MaxChanges = _maxChanges,
            IsValid = isValid
        };
    }

    /// <summary>Whether a prediction is on the target's side of the threshold.</summary>
    private bool ReachesTarget(double targetValue, double value)
        => targetValue >= _targetThreshold ? value >= _targetThreshold : value < _targetThreshold;

    /// <summary>Records <paramref name="counterfactual"/> as the valid result when it is nearer the instance than the best so far.</summary>
    private void RecordIfCloser(Vector<T> instance, T[] counterfactual, Vector<T> originalPred,
        ref double bestDistance, ref CounterfactualExplanation<T>? bestResult)
    {
        var candidate = new Vector<T>((T[])counterfactual.Clone());
        double distance = ComputeDistance(instance, candidate);
        if (distance >= bestDistance) return;
        bestDistance = distance;
        bestResult = CreateExplanation(instance, candidate, originalPred,
            _predictFunction(CreateSingleRowMatrix(candidate)), isValid: true);
    }

    /// <summary>The first output of the model for a single input row.</summary>
    private double PredictFirstOutput(T[] row) => PredictFirstScalar(row).Value;

    private (T Pred, double Value) PredictFirstScalar(T[] row)
    {
        var pred = _predictFunction(CreateSingleRowMatrix(new Vector<T>(row)))[0];
        return (pred, NumOps.ToDouble(pred));
    }

    private Matrix<T> CreateSingleRowMatrix(Vector<T> row)
    {
        var matrix = new Matrix<T>(1, row.Length);
        AiDotNetEngine.Current.SetRow(matrix, 0, row);
        return matrix;
    }
}
