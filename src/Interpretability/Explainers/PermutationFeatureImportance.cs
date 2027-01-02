using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Model-agnostic Permutation Feature Importance calculator.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Permutation Feature Importance measures how important each feature
/// is by randomly shuffling that feature's values and measuring how much worse the model performs.
///
/// The intuition is simple:
/// - If a feature is important, shuffling it destroys valuable information, and the model performs worse
/// - If a feature isn't important, shuffling it doesn't matter much
///
/// This method works with ANY model because it only looks at the model's predictions,
/// not its internal structure. It's like testing which ingredient is most important in a recipe
/// by randomly swapping each ingredient and seeing how much the dish changes.
/// </para>
/// </remarks>
public class PermutationFeatureImportance<T> : IGlobalExplainer<T, FeatureImportanceResult<T>>, IGPUAcceleratedExplainer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Matrix<T>, Vector<T>> _predictFunction;
    private readonly Func<Vector<T>, Vector<T>, T> _scoreFunction;
    private readonly int _nRepeats;
    private readonly int? _randomState;
    private readonly string[]? _featureNames;
    private GPUExplainerHelper<T>? _gpuHelper;

    /// <inheritdoc/>
    public string MethodName => "PermutationFeatureImportance";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => false;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => true;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, permutations and predictions
    /// are computed in parallel, significantly speeding up importance computation.
    /// </para>
    /// </remarks>
    public bool IsGPUAccelerated => _gpuHelper?.IsGPUEnabled ?? false;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this method to enable GPU acceleration for permutation processing.
    /// </para>
    /// </remarks>
    public void SetGPUHelper(GPUExplainerHelper<T>? helper)
    {
        _gpuHelper = helper;
    }

    /// <summary>
    /// Initializes a new Permutation Feature Importance calculator.
    /// </summary>
    /// <param name="predictFunction">A function that takes input data and returns predictions.</param>
    /// <param name="scoreFunction">A function that computes a score given (actual, predicted). Higher = better.</param>
    /// <param name="nRepeats">Number of times to repeat the permutation (default: 5).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - <b>predictFunction</b>: Your model's prediction method
    /// - <b>scoreFunction</b>: How to measure model quality (e.g., accuracy, R², negative MSE)
    /// - <b>nRepeats</b>: More repeats = more stable importance estimates. Start with 5.
    /// </para>
    /// </remarks>
    public PermutationFeatureImportance(
        Func<Matrix<T>, Vector<T>> predictFunction,
        Func<Vector<T>, Vector<T>, T> scoreFunction,
        int nRepeats = 5,
        string[]? featureNames = null,
        int? randomState = null)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;
        Guard.NotNull(scoreFunction);
        _scoreFunction = scoreFunction;

        if (nRepeats < 1)
            throw new ArgumentException("Number of repeats must be at least 1.", nameof(nRepeats));

        _nRepeats = nRepeats;
        _featureNames = featureNames;
        _randomState = randomState;
    }

    /// <summary>
    /// Creates a Permutation Feature Importance calculator from a model.
    /// </summary>
    public static PermutationFeatureImportance<T> FromModel<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        Func<Vector<T>, Vector<T>, T> scoreFunction,
        int nRepeats = 5,
        string[]? featureNames = null,
        int? randomState = null)
    {
        Func<Matrix<T>, Vector<T>> predictFunc = data =>
        {
            var input = ConvertToModelInput<TInput>(data);
            var output = model.Predict(input);
            return ConvertFromModelOutput<TOutput>(output);
        };

        return new PermutationFeatureImportance<T>(predictFunc, scoreFunction, nRepeats, featureNames, randomState);
    }

    /// <summary>
    /// Creates a calculator using R² as the scoring function (for regression).
    /// </summary>
    public static PermutationFeatureImportance<T> ForRegression<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        int nRepeats = 5,
        string[]? featureNames = null,
        int? randomState = null)
    {
        return FromModel(model, ComputeR2, nRepeats, featureNames, randomState);
    }

    /// <summary>
    /// Creates a calculator using accuracy as the scoring function (for classification).
    /// </summary>
    public static PermutationFeatureImportance<T> ForClassification<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        int nRepeats = 5,
        string[]? featureNames = null,
        int? randomState = null)
    {
        return FromModel(model, ComputeAccuracy, nRepeats, featureNames, randomState);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// PFI requires target values to compute feature importance. Use <see cref="Calculate(Matrix{T}, Vector{T})"/> instead.
    /// </remarks>
    public FeatureImportanceResult<T> ExplainGlobal(Matrix<T> data)
    {
        throw new NotSupportedException(
            "PermutationFeatureImportance requires target values. " +
            "Use Calculate(data, target) instead of ExplainGlobal.");
    }

    /// <summary>
    /// Calculates permutation feature importance.
    /// </summary>
    /// <param name="X">The feature matrix.</param>
    /// <param name="y">The target values.</param>
    /// <returns>Feature importance results.</returns>
    [AiDotNet.Attributes.ScalarKernel("In-place column permutation and restoration on a single cloned Matrix<T> eliminates per-repeat matrix clones and tensor gather allocations.")]
    public FeatureImportanceResult<T> Calculate(Matrix<T> X, Vector<T> y)
    {
        if (X.Rows != y.Length)
            throw new ArgumentException("Number of rows in X must match length of y.");

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        int n = X.Rows;
        int numFeatures = X.Columns;

        // Compute baseline score
        var basePredictions = _predictFunction(X);
        var baselineScore = _scoreFunction(y, basePredictions);
        double baselineDouble = NumOps.ToDouble(baselineScore);

        var importancesArr = new T[numFeatures];
        var importanceStdsArr = new T[numFeatures];

        if (numFeatures > 0 && _nRepeats > 0)
        {
            // Clone X once and permute/restore one column at a time instead of cloning per repeat
            var XPermuted = X.Clone();
            var origCol = new T[n];
            var shuffledCol = new T[n];
            var drops = new double[_nRepeats];

            for (int j = 0; j < numFeatures; j++)
            {
                for (int i = 0; i < n; i++)
                {
                    origCol[i] = X[i, j];
                }

                double sumDrop = 0.0;
                for (int r = 0; r < _nRepeats; r++)
                {
                    // Fisher-Yates shuffle directly on column values (same draws as shuffling indices)
                    Array.Copy(origCol, shuffledCol, n);
                    for (int i = n - 1; i > 0; i--)
                    {
                        int swapIdx = rand.Next(i + 1);
                        (shuffledCol[i], shuffledCol[swapIdx]) = (shuffledCol[swapIdx], shuffledCol[i]);
                    }

                    for (int i = 0; i < n; i++)
                    {
                        XPermuted[i, j] = shuffledCol[i];
                    }

                    var permutedPredictions = _predictFunction(XPermuted);
                    double score = NumOps.ToDouble(_scoreFunction(y, permutedPredictions));
                    double drop = baselineDouble - score;
                    drops[r] = drop;
                    sumDrop += drop;
                }

                // Restore column j for the next feature
                for (int i = 0; i < n; i++)
                {
                    XPermuted[i, j] = origCol[i];
                }

                double meanDrop = sumDrop / _nRepeats;
                double sumSqDev = 0.0;
                for (int r = 0; r < _nRepeats; r++)
                {
                    double dev = drops[r] - meanDrop;
                    sumSqDev += dev * dev;
                }

                importancesArr[j] = NumOps.FromDouble(meanDrop);
                importanceStdsArr[j] = NumOps.FromDouble(Math.Sqrt(sumSqDev / _nRepeats));
            }
        }

        return new FeatureImportanceResult<T>(
            importances: new Vector<T>(importancesArr),
            importanceStds: new Vector<T>(importanceStdsArr),
            baselineScore: baselineScore,
            featureNames: _featureNames);
    }

    /// <summary>
    /// Permutes (shuffles) a column in the matrix.
    /// </summary>
    private void PermuteColumn(Matrix<T> matrix, int columnIndex, Random rand)
    {
        int n = matrix.Rows;

        // Fisher-Yates shuffle of the row order (the same draws as shuffling the column in place)
        var order = Enumerable.Range(0, n).ToArray();
        for (int i = n - 1; i > 0; i--)
        {
            int j = rand.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        var engine = AiDotNetEngine.Current;
        var column = matrix.GetColumn(columnIndex).AsTensor();
        var shuffled = engine.TensorIndexSelect(column, new Tensor<int>(order, new[] { n }), 0).ToVector();
        engine.SetColumn(matrix, columnIndex, shuffled);
    }

    private static T ComputeR2(Vector<T> actual, Vector<T> predicted)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Vectors must have same length.");

        int n = actual.Length;
        if (n == 0) return NumOps.Zero;

        var engine = AiDotNetEngine.Current;
        var actualTensor = actual.AsTensor();
        T meanActual = engine.TensorMean(actualTensor);
        // Both sums pre-scaled by the largest magnitude: R^2 is unchanged and Half squares cannot overflow
        var (ssRes, ssTot, negligible) = ExplainerTensorOps<T>.ScaledSumsOfSquares(
            engine.TensorSubtract(actualTensor, predicted.AsTensor()), engine.TensorSubtractScalar(actualTensor, meanActual), 1e-10);

        if (negligible) return NumOps.Zero;
        return NumOps.Subtract(NumOps.One, NumOps.Divide(ssRes, ssTot));
    }

    private static T ComputeAccuracy(Vector<T> actual, Vector<T> predicted)
    {
        if (actual.Length != predicted.Length)
            throw new ArgumentException("Vectors must have same length.");

        int n = actual.Length;
        if (n == 0) return NumOps.Zero;

        // Round predictions for classification (banker's rounding, as Math.Round)
        var engine = AiDotNetEngine.Current;
        var actualClass = engine.TensorRound(actual.AsTensor());
        var predictedClass = engine.TensorRound(predicted.AsTensor());
        return engine.TensorMean(engine.TensorEquals(actualClass, predictedClass));
    }

    private static TInput ConvertToModelInput<TInput>(Matrix<T> data)
    {
        object result;
        if (typeof(TInput) == typeof(Matrix<T>))
            result = data;
        else if (typeof(TInput) == typeof(Tensor<T>))
            result = Tensor<T>.FromRowMatrix(data);
        else if (typeof(TInput) == typeof(Vector<T>) && data.Rows == 1)
            result = data.GetRow(0);
        else
            throw new NotSupportedException($"Cannot convert Matrix<T> to {typeof(TInput).Name}");

        return (TInput)result;
    }

    private static Vector<T> ConvertFromModelOutput<TOutput>(TOutput output)
    {
        if (output is Vector<T> vector)
            return vector;
        if (output is Matrix<T> matrix)
            return matrix.GetColumn(0);
        if (output is Tensor<T> tensor)
            return tensor.ToVector();
        if (output is T scalar)
            return new Vector<T>([scalar]);

        throw new NotSupportedException($"Cannot convert {typeof(TOutput).Name} to Vector<T>");
    }
}

/// <summary>
/// Represents the result of permutation feature importance calculation.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class FeatureImportanceResult<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the importance score for each feature (mean drop in performance when permuted).
    /// </summary>
    public Vector<T> Importances { get; }

    /// <summary>
    /// Gets the standard deviation of importance scores across repeats.
    /// </summary>
    public Vector<T> ImportanceStds { get; }

    /// <summary>
    /// Gets the baseline model score (before any permutation).
    /// </summary>
    public T BaselineScore { get; }

    /// <summary>
    /// Gets the feature names, if available.
    /// </summary>
    public string[]? FeatureNames { get; }

    /// <summary>
    /// Gets the number of features.
    /// </summary>
    public int NumFeatures => Importances.Length;

    /// <summary>
    /// Initializes a new feature importance result.
    /// </summary>
    public FeatureImportanceResult(
        Vector<T> importances,
        Vector<T> importanceStds,
        T baselineScore,
        string[]? featureNames = null)
    {
        Guard.NotNull(importances);
        Importances = importances;
        Guard.NotNull(importanceStds);
        ImportanceStds = importanceStds;
        BaselineScore = baselineScore;
        FeatureNames = featureNames;
    }

    /// <summary>
    /// Gets features sorted by importance (most important first).
    /// </summary>
    public IEnumerable<(int Index, string? Name, T Importance, T Std)> GetSortedFeatures()
    {
        var imps = Importances.ToArray();
        var stds = ImportanceStds.ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(Tensor<T>.FromVector(Importances));
        var result = new (int Index, string? Name, T Importance, T Std)[NumFeatures];
        int pos = 0;
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (idx < NumFeatures)
                result[pos++] = (idx, FeatureNames?[idx], imps[idx], stds[idx]);
        }
        return result;
    }

    /// <summary>
    /// Gets the top N most important features.
    /// </summary>
    public IEnumerable<(int Index, string? Name, T Importance, T Std)> GetTopFeatures(int n)
    {
        return GetSortedFeatures().Take(n);
    }

    /// <summary>
    /// Converts to a dictionary mapping feature names/indices to importance scores.
    /// </summary>
    public Dictionary<string, T> ToDictionary()
    {
        var result = new Dictionary<string, T>();
        var keys = Enumerable.Range(0, NumFeatures).Select(i => FeatureNames?[i] ?? $"Feature{i}");
        foreach (var (key, importance) in keys.Zip(Importances, (name, value) => (name, value)))
        {
            result[key] = importance;
        }
        return result;
    }

    /// <summary>
    /// Returns a human-readable summary.
    /// </summary>
    public override string ToString()
    {
        var top = GetTopFeatures(10).ToList();
        var lines = new List<string>
        {
            $"Permutation Feature Importance:",
            $"  Baseline Score: {BaselineScore}",
            $"  Feature Rankings:"
        };

        int rank = 1;
        foreach (var (index, name, importance, std) in top)
        {
            var featureLabel = name ?? $"Feature {index}";
            lines.Add($"    {rank}. {featureLabel}: {importance} (±{std})");
            rank++;
        }

        return string.Join(Environment.NewLine, lines);
    }
}
