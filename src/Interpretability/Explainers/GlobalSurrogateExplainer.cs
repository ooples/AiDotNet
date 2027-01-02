using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;
using AiDotNet.Interpretability.Helpers;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Global Surrogate Model explainer that approximates a complex model with an interpretable one.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A global surrogate model is a simple, interpretable model (like
/// linear regression or a decision tree) that tries to mimic a complex "black box" model.
///
/// How it works:
/// 1. Use the complex model to make predictions on a dataset
/// 2. Train a simple model to predict what the complex model predicts
/// 3. Analyze the simple model to understand the complex one
///
/// Think of it like having a translator explain a complex foreign language document.
/// The translator (surrogate model) isn't perfect, but they can explain the main ideas
/// in a way you understand.
///
/// The R² score tells you how well the surrogate approximates the black box:
/// - R² close to 1.0 = surrogate explains the black box well
/// - R² far from 1.0 = surrogate is too simple to capture the black box behavior
/// </para>
/// </remarks>
public class GlobalSurrogateExplainer<T> : IGlobalExplainer<T, SurrogateExplanation<T>>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Matrix<T>, Vector<T>> _blackBoxPredictFunction;
    private readonly string[]? _featureNames;

    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _surrogateCoefficients;
    private T _surrogateIntercept;
    private T _fidelity; // R² of surrogate vs black box

    /// <inheritdoc/>
    public string MethodName => "GlobalSurrogate";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => false;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => true;

    /// <summary>
    /// Gets the number of features.
    /// </summary>
    public int NumFeatures { get; }

    /// <summary>
    /// Gets whether the surrogate model has been fitted.
    /// </summary>
    public bool IsFitted => _surrogateCoefficients is not null;

    /// <summary>
    /// Gets the fidelity (R²) of the surrogate model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Fidelity measures how well the simple surrogate model
    /// approximates the complex black box model. A fidelity close to 1.0 means
    /// the surrogate explains the black box well; you can trust its explanations.
    /// Low fidelity means the black box is too complex for a linear surrogate.
    /// </para>
    /// </remarks>
    public T Fidelity => IsFitted ? _fidelity : throw new InvalidOperationException("Surrogate not fitted.");

    /// <summary>
    /// Initializes a new Global Surrogate explainer.
    /// </summary>
    /// <param name="blackBoxPredictFunction">A function that returns the black box model's predictions.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="featureNames">Optional names for features.</param>
    public GlobalSurrogateExplainer(
        Func<Matrix<T>, Vector<T>> blackBoxPredictFunction,
        int numFeatures,
        string[]? featureNames = null)
    {
        Guard.NotNull(blackBoxPredictFunction);
        _blackBoxPredictFunction = blackBoxPredictFunction;

        if (numFeatures < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(numFeatures));
        if (featureNames != null && featureNames.Length != numFeatures)
            throw new ArgumentException($"featureNames length ({featureNames.Length}) must match numFeatures ({numFeatures}).", nameof(featureNames));

        NumFeatures = numFeatures;
        _featureNames = featureNames;
        _surrogateIntercept = NumOps.Zero;
        _fidelity = NumOps.Zero;
    }

    /// <summary>
    /// Creates a Global Surrogate explainer from a model.
    /// </summary>
    public static GlobalSurrogateExplainer<T> FromModel<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> blackBoxModel,
        int numFeatures,
        string[]? featureNames = null)
    {
        if (blackBoxModel == null)
            throw new ArgumentNullException(nameof(blackBoxModel));

        Func<Matrix<T>, Vector<T>> predictFunc = data =>
        {
            var input = ConvertToModelInput<TInput>(data);
            var output = blackBoxModel.Predict(input);
            return ConvertFromModelOutput<TOutput>(output);
        };

        return new GlobalSurrogateExplainer<T>(predictFunc, numFeatures, featureNames);
    }

    /// <summary>
    /// Fits the surrogate model to approximate the black box on the given data.
    /// </summary>
    /// <param name="X">The feature matrix to train on.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method trains the simple surrogate model.
    /// Use representative data that covers the input space your model operates on.
    /// The more diverse the data, the better the surrogate will approximate
    /// the black box's global behavior.
    /// </para>
    /// </remarks>
    public void Fit(Matrix<T> X)
    {
        if (X.Columns != NumFeatures)
            throw new ArgumentException($"Data has {X.Columns} features but expected {NumFeatures}.");

        // Get black box predictions
        var blackBoxPredictions = _blackBoxPredictFunction(X);

        // Fit linear surrogate: y = X * β + intercept
        FitLinearSurrogate(X, blackBoxPredictions);
    }

    /// <inheritdoc/>
    public SurrogateExplanation<T> ExplainGlobal(Matrix<T> data)
    {
        Fit(data);

        return new SurrogateExplanation<T>(
            coefficients: (_surrogateCoefficients ?? throw new InvalidOperationException("_surrogateCoefficients is null where it is required.")),
            intercept: _surrogateIntercept,
            fidelity: _fidelity,
            featureNames: _featureNames);
    }

    /// <summary>
    /// Uses the surrogate model to make predictions.
    /// </summary>
    /// <param name="X">Input features.</param>
    /// <returns>Surrogate model predictions.</returns>
    public Vector<T> PredictSurrogate(Matrix<T> X)
    {
        if (!IsFitted)
            throw new InvalidOperationException("Surrogate model has not been fitted. Call Fit() first.");

        if (X.Columns != NumFeatures)
            throw new ArgumentException($"Data has {X.Columns} features but expected {NumFeatures}.");

        var coefficients = _surrogateCoefficients ?? throw new InvalidOperationException("_surrogateCoefficients has not been initialized.");
        var engine = AiDotNetEngine.Current;
        var predictions = engine.MatrixVectorMultiply(X, coefficients.GetSubVector(0, NumFeatures));
        return engine.TensorAddScalar(predictions.AsTensor(), _surrogateIntercept).ToVector();
    }

    /// <summary>
    /// Compares the surrogate predictions with the black box predictions.
    /// </summary>
    /// <param name="X">Input features.</param>
    /// <returns>A tuple containing (surrogate predictions, black box predictions, R² fidelity).</returns>
    public (Vector<T> SurrogatePredictions, Vector<T> BlackBoxPredictions, T Fidelity) Compare(Matrix<T> X)
    {
        var surrogatePreds = PredictSurrogate(X);
        var blackBoxPreds = _blackBoxPredictFunction(X);

        if (blackBoxPreds.Length != surrogatePreds.Length)
            throw new InvalidOperationException($"Black box returned {blackBoxPreds.Length} predictions but expected {surrogatePreds.Length}.");

        var fidelity = ComputeR2(blackBoxPreds, surrogatePreds);

        return (surrogatePreds, blackBoxPreds, fidelity);
    }

    /// <summary>
    /// Fits a linear regression model to approximate the black box.
    /// </summary>
    private void FitLinearSurrogate(Matrix<T> X, Vector<T> y)
    {
        int n = X.Rows;
        int p = X.Columns;

        var engine = AiDotNetEngine.Current;
        var xDouble = Tensor<T>.FromRowMatrix(X).Cast<double>();
        var yDouble = y.AsTensor().Cast<double>();

        // Center the data
        var xMeansTensor = engine.ReduceMean(xDouble, new[] { 0 }, true);
        double yMean = engine.Mean(yDouble.ToVector());
        var xCentered = engine.TensorSubtract(xDouble, engine.TensorBroadcastTo(xMeansTensor, new[] { n, p }));
        var yCentered = engine.TensorSubtractScalar(yDouble, yMean).Reshape(new[] { n, 1 });

        // Compute X'X and X'y via engine matrix multiply
        var xCenteredT = engine.TensorTranspose(xCentered);
        var xtXFlat = engine.TensorMatMul(xCenteredT, xCentered).ToArray();
        var Xty = engine.TensorMatMul(xCenteredT, yCentered).ToArray();

        var XtX = new double[p, p];
        for (int j1 = 0; j1 < p; j1++)
        {
            int rowOff = j1 * p;
            for (int j2 = 0; j2 < p; j2++)
            {
                XtX[j1, j2] = xtXFlat[rowOff + j2];
            }
            XtX[j1, j1] += 1e-6;
        }

        // Solve for coefficients
        var beta = SolveLinearSystem(XtX, Xty);

        // Compute intercept
        var xMeansVec = xMeansTensor.Reshape(new[] { p }).ToVector();
        double intercept = yMean - engine.DotProduct(new Vector<double>(beta), xMeansVec);

        // Store results
        _surrogateCoefficients = new Tensor<double>(beta, new[] { p }).Cast<T>().ToVector();
        _surrogateIntercept = NumOps.FromDouble(intercept);

        // Compute fidelity (R²)
        var predictions = PredictSurrogate(X);
        _fidelity = ComputeR2(y, predictions);
    }

    private double[] SolveLinearSystem(double[,] A, double[] b)
    {
        int n = b.Length;
        var augmented = new double[n, n + 1];

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                augmented[i, j] = A[i, j];
            }
            augmented[i, n] = b[i];
        }

        // Forward elimination with partial pivoting
        for (int k = 0; k < n; k++)
        {
            int maxRow = k;
            for (int i = k + 1; i < n; i++)
            {
                if (Math.Abs(augmented[i, k]) > Math.Abs(augmented[maxRow, k]))
                {
                    maxRow = i;
                }
            }

            for (int j = k; j <= n; j++)
            {
                (augmented[k, j], augmented[maxRow, j]) = (augmented[maxRow, j], augmented[k, j]);
            }

            for (int i = k + 1; i < n; i++)
            {
                if (Math.Abs(augmented[k, k]) > 1e-10)
                {
                    double factor = augmented[i, k] / augmented[k, k];
                    for (int j = k; j <= n; j++)
                    {
                        augmented[i, j] -= factor * augmented[k, j];
                    }
                }
            }
        }

        // Back substitution
        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            x[i] = augmented[i, n];
            for (int j = i + 1; j < n; j++)
            {
                x[i] -= augmented[i, j] * x[j];
            }
            if (Math.Abs(augmented[i, i]) > 1e-10)
            {
                x[i] /= augmented[i, i];
            }
            else
            {
                // Near-singular matrix: throw exception to prevent silent failures
                throw new InvalidOperationException(
                    $"Near-singular matrix detected at index {i}. " +
                    "The surrogate model coefficients cannot be reliably computed. " +
                    "This may indicate multicollinearity in the features or insufficient data variation.");
            }
        }

        return x;
    }

    private T ComputeR2(Vector<T> actual, Vector<T> predicted)
    {
        int n = actual.Length;
        if (n == 0) return NumOps.Zero;

        var engine = AiDotNetEngine.Current;
        var actualTensor = actual.AsTensor();
        T mean = engine.TensorMean(actualTensor);
        // Both sums pre-scaled by the largest magnitude: R^2 is unchanged and Half squares cannot overflow
        var (ssRes, ssTot, negligible) = ExplainerTensorOps<T>.ScaledSumsOfSquares(
            engine.TensorSubtract(actualTensor, predicted.GetSubVector(0, n).AsTensor()), engine.TensorSubtractScalar(actualTensor, mean), 1e-10);

        if (negligible) return NumOps.Zero;
        return NumOps.Subtract(NumOps.One, NumOps.Divide(ssRes, ssTot));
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
/// Represents a global surrogate model explanation.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class SurrogateExplanation<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the coefficients of the linear surrogate model.
    /// </summary>
    public Vector<T> Coefficients { get; }

    /// <summary>
    /// Gets the intercept of the linear surrogate model.
    /// </summary>
    public T Intercept { get; }

    /// <summary>
    /// Gets the fidelity (R²) indicating how well the surrogate approximates the black box.
    /// </summary>
    public T Fidelity { get; }

    /// <summary>
    /// Gets the feature names, if available.
    /// </summary>
    public string[]? FeatureNames { get; }

    /// <summary>
    /// Gets the number of features.
    /// </summary>
    public int NumFeatures => Coefficients.Length;

    /// <summary>
    /// Initializes a new surrogate explanation.
    /// </summary>
    public SurrogateExplanation(
        Vector<T> coefficients,
        T intercept,
        T fidelity,
        string[]? featureNames = null)
    {
        Guard.NotNull(coefficients);
        Coefficients = coefficients;
        Intercept = intercept;
        Fidelity = fidelity;
        FeatureNames = featureNames;
    }

    /// <summary>
    /// Gets features sorted by absolute coefficient (most important first).
    /// </summary>
    public IEnumerable<(int Index, string? Name, T Weight)> GetSortedFeatures()
    {
        var values = Coefficients.ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(
            AiDotNetEngine.Current.TensorAbs(Tensor<T>.FromVector(Coefficients)));
        var result = new (int Index, string? Name, T Weight)[NumFeatures];
        int pos = 0;
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (idx < NumFeatures)
                result[pos++] = (idx, FeatureNames?[idx], values[idx]);
        }
        return result;
    }

    /// <summary>
    /// Gets the top N most important features according to the surrogate model.
    /// </summary>
    public IEnumerable<(int Index, string? Name, T Weight)> GetTopFeatures(int n)
    {
        return GetSortedFeatures().Take(n);
    }

    /// <summary>
    /// Returns a human-readable summary.
    /// </summary>
    public override string ToString()
    {
        var top = GetTopFeatures(10).ToList();
        var lines = new List<string>
        {
            $"Global Surrogate Explanation (Linear Model):",
            $"  Fidelity (R²): {Fidelity}",
            $"  Intercept: {Intercept}",
            $"  Feature Weights:"
        };

        var directions = ExplainerTensorOps<T>.SignPrefixes(top.Select(entry => entry.Weight));
        foreach (var ((index, name, weight), direction) in top.Zip(directions, (entry, prefix) => (entry, prefix)))
        {
            var featureLabel = name ?? $"Feature {index}";
            lines.Add($"    {featureLabel}: {direction}{weight}");
        }

        return string.Join(Environment.NewLine, lines);
    }
}
