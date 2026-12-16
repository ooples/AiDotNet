using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Model-agnostic LIME (Local Interpretable Model-agnostic Explanations) explainer.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> LIME explains individual predictions by building a simple,
/// interpretable model (like linear regression) that approximates the complex model
/// locally around the prediction you want to understand.
///
/// How it works:
/// 1. Generate perturbed samples near your instance (slightly modified versions)
/// 2. Get the complex model's predictions for these samples
/// 3. Fit a simple linear model to these nearby predictions
/// 4. The linear model's coefficients show which features matter most
///
/// Think of it like zooming in on a curvy road - if you zoom in enough,
/// even a curved road looks straight. LIME zooms in on your prediction
/// and fits a "straight line" (linear model) to explain it.
/// </para>
/// </remarks>
public class LIMEExplainer<T> : ILocalExplainer<T, LIMEExplanationResult<T>>, IGPUAcceleratedExplainer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Matrix<T>, Vector<T>> _predictFunction;
    private readonly int _nSamples;
    private readonly double _kernelWidth;
    private readonly int? _randomState;
    private readonly string[]? _featureNames;
    private readonly double[]? _featureStdDevs;
    private GPUExplainerHelper<T>? _gpuHelper;

    /// <inheritdoc/>
    public string MethodName => "LIME";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => true;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => false;

    /// <summary>
    /// Gets the number of features being explained.
    /// </summary>
    public int NumFeatures { get; }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, LIME computes predictions
    /// for all perturbed samples in parallel, significantly speeding up explanation generation.
    /// </para>
    /// </remarks>
    public bool IsGPUAccelerated => _gpuHelper?.IsGPUEnabled ?? false;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this method to enable GPU acceleration for sample processing.
    /// </para>
    /// </remarks>
    public void SetGPUHelper(GPUExplainerHelper<T>? helper)
    {
        _gpuHelper = helper;
    }

    /// <summary>
    /// Initializes a new LIME explainer.
    /// </summary>
    /// <param name="predictFunction">A function that takes input data and returns predictions.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="nSamples">Number of perturbed samples to generate (default: 500).</param>
    /// <param name="kernelWidth">Width of the exponential kernel for weighting samples, in units of sqrt(numFeatures) standardized distance (default: 0.75, lime_tabular's 0.75 * sqrt(M)).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="featureStdDevs">Standard deviations for perturbing features (default: 1.0 for all). Each coefficient is the local effect of a one standard deviation change of its feature.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - <b>nSamples</b>: More samples = more accurate but slower. Start with 500.
    /// - <b>kernelWidth</b>: Controls how "local" the explanation is. Smaller = more local.
    /// - <b>featureStdDevs</b>: How much to perturb each feature. Use feature scales from your data.
    /// </para>
    /// </remarks>
    public LIMEExplainer(
        Func<Matrix<T>, Vector<T>> predictFunction,
        int numFeatures,
        int nSamples = 500,
        double kernelWidth = 0.75,
        string[]? featureNames = null,
        double[]? featureStdDevs = null,
        int? randomState = null)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;

        if (numFeatures < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(numFeatures));
        if (nSamples < 1)
            throw new ArgumentException("Number of samples must be at least 1.", nameof(nSamples));
        if (kernelWidth <= 0)
            throw new ArgumentException("Kernel width must be positive.", nameof(kernelWidth));
        if (featureNames != null && featureNames.Length != numFeatures)
            throw new ArgumentException($"featureNames length ({featureNames.Length}) must match numFeatures ({numFeatures}).", nameof(featureNames));
        if (featureStdDevs != null && featureStdDevs.Length != numFeatures)
            throw new ArgumentException($"featureStdDevs length ({featureStdDevs.Length}) must match numFeatures ({numFeatures}).", nameof(featureStdDevs));

        NumFeatures = numFeatures;
        _nSamples = nSamples;
        _kernelWidth = kernelWidth;
        _featureNames = featureNames;
        _featureStdDevs = featureStdDevs;
        _randomState = randomState;
    }

    /// <summary>
    /// Creates a LIME explainer from a model.
    /// </summary>
    public static LIMEExplainer<T> FromModel<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        int numFeatures,
        int nSamples = 500,
        double kernelWidth = 0.75,
        string[]? featureNames = null,
        double[]? featureStdDevs = null,
        int? randomState = null)
    {
        Func<Matrix<T>, Vector<T>> predictFunc = data =>
        {
            var input = ConvertToModelInput<TInput>(data);
            var output = model.Predict(input);
            return ConvertFromModelOutput<TOutput>(output);
        };

        return new LIMEExplainer<T>(predictFunc, numFeatures, nSamples, kernelWidth,
            featureNames, featureStdDevs, randomState);
    }

    /// <inheritdoc/>
    public LIMEExplanationResult<T> Explain(Vector<T> instance)
    {
        if (instance.Length != NumFeatures)
            throw new ArgumentException($"Instance has {instance.Length} features but explainer expects {NumFeatures}.");

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        // Samples around the instance (lime_tabular's sample_around_instance): every feature is the instance's value
        // plus Gaussian noise of that feature's standard deviation; the first sample is the instance itself.
        var (perturbedData, offsets) = GeneratePerturbedSamples(instance, rand);

        // Get predictions for perturbed samples
        double[] predictions = _predictFunction(perturbedData).AsTensor().Cast<double>().ToArray();

        // Kernel weights from the standardized distance to the instance
        var weights = ComputeWeights(offsets);

        // The weighted linear model of the prediction on the standardized feature offsets
        var (coefficients, intercept, r2) = FitWeightedLinearModel(offsets, predictions, weights);

        // Get original prediction
        var originalPrediction = PredictSingle(instance);

        return new LIMEExplanationResult<T>(
            coefficients: coefficients,
            intercept: intercept,
            prediction: originalPrediction,
            localR2: r2,
            featureNames: _featureNames);
    }

    /// <inheritdoc/>
    public LIMEExplanationResult<T>[] ExplainBatch(Matrix<T> instances)
    {
        var explanations = new LIMEExplanationResult<T>[instances.Rows];
        for (int i = 0; i < instances.Rows; i++)
        {
            explanations[i] = Explain(instances.GetRow(i));
        }
        return explanations;
    }

    /// <summary>
    /// Samples around the instance: row 0 is the instance, every other row draws each feature as
    /// <c>x_j + N(0, 1) * std_j</c>. Returns the samples and their standardized offsets <c>(z - x) / std</c>.
    /// </summary>
    /// <remarks>
    /// The explanation regresses the predictions on these offsets, as lime_tabular does with
    /// <c>sample_around_instance=True</c> and continuous features: each coefficient is the local effect of a one
    /// standard deviation change of its feature (the slope times the standard deviation). Regressing on whether each
    /// feature was perturbed instead, with the perturbation centered on the instance's own value, made the expected
    /// effect of every feature zero for a locally linear model, so the coefficients measured only noise.
    /// </remarks>
    private (Matrix<T> Data, double[,] Offsets) GeneratePerturbedSamples(Vector<T> instance, Random rand)
    {
        int numFeatures = NumFeatures;
        double[] x = instance.AsTensor().Cast<double>().ToArray();
        var data = new double[_nSamples * numFeatures];
        var offsets = new double[_nSamples, numFeatures];
        Array.Copy(x, 0, data, 0, numFeatures);

        for (int i = 1; i < _nSamples; i++)
        {
            for (int j = 0; j < numFeatures; j++)
            {
                double stdDev = _featureStdDevs?[j] ?? 1.0;
                double offset = SampleGaussian(rand);
                offsets[i, j] = offset;
                data[i * numFeatures + j] = x[j] + offset * stdDev;
            }
        }

        var samples = new Tensor<double>(data, new[] { _nSamples, numFeatures }).Cast<T>().ToMatrix();

        // Row 0 is the instance itself, exactly: a double round trip would round a wide T (decimal) value.
        AiDotNetEngine.Current.SetRow(samples, 0, instance.GetSubVector(0, numFeatures));
        return (samples, offsets);
    }

    /// <summary>
    /// LIME's exponential kernel <c>sqrt(exp(-d^2 / width^2))</c> on the Euclidean distance d of the standardized
    /// offsets, with width <c>kernelWidth * sqrt(M)</c> (lime_tabular's default width is <c>0.75 * sqrt(M)</c>).
    /// </summary>
    private double[] ComputeWeights(double[,] offsets)
    {
        int n = offsets.GetLength(0), numFeatures = offsets.GetLength(1);
        double width2 = _kernelWidth * _kernelWidth * numFeatures;
        var weights = new double[n];
        for (int i = 0; i < n; i++)
        {
            double d2 = 0;
            for (int j = 0; j < numFeatures; j++) d2 += offsets[i, j] * offsets[i, j];
            weights[i] = Math.Exp(-d2 / (2.0 * width2));
        }

        return weights;
    }

    /// <summary>
    /// Weighted least squares with an intercept (a 1e-6 ridge on the coefficients only for conditioning) and the
    /// weighted R^2 of the fit.
    /// </summary>
    private (Vector<T> Coefficients, T Intercept, T R2) FitWeightedLinearModel(double[,] X, double[] y, double[] w)
    {
        int n = X.GetLength(0);
        int p = X.GetLength(1);
        var XtWX = new double[p + 1, p + 1];
        var XtWy = new double[p + 1];
        var row = new double[p + 1];

        for (int i = 0; i < n; i++)
        {
            row[0] = 1.0;
            for (int j = 0; j < p; j++) row[j + 1] = X[i, j];
            for (int j1 = 0; j1 <= p; j1++)
            {
                double wx = w[i] * row[j1];
                XtWy[j1] += wx * y[i];
                for (int j2 = 0; j2 <= p; j2++) XtWX[j1, j2] += wx * row[j2];
            }
        }

        for (int j = 1; j <= p; j++) XtWX[j, j] += 1e-6;
        var beta = SolveLinearSystem(XtWX, XtWy);

        double weightSum = 0, weightedMean = 0;
        for (int i = 0; i < n; i++)
        {
            weightSum += w[i];
            weightedMean += w[i] * y[i];
        }

        weightedMean = weightSum > 0 ? weightedMean / weightSum : 0;
        double ssRes = 0, ssTot = 0;
        for (int i = 0; i < n; i++)
        {
            double yPred = beta[0];
            for (int j = 0; j < p; j++) yPred += beta[j + 1] * X[i, j];
            double residual = y[i] - yPred;
            ssRes += w[i] * residual * residual;
            ssTot += w[i] * (y[i] - weightedMean) * (y[i] - weightedMean);
        }

        var coefficients = new double[p];
        Array.Copy(beta, 1, coefficients, 0, p);
        double r2 = ssTot > 1e-10 ? 1 - ssRes / ssTot : 0.0;
        var tail = new Tensor<double>(new[] { beta[0], r2 }, new[] { 2 }).Cast<T>().ToArray();
        return (new Vector<T>(new Tensor<double>(coefficients, new[] { p }).Cast<T>().ToArray()), tail[0], tail[1]);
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
                // Near-singular matrix: set to NaN to indicate unreliable result
                x[i] = double.NaN;
            }
        }

        return x;
    }

    private double SampleGaussian(Random rand)
    {
        // Guard against u1 == 0 which would cause Log(0) = -Infinity and result in NaN
        double u1;
        do { u1 = rand.NextDouble(); } while (u1 == 0);
        double u2 = rand.NextDouble();
        return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
    }

    private T PredictSingle(Vector<T> instance)
    {
        var predictions = _predictFunction(ExplainerTensorOps<T>.RowMatrix(instance));
        return predictions[0];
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
/// Represents a LIME explanation result.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class LIMEExplanationResult<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the coefficients of the local linear model (feature weights).
    /// </summary>
    public Vector<T> Coefficients { get; }

    /// <summary>
    /// Gets the intercept of the local linear model.
    /// </summary>
    public T Intercept { get; }

    /// <summary>
    /// Gets the original prediction being explained.
    /// </summary>
    public T Prediction { get; }

    /// <summary>
    /// Gets the R² score of the local linear model (how well it fits locally).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> R² close to 1.0 means the simple linear model explains
    /// the complex model well in this local region. Low R² means the model behavior
    /// is harder to approximate with a linear model locally.
    /// </para>
    /// </remarks>
    public T LocalR2 { get; }

    /// <summary>
    /// Gets the feature names, if available.
    /// </summary>
    public string[]? FeatureNames { get; }

    /// <summary>
    /// Gets the number of features.
    /// </summary>
    public int NumFeatures => Coefficients.Length;

    /// <summary>
    /// Initializes a new LIME explanation result.
    /// </summary>
    public LIMEExplanationResult(
        Vector<T> coefficients,
        T intercept,
        T prediction,
        T localR2,
        string[]? featureNames = null)
    {
        Guard.NotNull(coefficients);
        Coefficients = coefficients;
        Intercept = intercept;
        Prediction = prediction;
        LocalR2 = localR2;
        FeatureNames = featureNames;
    }

    /// <summary>
    /// Gets features sorted by absolute coefficient (most important first).
    /// </summary>
    public IEnumerable<(int Index, string? Name, T Weight)> GetSortedFeatures()
    {
        return Enumerable.Range(0, NumFeatures)
            .Select(i => (
                Index: i,
                Name: FeatureNames?[i],
                Weight: Coefficients[i]))
            .OrderByDescending(x => Math.Abs(NumOps.ToDouble(x.Weight)));
    }

    /// <summary>
    /// Gets the top N most important features.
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
        var top = GetTopFeatures(5).ToList();
        var lines = new List<string>
        {
            $"LIME Explanation:",
            $"  Prediction: {Prediction}",
            $"  Local R²: {LocalR2}",
            $"  Intercept: {Intercept}",
            $"  Top contributing features:"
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
