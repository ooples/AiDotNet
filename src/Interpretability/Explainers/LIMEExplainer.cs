using AiDotNet.Attributes;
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
    [AiDotNet.Attributes.ScalarKernel("Direct Vector<T> to double[] extraction avoids intermediate Tensor<double> allocation.")]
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

        // Get predictions for perturbed samples (row 0 is the instance itself)
        var rawPredictions = _predictFunction(perturbedData);
        var originalPrediction = rawPredictions[0];
        var predictions = new double[rawPredictions.Length];
        for (int i = 0; i < predictions.Length; i++)
        {
            predictions[i] = NumOps.ToDouble(rawPredictions[i]);
        }

        // Kernel weights from the standardized distance to the instance
        var weights = ComputeWeightsFlat(offsets, _nSamples, NumFeatures);

        // The weighted linear model of the prediction on the standardized feature offsets
        var (coefficients, intercept, r2) = FitWeightedLinearModel(offsets, _nSamples, NumFeatures, predictions, weights);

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
    [AiDotNet.Attributes.ScalarKernel("Generates perturbed samples directly into Matrix<T> and flat double[] offsets without intermediate Tensor allocation.")]
    private (Matrix<T> Data, double[] Offsets) GeneratePerturbedSamples(Vector<T> instance, Random rand)
    {
        int numFeatures = NumFeatures;
        var x = new double[numFeatures];
        var samples = new Matrix<T>(_nSamples, numFeatures);
        var offsets = new double[_nSamples * numFeatures];

        // Row 0 is the instance itself, exactly: a double round trip would round a wide T (decimal) value.
        for (int j = 0; j < numFeatures; j++)
        {
            T val = instance[j];
            samples[0, j] = val;
            x[j] = NumOps.ToDouble(val);
        }

        var stdDevs = _featureStdDevs;
        for (int i = 1; i < _nSamples; i++)
        {
            int rowOffset = i * numFeatures;
            for (int j = 0; j < numFeatures; j++)
            {
                double stdDev = stdDevs != null ? stdDevs[j] : 1.0;
                double offset = SampleGaussian(rand);
                offsets[rowOffset + j] = offset;
                samples[i, j] = NumOps.FromDouble(x[j] + offset * stdDev);
            }
        }

        return (samples, offsets);
    }

    /// <summary>
    /// LIME's exponential kernel <c>sqrt(exp(-d^2 / width^2))</c> on the Euclidean distance d of the standardized
    /// offsets, with width <c>kernelWidth * sqrt(M)</c> (lime_tabular's default width is <c>0.75 * sqrt(M)</c>).
    /// Retained for reflection-based unit test compatibility (<c>LIME_SampleWeights_UseLimeKernel</c>).
    /// </summary>
    private double[] ComputeWeights(double[,] offsets)
    {
        int n = offsets.GetLength(0);
        int numFeatures = offsets.GetLength(1);
        double invTwoWidth2 = -1.0 / (2.0 * _kernelWidth * _kernelWidth * numFeatures);
        var weights = new double[n];
        for (int i = 0; i < n; i++)
        {
            double d2 = 0;
            for (int j = 0; j < numFeatures; j++)
            {
                double v = offsets[i, j];
                d2 += v * v;
            }
            weights[i] = Math.Exp(d2 * invTwoWidth2);
        }

        return weights;
    }

    private double[] ComputeWeightsFlat(double[] offsets, int n, int numFeatures)
    {
        double invTwoWidth2 = -1.0 / (2.0 * _kernelWidth * _kernelWidth * numFeatures);
        var weights = new double[n];
        for (int i = 0; i < n; i++)
        {
            int rowOffset = i * numFeatures;
            double d2 = 0;
            for (int j = 0; j < numFeatures; j++)
            {
                double v = offsets[rowOffset + j];
                d2 += v * v;
            }
            weights[i] = Math.Exp(d2 * invTwoWidth2);
        }

        return weights;
    }

    /// <summary>
    /// Weighted least squares with an intercept (a 1e-6 ridge on the coefficients only for conditioning) and the
    /// weighted R^2 of the fit.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Direct double[] to Vector<T> conversion without intermediate Tensor<double> allocation.")]
    private (Vector<T> Coefficients, T Intercept, T R2) FitWeightedLinearModel(double[] X, int n, int p, double[] y, double[] w)
    {
        int dim = p + 1;
        var XtWX = new double[dim * dim];
        var XtWy = new double[dim];

        for (int i = 0; i < n; i++)
        {
            int rowOffset = i * p;
            double wi = w[i];
            double yi = y[i];
            double wiy = wi * yi;

            XtWy[0] += wiy;
            XtWX[0] += wi;

            for (int j = 0; j < p; j++)
            {
                double xj = X[rowOffset + j];
                double wxj = wi * xj;
                XtWX[j + 1] += wxj;
                XtWy[j + 1] += wxj * yi;
            }

            for (int j1 = 0; j1 < p; j1++)
            {
                double wx1 = wi * X[rowOffset + j1];
                int matRow = (j1 + 1) * dim;
                for (int j2 = j1; j2 < p; j2++)
                {
                    XtWX[matRow + j2 + 1] += wx1 * X[rowOffset + j2];
                }
            }
        }

        // Mirror symmetric upper triangle to lower triangle
        for (int j1 = 0; j1 < dim; j1++)
        {
            int row1 = j1 * dim;
            for (int j2 = j1 + 1; j2 < dim; j2++)
            {
                XtWX[j2 * dim + j1] = XtWX[row1 + j2];
            }
        }

        for (int j = 1; j < dim; j++) XtWX[j * dim + j] += 1e-6;
        var beta = SolveLinearSystem(XtWX, XtWy, dim);

        double weightSum = 0, weightedMean = 0;
        for (int i = 0; i < n; i++)
        {
            weightSum += w[i];
            weightedMean += w[i] * y[i];
        }

        weightedMean = weightSum > 0 ? weightedMean / weightSum : 0;
        double ssRes = 0, ssTot = 0;
        double beta0 = beta[0];
        for (int i = 0; i < n; i++)
        {
            int rowOffset = i * p;
            double yPred = beta0;
            for (int j = 0; j < p; j++) yPred += beta[j + 1] * X[rowOffset + j];
            double residual = y[i] - yPred;
            double diffMean = y[i] - weightedMean;
            ssRes += w[i] * residual * residual;
            ssTot += w[i] * diffMean * diffMean;
        }

        var coeffArr = new T[p];
        for (int j = 0; j < p; j++)
        {
            coeffArr[j] = NumOps.FromDouble(beta[j + 1]);
        }

        double r2 = ssTot > 1e-10 ? 1 - ssRes / ssTot : 0.0;
        return (new Vector<T>(coeffArr), NumOps.FromDouble(beta0), NumOps.FromDouble(r2));
    }

    private static double[] SolveLinearSystem(double[] A, double[] b, int n)
    {
        int stride = n + 1;
        var augmented = new double[n * stride];

        for (int i = 0; i < n; i++)
        {
            Array.Copy(A, i * n, augmented, i * stride, n);
            augmented[i * stride + n] = b[i];
        }

        // Forward elimination with partial pivoting
        for (int k = 0; k < n; k++)
        {
            int maxRow = k;
            double maxVal = Math.Abs(augmented[k * stride + k]);
            for (int i = k + 1; i < n; i++)
            {
                double val = Math.Abs(augmented[i * stride + k]);
                if (val > maxVal)
                {
                    maxVal = val;
                    maxRow = i;
                }
            }

            if (maxRow != k)
            {
                int rowK = k * stride;
                int rowMax = maxRow * stride;
                for (int j = k; j <= n; j++)
                {
                    (augmented[rowK + j], augmented[rowMax + j]) = (augmented[rowMax + j], augmented[rowK + j]);
                }
            }

            double pivot = augmented[k * stride + k];
            if (Math.Abs(pivot) > 1e-10)
            {
                int rowK = k * stride;
                for (int i = k + 1; i < n; i++)
                {
                    int rowI = i * stride;
                    double factor = augmented[rowI + k] / pivot;
                    for (int j = k; j <= n; j++)
                    {
                        augmented[rowI + j] -= factor * augmented[rowK + j];
                    }
                }
            }
        }

        // Back substitution
        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            int rowI = i * stride;
            double sum = augmented[rowI + n];
            for (int j = i + 1; j < n; j++)
            {
                sum -= augmented[rowI + j] * x[j];
            }
            double diag = augmented[rowI + i];
            if (Math.Abs(diag) > 1e-10)
            {
                x[i] = sum / diag;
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
        var coeffs = Coefficients.ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(
            AiDotNetEngine.Current.TensorAbs(Tensor<T>.FromVector(Coefficients)));
        var result = new (int Index, string? Name, T Weight)[NumFeatures];
        int pos = 0;
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (idx < NumFeatures)
                result[pos++] = (idx, FeatureNames?[idx], coeffs[idx]);
        }
        return result;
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
