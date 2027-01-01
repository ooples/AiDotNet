using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// Model-agnostic SHAP (SHapley Additive exPlanations) explainer using Kernel SHAP algorithm.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SHAP values come from game theory and answer the question:
/// "How much did each feature contribute to this specific prediction?"
///
/// Imagine you're splitting a restaurant bill fairly among friends based on what each person ordered.
/// SHAP does something similar - it fairly distributes the "credit" for a prediction among all input features.
///
/// Key properties of SHAP values:
/// - They sum up to the difference between the prediction and the average prediction
/// - Positive values mean the feature pushed the prediction higher
/// - Negative values mean the feature pushed the prediction lower
/// - The magnitude shows how important that feature was
///
/// This implementation uses Kernel SHAP, which works with ANY model by treating it as a black box.
/// </para>
/// </remarks>
public class SHAPExplainer<T> : ILocalExplainer<T, SHAPExplanation<T>>, IGlobalExplainer<T, GlobalSHAPExplanation<T>>, IGPUAcceleratedExplainer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly Func<Matrix<T>, Vector<T>> _predictFunction;
    private readonly Matrix<T> _backgroundData;
    private readonly int _nSamples;
    private readonly int? _randomState;
    private readonly T _baselineValue;
    private readonly string[]? _featureNames;
    private GPUExplainerHelper<T>? _gpuHelper;

    /// <inheritdoc/>
    public string MethodName => "KernelSHAP";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => true;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => true;

    /// <summary>
    /// Gets the baseline (expected) prediction value computed from background data.
    /// </summary>
    public T BaselineValue => _baselineValue;

    /// <summary>
    /// Gets the number of features being explained.
    /// </summary>
    public int NumFeatures => _backgroundData.Columns;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, SHAP computation can be
    /// significantly faster because coalition predictions are processed in parallel on the GPU.
    /// </para>
    /// </remarks>
    public bool IsGPUAccelerated => _gpuHelper?.IsGPUEnabled ?? false;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this method to enable GPU acceleration.
    /// Example:
    /// <code>
    /// var helper = GPUExplainerHelper&lt;double&gt;.CreateWithAutoDetect();
    /// explainer.SetGPUHelper(helper);
    /// </code>
    /// </para>
    /// </remarks>
    public void SetGPUHelper(GPUExplainerHelper<T>? helper)
    {
        _gpuHelper = helper;
    }

    /// <summary>
    /// Initializes a new SHAP explainer with a prediction function and background data.
    /// </summary>
    /// <param name="predictFunction">A function that takes input data and returns predictions.</param>
    /// <param name="backgroundData">Representative data used to compute expected values.</param>
    /// <param name="nSamples">Number of samples for Kernel SHAP approximation (default: 100).</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The background data represents "typical" inputs to your model.
    /// SHAP compares each prediction to what the model would predict on average for the background data.
    /// Using training data or a sample of it usually works well.
    ///
    /// More samples (nSamples) gives more accurate SHAP values but takes longer to compute.
    /// Start with 100 and increase if you need more precision.
    /// </para>
    /// </remarks>
    public SHAPExplainer(
        Func<Matrix<T>, Vector<T>> predictFunction,
        Matrix<T> backgroundData,
        int nSamples = 100,
        string[]? featureNames = null,
        int? randomState = null)
    {
        Guard.NotNull(predictFunction);
        _predictFunction = predictFunction;
        Guard.NotNull(backgroundData);
        _backgroundData = backgroundData;

        if (backgroundData.Rows == 0)
            throw new ArgumentException("Background data must have at least one row.", nameof(backgroundData));
        if (nSamples < 1)
            throw new ArgumentException("Number of samples must be at least 1.", nameof(nSamples));

        _nSamples = nSamples;
        _featureNames = featureNames;
        _randomState = randomState;

        // Compute baseline value (expected prediction on background data)
        var backgroundPredictions = _predictFunction(_backgroundData);
        _baselineValue = ComputeMean(backgroundPredictions);
    }

    /// <summary>
    /// Initializes a new SHAP explainer with a model that implements prediction.
    /// </summary>
    /// <typeparam name="TInput">The model's input type.</typeparam>
    /// <typeparam name="TOutput">The model's output type.</typeparam>
    /// <param name="model">The model to explain.</param>
    /// <param name="backgroundData">Representative data used to compute expected values.</param>
    /// <param name="nSamples">Number of samples for Kernel SHAP approximation.</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <param name="randomState">Random seed for reproducibility.</param>
    public static SHAPExplainer<T> FromModel<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        Matrix<T> backgroundData,
        int nSamples = 100,
        string[]? featureNames = null,
        int? randomState = null)
    {
        Func<Matrix<T>, Vector<T>> predictFunc = data =>
        {
            var input = ConvertToModelInput<TInput>(data);
            var output = model.Predict(input);
            return ConvertFromModelOutput<TOutput>(output);
        };

        return new SHAPExplainer<T>(predictFunc, backgroundData, nSamples, featureNames, randomState);
    }

    /// <inheritdoc/>
    public SHAPExplanation<T> Explain(Vector<T> instance)
    {
        if (instance.Length != NumFeatures)
            throw new ArgumentException($"Instance has {instance.Length} features but model expects {NumFeatures}.");

        var prediction = PredictSingle(instance);
        var shapValues = ComputeKernelSHAP(instance, prediction);

        return new SHAPExplanation<T>(
            shapValues: shapValues,
            baselineValue: _baselineValue,
            prediction: prediction,
            featureNames: _featureNames);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, batch explanations are computed
    /// in parallel, making it much faster to explain many instances at once.
    /// </para>
    /// </remarks>
    public SHAPExplanation<T>[] ExplainBatch(Matrix<T> instances)
    {
        var explanations = new SHAPExplanation<T>[instances.Rows];

        if (_gpuHelper != null && _gpuHelper.IsGPUEnabled && instances.Rows > 1)
        {
            // Use parallel processing for batch explanations
            Parallel.For(0, instances.Rows, new ParallelOptions
            {
                MaxDegreeOfParallelism = _gpuHelper.MaxParallelism
            }, i =>
            {
                var instance = instances.GetRow(i);
                explanations[i] = Explain(instance);
            });
        }
        else
        {
            for (int i = 0; i < instances.Rows; i++)
            {
                var instance = instances.GetRow(i);
                explanations[i] = Explain(instance);
            }
        }

        return explanations;
    }

    /// <inheritdoc/>
    public GlobalSHAPExplanation<T> ExplainGlobal(Matrix<T> data)
    {
        var localExplanations = ExplainBatch(data);
        return new GlobalSHAPExplanation<T>(localExplanations, _featureNames);
    }

    /// <summary>
    /// Computes SHAP values using the Kernel SHAP algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Kernel SHAP works by:
    /// 1. Sampling many "coalitions" (subsets of features)
    /// 2. For each coalition, computing the expected prediction when only those features are known
    /// 3. Using weighted linear regression to find the marginal contribution of each feature
    ///
    /// With GPU acceleration, step 2 is parallelized across all coalitions simultaneously.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Avoids per-coalition Tensor/Cast allocation when extracting scalar predictions to double[].")]
    private Vector<T> ComputeKernelSHAP(Vector<T> instance, T fullPrediction)
    {
        int numFeatures = instance.Length;
        double baseline = NumOps.ToDouble(_baselineValue);
        double fullValue = NumOps.ToDouble(fullPrediction);
        var shap = new double[numFeatures];
        if (numFeatures == 1)
        {
            shap[0] = fullValue - baseline;
            return FromDoubles(shap);
        }

        // Sampled coalitions with their Shapley kernel weights. The empty and the full coalition have infinite kernel
        // weight: they are not sampled but enforced exactly (Lundberg and Lee 2017; shap's KernelExplainer), as
        // v(empty) = E[f] and sum(phi) = f(x) - E[f].
        var (coalitions, weights) = SampleCoalitions(numFeatures);

        Vector<T> predictionsVector;
        if (_gpuHelper != null && _gpuHelper.IsGPUEnabled)
        {
            predictionsVector = _gpuHelper.ComputeCoalitionPredictions(
                _predictFunction, instance, coalitions, _backgroundData, _backgroundData.Rows);
        }
        else
        {
            predictionsVector = ComputeCoalitionPredictions(instance, coalitions);
        }

        var values = new double[predictionsVector.Length];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = NumOps.ToDouble(predictionsVector[i]);
        }

        var solved = SolveConstrainedKernelRegression(coalitions, values, weights, numFeatures, baseline, fullValue);
        return FromDoubles(solved);
    }

    /// <summary>
    /// The coalitions to evaluate and their kernel weights: every non-trivial coalition (exact Shapley values) when
    /// <c>2^M - 2</c> fits in the sample budget, otherwise <c>nSamples</c> uniform draws, each weighted by its Shapley
    /// kernel weight. A draw of the empty or the full coalition is redrawn (both are enforced exactly), so every
    /// sample is evidence: at least one non-trivial coalition is always evaluated.
    /// </summary>
    private (List<bool[]> Coalitions, List<double> Weights) SampleCoalitions(int numFeatures)
    {
        // Precompute Shapley kernel weights for all coalition sizes 1..numFeatures-1 once
        var kernelWeightsBySize = PrecomputeShapleyKernelWeights(numFeatures);

        if (numFeatures < 31 && (1L << numFeatures) - 2 <= _nSamples)
        {
            int count = (int)((1L << numFeatures) - 2);
            var coalitions = new List<bool[]>(count);
            var weights = new List<double>(count);
            for (long mask = 1; mask < (1L << numFeatures) - 1; mask++)
            {
                var coalition = new bool[numFeatures];
                int size = 0;
                for (int j = 0; j < numFeatures; j++)
                {
                    bool present = ((mask >> j) & 1) == 1;
                    coalition[j] = present;
                    if (present) size++;
                }

                coalitions.Add(coalition);
                weights.Add(kernelWeightsBySize[size]);
            }

            return (coalitions, weights);
        }

        var sampledCoalitions = new List<bool[]>(_nSamples);
        var sampledWeights = new List<double>(_nSamples);
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();
        for (int s = 0; s < _nSamples; s++)
        {
            // With M >= 2 features at most half of the uniform draws are trivial, so this terminates quickly.
            var coalition = new bool[numFeatures];
            int size;
            do
            {
                size = 0;
                for (int j = 0; j < numFeatures; j++)
                {
                    bool present = rand.NextDouble() > 0.5;
                    coalition[j] = present;
                    if (present) size++;
                }
            }
            while (size == 0 || size == numFeatures);

            sampledCoalitions.Add(coalition);
            sampledWeights.Add(kernelWeightsBySize[size]);
        }

        return (sampledCoalitions, sampledWeights);
    }

    private static double[] PrecomputeShapleyKernelWeights(int numFeatures)
    {
        var logFact = new double[numFeatures + 1];
        for (int i = 2; i <= numFeatures; i++)
        {
            logFact[i] = logFact[i - 1] + Math.Log(i);
        }

        var weights = new double[numFeatures + 1];
        weights[0] = double.MaxValue / 2;
        weights[numFeatures] = double.MaxValue / 2;
        double logMMinus1 = Math.Log(numFeatures - 1);
        double logFactM = logFact[numFeatures];
        for (int k = 1; k < numFeatures; k++)
        {
            double logBinom = logFactM - logFact[k] - logFact[numFeatures - k];
            double logWeight = logMMinus1 - logBinom - Math.Log(k) - Math.Log(numFeatures - k);
            weights[k] = Math.Exp(logWeight);
        }

        return weights;
    }

    /// <summary>
    /// The expected prediction of each coalition, marginalizing the absent features over every background row, the
    /// same rows <see cref="BaselineValue"/> averages, so the empty coalition predicts exactly the baseline.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Updates only changed columns in a single reusable Matrix<T> buffer per coalition without allocating masks or tensors.")]
    private Vector<T> ComputeCoalitionPredictions(Vector<T> instance, List<bool[]> coalitions)
    {
        int nBackground = _backgroundData.Rows;
        int numFeatures = NumFeatures;
        var maskedMatrix = _backgroundData.Clone();
        var currentState = new bool[numFeatures];

        var means = new T[coalitions.Count];
        for (int c = 0; c < coalitions.Count; c++)
        {
            var coalition = coalitions[c];
            for (int j = 0; j < numFeatures; j++)
            {
                bool wantInstance = coalition[j];
                if (wantInstance == currentState[j])
                    continue;

                if (wantInstance)
                {
                    T val = instance[j];
                    for (int r = 0; r < nBackground; r++)
                    {
                        maskedMatrix[r, j] = val;
                    }
                }
                else
                {
                    for (int r = 0; r < nBackground; r++)
                    {
                        maskedMatrix[r, j] = _backgroundData[r, j];
                    }
                }

                currentState[j] = wantInstance;
            }

            means[c] = ComputeMean(_predictFunction(maskedMatrix));
        }

        return new Vector<T>(means);
    }

    /// <summary>
    /// Kernel SHAP's weighted least squares with the efficiency constraint eliminated, as shap's KernelExplainer
    /// solves it: with <c>y_z = v(z) - E[f]</c> and <c>delta = f(x) - E[f]</c>, the last feature's value is
    /// <c>delta - sum of the others</c>, so <c>y_z - z_M delta = sum_{j &lt; M} (z_j - z_M) phi_j</c> is fitted with the
    /// sampled coalitions at their true kernel weights.
    /// </summary>
    private double[] SolveConstrainedKernelRegression(
        List<bool[]> coalitions,
        double[] values,
        List<double> weights,
        int numFeatures,
        double baseline,
        double fullValue)
    {
        int free = numFeatures - 1;
        double delta = fullValue - baseline;
        var XtWX = new double[free, free];
        var XtWy = new double[free];
        var row = new double[free];

        for (int i = 0; i < coalitions.Count; i++)
        {
            var z = coalitions[i];
            double last = z[free] ? 1.0 : 0.0;
            for (int j = 0; j < free; j++) row[j] = (z[j] ? 1.0 : 0.0) - last;
            double target = values[i] - baseline - last * delta;
            double w = weights[i];
            for (int j1 = 0; j1 < free; j1++)
            {
                double r1 = row[j1];
                if (r1 == 0) continue;
                double wx = w * r1;
                XtWy[j1] += wx * target;
                for (int j2 = j1; j2 < free; j2++)
                {
                    double r2 = row[j2];
                    if (r2 != 0) XtWX[j1, j2] += wx * r2;
                }
            }
        }

        for (int j1 = 0; j1 < free; j1++)
        {
            for (int j2 = j1 + 1; j2 < free; j2++)
            {
                XtWX[j2, j1] = XtWX[j1, j2];
            }
        }

        // The kernel weights shrink combinatorially with M and a small budget may not sample every direction, so the
        // normal equations are solved by their minimum-norm (pseudo-inverse) solution with an eigenvalue cutoff relative
        // to the largest eigenvalue: exact when the coalitions identify every feature, and zero (not noise divided by a
        // vanishing pivot) along a direction the samples never constrain.
        var phi = SolveMinimumNorm(XtWX, XtWy);
        var shap = new double[numFeatures];
        double sum = 0;
        for (int j = 0; j < free; j++)
        {
            shap[j] = phi[j];
            sum += phi[j];
        }

        shap[free] = delta - sum;
        return shap;
    }

    /// <summary>
    /// The minimum-norm solution of the symmetric positive semidefinite system <c>A x = b</c>: <c>x = sum over
    /// eigenpairs with lambda_i above 1e-12 lambda_max of (v_i . b / lambda_i) v_i</c>, from a cyclic Jacobi
    /// eigendecomposition.
    /// </summary>
    private static double[] SolveMinimumNorm(double[,] A, double[] b)
    {
        int n = b.Length;
        var a = (double[,])A.Clone();
        var v = new double[n, n];
        for (int i = 0; i < n; i++) v[i, i] = 1.0;

        for (int sweep = 0; sweep < 100; sweep++)
        {
            double off = 0, diag = 0;
            for (int p = 0; p < n; p++)
            {
                diag += a[p, p] * a[p, p];
                for (int q = p + 1; q < n; q++) off += a[p, q] * a[p, q];
            }

            if (off <= 1e-30 * Math.Max(diag, double.Epsilon)) break;

            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[p, q];
                    if (apq == 0.0) continue;
                    double theta = (a[q, q] - a[p, p]) / (2.0 * apq);
                    double t = Math.Sign(theta == 0 ? 1.0 : theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1.0));
                    double c = 1.0 / Math.Sqrt(t * t + 1.0), sn = t * c;
                    for (int k = 0; k < n; k++)
                    {
                        double akp = a[k, p], akq = a[k, q];
                        a[k, p] = c * akp - sn * akq;
                        a[k, q] = sn * akp + c * akq;
                    }

                    for (int k = 0; k < n; k++)
                    {
                        double apk = a[p, k], aqk = a[q, k];
                        a[p, k] = c * apk - sn * aqk;
                        a[q, k] = sn * apk + c * aqk;
                    }

                    for (int k = 0; k < n; k++)
                    {
                        double vkp = v[k, p], vkq = v[k, q];
                        v[k, p] = c * vkp - sn * vkq;
                        v[k, q] = sn * vkp + c * vkq;
                    }
                }
            }
        }

        double maxEigen = 0;
        for (int i = 0; i < n; i++) maxEigen = Math.Max(maxEigen, a[i, i]);
        double cutoff = maxEigen * 1e-12;
        var x = new double[n];
        if (!(maxEigen > 0)) return x;
        for (int i = 0; i < n; i++)
        {
            double lambda = a[i, i];
            if (!(lambda > cutoff)) continue;
            double projection = 0;
            for (int k = 0; k < n; k++) projection += v[k, i] * b[k];
            double coefficient = projection / lambda;
            for (int k = 0; k < n; k++) x[k] += coefficient * v[k, i];
        }

        return x;
    }

    [AiDotNet.Attributes.ScalarKernel("Direct double[] to Vector<T> conversion without intermediate Tensor<double> allocation.")]
    private static Vector<T> FromDoubles(double[] values)
    {
        var result = new T[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            result[i] = NumOps.FromDouble(values[i]);
        }
        return new Vector<T>(result);
    }

    private T PredictSingle(Vector<T> instance)
    {
        var matrix = new Matrix<T>(1, instance.Length);
        AiDotNetEngine.Current.SetRow(matrix, 0, instance);
        var predictions = _predictFunction(matrix);
        return predictions[0];
    }

    private T ComputeMean(Vector<T> values)
    {
        if (values.Length == 0)
            return NumOps.Zero;

        return AiDotNetEngine.Current.Mean(values);
    }

    /// <summary>
    /// Computes the exact Shapley kernel weight for a coalition of size k.
    /// </summary>
    /// <param name="numFeatures">Total number of features (M).</param>
    /// <param name="coalitionSize">Size of the coalition (k).</param>
    /// <returns>The Shapley kernel weight.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Shapley kernel weight ensures that the weighted
    /// linear regression correctly computes SHAP values. The formula is:
    ///
    /// π(k) = (M - 1) / (C(M, k) * k * (M - k))
    ///
    /// where C(M, k) is the binomial coefficient "M choose k".
    ///
    /// This weight is higher for coalitions near size 0 or M (which provide more
    /// information about individual feature contributions) and lower for coalitions
    /// near size M/2 (which are less informative).
    ///
    /// <b>Reference:</b> Lundberg &amp; Lee, "A Unified Approach to Interpreting Model Predictions" (2017)
    /// </para>
    /// </remarks>
    private static double ComputeShapleyKernelWeight(int numFeatures, int coalitionSize)
    {
        // Edge cases: empty and full coalitions get very high weight
        // because they define the base value and full prediction
        if (coalitionSize == 0 || coalitionSize == numFeatures)
        {
            return double.MaxValue / 2;
        }

        // Compute binomial coefficient C(M, k) using log to avoid overflow
        double logBinom = LogBinomial(numFeatures, coalitionSize);

        // Shapley kernel weight: (M - 1) / (C(M, k) * k * (M - k))
        // Using logs: log(weight) = log(M-1) - logBinom - log(k) - log(M-k)
        double logWeight = Math.Log(numFeatures - 1)
                         - logBinom
                         - Math.Log(coalitionSize)
                         - Math.Log(numFeatures - coalitionSize);

        return Math.Exp(logWeight);
    }

    /// <summary>
    /// Computes the natural logarithm of the binomial coefficient C(n, k).
    /// </summary>
    /// <param name="n">Total number of items.</param>
    /// <param name="k">Number of items to choose.</param>
    /// <returns>log(C(n, k))</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> We use logarithms to compute the binomial coefficient
    /// because directly computing C(n, k) = n! / (k! * (n-k)!) can overflow
    /// for large n. Using logs: log(C(n,k)) = log(n!) - log(k!) - log((n-k)!)
    ///
    /// We use the log-gamma function since log(n!) = log(Gamma(n+1)).
    /// </para>
    /// </remarks>
    private static double LogBinomial(int n, int k)
    {
        if (k < 0 || k > n)
            return double.NegativeInfinity;

        if (k == 0 || k == n)
            return 0.0;

        // log(C(n,k)) = log(n!) - log(k!) - log((n-k)!)
        // Using Stirling approximation for log-gamma where needed
        return LogFactorial(n) - LogFactorial(k) - LogFactorial(n - k);
    }

    /// <summary>
    /// Computes log(n!) using a simple approach for reasonable n values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For typical feature counts in ML (up to a few hundred),
    /// we can compute log(n!) = sum(log(i)) for i=1 to n directly.
    /// </para>
    /// </remarks>
    private static double LogFactorial(int n)
    {
        if (n <= 1)
            return 0.0;

        // For small n, compute directly
        double result = 0.0;
        for (int i = 2; i <= n; i++)
        {
            result += Math.Log(i);
        }
        return result;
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
