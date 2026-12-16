namespace AiDotNet.UncertaintyQuantification.Calibration;



/// <summary>
/// Implements temperature scaling for probability calibration.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Temperature scaling is a simple but effective way to calibrate neural network probabilities.
///
/// Neural networks often output probabilities that don't match reality:
/// - They might be overconfident: predicting 99% when accuracy is only 70%
/// - Or underconfident: predicting 60% when accuracy is actually 95%
///
/// Temperature scaling fixes this by dividing the network's logits (pre-softmax values) by a learned
/// temperature parameter before applying softmax:
/// - Temperature > 1: Makes predictions less confident (softer)
/// - Temperature &lt; 1: Makes predictions more confident (sharper)
/// - Temperature = 1: No change
///
/// This is calibrated on a held-out validation set to find the temperature that makes the predicted
/// probabilities match actual frequencies.
///
/// Example:
/// If a model predicts 80% confidence for 100 cases, and 80 of them are actually correct,
/// the model is well-calibrated. If only 60 are correct, the model needs calibration.
/// </para>
/// </remarks>
public class TemperatureScaling<T>
{
    private readonly INumericOperations<T> _numOps;

    private T _temperature;


    /// <summary>
    /// Gets or sets the temperature parameter.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This is the scaling factor applied to logits before softmax.
    /// It's learned from validation data to improve calibration.
    /// </remarks>
    public T Temperature
    {
        get => _temperature;
        set
        {
            if (_numOps.LessThanOrEquals(value, _numOps.Zero))
                throw new ArgumentException("Temperature must be positive");
            _temperature = value;
        }
    }

    /// <summary>
    /// Initializes a new instance of the TemperatureScaling class.
    /// </summary>
    /// <param name="initialTemperature">The initial temperature value (default: 1.0).</param>
    public TemperatureScaling(double initialTemperature = 1.0)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _temperature = _numOps.Zero;
        if (initialTemperature <= 0)
            throw new ArgumentOutOfRangeException(nameof(initialTemperature), "Initial temperature must be positive.");

        Temperature = _numOps.FromDouble(initialTemperature);
    }

    /// <summary>
    /// Applies temperature scaling to logits.
    /// </summary>
    /// <param name="logits">The input logits from the neural network.</param>
    /// <returns>The temperature-scaled logits.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This divides each logit by the temperature before you apply softmax.
    /// Use this during inference after calibrating the temperature on validation data.
    /// </remarks>
    public Tensor<T> ScaleLogits(Tensor<T> logits)
    {
        return AiDotNetEngine.Current.TensorDivideScalar(logits, _temperature);
    }

    /// <summary>
    /// Calibrates the temperature parameter using validation data.
    /// </summary>
    /// <param name="logits">The logits from the model for validation samples.</param>
    /// <param name="labels">The true labels for validation samples.</param>
    /// <param name="learningRate">Not used: the temperature is found by Newton's method on the convex NLL, which needs
    /// no step size. Kept for compatibility.</param>
    /// <param name="maxIterations">Safety cap on the Newton iterations (default: 100); the fit stops at convergence,
    /// normally within a few dozen.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This finds the best temperature value using a validation set.
    ///
    /// The process:
    /// 1. Try different temperature values
    /// 2. For each temperature, compute how well calibrated the predictions are
    /// 3. Choose the temperature that gives the best calibration (lowest negative log-likelihood)
    ///
    /// You should call this method once on a validation set (not your training or test set)
    /// before using the model for predictions.
    /// </para>
    /// </remarks>
    public void Calibrate(Matrix<T> logits, Vector<int> labels, double learningRate = 0.01, int maxIterations = 100)
    {
        if (logits.Rows != labels.Length)
            throw new ArgumentException("Number of logit samples must match number of labels");

        int n = logits.Rows;
        int k = logits.Columns;
        if (n == 0 || k == 0)
            return;

        _ = learningRate;

        // The fit is one-dimensional, so it runs in double on a single copy of the logits.
        var z = Tensor<T>.FromMatrix(logits).Cast<double>().AsSpan().ToArray();
        var y = labels.ToArray();
        for (int i = 0; i < n; i++)
        {
            if (y[i] < 0 || y[i] >= k)
                throw new ArgumentOutOfRangeException(nameof(labels), $"Label {y[i]} at index {i} is outside [0, {k}).");

            // softmax(beta z) and the NLL do not change when a row is shifted by a constant, so center each row: a large
            // common offset would otherwise cancel away the spread the derivatives are computed from.
            int row = i * k;
            double rowMean = 0;
            for (int c = 0; c < k; c++)
                rowMean += z[row + c];
            rowMean /= k;
            for (int c = 0; c < k; c++)
                z[row + c] -= rowMean;
        }

        // Minimize the mean NLL over beta = 1/T to convergence (Guo et al. 2017 use LBFGS). The NLL is convex in beta
        // (its second derivative is the mean variance of z under softmax(beta z)), so damped Newton converges from any
        // start; maxIterations is only a safety cap and learningRate is not needed.
        double beta = 1.0 / Math.Max(_numOps.ToDouble(_temperature), 1e-12);
        var (f, gradient, curvature) = NllInverseTemperature(z, y, n, k, beta);
        int iterations = Math.Max(1, maxIterations);
        for (int iter = 0; iter < iterations; iter++)
        {
            if (Math.Abs(gradient) < 1e-12)
                break;

            double direction = curvature > 1e-300 ? -gradient / curvature : -gradient;
            // A nearly flat curvature can give a Newton step far past beta = 0; start such a step at half of beta
            // instead, so the trial stays inside the domain and the backtracking has something to accept.
            double step = beta + direction > 0 ? 1.0 : 0.5 * beta / -direction;
            bool accepted = false;
            double newBeta = beta, newF = f, newGradient = gradient, newCurvature = curvature;
            for (int trial = 0; trial < 60; trial++)
            {
                newBeta = beta + step * direction;
                if (newBeta > 0)
                {
                    (newF, newGradient, newCurvature) = NllInverseTemperature(z, y, n, k, newBeta);
                    if (newF <= f + 1e-4 * step * direction * gradient)
                    {
                        accepted = true;
                        break;
                    }
                }

                step *= 0.5;
            }

            if (!accepted)
                break;

            bool converged = Math.Abs(newBeta - beta) <= 1e-12 * Math.Max(1.0, beta);
            beta = newBeta;
            f = newF;
            gradient = newGradient;
            curvature = newCurvature;
            if (converged)
                break;
        }

        // A temperature at or below 0.01 is clamped, as before
        _temperature = _numOps.FromDouble(Math.Max(1.0 / beta, 0.01));
    }

    /// <summary>
    /// Mean NLL of softmax(beta z) and its first and second derivatives with respect to beta = 1/T:
    /// NLL_i = logsumexp(beta z_i) - beta z_{i, y_i}, dNLL_i/dbeta = E_p[z_i] - z_{i, y_i}, d2NLL_i/dbeta2 = Var_p[z_i].
    /// </summary>
    private static (double Value, double Gradient, double Curvature) NllInverseTemperature(
        double[] z, int[] y, int n, int k, double beta)
    {
        double value = 0, gradient = 0, curvature = 0;
        for (int i = 0; i < n; i++)
        {
            int row = i * k;
            double max = double.NegativeInfinity;
            for (int c = 0; c < k; c++)
                max = Math.Max(max, beta * z[row + c]);

            double sumExp = 0, sumZ = 0;
            for (int c = 0; c < k; c++)
            {
                double e = Math.Exp(beta * z[row + c] - max);
                sumExp += e;
                sumZ += e * z[row + c];
            }

            double meanZ = sumZ / sumExp;

            // Two-pass variance: E[(z - E z)^2], not E[z^2] - (E z)^2, which cancels when the spread is small.
            double sumSq = 0;
            for (int c = 0; c < k; c++)
            {
                double d = z[row + c] - meanZ;
                sumSq += Math.Exp(beta * z[row + c] - max) * d * d;
            }

            double trueZ = z[row + y[i]];
            value += max + Math.Log(sumExp) - beta * trueZ;
            gradient += meanZ - trueZ;
            curvature += sumSq / sumExp;
        }

        return (value / n, gradient / n, curvature / n);
    }
}
