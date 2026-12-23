using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a negative binomial regression model for count data that may exhibit overdispersion.
/// </summary>
/// <remarks>
/// <para>
/// Negative binomial regression is a type of generalized linear model used for modeling count data when the variance
/// exceeds the mean (overdispersion), which violates the assumption of Poisson regression. It extends Poisson regression
/// by adding a dispersion parameter that accounts for the extra variance in the data. The model uses a log link function
/// to ensure that predictions are always positive, as required for count data.
/// </para>
/// <para><b>For Beginners:</b> Negative binomial regression is a special model for predicting counts when your data shows more variation than expected.
/// 
/// Think of it like predicting the number of customer service calls a business receives each day:
/// - A simple model might assume consistent variation around the average (Poisson model)
/// - But real data often shows much more variation - some days have way more calls than expected
/// - Negative binomial regression handles this "extra randomness" by including a special adjustment (dispersion parameter)
/// 
/// For example, the model might predict that a business receives 15 calls per day on average, but also accounts for the fact
/// that some days might have 5 calls while others have 40, which is more extreme variation than simpler models would expect.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a negative binomial regression for overdispersed count data
/// var options = new NegativeBinomialRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, count targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2, 5, 12, 28, 45 });
///
/// // Train with log link and dispersion parameter estimation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NegativeBinomialRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict count for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Generalized Linear Models", "https://doi.org/10.1007/978-1-4899-3242-6")]
public partial class NegativeBinomialRegression<T> : RegressionBase<T>, ITrainingNoticeSource
{
    /// <summary>
    /// The dispersion parameter that accounts for overdispersion in the data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The dispersion parameter captures the degree to which the variance in the data exceeds the mean. A value of 1
    /// indicates no overdispersion (equivalent to Poisson regression), while larger values indicate increasing levels
    /// of overdispersion.
    /// </para>
    /// <para><b>For Beginners:</b> This is the "extra randomness adjuster" in the model.
    /// 
    /// The dispersion parameter:
    /// - Measures how much extra variation exists in your data beyond what's expected
    /// - A value of 1 means normal variation (like a Poisson distribution)
    /// - Larger values mean more extreme ups and downs in your data
    /// 
    /// It's like a dial that adjusts how much random fluctuation the model expects - higher values tell the model
    /// that large deviations from the average are normal for this data.
    /// </para>
    /// </remarks>

    private T _dispersion;


    /// <summary>
    /// The configuration options for the negative binomial regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the behavior of the negative binomial regression algorithm during training, including
    /// parameters such as the maximum number of iterations, convergence tolerance, and the matrix decomposition method
    /// used for solving the linear system.
    /// </para>
    /// <para><b>For Beginners:</b> These are the settings that control how the model learns.
    /// 
    /// Key settings include:
    /// - How many attempts (iterations) the model makes to improve itself
    /// - How precise the model needs to be before it stops training
    /// - What mathematical method to use for calculations
    /// 
    /// These settings affect how quickly the model trains and how accurate it becomes.
    /// </para>
    /// </remarks>
    private readonly NegativeBinomialRegressionOptions<T> _options;

    /// <summary>
    /// Initializes a new instance of the <see cref="NegativeBinomialRegression{T}"/> class with optional custom options and regularization.
    /// </summary>
    /// <param name="options">Custom options for the negative binomial regression algorithm. If null, default options are used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization is applied.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new negative binomial regression model with the specified options and regularization.
    /// If no options are provided, default values are used. Regularization helps prevent overfitting by penalizing
    /// large coefficient values. The dispersion parameter is initially set to 1, which is equivalent to a Poisson model.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new negative binomial regression model with your chosen settings.
    /// 
    /// When creating the model:
    /// - You can provide custom settings (options) or use the defaults
    /// - You can add regularization, which helps prevent the model from memorizing the training data
    /// - The model starts with a dispersion value of 1 (standard amount of randomness)
    /// 
    /// The model will adjust the dispersion parameter during training based on the actual variation in your data.
    /// </para>
    /// </remarks>

    private T _yShift;

    private const string ReleasedModelNotice =
        "This negative binomial model was saved by AiDotNet 0.237.1 or earlier. As in that release, Predict returns the " +
        "logarithm of the expected count. A newly trained model returns the expected count itself.";

    // Set when a file of those releases was loaded; such a file says nothing about it.
    private bool _predictsLinearly;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("NegativeBinomialRegression._predictsLinearly", () =>
        {
            _predictsLinearly = true;
            System.Diagnostics.Trace.TraceWarning(ReleasedModelNotice);
        });
    }

    /// <summary>Says after loading a file of release 0.237.1 or earlier that its predictions are logarithms.</summary>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices
        => _predictsLinearly ? new[] { ReleasedModelNotice } : Array.Empty<string>();

    public NegativeBinomialRegression(NegativeBinomialRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _yShift = NumOps.Zero;
        _options = options ?? new NegativeBinomialRegressionOptions<T>();
        _dispersion = NumOps.One;
    }

    /// <summary>
    /// Trains the negative binomial regression model using the provided features and target values.
    /// </summary>
    /// <param name="X">The feature matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target vector containing the count values to predict.</param>
    /// <exception cref="ArgumentException">Thrown when the number of rows in X does not match the length of y.</exception>
    /// <remarks>
    /// <para>
    /// This method trains the negative binomial regression model using iteratively reweighted least squares (IRLS),
    /// which is a form of Fisher scoring. It iteratively updates the coefficients by solving a weighted least squares
    /// problem until convergence. After finding the optimal coefficients, it updates the dispersion parameter to account
    /// for the observed variance in the data.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the model learns from your data.
    /// 
    /// During training:
    /// 1. The model starts with initial guesses for the coefficients
    /// 2. It calculates predictions based on current coefficients
    /// 3. It computes how much to adjust each coefficient to improve predictions
    /// 4. It updates the coefficients and checks if they've stabilized
    /// 5. Steps 2-4 repeat until the changes become very small or a maximum number of iterations is reached
    /// 6. Finally, it calculates the dispersion parameter to account for extra variation in the data
    /// 
    /// This process finds the best coefficients for predicting count data while accounting for
    /// the extra randomness that's often present in real-world counts.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> X, Vector<T> y)
    {
        if (X.Rows != y.Length)
            throw new ArgumentException("The number of rows in X must match the length of y.");
        TrainingFeatureCount = X.Columns;

        // Counts are non-negative; zero is the most common count of all. This used to shift the target by
        // |min| + 1 whenever it contained a zero, which fitted log(mu + 1) instead of log(mu).
        if (y.Length > 0)
        {
            T smallest = Engine.TensorMinValue(Tensor<T>.FromVector(y));
            if (!NumOps.GreaterThanOrEquals(smallest, NumOps.Zero))
            {
                throw new ArgumentException(
                    $"Negative binomial regression requires non-negative counts. Found value {NumOps.ToDouble(smallest)}.",
                    nameof(y));
            }
        }

        _yShift = NumOps.Zero;
        _predictsLinearly = false;
        InitializeCoefficients(X.Columns);
        T meanY = NumOps.Divide(Engine.Sum(y), NumOps.FromDouble(y.Length));
        T meanFloor = NumOps.FromDouble(1e-10);
        Intercept = NumOps.Log(NumOps.GreaterThan(meanY, meanFloor) ? meanY : meanFloor);
        var xWithIntercept = X.AddColumn(Vector<T>.CreateDefault(X.Rows, NumOps.One));

        // Joint maximum likelihood of the coefficients and the overdispersion alpha (NB2: Var = mu + alpha mu^2;
        // Lawless 1987, statsmodels' NegativeBinomial). Coordinate ascent: IRLS for the coefficients at fixed
        // alpha, then Newton for alpha at fixed means, until neither moves. The model used to run IRLS once at
        // its initial dispersion and then set the dispersion from a Pearson ratio, which is not the MLE.
        _dispersion = NumOps.One;
        for (int outer = 0; outer < _options.MaxIterations; outer++)
        {
            int steps = FitCoefficientsAtFixedDispersion(X, xWithIntercept, y);
            if (UpdateDispersion(X, y) && steps <= 1)
            {
                break;
            }
        }
    }

    /// <summary>
    /// Sets the dispersion to its maximum-likelihood value for the current coefficients and reports whether it
    /// moved by less than the tolerance (on the log scale).
    /// </summary>
    private bool UpdateDispersion(Matrix<T> X, Vector<T> y)
    {
        double previous = NumOps.ToDouble(_dispersion);
        double next = EstimateDispersionMle(y, PredictMeans(X), previous);
        _dispersion = NumOps.FromDouble(next);
        return Math.Abs(Math.Log(next) - Math.Log(previous)) < _options.Tolerance;
    }

    /// <summary>
    /// IRLS for the coefficients with the dispersion held fixed; returns the number of steps taken.
    /// </summary>
    private int FitCoefficientsAtFixedDispersion(Matrix<T> X, Matrix<T> xWithIntercept, Vector<T> y)
    {
        T etaFloor = NumOps.FromDouble(-700.0);
        T etaCeiling = NumOps.FromDouble(700.0);
        T tolerance = NumOps.FromDouble(_options.Tolerance);
        var userStrength = Regularization?.GetOptions().Strength ?? 0.0;
        var ridge = userStrength > 0
            ? Matrix<T>.CreateDiagonal(Engine.Fill(X.Columns + 1, NumOps.FromDouble(userStrength)))
            : null;
        for (int iteration = 0; iteration < _options.MaxIterations; iteration++)
        {
            var oldCoefficients = RegressionEngineOps2.Append(Coefficients, Intercept);
            var linearPredictors = X.Multiply(Coefficients).Add(Intercept);
            var means = Engine.Exp(Engine.Clamp(linearPredictors, etaFloor, etaCeiling));
            var weights = CalculateWeights(means);
            var workingResponse = CalculateWorkingResponse(y, means, linearPredictors);
            var sqrtWeights = Engine.Sqrt(weights);
            var weightedX = sqrtWeights.CreateDiagonal().Multiply(xWithIntercept);
            var weightedZ = workingResponse.PointwiseMultiply(sqrtWeights);
            var xTwx = weightedX.Transpose().Multiply(weightedX);
            var xTwz = weightedX.Transpose().Multiply(weightedZ);
            if (ridge is not null)
            {
                xTwx = Engine.MatrixAdd(xTwx, ridge);
            }

            var newCoefficients = MatrixSolutionHelper.SolveLinearSystem(xTwx, xTwz, _options.DecompositionType);
            if (Regularization != null)
            {
                newCoefficients = Regularization.Regularize(newCoefficients);
            }

            UnpackCoefficients(newCoefficients, X.Columns);
            if (HasConverged(oldCoefficients, newCoefficients, tolerance))
            {
                return iteration + 1;
            }
        }

        return _options.MaxIterations;
    }

    private bool HasConverged(Vector<T> oldCoefficients, Vector<T> newCoefficients, T tolerance)
        => NumOps.LessThan(newCoefficients.Subtract(oldCoefficients).Norm(), tolerance);

    private Vector<T> PredictMeans(Matrix<T> X)
        => Engine.Exp(Engine.Clamp(X.Multiply(Coefficients).Add(Intercept), NumOps.FromDouble(-700.0), NumOps.FromDouble(700.0)));

    /// <summary>
    /// The maximum-likelihood overdispersion alpha for fixed means, by Newton's method on log(1/alpha).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Newton's method for one scalar parameter; each pass sums digamma and trigamma terms, which have no engine op, over the rows.")]
    private static double EstimateDispersionMle(Vector<T> y, Vector<T> means, double start)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = y.Length;
        var counts = new double[n];
        var mu = new double[n];
        for (int i = 0; i < n; i++)
        {
            counts[i] = numOps.ToDouble(y[i]);
            mu[i] = numOps.ToDouble(means[i]);
        }

        // Work with theta = 1/alpha: the log-likelihood in theta is
        //   sum lgamma(y + theta) - lgamma(theta) + theta log theta - (theta + y) log(theta + mu) + const.
        const double MaxTheta = 1e8; // alpha below 1e-8 is the Poisson limit
        double t = Math.Log(Math.Min(MaxTheta, 1.0 / Math.Max(start, 1e-8)));
        for (int iteration = 0; iteration < 200; iteration++)
        {
            double theta = Math.Exp(t);
            double score = 0.0, curvature = 0.0;
            for (int i = 0; i < n; i++)
            {
                double tm = theta + mu[i];
                score += Digamma(counts[i] + theta) - Digamma(theta) + Math.Log(theta) + 1.0 - Math.Log(tm) - (counts[i] + theta) / tm;
                curvature += Trigamma(counts[i] + theta) - Trigamma(theta) + 1.0 / theta - 2.0 / tm + (counts[i] + theta) / (tm * tm);
            }

            // Derivatives with respect to t = log theta.
            double gradient = theta * score;
            double hessian = gradient + theta * theta * curvature;
            double step = hessian < 0 ? -gradient / hessian : Math.Sign(gradient);
            step = Math.Max(-2.0, Math.Min(2.0, step));
            t += step;
            if (t > Math.Log(MaxTheta))
            {
                t = Math.Log(MaxTheta);
                break;
            }

            if (Math.Abs(step) < 1e-12)
            {
                break;
            }
        }

        return 1.0 / Math.Exp(t);
    }

    private static double Digamma(double x)
    {
        double result = 0.0;
        while (x < 10.0)
        {
            result -= 1.0 / x;
            x += 1.0;
        }

        double x2 = 1.0 / (x * x);
        return result + Math.Log(x) - 0.5 / x - x2 * (1.0 / 12.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 252.0 - x2 * (1.0 / 240.0 - x2 / 132.0))));
    }

    private static double Trigamma(double x)
    {
        double result = 0.0;
        while (x < 10.0)
        {
            result += 1.0 / (x * x);
            x += 1.0;
        }

        double x2 = 1.0 / (x * x);
        return result + 1.0 / x + x2 * (0.5 + 1.0 / x * (1.0 / 6.0 - x2 * (1.0 / 30.0 - x2 * (1.0 / 42.0 - x2 / 30.0))));
    }

    /// <summary>
    /// Initializes the model coefficients to zeros.
    /// </summary>
    /// <param name="featureCount">The number of features in the model.</param>
    /// <remarks>
    /// <para>
    /// This method initializes the model coefficients to zeros. This provides a starting point for the iterative
    /// optimization procedure used in training.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up the starting values for the model.
    /// 
    /// Before training begins:
    /// - The model creates a coefficient for each feature
    /// - All coefficients start at zero (no effect)
    /// - The intercept (baseline value) also starts at zero
    /// 
    /// These values will be adjusted during training to find the optimal prediction formula.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Splits the augmented IRLS solution [coefficients..., intercept] into Coefficients and Intercept.
    /// </summary>
    private void UnpackCoefficients(Vector<T> augmented, int featureCount)
    {
        Coefficients = augmented.Slice(0, featureCount);
        Intercept = augmented[featureCount];
    }

    private void InitializeCoefficients(int featureCount)
    {
        Coefficients = new Vector<T>(featureCount);
        Intercept = NumOps.Zero;
    }

    /// <summary>
    /// Makes predictions for new data points using the trained negative binomial regression model.
    /// </summary>
    /// <param name="X">The feature matrix where each row is a sample to predict.</param>
    /// <returns>A vector containing the predicted count values.</returns>
    /// <remarks>
    /// <para>
    /// This method makes predictions by applying the learned coefficients to the input features and transforming
    /// the result with the exponential function. This ensures that the predictions are always positive, as required
    /// for count data. The predictions represent the expected counts based on the input features.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the model makes predictions on new data.
    /// 
    /// The prediction process:
    /// 1. For each data point, multiply each feature by its corresponding coefficient
    /// 2. Add all these products together (plus the intercept)
    /// 3. Apply the exponential function to ensure the result is positive
    /// 4. The final value is the predicted count
    /// 
    /// For example, if predicting daily customer service calls based on day of week, staffing level, and
    /// weather conditions, the model combines these factors mathematically to estimate the expected number of calls.
    /// </para>
    /// <para>
    /// A model loaded from a file of AiDotNet 0.237.1 or earlier returns the logarithm of the expected count, as that release
    /// did. The build result's training notices and a trace warning say so. Train it again to get the expected count.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> X)
    {
        // The predicted count is the mean mu = exp(X b + intercept). This used to return the linear predictor
        // itself, log(mu).
        var means = _predictsLinearly ? X.Multiply(Coefficients).Add(Intercept) : PredictMeans(X);
        if (NumOps.GreaterThan(_yShift, NumOps.Zero))
        {
            // Only a model serialized before the target shift was removed carries one.
            means = Engine.Subtract(means, Engine.Fill(means.Length, _yShift));
        }

        return means;
    }

    /// <summary>
    /// Calculates the weights for the iteratively reweighted least squares algorithm.
    /// </summary>
    /// <param name="means">The vector of predicted means.</param>
    /// <returns>A vector of weights for each observation.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the weights used in the iteratively reweighted least squares (IRLS) algorithm based on the
    /// predicted means and the current dispersion parameter. The weights are inversely proportional to the variance of
    /// each observation, which depends on both the mean and the dispersion parameter.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how much to trust each data point during training.
    /// 
    /// The weights:
    /// - Determine how much influence each data point has on the model
    /// - Adjust based on the expected variance for each point
    /// - Account for the extra randomness captured by the dispersion parameter
    /// 
    /// Data points with higher expected variance get lower weights, meaning they have less
    /// influence on the model's learning process. This helps the model focus on more reliable patterns.
    /// </para>
    /// </remarks>
    private Vector<T> CalculateWeights(Vector<T> means)
    {
        // W = (dmu/deta)^2 / Var(y) = mu^2 / (mu + alpha mu^2) = mu / (1 + alpha mu) under the log link.
        return means.Transform(mu => NumOps.Divide(mu, NumOps.Add(NumOps.One, NumOps.Multiply(_dispersion, mu))));
    }

    /// <summary>
    /// Calculates the working response for the iteratively reweighted least squares algorithm.
    /// </summary>
    /// <param name="y">The observed count values.</param>
    /// <param name="means">The predicted mean values.</param>
    /// <param name="linearPredictors">The linear predictors (log of the means).</param>
    /// <returns>A vector of working responses for each observation.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the working response used in the iteratively reweighted least squares (IRLS) algorithm.
    /// The working response is a transformed version of the original response that makes the problem more like a
    /// weighted linear regression problem. It combines the linear predictors with a term based on the residuals.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates adjusted target values that help the model learn more effectively.
    /// 
    /// The working response:
    /// - Transforms the problem into a form that's easier to solve mathematically
    /// - Combines the current predictions with information about the prediction errors
    /// - Helps the iterative algorithm converge to the optimal solution
    /// 
    /// It's like creating a temporary "target" for each step of the learning process that points
    /// the model in the right direction for improvement.
    /// </para>
    /// </remarks>
    private Vector<T> CalculateWorkingResponse(Vector<T> y, Vector<T> means, Vector<T> linearPredictors)
    {
        return linearPredictors.Add(y.Subtract(means).PointwiseDivide(means));
    }
}
