using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Gamma regression, a generalized linear model for positive continuous data with right-skewed distributions.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Gamma regression is appropriate when the response variable is positive continuous and often right-skewed,
/// with variance that increases with the mean. It's commonly used for modeling durations, costs, and other
/// positive quantities where the coefficient of variation is approximately constant.
/// </para>
/// <para>
/// The Gamma distribution has two parameters: shape (k) and scale (θ), with:
/// - Mean: μ = k × θ
/// - Variance: μ²/k = φ × μ², where φ = 1/k is the dispersion parameter
/// </para>
/// <para>
/// The model is fitted using iteratively reweighted least squares (IRLS), a form of maximum likelihood estimation.
/// </para>
/// <para>
/// For Beginners:
/// Gamma regression is used when you're trying to predict positive continuous values that are often right-skewed
/// (meaning most values are small but some are very large). Common examples include:
/// - Insurance claim amounts
/// - Hospital length of stay
/// - Income levels
/// - Time until an event occurs
/// - Costs and prices
///
/// Unlike linear regression which can predict negative values, Gamma regression ensures predictions are always
/// positive. It also handles the common pattern where larger values tend to be more variable.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Gamma regression for positive right-skewed data
/// var options = new GammaRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, positive targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 1.5, 4.2, 8.7, 15.3, 25.1 });
///
/// // Train with log link function (predictions always positive)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GammaRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Generalized Linear Models", "https://doi.org/10.1007/978-1-4899-3242-6")]
public partial class GammaRegression<T> : RegressionBase<T>
{
    private const double MuFloor = 1e-10;
    private const double MuCeiling = 1e10;

    /// <summary>
    /// Configuration options for the Gamma regression model.
    /// </summary>
    private readonly GammaRegressionOptions<T> _options;

    /// <summary>
    /// The estimated dispersion parameter (φ = 1/shape).
    /// </summary>
    private T _dispersion;

    // Releases up to 0.237.1 predicted the linear predictor, without the inverse link; their files say nothing about it.
    private bool _predictsLinearly;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("GammaRegression._predictsLinearly", () => _predictsLinearly = true);
    }

    /// <summary>
    /// Gets the estimated dispersion parameter.
    /// </summary>
    /// <value>
    /// The dispersion parameter φ, which controls the variance relative to the mean.
    /// For Gamma distribution, Variance = φ × μ².
    /// </value>
    /// <remarks>
    /// <para>
    /// The dispersion parameter is estimated after model fitting using the Pearson residuals.
    /// Smaller values indicate less spread in the data relative to the mean.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The dispersion parameter tells you how spread out your data is relative to its average.
    /// A smaller dispersion means the predictions are more precise; a larger dispersion means
    /// there's more variability in the actual values around the predicted values.
    /// </para>
    /// </remarks>
    public T Dispersion => _dispersion;

    /// <summary>
    /// Initializes a new instance of the GammaRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the Gamma regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the Gamma regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public GammaRegression(GammaRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new GammaRegressionOptions<T>();
        _dispersion = NumOps.FromDouble(_options.InitialDispersion);
    }

    /// <summary>
    /// Trains the Gamma regression model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target positive continuous values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This method implements the iteratively reweighted least squares (IRLS) algorithm to fit the Gamma regression model.
    /// The steps are:
    /// 1. Initialize coefficients and intercept
    /// 2. For each iteration:
    ///    a. Compute the predicted mean (mu) using the current coefficients and link function
    ///    b. Compute the weights matrix (W) based on mu and link function
    ///    c. Compute the working response (z)
    ///    d. Solve the weighted least squares problem to get new coefficients
    ///    e. Check for convergence
    /// 3. Estimate the dispersion parameter from the residuals
    /// </para>
    /// <para>
    /// For Beginners:
    /// Training is the process where the model learns from your data. The algorithm starts with initial guesses
    /// for the coefficients and then iteratively improves them until they converge to the best values. At each step,
    /// it calculates predicted values, compares them to the actual values, and adjusts the coefficients to reduce
    /// the difference. This process continues until the changes become very small (convergence) or until a maximum
    /// number of iterations is reached.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when any target value is not positive.</exception>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        ValidateGammaData(y);
        TrainingFeatureCount = x.Columns;

        // Iteratively reweighted least squares for the Gamma GLM (McCullagh & Nelder 1989, section 8.3).
        // This used to fit ORDINARY LEAST SQUARES and return, so the model was a linear regression that
        // ignored both the Gamma variance function and the link.
        int numFeatures = x.Columns;
        var design = x.AddColumn(Vector<T>.CreateDefault(x.Rows, NumOps.One)); // intercept last
        T meanY = NumOps.Divide(Engine.Sum(y), NumOps.FromDouble(y.Length));
        var beta = new Vector<T>(numFeatures + 1);
        beta[numFeatures] = ApplyLink(new Vector<T>(new[] { meanY }))[0];

        var userStrength = Regularization?.GetOptions().Strength ?? 0.0;
        for (int iteration = 0; iteration < _options.MaxIterations; iteration++)
        {
            var eta = design.Multiply(beta);
            var mu = ClampMu(ApplyInverseLink(eta));
            var w = ComputeWeights(mu);
            var z = ComputeWorkingResponse(eta, y, mu);
            var xTw = design.Transpose().Multiply(w);
            var xTwx = xTw.Multiply(design);
            if (userStrength > 0)
            {
                xTwx = Engine.MatrixAdd(xTwx, Matrix<T>.CreateDiagonal(Engine.Fill(xTwx.Rows, NumOps.FromDouble(userStrength))));
            }

            var newBeta = MatrixSolutionHelper.SolveLinearSystem(xTwx, xTw.Multiply(z), _options.DecompositionType);
            if (Regularization != null)
            {
                newBeta = Regularization.Regularize(newBeta);
            }

            bool converged = HasConverged(beta, newBeta);
            beta = newBeta;
            if (converged)
            {
                break;
            }
        }

        Coefficients = beta.GetSubVector(0, numFeatures);
        Intercept = beta[numFeatures];
        _predictsLinearly = false;
        EstimateDispersion(x, y);
    }

    /// <summary>
    /// Validates that all target values are positive, as required for Gamma regression.
    /// </summary>
    /// <param name="y">The target values vector to validate.</param>
    /// <exception cref="ArgumentException">Thrown when any value is not positive.</exception>
    /// <remarks>
    /// <para>
    /// The Gamma distribution is only defined for positive values. This validation ensures
    /// the data is appropriate for Gamma regression.
    /// </para>
    /// <para>
    /// For Beginners:
    /// Gamma regression can only work with positive numbers (greater than zero). If your data
    /// contains zero or negative values, you'll need to transform it or use a different model.
    /// </para>
    /// </remarks>
    private void ValidateGammaData(Vector<T> y)
    {
        // A non-positive target is outside the Gamma distribution's support. This used to shift the whole
        // target (the caller's own vector, in place) until it was positive, which silently fitted a
        // different problem and corrupted the caller's data.
        if (y.Length > 0)
        {
            T smallest = Engine.TensorMinValue(Tensor<T>.FromVector(y));
            if (!NumOps.GreaterThan(smallest, NumOps.Zero))
            {
                throw new ArgumentException(
                    $"Gamma regression requires strictly positive target values. Found value {NumOps.ToDouble(smallest)}.",
                    nameof(y));
            }
        }
    }

    /// <summary>
    /// Applies the inverse link function to convert the linear predictor to the mean.
    /// </summary>
    /// <param name="eta">The linear predictor (X × β).</param>
    /// <returns>The predicted mean values μ.</returns>
    /// <remarks>
    /// <para>
    /// The inverse link function converts from the linear scale to the response scale:
    /// - Log link: μ = exp(η)
    /// - Inverse link: μ = 1/η
    /// - Identity link: μ = η
    /// </para>
    /// <para>
    /// For Beginners:
    /// The link function transforms predictions to ensure they're always positive.
    /// The log link is most common because it naturally ensures positive predictions
    /// through the exponential function.
    /// </para>
    /// </remarks>
    private Vector<T> ApplyInverseLink(Vector<T> eta)
    {
        return _options.LinkFunction switch
        {
            GammaLinkFunction.Log => Engine.Exp(eta),
            GammaLinkFunction.Inverse => Engine.Reciprocal(eta),
            GammaLinkFunction.Identity => eta.Clone(),
            _ => Engine.Exp(eta)
        };
    }

    /// <summary>
    /// Applies the link function to convert the mean to the linear predictor scale.
    /// </summary>
    /// <param name="mu">The mean values.</param>
    /// <returns>The linear predictor η.</returns>
    /// <remarks>
    /// <para>
    /// The link function maps from the response scale to the linear predictor scale:
    /// - Log link: η = log(μ)
    /// - Inverse link: η = 1/μ
    /// - Identity link: η = μ
    /// </para>
    /// <para>
    /// For Beginners:
    /// The link function is the mathematical transformation that connects your predicted
    /// values to the linear combination of features. It's the "bridge" between the feature
    /// weights and the actual predictions.
    /// </para>
    /// </remarks>
    private Vector<T> ApplyLink(Vector<T> mu)
    {
        return _options.LinkFunction switch
        {
            GammaLinkFunction.Log => Engine.Log(mu),
            GammaLinkFunction.Inverse => Engine.Reciprocal(mu),
            GammaLinkFunction.Identity => mu.Clone(),
            _ => Engine.Log(mu)
        };
    }

    /// <summary>
    /// Clamps the mean values to ensure they're positive and numerically stable.
    /// </summary>
    /// <param name="mu">The mean values to clamp.</param>
    /// <returns>The clamped mean values.</returns>
    /// <remarks>
    /// <para>
    /// This prevents numerical issues when mu gets too close to zero or becomes negative
    /// due to numerical errors in the optimization process.
    /// </para>
    /// <para>
    /// For Beginners:
    /// During the iterative fitting process, the predicted values might temporarily become
    /// very small or even slightly negative due to numerical approximations. This method
    /// ensures they stay positive and reasonably sized to keep the calculations stable.
    /// </para>
    /// </remarks>
    private Vector<T> ClampMu(Vector<T> mu)
    {
        T minValue = NumOps.FromDouble(MuFloor);
        T maxValue = NumOps.FromDouble(MuCeiling);

        return Engine.Clamp(mu, minValue, maxValue);
    }

    /// <summary>
    /// Computes the weights matrix for the iteratively reweighted least squares algorithm.
    /// </summary>
    /// <param name="mu">The vector of predicted mean values.</param>
    /// <returns>A diagonal matrix of weights.</returns>
    /// <remarks>
    /// <para>
    /// For Gamma regression, the weights depend on the link function:
    /// - Log link: W = 1 (constant weights, since variance × (dη/dμ)² = μ² × (1/μ)² = 1)
    /// - Inverse link: W = μ² (canonical link, since variance × (dη/dμ)² = μ² × (1/μ²)² = 1/μ²)
    /// - Identity link: W = 1/μ² (since variance × (dη/dμ)² = μ² × 1 = μ²)
    ///
    /// The weight formula is: W = 1 / (V(μ) × (g'(μ))²)
    /// where V(μ) = μ² is the variance function for Gamma.
    /// </para>
    /// <para>
    /// For Beginners:
    /// In the iterative fitting process, each observation is given a weight that depends on
    /// its current predicted value and the link function being used. These weights help the
    /// algorithm converge to the correct solution by balancing the influence of different
    /// observations.
    /// </para>
    /// </remarks>
    private Matrix<T> ComputeWeights(Vector<T> mu)
    {
        var weights = _options.LinkFunction switch
        {
            // W = 1 / (V(μ) × (g'(μ))²) = 1 / (μ² × (1/μ)²) = 1
            GammaLinkFunction.Log => Engine.Fill(mu.Length, NumOps.One),
            // W = 1 / (V(μ) × (g'(μ))²) = 1 / (μ² × (1/μ²)²) = μ²
            GammaLinkFunction.Inverse => Engine.Multiply(mu, mu),
            // W = 1 / (V(μ) × (g'(μ))²) = 1 / (μ² × 1) = 1/μ²
            GammaLinkFunction.Identity => Engine.Reciprocal(Engine.Multiply(mu, mu)),
            _ => Engine.Fill(mu.Length, NumOps.One)
        };

        return Matrix<T>.CreateDiagonal(weights);
    }

    /// <summary>
    /// Computes the working response for the iteratively reweighted least squares algorithm.
    /// </summary>
    /// <param name="eta">The linear predictor.</param>
    /// <param name="y">The target values vector.</param>
    /// <param name="mu">The vector of predicted mean values.</param>
    /// <returns>The working response vector.</returns>
    /// <remarks>
    /// <para>
    /// The working response is computed as: z = η + (y - μ) × g'(μ)
    /// where g'(μ) is the derivative of the link function.
    ///
    /// For different link functions:
    /// - Log link: z = η + (y - μ)/μ
    /// - Inverse link: z = η - (y - μ)/μ²
    /// - Identity link: z = η + (y - μ) = y
    /// </para>
    /// <para>
    /// For Beginners:
    /// The working response is an adjusted version of the target variable that helps the algorithm
    /// converge to the correct solution. It combines the current linear predictor with the error term
    /// (difference between actual and predicted values) scaled appropriately for the link function.
    /// </para>
    /// </remarks>
    private Vector<T> ComputeWorkingResponse(Vector<T> eta, Vector<T> y, Vector<T> mu)
    {
        var diff = Engine.Subtract(y, mu);

        return _options.LinkFunction switch
        {
            // g'(μ) = 1/μ, so z = η + (y - μ)/μ
            GammaLinkFunction.Log => Engine.Add(eta, Engine.Divide(diff, mu)),
            // g'(μ) = -1/μ², so z = η - (y - μ)/μ²
            GammaLinkFunction.Inverse => Engine.Subtract(eta, Engine.Divide(diff, Engine.Multiply(mu, mu))),
            // g'(μ) = 1, so z = η + (y - μ) = y
            GammaLinkFunction.Identity => y.Clone(),
            _ => Engine.Add(eta, Engine.Divide(diff, mu))
        };
    }

    /// <summary>
    /// Checks if the algorithm has converged by comparing the change in coefficients.
    /// </summary>
    /// <param name="oldCoefficients">The coefficients from the previous iteration.</param>
    /// <param name="newCoefficients">The coefficients from the current iteration.</param>
    /// <returns>True if the change is less than the tolerance, indicating convergence; otherwise, false.</returns>
    /// <remarks>
    /// <para>
    /// Convergence is determined by calculating the L2 norm (Euclidean distance) between the old and new coefficients
    /// and checking if it's less than the specified tolerance.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This method checks if the model has "settled down" and found the best solution. It does this by measuring
    /// how much the coefficients changed in the last iteration. If the change is very small (less than the tolerance),
    /// we consider the model to have converged and stop the training process.
    /// </para>
    /// </remarks>
    private bool HasConverged(Vector<T> oldCoefficients, Vector<T> newCoefficients)
    {
        T diff = oldCoefficients.Subtract(newCoefficients).L2Norm();
        return NumOps.LessThan(diff, NumOps.FromDouble(_options.Tolerance));
    }

    /// <summary>
    /// Estimates the dispersion parameter using Pearson residuals after model fitting.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// The dispersion parameter is estimated as:
    /// φ = (1/(n-p)) × Σ((y_i - μ_i)/μ_i)²
    /// where n is the number of samples and p is the number of parameters.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The dispersion parameter measures how much the actual values vary compared to what the model predicts.
    /// It's calculated after the model is fitted by looking at the squared standardized differences between
    /// actual and predicted values.
    /// </para>
    /// </remarks>
    private void EstimateDispersion(Matrix<T> x, Vector<T> y)
    {
        Vector<T> predictions = Predict(x);
        int n = y.Length;
        int p = Coefficients.Length + 1; // coefficients + intercept

        var pearsonResiduals = Engine.Divide(Engine.Subtract(y, predictions), predictions);
        T sumPearsonResidualsSq = Engine.DotProduct(pearsonResiduals, pearsonResiduals);

        // Estimate dispersion as sum of squared Pearson residuals divided by degrees of freedom
        _dispersion = NumOps.Divide(sumPearsonResidualsSq, NumOps.FromDouble(Math.Max(1, n - p)));
    }

    /// <summary>
    /// Makes predictions for the given input data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A vector of predicted mean values for each input example.</returns>
    /// <remarks>
    /// <para>
    /// This method adds an intercept column to the input matrix, computes the linear predictor,
    /// and applies the inverse link function to get the predicted means.
    /// </para>
    /// <para>
    /// For Beginners:
    /// After training, this method is used to make predictions on new data. It takes your input features,
    /// applies the learned coefficients, and returns the predicted positive values. The predictions are always
    /// positive, which is appropriate for data like costs, durations, or amounts.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> x)
    {
        // The predicted mean mu = g^-1(X b + intercept).
        var eta = Engine.Add(x.Multiply(Coefficients), Engine.Fill(x.Rows, Intercept));
        return _predictsLinearly ? eta : ApplyInverseLink(eta);
    }
}
