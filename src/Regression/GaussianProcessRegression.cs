global using AiDotNet.Models.Options;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements a Gaussian Process Regression model, which is a non-parametric, probabilistic approach 
/// to regression that provides uncertainty estimates along with predictions.
/// </summary>
/// <remarks>
/// <para>
/// Gaussian Process Regression (GPR) is a flexible, non-parametric approach to regression that models
/// the target function as a sample from a Gaussian process. It provides not only predictions but also
/// uncertainty estimates, making it suitable for applications where quantifying prediction uncertainty
/// is important. The model is defined by a kernel function that determines the covariance between any
/// two points in the input space.
/// </para>
/// <para><b>For Beginners:</b> A Gaussian Process Regression model is like a sophisticated way to draw smooth curves through data points.
/// 
/// Unlike simpler models that assume a specific shape (like a straight line or parabola), Gaussian Process Regression:
/// - Adapts to fit the data without assuming a predefined shape
/// - Provides not just predictions but also how confident it is in each prediction
/// - Works well with small to medium-sized datasets
/// - Can capture complex patterns in the data
/// 
/// You can think of it as drawing a smooth curve through your data points, where the model considers
/// all possible curves that could fit your data and chooses the most likely one based on how similar
/// input points are to each other (defined by a "kernel function").
/// 
/// A unique advantage of this model is that it tells you not just what the prediction is, but also
/// how certain or uncertain that prediction is - like saying "I predict the value is about 42, 
/// and I'm pretty confident it's between 40 and 44."
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows, and weights that the targets can be worked out from,
/// because predictions compare new rows with every training row. Do not share the file if the data is private.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Gaussian Process regression with uncertainty estimates
/// var options = new GaussianProcessRegressionOptions();
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train with kernel-based covariance estimation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GaussianProcessRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (includes uncertainty bounds)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Kernel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Gaussian Processes for Machine Learning", "https://gaussianprocess.org/gpml/")]
public partial class GaussianProcessRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Empty: the kernel matrix has an entry per pair of training rows and is needed only for the solve, so a trained model
    /// does not hold it. The field stays because the files of earlier versions carry the matrix.
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private Matrix<T> _kernelMatrix;

    /// <summary>
    /// The vector of coefficients used for making predictions.
    /// </summary>
    [AiDotNet.Attributes.Buffer]
    private Vector<T> _alpha;

    /// <summary>
    /// Gets the configuration options specific to Gaussian Process Regression.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to the configuration options that control the Gaussian Process Regression
    /// algorithm, such as kernel parameters, noise level, and optimization settings.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// The same object the base class serializes, so hyperparameters fitted during training (the auto-scaled and
    /// optimized length scale and signal variance) are written by <c>Serialize</c> and come back on
    /// <c>Deserialize</c> rather than reverting to the constructor's values.
    /// </remarks>
    private new GaussianProcessRegressionOptions Options =>
        base.Options as GaussianProcessRegressionOptions ?? _constructionOptions;

    private readonly GaussianProcessRegressionOptions _constructionOptions;

    // What the caller asked for and what the last fit made of it. The fitted values are kept in the options, which Predict
    // reads, so the next fit puts the asked values back first. Values the caller changed in between stay.
    private double _askedLengthScale;
    private double _askedSignalVariance;
    private double _fittedLengthScale;
    private double _fittedSignalVariance;

    /// <summary>
    /// Initializes a new instance of the <see cref="GaussianProcessRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Optional configuration options for the Gaussian Process Regression algorithm.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Gaussian Process Regression model with the specified options and regularization
    /// strategy. If no options are provided, default values are used. If no regularization is specified, no regularization
    /// is applied.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Gaussian Process Regression model.
    /// 
    /// When creating a model, you can specify:
    /// - Options: Controls settings like kernel parameters and how much to trust the training data
    /// - Regularization: Helps prevent the model from becoming too complex
    /// 
    /// If you don't specify these parameters, the model will use reasonable default settings.
    /// 
    /// Example:
    /// ```csharp
    /// // Create a Gaussian Process Regression model with default settings
    /// var gpr = new GaussianProcessRegression&lt;double&gt;();
    /// 
    /// // Create a model with custom options
    /// var options = new GaussianProcessRegressionOptions { 
    ///     NoiseLevel = 0.1,
    ///     OptimizeHyperparameters = true
    /// };
    /// var customGpr = new GaussianProcessRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public GaussianProcessRegression(GaussianProcessRegressionOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new GaussianProcessRegressionOptions(), regularization)
    {
        _constructionOptions = options;
        _kernelMatrix = new Matrix<T>(0, 0);
        _alpha = new Vector<T>(0);
    }

    /// <summary>
    /// GP solves analytically via kernel matrix inversion — no optimizer parameter injection.
    /// </summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <summary>
    /// Optimizes the Gaussian Process model based on the provided training data.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <remarks>
    /// <para>
    /// This method builds the Gaussian Process Regression model by computing the kernel matrix, optimizing
    /// hyperparameters if requested, and solving for the alpha coefficients that will be used for making
    /// predictions. The kernel matrix represents the similarity or covariance between all pairs of training
    /// points.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model how to make predictions using your data.
    /// 
    /// During this process:
    /// 1. The model calculates how similar each data point is to every other data point
    /// 2. It creates a "kernel matrix" that represents these similarities
    /// 3. If requested, it automatically tunes the model parameters to better fit your data
    /// 4. It solves a mathematical equation to find the best coefficients for making predictions
    /// 5. It stores these coefficients and the training data for later use
    /// 
    /// This is a key step that prepares the model to make accurate predictions with appropriate
    /// uncertainty estimates.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        // Every fit starts from what was asked for, not from the scale of the table before.
        if (_fittedLengthScale > 0 && Options.LengthScale == _fittedLengthScale) Options.LengthScale = _askedLengthScale;
        if (_fittedSignalVariance > 0 && Options.SignalVariance == _fittedSignalVariance) Options.SignalVariance = _askedSignalVariance;
        _askedLengthScale = Options.LengthScale;
        _askedSignalVariance = Options.SignalVariance;

        // Auto-scale length scale if using the default value of 1.0
        // Default is too small for typical data ranges, causing kernel to be nearly diagonal
        if (Math.Abs(Options.LengthScale - 1.0) < 1e-10)
        {
            // Sum over features of the population variance of each column (two-pass: mean, then deviations)
            var xTensor = Tensor<T>.FromMatrix(x);
            var columnMeans = Engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
            var deviations = Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(columnMeans, new[] { x.Rows, x.Columns }));
            var columnVariances = Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorSquare(deviations), new[] { 0 }, keepDims: false), NumOps.FromDouble(x.Rows));
            T totalVar = Engine.TensorSum(columnVariances);

            // LengthScale is a double-valued option, so the scalar result is converted once here.
            Options.LengthScale = Math.Max(Math.Sqrt(NumOps.ToDouble(totalVar) / x.Columns), 0.1);
        }

        // Sync Gamma with LengthScale for the RBF kernel: gamma = 1/(2*lengthScale²)
        Options.Gamma = 1.0 / (2.0 * Options.LengthScale * Options.LengthScale);

        double ls = Options.LengthScale;
        double sv = Options.SignalVariance;
        if (Options.OptimizeHyperparameters)
        {
            OptimizeHyperparameters(x, y);

            // The weights must be solved against the kernel of the optimized hyperparameters, the ones Predict uses
            ls = Options.LengthScale;
            sv = Options.SignalVariance;
            Options.Gamma = 1.0 / (2.0 * ls * ls);
        }

        _fittedLengthScale = ls;
        _fittedSignalVariance = sv;

        // The GP-specific RBF kernel with LengthScale, and the noise on its diagonal for numerical stability
        var kernel = RBFKernelMatrix(x, x, ls, sv);
        GaussianProcesses.GaussianProcessEngineOps.AddToDiagonalInPlace(kernel, NumOps.FromDouble(Options.NoiseLevel));

        // Note: GP regularization is already handled via noise level added to the diagonal.
        // Ridge-type regularization can be added by using the regularization strength.
        var regularizationStrength = Regularization?.GetOptions().Strength ?? 0.0;
        if (regularizationStrength > 0)
        {
            GaussianProcesses.GaussianProcessEngineOps.AddToDiagonalInPlace(kernel, NumOps.FromDouble(regularizationStrength));
        }

        // Solve (K + σ²I) α = y. Rasmussen & Williams 2006 §2.2 requires
        // K + σ²I to be strictly positive definite for Cholesky to succeed.
        // In practice the RBF kernel on collinear features, near-duplicate
        // data points, or poorly-scaled inputs yields a near-singular
        // matrix that the default Options.NoiseLevel = 1e-5 cannot lift to
        // strict PD. Paper standard practice (§2.2 and GPy, GPflow, scikit-
        // learn implementations): retry with increasing jitter σ²_k = σ²
        // · 10^k until Cholesky succeeds, up to a small k_max. If all
        // retries fail, fall back to a rank-revealing QR that does NOT
        // require PD — slower, but guaranteed to produce a least-squares
        // solution on any full-rank kernel matrix.
        _alpha = SolveWithJitterRetry(kernel, y, Options.DecompositionType);
        _kernelMatrix = new Matrix<T>(0, 0);

        // Store x as support vectors for prediction
        SupportVectors = x;
        Alphas = _alpha;
    }

    /// <summary>
    /// Solves (K + σ²I) α = y with progressive jitter escalation (×10 per
    /// retry) on Cholesky failure per Rasmussen &amp; Williams 2006 §2.2
    /// numerical-stability note. Each retry adds 10× the previous jitter
    /// to the diagonal and re-attempts. After 6 retries (up to 10^6-fold
    /// jitter boost) falls back to a rank-revealing QR that works on any
    /// full-rank matrix without a PD precondition.
    /// </summary>
    private Vector<T> SolveWithJitterRetry(Matrix<T> K, Vector<T> y, MatrixDecompositionType preferredType)
    {
        const int maxRetries = 6;
        double baseNoise = Options.NoiseLevel;
        for (int attempt = 0; attempt <= maxRetries; attempt++)
        {
            BuildCancellation.ThrowIfRequested();
            try
            {
                return MatrixSolutionHelper.SolveLinearSystem(K, y, preferredType);
            }
            // This matches MatrixSolutionHelper.SolveLinearSystem's specific
            // ArgumentException messages for non-PD / singular matrices.
            // If those messages change (rewording, localization), update
            // the substring set here — failing to match falls through to
            // the throw rather than retrying with jitter, so the
            // dependency is fragile but not silent. Case-insensitive
            // match guards against minor capitalization drift.
            catch (ArgumentException ex) when (
                ex.Message.IndexOf("positive definite", StringComparison.OrdinalIgnoreCase) >= 0
                || ex.Message.IndexOf("singular", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                if (attempt == maxRetries)
                {
                    // Last-resort QR fallback — handles near-singular K
                    // without PD requirement. Slower but robust.
                    return MatrixSolutionHelper.SolveLinearSystem(K, y, MatrixDecompositionType.Qr);
                }
                // Bump diagonal jitter by 10x for the next attempt. K already
                // includes the base noise (added at Lines 209 / 214-217 before
                // we got here), so the previous total at attempt 0 is baseNoise
                // (not zero). Computing the delta as `next - previous` keeps
                // the cumulative schedule at exactly baseNoise × 10^k after
                // retry k; the previous code's "zero at attempt 0" gave 11×
                // after retry 1 instead of 10×.
                double targetTotalJitter   = baseNoise * Math.Pow(10, attempt + 1);
                double previousTotalJitter = baseNoise * Math.Pow(10, attempt);
                T delta = NumOps.FromDouble(targetTotalJitter - previousTotalJitter);
                GaussianProcesses.GaussianProcessEngineOps.AddToDiagonalInPlace(K, delta);
            }
        }
        // Unreachable — loop either returns or falls back to QR above.
        throw new InvalidOperationException("SolveWithJitterRetry exhausted all retries.");
    }

    /// <summary>
    /// Maximizes the log marginal likelihood over the log length scale and log signal variance with L-BFGS and a
    /// backtracking line search (Rasmussen &amp; Williams 2006 §5.4; scikit-learn optimizes the same log-hyperparameters
    /// with L-BFGS-B inside the bounds [1e-5, 1e5]).
    /// </summary>
    /// <param name="x">The feature matrix of training samples.</param>
    /// <param name="y">The target vector of training samples.</param>
    /// <remarks>
    /// Working in log space keeps both hyperparameters positive and makes the step scale-free; the line search only
    /// accepts steps that raise the likelihood, so the result is never worse than the starting point (the previous
    /// fixed-rate ascent on the raw values could run the length scale to its clamp, where every prediction is 0).
    /// </remarks>
    private void OptimizeHyperparameters(Matrix<T> x, Vector<T> y)
    {
        const int memory = 10;
        double lowerBound = Math.Log(1e-5);
        double upperBound = Math.Log(1e5);
        int maxIterations = Math.Max(1, Options.MaxIterations);
        double tolerance = Options.Tolerance;

        double[] theta =
        {
            Clamp(Math.Log(Options.LengthScale), lowerBound, upperBound),
            Clamp(Math.Log(Options.SignalVariance), lowerBound, upperBound)
        };

        // Minimize the negative log likelihood f(theta)
        var (f, grad) = NegativeLogLikelihoodAndGradient(x, y, theta);
        if (double.IsNaN(f) || double.IsInfinity(f))
        {
            return;
        }

        var sHistory = new List<double[]>();
        var yHistory = new List<double[]>();
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            if (Math.Sqrt(Dot(grad, grad)) < 1e-6)
            {
                break;
            }

            // L-BFGS two-loop recursion for the search direction
            var q = (double[])grad.Clone();
            var alphas = new double[sHistory.Count];
            for (int k = sHistory.Count - 1; k >= 0; k--)
            {
                double rho = 1.0 / Dot(yHistory[k], sHistory[k]);
                alphas[k] = rho * Dot(sHistory[k], q);
                Axpy(-alphas[k], yHistory[k], q);
            }

            double gamma = sHistory.Count > 0
                ? Dot(sHistory[sHistory.Count - 1], yHistory[yHistory.Count - 1]) / Dot(yHistory[yHistory.Count - 1], yHistory[yHistory.Count - 1])
                : 1.0 / Math.Max(1.0, Math.Sqrt(Dot(grad, grad)));
            for (int d = 0; d < q.Length; d++)
            {
                q[d] *= gamma;
            }

            for (int k = 0; k < sHistory.Count; k++)
            {
                double rho = 1.0 / Dot(yHistory[k], sHistory[k]);
                double beta = rho * Dot(yHistory[k], q);
                Axpy(alphas[k] - beta, sHistory[k], q);
            }

            var direction = new double[q.Length];
            for (int d = 0; d < q.Length; d++)
            {
                direction[d] = -q[d];
            }

            double slope = Dot(grad, direction);
            if (slope >= 0)
            {
                // Not a descent direction: restart from steepest descent
                sHistory.Clear();
                yHistory.Clear();
                for (int d = 0; d < q.Length; d++)
                {
                    direction[d] = -grad[d] / Math.Max(1.0, Math.Sqrt(Dot(grad, grad)));
                }

                slope = Dot(grad, direction);
            }

            // Backtracking (Armijo) line search inside the bounds
            double step = 1.0;
            double[] candidate = theta;
            double fCandidate = f;
            double[] gradCandidate = grad;
            bool accepted = false;
            for (int trial = 0; trial < 40; trial++)
            {
                candidate = new double[theta.Length];
                for (int d = 0; d < theta.Length; d++)
                {
                    candidate[d] = Clamp(theta[d] + step * direction[d], lowerBound, upperBound);
                }

                (fCandidate, gradCandidate) = NegativeLogLikelihoodAndGradient(x, y, candidate);
                if (!double.IsNaN(fCandidate) && !double.IsInfinity(fCandidate) && fCandidate <= f + 1e-4 * step * slope)
                {
                    accepted = true;
                    break;
                }

                step *= 0.5;
            }

            if (!accepted)
            {
                break;
            }

            var sStep = new double[theta.Length];
            var yStep = new double[theta.Length];
            for (int d = 0; d < theta.Length; d++)
            {
                sStep[d] = candidate[d] - theta[d];
                yStep[d] = gradCandidate[d] - grad[d];
            }

            double improvement = f - fCandidate;
            theta = candidate;
            f = fCandidate;
            grad = gradCandidate;

            if (Dot(sStep, yStep) > 1e-12)
            {
                sHistory.Add(sStep);
                yHistory.Add(yStep);
                if (sHistory.Count > memory)
                {
                    sHistory.RemoveAt(0);
                    yHistory.RemoveAt(0);
                }
            }

            if (improvement < tolerance * 1e-3 * Math.Max(1.0, Math.Abs(f)))
            {
                break;
            }
        }

        // Update the options with optimized hyperparameters
        Options.LengthScale = Math.Exp(theta[0]);
        Options.SignalVariance = Math.Exp(theta[1]);
    }

    /// <summary>
    /// The negative log marginal likelihood at log-hyperparameters <paramref name="theta"/> and its gradient with
    /// respect to them (the chain rule through <c>exp</c> multiplies each raw gradient by the hyperparameter).
    /// Returns infinity when the kernel matrix is not positive definite.
    /// </summary>
    private (double value, double[] gradient) NegativeLogLikelihoodAndGradient(Matrix<T> x, Vector<T> y, double[] theta)
    {
        BuildCancellation.ThrowIfRequested();
        double lengthScale = Math.Exp(theta[0]);
        double signalVariance = Math.Exp(theta[1]);
        Matrix<T> K = ComputeKernelMatrix(x, lengthScale, signalVariance);
        GaussianProcesses.GaussianProcessEngineOps.AddToDiagonalInPlace(K, NumOps.FromDouble(Options.NoiseLevel));

        try
        {
            double logLikelihood = ComputeLogLikelihood(K, y);
            BuildCancellation.ThrowIfRequested();
            (double gradLengthScale, double gradSignalVariance) = ComputeGradients(x, y, K, lengthScale, signalVariance);
            return (-logLikelihood, new[] { -gradLengthScale * lengthScale, -gradSignalVariance * signalVariance });
        }
        catch (ArgumentException)
        {
            return (double.PositiveInfinity, new double[theta.Length]);
        }
        catch (InvalidOperationException)
        {
            return (double.PositiveInfinity, new double[theta.Length]);
        }
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }

    private static void Axpy(double a, double[] x, double[] y)
    {
        for (int i = 0; i < x.Length; i++)
        {
            y[i] += a * x[i];
        }
    }

    private static double Clamp(double value, double min, double max) => Math.Min(Math.Max(value, min), max);

    /// <summary>
    /// Computes the kernel matrix for a given set of samples using the specified hyperparameters.
    /// </summary>
    /// <param name="x">The feature matrix of samples.</param>
    /// <param name="lengthScale">The length scale hyperparameter of the RBF kernel.</param>
    /// <param name="signalVariance">The signal variance hyperparameter of the RBF kernel.</param>
    /// <returns>The computed kernel matrix.</returns>
    private Matrix<T> ComputeKernelMatrix(Matrix<T> x, double lengthScale, double signalVariance)
    {
        return RBFKernelMatrix(x, x, lengthScale, signalVariance);
    }

    /// <summary>
    /// Computes the RBF (Radial Basis Function) kernel value for every pair of rows:
    /// signalVariance * exp(-||a - b||^2 / (2 * lengthScale^2)).
    /// </summary>
    /// <param name="left">The first set of feature rows.</param>
    /// <param name="right">The second set of feature rows.</param>
    /// <param name="lengthScale">The length scale hyperparameter of the RBF kernel.</param>
    /// <param name="signalVariance">The signal variance hyperparameter of the RBF kernel.</param>
    /// <returns>The [left.Rows, right.Rows] kernel matrix.</returns>
    private Matrix<T> RBFKernelMatrix(Matrix<T> left, Matrix<T> right, double lengthScale, double signalVariance)
    {
        return RegressionEngineOps2.InRowBlocks(left, right, rows => RBFKernelFromSquaredDistances(
            RegressionEngineOps.PairwiseSquaredDistances(rows, right), lengthScale, signalVariance));
    }

    /// <summary>
    /// signalVariance * exp(-d / (2 * lengthScale^2)) for every squared distance d.
    /// </summary>
    private Matrix<T> RBFKernelFromSquaredDistances(Matrix<T> squaredDistances, double lengthScale, double signalVariance)
    {
        var scaled = Engine.TensorDivideScalar(
            Engine.TensorNegate(Tensor<T>.FromMatrix(squaredDistances)), NumOps.FromDouble(2 * lengthScale * lengthScale));
        return Engine.TensorMultiplyScalar(Engine.TensorExp(scaled), NumOps.FromDouble(signalVariance)).ToMatrix();
    }

    /// <summary>
    /// Predicts using the GP-specific RBF kernel with LengthScale (not base class Gamma).
    /// </summary>
    protected override T PredictSingle(Vector<T> input)
    {
        double ls = Options.LengthScale;
        double sv = Options.SignalVariance;
        if (SupportVectors.Rows == 0)
        {
            return B;
        }

        var queryRow = new Tensor<T>(new[] { 1, input.Length }, input).ToMatrix();
        var kernelValues = RBFKernelMatrix(queryRow, SupportVectors, ls, sv).GetRow(0);
        var alphas = Alphas.Length == kernelValues.Length ? Alphas : Alphas.GetSubVector(0, kernelValues.Length);
        return NumOps.Add(B, Engine.DotProduct(alphas, kernelValues));
    }

    /// <summary>
    /// Computes the log marginal likelihood of the Gaussian Process model.
    /// </summary>
    /// <param name="K">The kernel matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>The computed log marginal likelihood.</returns>
    private double ComputeLogLikelihood(Matrix<T> K, Vector<T> y)
    {
        var choleskyDecomposition = new CholeskyDecomposition<T>(K);
        Vector<T> alpha = choleskyDecomposition.Solve(y);

        // log det K = 2 * sum(log diag L) for K = L L^T. The diagonal of K itself gives log det K only for a diagonal K,
        // and the gradient (ComputeGradients) is that of the true log marginal likelihood, so the line search needs it.
        double logDeterminant = K.Rows == 0 ? 0 : 2.0 * NumOps.ToDouble(Engine.Sum(Engine.Log(choleskyDecomposition.L.Diagonal())));

        return -0.5 * Convert.ToDouble(y.DotProduct(alpha)) - 0.5 * logDeterminant - 0.5 * K.Rows * Math.Log(2 * Math.PI);
    }

    /// <summary>
    /// Computes the gradients of the log marginal likelihood with respect to the hyperparameters.
    /// </summary>
    /// <param name="x">The feature matrix of training samples.</param>
    /// <param name="y">The target vector of training samples.</param>
    /// <param name="K">The kernel matrix.</param>
    /// <param name="lengthScale">The current length scale hyperparameter.</param>
    /// <param name="signalVariance">The current signal variance hyperparameter.</param>
    /// <returns>A tuple containing the gradients with respect to length scale and signal variance.</returns>
    private (double gradLengthScale, double gradSignalVariance) ComputeGradients(Matrix<T> x, Vector<T> y, Matrix<T> K, double lengthScale, double signalVariance)
    {
        var choleskyDecomposition = new CholeskyDecomposition<T>(K);
        Vector<T> alpha = choleskyDecomposition.Solve(y);

        Matrix<T> KInverse = MatrixHelper<T>.InvertUsingDecomposition(choleskyDecomposition);

        Matrix<T> dK_dLengthScale = ComputeKernelMatrixDerivative(x, lengthScale, signalVariance, true);
        Matrix<T> dK_dSignalVariance = ComputeKernelMatrixDerivative(x, lengthScale, signalVariance, false);

        double gradLengthScale = 0.5 * Convert.ToDouble(alpha.DotProduct(dK_dLengthScale.Multiply(alpha))) - 0.5 * Convert.ToDouble(KInverse.ElementWiseMultiplyAndSum(dK_dLengthScale));
        double gradSignalVariance = 0.5 * Convert.ToDouble(alpha.DotProduct(dK_dSignalVariance.Multiply(alpha))) - 0.5 * Convert.ToDouble(KInverse.ElementWiseMultiplyAndSum(dK_dSignalVariance));

        return (gradLengthScale, gradSignalVariance);
    }

    /// <summary>
    /// Computes the derivative of the kernel matrix with respect to the specified hyperparameter.
    /// </summary>
    /// <param name="x">The feature matrix of samples.</param>
    /// <param name="lengthScale">The current length scale hyperparameter.</param>
    /// <param name="signalVariance">The current signal variance hyperparameter.</param>
    /// <param name="isLengthScale">True if computing derivative with respect to length scale, false for signal variance.</param>
    /// <returns>The computed derivative matrix.</returns>
    private Matrix<T> ComputeKernelMatrixDerivative(Matrix<T> x, double lengthScale, double signalVariance, bool isLengthScale)
    {
        var squaredDistances = RegressionEngineOps.PairwiseSquaredDistances(x, x);
        var kernelValues = RBFKernelFromSquaredDistances(squaredDistances, lengthScale, signalVariance);

        if (isLengthScale)
        {
            // dK/dl = K * d / l^3
            var scaledDistances = Engine.TensorDivideScalar(
                Tensor<T>.FromMatrix(squaredDistances), NumOps.FromDouble(lengthScale * lengthScale * lengthScale));
            return Engine.TensorMultiply(Tensor<T>.FromMatrix(kernelValues), scaledDistances).ToMatrix();
        }

        // dK/ds = K / s
        return Engine.TensorDivideScalar(Tensor<T>.FromMatrix(kernelValues), NumOps.FromDouble(signalVariance)).ToMatrix();
    }

    /// <summary>
    /// Gets metadata about the Gaussian Process Regression model and its configuration.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type and configuration options. This information
    /// can be useful for model management, comparison, and documentation purposes. The metadata includes the noise
    /// level, hyperparameter optimization settings, and current hyperparameter values.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about your Gaussian Process Regression model.
    /// 
    /// The metadata includes:
    /// - The type of model (Gaussian Process Regression)
    /// - Noise level: How much random noise is assumed in the data
    /// - Whether hyperparameter optimization was performed
    /// - Length scale: How quickly the correlation between points falls off with distance
    /// - Signal variance: The overall variance of the process
    /// 
    /// This information is helpful when:
    /// - Comparing different models
    /// - Documenting your model's configuration
    /// - Troubleshooting model performance
    /// - Understanding the model's behavior
    /// 
    /// Example:
    /// ```csharp
    /// var metadata = gpr.GetModelMetadata();
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// ```
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NoiseLevel"] = Options.NoiseLevel;
        metadata.AdditionalInfo["OptimizeHyperparameters"] = Options.OptimizeHyperparameters;
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        metadata.AdditionalInfo["Tolerance"] = Options.Tolerance;
        metadata.AdditionalInfo["LengthScale"] = Options.LengthScale;
        metadata.AdditionalInfo["SignalVariance"] = Options.SignalVariance;

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the Gaussian Process Regression model with the same configuration.
    /// </summary>
    /// <returns>
    /// A new instance of <see cref="GaussianProcessRegression{T}"/> with the same configuration as the current instance.
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method creates a new Gaussian Process Regression model that has the same configuration as the current instance.
    /// It's used for model persistence, cloning, and transferring the model's configuration to new instances.
    /// The new instance will have the same hyperparameters and options as the original,
    /// but will not share learned data unless explicitly trained with the same dataset.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes a fresh copy of the current model with the same settings.
    /// 
    /// It's like creating a blueprint copy of your model that can be used to:
    /// - Save your model's settings
    /// - Create a new identical model
    /// - Transfer your model's configuration to another system
    /// 
    /// This is useful when you want to:
    /// - Create multiple similar Gaussian Process models
    /// - Save a model's configuration for later use
    /// - Reset a model while keeping its hyperparameters
    /// 
    /// Note that while the settings are copied, the training data and learned patterns are not automatically
    /// transferred, so the new instance will need training before it can make predictions.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create and return a new instance with the same configuration
        return new GaussianProcessRegression<T>(Options, Regularization)
        {
            _askedLengthScale = _askedLengthScale,
            _askedSignalVariance = _askedSignalVariance,
            _fittedLengthScale = _fittedLengthScale,
            _fittedSignalVariance = _fittedSignalVariance,
        };
    }
}
