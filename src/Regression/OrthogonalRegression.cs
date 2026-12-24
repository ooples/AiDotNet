using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements orthogonal regression (also known as total least squares), which minimizes the perpendicular 
/// distance from data points to the fitted line or hyperplane.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Unlike ordinary least squares regression which minimizes vertical distances, orthogonal regression 
/// minimizes the perpendicular (orthogonal) distance from each data point to the regression line or hyperplane.
/// This approach is more appropriate when both dependent and independent variables contain measurement errors.
/// </para>
/// <para>
/// The algorithm works by centering the data, optionally scaling the variables, and then finding the 
/// solution using matrix decomposition methods such as SVD (Singular Value Decomposition).
/// </para>
/// <para>
/// Use it for measurements with noise of similar size in the inputs and the target, not for general prediction. When
/// some inputs are nearly linear combinations of others, it can fit that relation instead of the target and predict
/// worse than the mean: on scikit-learn's diabetes data the error is several times that of predicting the mean.
/// </para>
/// <para>
/// For Beginners:
/// Orthogonal regression is useful when you're not sure which variable is dependent and which is independent,
/// or when both variables have measurement errors. Think of it as finding the line that's as close as possible
/// to all points when measuring distance perpendicular to the line, rather than just vertically.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an orthogonal (total least squares) regression model
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train minimizing perpendicular distance to the hyperplane
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new OrthogonalRegression&lt;double&gt;())
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Total Least Squares and Errors-in-Variables Modeling", "https://doi.org/10.1007/978-94-017-3552-0")]
public partial class OrthogonalRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the orthogonal regression model.
    /// </summary>
    /// <value>
    /// Contains settings like tolerance, maximum iterations, and whether to scale variables.
    /// </value>
    private readonly OrthogonalRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new instance of the OrthogonalRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the orthogonal regression model. If null, default options will be used.</param>
    /// <param name="regularization">An L2 penalty on the coefficients, or null for plain total least squares.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the orthogonal regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// <para>
    /// With an L2 penalty of strength k the model minimizes 1/2 ||y - Xb||^2 / (1 + ||b||^2) + k/2 ||b||^2, the Tikhonov
    /// form of total least squares (Beck and Ben-Tal 2006). The penalty applies to the coefficients of the variables as
    /// fitted, so to the standardized ones when <see cref="OrthogonalRegressionOptions{T}.ScaleVariables"/> is set, and
    /// never to the intercept. Where collinear features leave the solution undetermined, it is sought among the combinations
    /// of the training rows, the usual choice for total least squares. Training refuses other penalties.
    /// </para>
    /// </remarks>
    public OrthogonalRegression(OrthogonalRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new OrthogonalRegressionOptions<T>();
    }

    /// <summary>
    /// Trains the orthogonal regression model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This method performs the following steps:
    /// 1. Centers the data by subtracting the mean from each feature and the target, unless there is no intercept
    /// 2. Optionally scales the variables to have unit variance
    /// 3. Finds the solution from the singular vectors of the augmented matrix [X y], or, with an L2 penalty, from those of X
    /// 4. Maps the coefficients back to the units of the data and computes the intercept
    /// </para>
    /// <para>
    /// For Beginners:
    /// Training is the process where the model learns from your data. The algorithm first centers the data
    /// (subtracts the average from each variable) and optionally scales it (makes all variables have similar ranges).
    /// Then it uses advanced matrix math to find the best-fitting line or plane that minimizes the perpendicular
    /// distance from all points. The result is a set of coefficients that define this line or plane.
    /// </para>
    /// </remarks>
    /// <exception cref="NotSupportedException">The configured regularization is not an L2 penalty.</exception>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int p = x.Columns;
        var (l1, l2) = GetPenalty();
        if (l1 > 0.0)
        {
            throw new NotSupportedException(
                $"{nameof(OrthogonalRegression<T>)} supports L2 regularization only; {Regularization.GetType().Name} adds an " +
                "L1 penalty. Use L2Regularization, or a Lasso or Elastic Net regression.");
        }

        bool eigen = _options.DecompositionType switch
        {
            MatrixDecompositionType.Svd => false,
            MatrixDecompositionType.Eigen => true,
            _ => throw new NotSupportedException(
                $"{nameof(OrthogonalRegression<T>)} finds its solution among singular vectors or eigenvectors; " +
                $"{_options.DecompositionType} gives neither. Use Svd or Eigen."),
        };

        // Center the data; without an intercept the fit goes through the origin
        var xTensor = Tensor<T>.FromMatrix(x);
        var meanRow = _options.UseIntercept
            ? Engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true)
            : new Tensor<T>(new[] { 1, p });
        Vector<T> meanX = meanRow.Reshape(new[] { p }).ToVector();
        T meanY = _options.UseIntercept ? y.Mean() : NumOps.Zero;

        Matrix<T> centeredX = Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(meanRow, new[] { n, p })).ToMatrix();
        Vector<T> centeredY = y.Subtract(meanY);

        // Scale the variables if option is set
        // Both X and Y must be scaled consistently for TLS to work correctly
        Vector<T> scaleX = Vector<T>.CreateDefault(p, NumOps.One);
        T scaleY = NumOps.One;
        if (_options.ScaleVariables)
        {
            // Penalized TLS uses sample standard deviations. A common scaling changes the size of the
            // residual relative to the penalty, even though it cancels in the unpenalized fit.
            // Without an intercept the scale is the root mean square.
            T correction = l2 > 0.0 && n > 1 && _options.UseIntercept ? NumOps.FromDouble((double)n / (n - 1)) : NumOps.One;
            var columnVariances = new Vector<T>(centeredX.Transpose().GetRows().Select(Spread));
            scaleX = Engine.Sqrt(Engine.Multiply(columnVariances, correction));
            var scaleTensor = Tensor<T>.FromVector(scaleX);
            var divisors = Engine.TensorWhere(
                Engine.TensorEquals(scaleTensor, NumOps.Zero),
                Tensor<T>.FromVector(Engine.Fill(p, NumOps.One)),
                scaleTensor);
            centeredX = Engine.TensorDivide(
                Tensor<T>.FromMatrix(centeredX),
                Engine.TensorBroadcastTo(divisors.Reshape(new[] { 1, p }), new[] { n, p })).ToMatrix();

            // Scale Y as well to keep the augmented matrix in consistent units
            T yVariance = NumOps.Multiply(Spread(centeredY), correction);
            scaleY = NumOps.Sqrt(yVariance);
            if (!NumOps.Equals(scaleY, NumOps.Zero))
            {
                centeredY = Engine.Divide(centeredY, scaleY);
            }
        }

        if (l2 > 0.0)
        {
            var penalized = PenalizedTotalLeastSquares.Fit(
                Tensor<T>.FromMatrix(centeredX).Cast<double>().ToMatrix(), centeredY.AsTensor().Cast<double>().ToVector(), l2,
                _options.Tolerance, _options.MaxIterations, eigen);
            Coefficients = Unscale(new Vector<double>(penalized).AsTensor().Cast<T>().ToVector(), scaleX, scaleY);
            Intercept = NumOps.Subtract(meanY, Coefficients.DotProduct(meanX));
            return;
        }

        // Total Least Squares via SVD of the augmented matrix [X | y]
        // The TLS solution is extracted from the last right singular vector of [X y].
        Matrix<T> augmentedMatrix = Engine.TensorConcatenate(
            new[] { Tensor<T>.FromMatrix(centeredX), new Tensor<T>(new[] { n, 1 }, centeredY) }, 1).ToMatrix();

        // The model is total least squares: the hyperplane minimizing the sum of squared ORTHOGONAL distances
        // (Golub & Van Loan 1980), on standardized variables when ScaleVariables is set. That fit always has a
        // larger VERTICAL residual sum of squares than ordinary least squares, so the previous rule -- keep TLS
        // only when its vertical residuals beat a ridge fit -- returned the ridge fit on essentially every
        // dataset. The ridge solution is now only the fallback for when TLS is undefined (the last right
        // singular vector has no y component) or the SVD fails.
        var ridgeCoeffs = ComputeRidgeCoefficients(centeredX, centeredY, scaleX, scaleY, p);
        Coefficients = ridgeCoeffs;
        Intercept = NumOps.Subtract(meanY, ridgeCoeffs.DotProduct(meanX));

        try
        {
            var direction = eigen ? SmallestEigenvector(augmentedMatrix) : SmallestSingularVector(augmentedMatrix);
            T vLast = direction[p];
            if (NumOps.GreaterThan(NumOps.Abs(vLast), NumOps.FromDouble(1e-14)))
            {
                // TLS coefficient in scaled space: -v_j / v_last, unscaled by scaleY / scaleX[j].
                // Zero-variance feature: scaleX[j] ~ 0 means the column is constant and contributes no
                // information; its coefficient is 0 rather than an Inf/NaN.
                var scaledCoeffs = Engine.Divide(
                    Engine.Multiply(direction.GetSubVector(0, p), NumOps.Negate(NumOps.One)), vLast);
                var tlsCoeffs = Unscale(scaledCoeffs, scaleX, scaleY);

                Coefficients = tlsCoeffs;
                Intercept = NumOps.Subtract(meanY, tlsCoeffs.DotProduct(meanX));
            }
        }
        catch (Exception ex) when (
            ex is InvalidOperationException ||
            ex is ArithmeticException)
        {
            // SVD decomposition failed on ill-conditioned matrix; ridge OLS
            // already selected above. Narrow the catch so unexpected
            // exceptions (NullReferenceException, ArgumentException for
            // shape mismatches, etc.) bubble up instead of being swallowed
            // as 'numerical failure'.
            System.Diagnostics.Debug.WriteLine(
                $"[OrthogonalRegression] TLS fallback to ridge OLS: {ex.GetType().Name}: {ex.Message}");
        }
    }

    /// <summary>The variance, or the mean square when there is no intercept.</summary>
    private T Spread(Vector<T> values) => _options.UseIntercept
        ? values.Variance()
        : NumOps.Divide(values.DotProduct(values), NumOps.FromDouble(Math.Max(1, values.Length)));

    private static Vector<T> SmallestSingularVector(Matrix<T> matrix)
    {
        var vt = new SvdDecomposition<T>(matrix).Vt;
        return vt.GetRow(vt.Rows - 1);
    }

    private Vector<T> SmallestEigenvector(Matrix<T> matrix)
    {
        var decomposition = new EigenDecomposition<T>(matrix.Transpose().Multiply(matrix));
        int smallest = 0;
        for (int i = 1; i < decomposition.EigenValues.Length; i++)
        {
            if (NumOps.LessThan(decomposition.EigenValues[i], decomposition.EigenValues[smallest])) smallest = i;
        }

        return decomposition.EigenVectors.GetColumn(smallest);
    }

    private Vector<T> ComputeRidgeCoefficients(
        Matrix<T> centeredX, Vector<T> centeredY,
        Vector<T> scaleX, T scaleY, int p)
    {
        var xTx = centeredX.Transpose().Multiply(centeredX);
        xTx = Engine.MatrixAdd(xTx, Matrix<T>.CreateDiagonal(Engine.Fill(xTx.Rows, NumOps.FromDouble(1e-8))));
        var xTy = centeredX.Transpose().Multiply(centeredY);
        var ridge = xTx.Inverse().Multiply(xTy);
        return Unscale(ridge.GetSubVector(0, p), scaleX, scaleY);
    }

    /// <summary>
    /// Map coefficients to the original units. Mask constant columns before dividing by their scale.
    /// </summary>
    private Vector<T> Unscale(Vector<T> coefficients, Vector<T> scaleX, T scaleY)
    {
        var scales = Tensor<T>.FromVector(scaleX);
        var constant = Engine.TensorLessThan(Engine.TensorAbs(scales), NumOps.FromDouble(1e-14));
        var divisors = Engine.TensorWhere(constant, Tensor<T>.FromVector(Engine.Fill(scaleX.Length, NumOps.One)), scales);
        var active = Engine.TensorWhere(constant, Tensor<T>.FromVector(Engine.FillZero<T>(coefficients.Length)),
            Tensor<T>.FromVector(coefficients));
        return Engine.Multiply(Engine.Divide(active.ToVector(), divisors.ToVector()), scaleY);
    }
}
