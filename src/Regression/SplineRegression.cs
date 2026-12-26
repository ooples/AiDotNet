using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements spline regression, which models nonlinear relationships by fitting piecewise polynomial functions.
/// This advanced regression technique offers more flexibility than simple linear regression by allowing the model
/// to change its behavior across different regions of the data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Spline regression uses basis functions centered at specific points called knots. The model combines:
/// - A constant term
/// - Polynomial terms of the input features (up to a specified degree)
/// - Spline terms that activate beyond each knot
///
/// This creates a piecewise function that can smoothly adapt to local patterns in the data.
/// </para>
/// <para><b>For Beginners:</b> Spline regression is like drawing a curve through your data that can bend and adjust
/// at specific points (called knots).
/// 
/// Think of it like this:
/// - Instead of forcing a single straight line through all your data
/// - The model places connection points (knots) where the curve can change direction
/// - These knots let the model adapt to different patterns in different regions of your data
/// 
/// For example, if modeling how temperature affects plant growth:
/// - Below freezing: plants don't grow at all (flat line)
/// - From freezing to optimal: growth increases rapidly (steep curve)
/// - Above optimal: growth slows again (flatter curve)
/// 
/// A spline regression can capture these changing relationships much better than a simple line.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a spline regression with piecewise polynomial fitting
/// var options = new SplineRegressionOptions();
///
/// // Prepare training data: 6 samples with 1 feature
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 }, { 6 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 1.0, 3.5, 4.0, 3.8, 5.5, 8.0 });
///
/// // Train with piecewise polynomials at knot points
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SplineRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 3.5 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Spline Models for Observational Data", "https://doi.org/10.1137/1.9781611970128")]
public partial class SplineRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Configuration options for the spline regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control key aspects of the spline regression algorithm, including the number
    /// of knots to use and the polynomial degree of the spline functions.
    /// </para>
    /// <para><b>For Beginners:</b> These settings determine how flexible your model will be:
    /// 
    /// - The number of knots controls how many times your curve can change its behavior
    /// - The degree controls how smoothly the curve bends (higher degree = smoother curves)
    /// 
    /// Like adjusting the sensitivity settings on a drawing tool, these options help
    /// you balance between a model that's too rigid (underfitting) and one that's too
    /// wiggly (overfitting).
    /// </para>
    /// </remarks>
    private readonly SplineRegressionOptions _options;

    /// <summary>
    /// The collection of knot points for each feature.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each vector in this list contains the knot positions for a specific input feature. Knots are
    /// the values where the spline functions change their behavior, allowing the model to adapt
    /// to different regions in the data.
    /// </para>
    /// <para><b>For Beginners:</b> Knots are like the special points where your curve can change direction.
    /// 
    /// Think of knots as the joints in a flexible pipe:
    /// - The pipe can bend at each joint
    /// - Between joints, the pipe follows a smooth curve
    /// - More joints = more places where the pipe can change direction
    /// 
    /// These knots help the model capture changing patterns across your data range.
    /// </para>
    /// </remarks>
    private List<Vector<T>> _knots;

    /// <summary>
    /// The coefficients for the spline model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These coefficients determine the weight of each basis function in the final model. The vector includes
    /// coefficients for the constant term, polynomial terms, and spline terms.
    /// </para>
    /// <para><b>For Beginners:</b> These are the numbers that define your model's behavior.
    /// 
    /// Think of coefficients like recipe ingredients:
    /// - Each ingredient (basis function) contributes to the final dish (prediction)
    /// - The coefficients tell you how much of each ingredient to use
    /// - The model finds the perfect "recipe" during training
    /// 
    /// The coefficients are what the model learns when you train it on your data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.Buffer]
    private Vector<T> _coefficients;

    /// <summary>
    /// Creates a new spline regression model.
    /// </summary>
    /// <param name="options">
    /// Optional configuration settings for the spline regression model. These settings control aspects like:
    /// - The number of knots to use for each feature
    /// - The polynomial degree of the spline functions
    /// - The matrix decomposition method used for solving the system
    /// If not provided, default options will be used.
    /// </param>
    /// <param name="regularization">
    /// Optional regularization method to prevent overfitting. Regularization is a technique that helps
    /// the model perform better on new, unseen data by preventing it from fitting the training data too closely.
    /// If not provided, no regularization will be applied.
    /// </param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new spline regression model with the specified configuration options and
    /// regularization method. If options are not provided, default values are used. The constructor
    /// initializes the knots list and coefficients vector to empty collections, which will be populated
    /// during training.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up a new spline regression model before training.
    /// 
    /// Think of it like preparing to build a flexible curve:
    /// - You decide how many bend points (knots) you want
    /// - You choose how smooth the curve should be (degree)
    /// - You can add safeguards to prevent the curve from becoming too wiggly (regularization)
    /// 
    /// After setting up the model with these options, you'll need to train it on your data
    /// to find the actual curve that best fits your points.
    /// </para>
    /// </remarks>
    public SplineRegression(SplineRegressionOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
    : base(options ??= new SplineRegressionOptions(), regularization)
    {
        _options = options;
        _knots = new List<Vector<T>>();
        _coefficients = new Vector<T>(0);
    }

    /// <summary>
    /// Spline regression solves analytically — no optimizer parameter injection needed.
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
    /// Returns original feature indices (not expanded spline basis indices).
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        return Enumerable.Range(0, _knots.Count > 0 ? _knots.Count : 0);
    }

    /// <summary>
    /// Optimizes the spline regression model using the provided input data and target values.
    /// </summary>
    /// <param name="x">The input feature matrix, where rows represent observations and columns represent features.</param>
    /// <param name="y">The target values vector containing the actual output values to predict.</param>
    /// <remarks>
    /// <para>
    /// This method implements the core optimization for spline regression. It:
    /// 1. Generates appropriate knots for each feature based on data distribution
    /// 2. Creates basis functions for the model (constant, polynomial, and spline terms)
    /// 3. Applies regularization to the basis functions if configured
    /// 4. Solves the linear system to find optimal coefficients
    /// 5. Applies regularization to the coefficients if configured
    /// </para>
    /// <para><b>For Beginners:</b> This method finds the best curve to fit your data points.
    /// 
    /// The process works like this:
    /// 
    /// 1. The model places knots (bend points) at strategic positions in your data
    /// 2. It creates a set of special functions that can form curves with bends at these knots
    /// 3. It finds the perfect combination of these functions to match your data
    /// 4. If regularization is enabled, it ensures the curve stays reasonably smooth
    /// 
    /// After optimization, the model has learned the specific curve shape that best represents
    /// the pattern in your data.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        // Generate knots for each feature
        _knots = new List<Vector<T>>();
        for (int i = 0; i < x.Columns; i++)
        {
            _knots.Add(GenerateKnots(x.GetColumn(i)));
        }

        // Generate basis functions
        var basisFunctions = GenerateBasisFunctions(x);

        // Least squares on the spline basis. The basis spans powers of x up to the degree, so its raw columns
        // differ in scale by orders of magnitude (cond(B'B) = 2e11 on one Diabetes feature); each column is
        // scaled to unit norm first, which brings that to 6e5 and leaves the fitted function unchanged. The
        // ridge of 1e-4 that used to be added unconditionally "for stability" changed the fit itself (by up to
        // 39 on Diabetes against an unpenalized cubic spline) and is gone; a regularization the caller
        // configures is still applied, with its strength measured in the original basis units.
        int basisCount = basisFunctions.Columns;
        var norms = Engine.TensorSqrt(Engine.ReduceSum(
            Engine.TensorSquare(Tensor<T>.FromMatrix(basisFunctions)), new[] { 0 }, keepDims: false));
        var scales = Engine.TensorWhere(
            Engine.TensorGreaterThan(norms, NumOps.Zero), norms, Engine.TensorOnesLike(norms)).ToVector();

        var scaledBasis = Engine.TensorDivide(
            Tensor<T>.FromMatrix(basisFunctions),
            Engine.TensorBroadcastTo(Tensor<T>.FromVector(scales).Reshape(new[] { 1, basisCount }),
                new[] { basisFunctions.Rows, basisCount })).ToMatrix();
        var xTx = scaledBasis.Transpose().Multiply(scaledBasis);

        // Symmetrize X'X to handle floating-point rounding in matrix multiplication
        // (X'X is mathematically symmetric but may have tiny asymmetries)
        // A / 2 + A^T / 2: halving by a power of two is exact, so the diagonal is unchanged, and halving
        // before the addition keeps entries near the type's maximum from overflowing.
        T half = NumOps.FromDouble(0.5);
        xTx = Engine.MatrixAdd(
            Engine.MatrixMultiplyScalar(xTx, half), Engine.MatrixMultiplyScalar(Engine.MatrixTranspose(xTx), half));

        var regularizationStrength = Regularization?.GetOptions().Strength ?? 0.0;
        if (regularizationStrength > 0)
        {
            // lambda * ||b||^2 in the original units is lambda * ||b_scaled / s||^2 here.
            var penalty = Engine.Divide(
                Engine.Fill(basisCount, NumOps.FromDouble(regularizationStrength)), Engine.Multiply(scales, scales));
            xTx = RegressionEngineOps2.AddDiagonal(xTx, penalty);
        }

        var xTy = scaledBasis.Transpose().Multiply(y);
        Vector<T> scaledCoefficients;
        try
        {
            scaledCoefficients = MatrixSolutionHelper.SolveLinearSystem(xTx, xTy, _options.DecompositionType);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or ArithmeticException)
        {
            // A rank-deficient basis (collinear features): the minimum-norm least-squares solution.
            scaledCoefficients = RegressionEngineOps2.SolveLeastSquares(scaledBasis, y);
        }

        if (!RegressionEngineOps2.AllFinite(scaledCoefficients))
        {
            scaledCoefficients = RegressionEngineOps2.SolveLeastSquares(scaledBasis, y);
        }

        _coefficients = Engine.Divide(scaledCoefficients, scales);
    }

    /// <summary>
    /// Generates the basis functions matrix for the input data.
    /// </summary>
    /// <param name="x">The input feature matrix.</param>
    /// <returns>A matrix of basis function values for each observation.</returns>
    /// <remarks>
    /// <para>
    /// This method constructs the basis functions used in the spline regression model. It creates:
    /// 1. A constant term (intercept)
    /// 2. Polynomial terms for each feature up to the specified degree
    /// 3. Spline terms for each knot and feature
    /// 
    /// The resulting matrix contains the values of each basis function evaluated at each data point.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates the building blocks for your flexible curve.
    /// 
    /// Think of basis functions like a set of different shaped pieces:
    /// - A flat piece (the constant term)
    /// - Basic curve pieces of different steepness (polynomial terms)
    /// - Special pieces that activate after passing each knot point
    /// 
    /// By combining these pieces with different weights (coefficients), the model
    /// can create a wide variety of curve shapes to match your data pattern.
    /// </para>
    /// </remarks>
    private Matrix<T> GenerateBasisFunctions(Matrix<T> x)
    {
        int totalBasis = 1; // Constant term
        for (int i = 0; i < x.Columns; i++)
        {
            totalBasis += _options.Degree + _knots[i].Length;
        }

        if (x.Rows == 0)
        {
            return new Matrix<T>(0, totalBasis);
        }

        // Build each basis column as a whole vector, then stack them as the columns of the matrix.
        var columns = new List<Tensor<T>>(totalBasis) { Engine.Fill(x.Rows, NumOps.One).AsTensor() };
        var zeros = Engine.FillZero<T>(x.Rows).AsTensor();
        T splineDegree = NumOps.FromDouble(_options.Degree);

        for (int feature = 0; feature < x.Columns; feature++)
        {
            var featureVector = x.GetColumn(feature);

            // Linear and higher-order terms: x, x^2, ..., x^degree
            if (_options.Degree > 0)
            {
                var powers = RegressionEngineOps2.PolynomialExpand(
                    new Tensor<T>(new[] { x.Rows, 1 }, featureVector).ToMatrix(), _options.Degree);
                columns.Add(Tensor<T>.FromMatrix(powers));
            }

            // Knot terms: (x - knot)^degree where x > knot, else 0
            var knots = _knots[feature];
            foreach (var knot in knots)
            {
                var diff = Engine.Subtract(featureVector, Engine.Fill(x.Rows, knot)).AsTensor();
                columns.Add(Engine.TensorWhere(
                    Engine.TensorGreaterThan(diff, NumOps.Zero),
                    Engine.TensorPower(diff, splineDegree),
                    zeros));
            }
        }

        // Bias and knot terms are rank-1 columns; the polynomial block is already [rows, degree].
        var basis = Engine.TensorConcatenate(
            columns.Select(c => c.Rank == 1 ? Engine.Reshape(c, new[] { x.Rows, 1 }) : c).ToArray(), 1).ToMatrix();

        return basis;
    }

    /// <summary>
    /// Predicts target values for a matrix of input features.
    /// </summary>
    /// <param name="input">The input feature matrix for which to make predictions.</param>
    /// <returns>A vector of predicted values, one for each row in the input matrix.</returns>
    /// <remarks>
    /// <para>
    /// This method makes predictions for multiple input samples. It:
    /// 1. Generates the basis functions for the input data
    /// 2. Multiplies these basis functions by the model coefficients to get predictions
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions for new data.
    /// 
    /// The prediction process works like this:
    /// 1. The model transforms your input data into the special basis functions
    /// 2. It applies the learned coefficients to these functions
    /// 3. It combines the results to produce the final predictions
    /// 
    /// It's like using your recipe (the model) to prepare new dishes (predictions)
    /// using new ingredients (input data).
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        RegressionTrainingRows.ValidateQuery(input, _coefficients.Length > 0, _knots.Count);
        var basisFunctions = GenerateBasisFunctions(input);
        return basisFunctions.Multiply(_coefficients);
    }

    /// <summary>
    /// Predicts a target value for a single input feature vector.
    /// </summary>
    /// <param name="input">The input feature vector for which to make a prediction.</param>
    /// <returns>The predicted value for the input vector.</returns>
    /// <remarks>
    /// <para>
    /// This method makes a prediction for a single input sample by:
    /// 1. Converting the input vector to a matrix with one row
    /// 2. Generating the basis functions for this matrix
    /// 3. Multiplying by the coefficients to get a prediction
    /// 4. Extracting the single prediction value
    /// </para>
    /// <para><b>For Beginners:</b> This method predicts the output for a single data point.
    /// 
    /// It works just like the batch prediction method, but for just one input:
    /// 1. Transform the single input into basis functions
    /// 2. Apply the learned coefficients
    /// 3. Return the resulting prediction
    /// 
    /// For example, given a house's features, it would return a single predicted price.
    /// </para>
    /// </remarks>
    protected override T PredictSingle(Vector<T> input)
    {
        var basisFunctions = GenerateBasisFunctions(new Matrix<T>([input]));
        return basisFunctions.Multiply(_coefficients)[0];
    }

    /// <summary>
    /// Generates knots for a single feature vector.
    /// </summary>
    /// <param name="x">The feature vector for which to generate knots.</param>
    /// <returns>A vector of knot positions for the feature.</returns>
    /// <remarks>
    /// <para>
    /// This method determines appropriate knot positions for a feature by:
    /// 1. Sorting the feature values in ascending order
    /// 2. Selecting values at regular percentiles of the sorted data
    /// 
    /// This approach ensures that knots are placed where they can effectively capture
    /// the distribution of the data.
    /// </para>
    /// <para><b>For Beginners:</b> This method decides where to place the bend points in your curve.
    /// 
    /// Think of it like this:
    /// - It first arranges all your data points from smallest to largest
    /// - It then places knots at evenly spaced positions throughout this range
    /// - This ensures the knots cover the full range of your data distribution
    /// 
    /// For example, if your data ranges from 0 to 100, and you want 3 knots,
    /// they might be placed at approximately 25, 50, and 75.
    /// </para>
    /// </remarks>
    private Vector<T> GenerateKnots(Vector<T> x)
    {
        int numKnots = _options.NumberOfKnots;
        var sortedX = x.OrderBy(v => Convert.ToDouble(v)).ToArray();
        var knotIndices = Enumerable.Range(1, numKnots)
            .Select(i => (int)Math.Round((double)(i * (sortedX.Length - 1)) / (numKnots + 1)))
            .ToArray();

        return new Vector<T>([.. knotIndices.Select(i => sortedX[i])]);
    }

    /// <summary>
    /// Returns the type identifier for this regression model.
    /// </summary>
    /// <returns>
    /// The model type identifier for spline regression.
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method returns the enum value that identifies this model as a spline regression model. This is used 
    /// for model identification in serialization/deserialization and for logging purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method simply tells the system what kind of model this is.
    /// 
    /// It's like a name tag for the model that says "I am a spline regression model."
    /// This is useful when:
    /// - Saving the model to a file
    /// - Loading a model from a file
    /// - Logging information about the model
    /// 
    /// You generally won't need to call this method directly in your code.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Creates a new instance of the Spline Regression model with the same configuration.
    /// </summary>
    /// <returns>A new instance of the Spline Regression model.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the creation fails or required components are null.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a deep copy of the current Spline Regression model, including its options,
    /// knots, coefficients, and regularization settings. The new instance is completely independent of the original,
    /// allowing modifications without affecting the original model.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact copy of your trained model.
    /// 
    /// Think of it like making a perfect duplicate of your flexible curve:
    /// - It copies all the configuration settings (like number of knots and degree)
    /// - It preserves the locations of all bend points (knots)
    /// - It duplicates all the coefficients that define the curve's shape
    /// 
    /// Creating a copy is useful when you want to:
    /// - Create a backup before further modifying the model
    /// - Create variations of the same model for different purposes
    /// - Share the model with others while keeping your original intact
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        var newModel = new SplineRegression<T>(_options, Regularization);

        // Deep copy the knots list
        newModel._knots = new List<Vector<T>>();
        foreach (var knotVector in _knots)
        {
            newModel._knots.Add(knotVector.Clone());
        }

        // Deep copy the coefficients
        if (_coefficients != null)
        {
            newModel._coefficients = _coefficients.Clone();
        }

        return newModel;
    }
}
