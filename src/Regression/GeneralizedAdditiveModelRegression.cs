using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements a Generalized Additive Model (GAM) for regression, which models the target as a sum of smooth functions
/// of individual features, allowing for flexible nonlinear relationships while maintaining interpretability.
/// </summary>
/// <remarks>
/// <para>
/// Generalized Additive Models extend linear regression by allowing nonlinear relationships between features and the target
/// variable, while maintaining additivity. Each feature is transformed using basis functions (typically splines), and
/// the model is expressed as a sum of these transformations. This approach balances flexibility and interpretability,
/// as the effect of each feature can be visualized independently.
/// </para>
/// <para><b>For Beginners:</b> A Generalized Additive Model is like a more flexible version of linear regression.
/// 
/// Instead of assuming that each feature has a straight-line relationship with the target (like y = mx + b),
/// GAMs allow each feature to have its own curved relationship with the target. The model then adds up
/// all these individual curves to make a prediction.
/// 
/// Think of it this way:
/// - Linear regression: House price = a × Size + b × Age + c × Location + ...
/// - GAM: House price = f1(Size) + f2(Age) + f3(Location) + ...
///   Where f1, f2, f3 are curves rather than straight lines
/// 
/// The benefit is that you can:
/// - Capture more complex patterns in your data
/// - Still understand how each feature individually affects the prediction
/// - Visualize the shape of the relationship for each feature
/// 
/// GAMs are a good middle ground between simple linear models and complex "black box" models
/// like neural networks.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a GAM with smooth spline functions per feature
/// var options = new GeneralizedAdditiveModelOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with smooth nonlinear functions for each feature
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GeneralizedAdditiveModel&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (sum of smooth feature functions)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Interpretable)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Generalized Additive Models", "https://doi.org/10.1214/ss/1177013604", Year = 1986, Authors = "Trevor Hastie, Robert Tibshirani")]
public partial class GeneralizedAdditiveModel<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the Generalized Additive Model.
    /// </summary>
    private readonly GeneralizedAdditiveModelOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Matrix of basis functions applied to the input features.
    /// </summary>
    [Buffer]
    private Matrix<T> _basisFunctions;

    /// <summary>
    /// Vector of model coefficients for the basis functions.
    /// </summary>
    [Buffer]
    private Vector<T> _coefficients;
    [Buffer]
    private Vector<T> _basisScales = new Vector<T>(0);

    /// <summary>
    /// Knots fitted from the TRAINING feature distribution, one knot vector per feature
    /// column. Reused at predict time so test-data basis functions are evaluated against
    /// the same break-points the coefficients were learned over — without this, knots
    /// were recomputed from each call's input data, and predictions on a held-out
    /// distribution landed in a completely different basis (Hastie &amp; Tibshirani 1986
    /// §4: knot placement is part of the fitted model, not a per-call decision).
    /// </summary>
    [Buffer]
    private List<Vector<T>>? _trainingKnots;

    /// <summary>
    /// Initializes a new instance of the <see cref="GeneralizedAdditiveModel{T}"/> class.
    /// </summary>
    /// <param name="options">Optional configuration options for the Generalized Additive Model.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Generalized Additive Model with the specified options and regularization
    /// strategy. If no options are provided, default values are used. If no regularization is specified, no regularization
    /// is applied.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new GAM model.
    /// 
    /// When creating a GAM, you can specify:
    /// - Options: Controls how many splines to use and their shape
    /// - Regularization: Helps prevent the model from becoming too wiggly or overfitting
    /// 
    /// If you don't specify these parameters, the model will use reasonable default settings.
    /// 
    /// Example:
    /// ```csharp
    /// // Create a GAM with default settings
    /// var gam = new GeneralizedAdditiveModel&lt;double&gt;();
    /// 
    /// // Create a GAM with custom options
    /// var options = new GeneralizedAdditiveModelOptions&lt;double&gt; { 
    ///     NumSplines = 10,
    ///     Degree = 3
    /// };
    /// var customGam = new GeneralizedAdditiveModel&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public GeneralizedAdditiveModel(
        GeneralizedAdditiveModelOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new GeneralizedAdditiveModelOptions<T>();
        _basisFunctions = new Matrix<T>(0, 0);
        _coefficients = new Vector<T>(0);
    }

    /// <summary>
    /// Trains the Generalized Additive Model using the provided input features and target values.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <remarks>
    /// <para>
    /// This method builds the Generalized Additive Model by creating basis functions (splines) for each feature,
    /// and then fitting coefficients to these basis functions to minimize the prediction error.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model how to make predictions using your data.
    /// 
    /// During training:
    /// 1. The model transforms each feature into a set of basis functions (mathematical curves)
    /// 2. For each feature, it creates multiple basis functions to capture different aspects of the relationship
    /// 3. It then finds the best coefficients (weights) for each basis function
    /// 4. These coefficients determine how much each curve contributes to the final prediction
    /// 
    /// After training, the model can predict values for new data by applying these same transformations
    /// and combining them according to the learned coefficients.
    /// 
    /// Example:
    /// ```csharp
    /// // Train the model
    /// gam.Train(features, targets);
    /// ```
    /// </para>
    /// </remarks>
    /// <summary>GAM doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector and anything pairing the two by
    /// length saw parameters the model claimed not to have.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ValidateInputs(x, y);
        TrainingFeatureCount = x.Columns;

        // An additive regression spline (Hastie & Tibshirani 1986): every feature gets the cubic (Degree) polynomial
        // terms x, ..., x^Degree plus a truncated-power term (x - k)_+^Degree at each of its NumSplines knots, and the
        // whole additive basis is fitted by least squares. Three things here made it something else: the basis had
        // only the truncated-power terms (no polynomial part, so below the first knot every feature's function was
        // flat zero), a fixed ridge of 0.001 was added to the normal equations, and Intercept / Coefficients were then
        // overwritten by a separate ordinary-least-squares fit of the raw features that has nothing to do with the
        // model that predicts.
        _basisFunctions = CreateBasisFunctions(x, storeFittedKnots: true);
        FitModel(y);

        // The linear descriptors come from the fitted model itself: the intercept, and each feature's coefficient on
        // its linear term, both on the caller's scale.
        var unscaled = Engine.Divide(_coefficients, _basisScales);
        Intercept = unscaled[0];
        int block = BasisColumnsPerFeature;
        Coefficients = RegressionEngineOps.Gather(unscaled, Enumerable.Range(0, x.Columns).Select(i => 1 + i * block).ToArray());
    }

    /// <summary>Basis columns per feature: the polynomial terms x..x^Degree, then one per knot.</summary>
    private int BasisColumnsPerFeature => _options.Degree + _options.NumSplines;

    /// <summary>
    /// The polynomial terms per feature of the fitted basis. Releases up to 0.237.1 fitted none: their models have one
    /// coefficient per knot and the intercept, and keep predicting on that basis.
    /// </summary>
    private int FittedPolynomialTerms
        => _trainingKnots is { Count: > 0 } knots && _coefficients.Length == 1 + knots.Sum(k => k.Length) ? 0 : _options.Degree;

    /// <summary>
    /// Validates that the input data dimensions are compatible.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <exception cref="ArgumentException">Thrown when the number of rows in x doesn't match the length of y.</exception>
    /// <summary>
    /// Divides every column j of <paramref name="matrix"/> by <paramref name="scales"/>[j].
    /// </summary>
    private Matrix<T> DivideColumns(Matrix<T> matrix, Vector<T> scales)
    {
        var broadcastScales = Engine.TensorBroadcastTo(
            new Tensor<T>(new[] { 1, scales.Length }, scales), new[] { matrix.Rows, matrix.Columns });
        return Engine.TensorDivide(Tensor<T>.FromMatrix(matrix), broadcastScales).ToMatrix();
    }

    private void ValidateInputs(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of rows in x must match the length of y.");
        }
    }

    /// <summary>
    /// Creates basis functions for each feature in the input data. During training
    /// (<paramref name="storeFittedKnots"/> = true) the knots are computed from the
    /// training feature distribution and stored on the model; at predict time the
    /// stored training knots are reused so the test-data basis functions live in the
    /// same basis the coefficients were fitted against.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="storeFittedKnots">
    /// True only inside <see cref="Train"/> — compute fresh knots from
    /// <paramref name="x"/> and cache them on the model. False elsewhere (predict
    /// path) — require the cached training knots and reuse them.
    /// </param>
    private Matrix<T> CreateBasisFunctions(Matrix<T> x, bool storeFittedKnots)
    {
        int numFeatures = x.Columns;
        int polynomialTerms = storeFittedKnots ? _options.Degree : FittedPolynomialTerms;
        // +1 for the intercept column
        int block = polynomialTerms + _options.NumSplines;
        int numBasisFunctions = block * numFeatures + 1;
        Matrix<T> basisFunctions = new Matrix<T>(x.Rows, numBasisFunctions);

        // First column is the intercept (all 1s)
        basisFunctions.SetColumn(0, Engine.Fill(x.Rows, NumOps.One));

        if (storeFittedKnots)
        {
            _trainingKnots = new List<Vector<T>>(numFeatures);
        }
        else if (_trainingKnots is null || _trainingKnots.Count != numFeatures)
        {
            throw new InvalidOperationException(
                "GeneralizedAdditiveModel.Predict was called before Train, or the model was " +
                "loaded without its fitted knot vectors. Train the model on data with the same " +
                "feature count before predicting.");
        }

        for (int i = 0; i < numFeatures; i++)
        {
            Vector<T> feature = x.GetColumn(i);
            Vector<T> knots;
            if (storeFittedKnots)
            {
                knots = CreateKnots(feature);
                _trainingKnots.Add(knots);
            }
            else
            {
                knots = _trainingKnots[i];
            }

            int column = 1 + i * block;
            for (int power = 1; power <= polynomialTerms; power++)
            {
                basisFunctions.SetColumn(column++,
                    Engine.TensorPower(Tensor<T>.FromVector(feature), NumOps.FromDouble(power)).ToVector());
            }

            foreach (var knot in knots.Take(_options.NumSplines))
            {
                basisFunctions.SetColumn(column++, CreateSpline(feature, knot, _options.Degree));
            }
        }

        return basisFunctions;
    }

    /// <summary>
    /// Creates knot points for spline basis functions based on the feature values.
    /// </summary>
    /// <param name="feature">The feature vector.</param>
    /// <returns>A vector of knot points.</returns>
    private Vector<T> CreateKnots(Vector<T> feature)
    {
        Vector<T> sortedFeature = new Vector<T>(feature.OrderBy(v => v));
        int step = sortedFeature.Length / (_options.NumSplines + 1);
        var knotPositions = Enumerable.Range(1, _options.NumSplines).Select(i => i * step).ToArray();
        return RegressionEngineOps.Gather(sortedFeature, knotPositions);
    }

    /// <summary>
    /// Creates a spline basis function for a feature using the specified knot and degree.
    /// </summary>
    /// <param name="feature">The feature vector.</param>
    /// <param name="knot">The knot point for the spline.</param>
    /// <param name="degree">The degree of the spline.</param>
    /// <returns>A vector of spline function values.</returns>
    private Vector<T> CreateSpline(Vector<T> feature, T knot, int degree)
    {
        // Truncated power basis: (x - knot)^degree where x > knot, else 0
        var diff = Engine.Subtract(feature, Engine.Fill(feature.Length, knot));
        var diffTensor = Tensor<T>.FromVector(diff);
        return Engine.TensorWhere(
            Engine.TensorGreaterThan(diffTensor, NumOps.Zero),
            Engine.TensorPower(diffTensor, NumOps.FromDouble(degree)),
            Tensor<T>.FromVector(Engine.FillZero<T>(feature.Length))).ToVector();
    }

    /// <summary>
    /// Fits the model coefficients using the basis functions and target values.
    /// </summary>
    /// <param name="y">The target vector.</param>
    private void FitModel(Vector<T> y)
    {
        // Standardize each basis function column to prevent ill-conditioning
        // Truncated power splines produce values like (x-knot)^3 which vary enormously
        int n = _basisFunctions.Rows;
        int p = _basisFunctions.Columns;
        // Column RMS, with near-zero scales replaced by 1
        var sumSq = Engine.ReduceSum(
            Engine.TensorSquare(Tensor<T>.FromMatrix(_basisFunctions)), new[] { 0 }, keepDims: false).ToVector();
        var scales = Engine.Sqrt(Engine.Divide(sumSq, NumOps.FromDouble(n)));
        var scaleTensor = Tensor<T>.FromVector(scales);
        _basisScales = Engine.TensorWhere(
            Engine.TensorLessThan(scaleTensor, NumOps.FromDouble(1e-10)),
            Tensor<T>.FromVector(Engine.Fill(p, NumOps.One)),
            scaleTensor).ToVector();
        _basisFunctions = DivideColumns(_basisFunctions, _basisScales);

        // Column 0 is the intercept, which the solver fits itself and leaves out of the penalty.
        var (l1, l2) = GetPenalty();
        if (Options.DecompositionMethod is { } supplied)
        {
            if (l1 > 0.0 || l2 > 0.0)
            {
                throw new NotSupportedException(
                    $"{nameof(Options.DecompositionMethod)} holds an already factorized matrix, so a regularization " +
                    "penalty cannot be added to it. Configure one or the other.");
            }

            // The factorization of B'B, with B the scaled basis whose first column is the intercept.
            _coefficients = supplied.Solve(_basisFunctions.Transpose().Multiply(y));
            return;
        }

        var fit = PenalizedLeastSquares.Fit(
            _basisFunctions.GetSubMatrix(0, 1, n, p - 1), y, fitIntercept: true, l1, l2);
        _coefficients = new Vector<T>(
            new[] { fit.Intercept }.Concat(fit.Coefficients).Select(NumOps.FromDouble).ToArray());
    }

    /// <summary>
    /// Predicts target values for the provided input features using the trained Generalized Additive Model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts target values for new input data by transforming the input features into basis functions
    /// and applying the learned coefficients to compute the predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions on new data.
    /// 
    /// The prediction process:
    /// 1. Each input feature is transformed into the same basis functions used during training
    /// 2. These basis functions are multiplied by the coefficients learned during training
    /// 3. The results are summed to produce the final prediction
    /// 
    /// This is similar to how linear regression makes predictions, but with transformed features
    /// that allow for non-linear relationships.
    /// 
    /// Example:
    /// ```csharp
    /// // Make predictions
    /// var predictions = gam.Predict(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        Matrix<T> inputBasisFunctions = CreateBasisFunctions(input, storeFittedKnots: false);

        // Apply the same scaling used during training
        if (_basisScales.Length == inputBasisFunctions.Columns)
        {
            inputBasisFunctions = DivideColumns(inputBasisFunctions, _basisScales);
        }

        return inputBasisFunctions.Multiply(_coefficients);
    }

    /// <summary>
    /// Gets metadata about the Generalized Additive Model and its configuration.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, coefficients, feature importances,
    /// and configuration options. This information can be useful for model management, comparison, visualization,
    /// and documentation purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about your GAM model.
    /// 
    /// The metadata includes:
    /// - The type of model (Generalized Additive Model)
    /// - The coefficients for each basis function
    /// - How important each feature is for predictions
    /// - Configuration settings like the number of splines and their degree
    /// 
    /// This information is helpful when:
    /// - Comparing different models
    /// - Visualizing how each feature affects predictions
    /// - Documenting your model's configuration
    /// - Troubleshooting model performance
    /// 
    /// Example:
    /// ```csharp
    /// var metadata = gam.GetModelMetadata();
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// ```
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Coefficients", _coefficients },
                { "FeatureImportance", CalculateFeatureImportances() },
                { "NumSplines", _options.NumSplines },
                { "Degree", _options.Degree }
            }
        };
    }

    /// <summary>
    /// Gets the model type of the Generalized Additive Model.
    /// </summary>
    /// <returns>The model type enumeration value.</returns>

    /// <summary>
    /// Calculates the importance of each feature in the model based on the magnitude of its coefficients.
    /// </summary>
    /// <returns>A vector of feature importance scores.</returns>
    protected override Vector<T> CalculateFeatureImportances()
    {
        int block = FittedPolynomialTerms + _options.NumSplines;
        int numFeatures = _coefficients.Length > 0 ? (_coefficients.Length - 1) / block : 0;
        if (numFeatures <= 0)
        {
            return new Vector<T>(0);
        }

        // importance_i = sum_j |coefficient| over feature i's block of basis columns (column 0 is the intercept)
        int span = numFeatures * block;
        var absCoefficients = Engine.Abs(_coefficients.GetSubVector(1, span));
        return Engine.ReduceSum(
            new Tensor<T>(new[] { numFeatures, block }, absCoefficients), new[] { 1 }, keepDims: false).ToVector();
    }
}
