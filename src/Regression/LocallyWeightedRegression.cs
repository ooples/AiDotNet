using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Locally Weighted Regression, a non-parametric approach that creates a different model
/// for each prediction point based on the weighted influence of nearby training examples.
/// </summary>
/// <remarks>
/// <para>
/// Locally Weighted Regression (LWR) is a memory-based, non-parametric method that creates a unique model
/// for each prediction point. Unlike global regression methods that find a single model for all data,
/// LWR fits a separate weighted regression model for each query point, giving higher influence to
/// nearby training examples. This approach provides excellent flexibility for modeling complex, nonlinear
/// relationships without specifying a fixed functional form.
/// </para>
/// <para><b>For Beginners:</b> Locally Weighted Regression is like having a personalized prediction for each point.
/// 
/// Instead of creating a single model for all data (like linear regression does), LWR:
/// - Creates a new, custom model for each prediction point you want to estimate
/// - Gives more importance to training examples that are close to your prediction point
/// - Gives less importance to training examples that are far away
/// 
/// Imagine predicting house prices: When estimating the price of a specific house, LWR would:
/// - Give most influence to similar houses in the same neighborhood
/// - Give moderate influence to somewhat similar houses in nearby areas
/// - Give little or no influence to very different houses in distant locations
/// 
/// This approach is flexible and works well for complex patterns, but requires keeping all training
/// data around for making predictions, which can be computationally intensive for large datasets.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a locally weighted regression (LOESS/LOWESS)
/// var options = new LocallyWeightedRegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Store all training examples for local model fitting
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LocallyWeightedRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict by fitting a weighted local model near the query point
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 6, 7 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Locally Weighted Regression: An Approach to Regression Analysis by Local Fitting", "https://doi.org/10.1080/01621459.1988.10478639")]
public partial class LocallyWeightedRegression<T> : NonLinearRegressionBase<T>
{
    /// <summary>
    /// Configuration options for the Locally Weighted Regression algorithm.
    /// </summary>
    /// <remarks>
    /// A VIEW of the base's options, not a second reference to them. Holding its own field meant that
    /// after Deserialize replaced <c>base.Options</c> the model went on reading the object it was
    /// constructed with -- so loading a saved model into a default-constructed instance restored the
    /// training set and kept the wrong span, and predictions differed while everything looked
    /// restored. Anything that shadows configuration this way has the same defect waiting in it.
    /// </remarks>
    private LocallyWeightedRegressionOptions _options
        => Options as LocallyWeightedRegressionOptions ?? _optionsFallback;

    /// <summary>
    /// Stands in when the base's <c>Options</c> comes back as the declared base type.
    /// </summary>
    /// <remarks>
    /// A hard cast here threw InvalidCastException on the first prediction after a rebuild -- 19 tests,
    /// all of them inside Predict rather than anywhere near deserialisation, which is what made it read
    /// as a model bug rather than a supply-path one. Reading configuration must not be able to crash a
    /// prediction; the LOESS parameters that actually matter are carried as state below, so a fallback
    /// here costs nothing and removes the crash.
    /// </remarks>
    private readonly LocallyWeightedRegressionOptions _optionsFallback = new();

    /// <summary>
    /// The span and bandwidth this model predicts with, as MODEL STATE rather than configuration.
    /// </summary>
    /// <remarks>
    /// Anything training computes is model state -- that is the rule this follows. LOESS's neighbourhood
    /// is a fitted property of the data (Cleveland and Devlin 1988): the span selects the q-th nearest
    /// neighbour, and a model restored without it predicts from a different neighbourhood than the one
    /// it was fitted with. Held here, they are declared by the generator and travel in the payload, so
    /// they survive a round trip even when the options object does not.
    /// </remarks>
    private double _span;

    private double _bandwidth;

    /// <summary>
    /// Tolerance below which total kernel weight is treated as zero (no neighbors in bandwidth).
    /// </summary>
    private const double ZeroWeightTolerance = 1e-15;

    /// <summary>
    /// Floor for the local bandwidth when every training row coincides with the query.
    /// </summary>
    private const double MinimumStabilityStrength = 1e-6;

    /// <summary>
    /// Matrix containing the feature vectors of the training samples.
    /// </summary>
    [Buffer]
    private Matrix<T> _xTrain;

    /// <summary>
    /// Vector containing the target values of the training samples.
    /// </summary>
    [Buffer]
    private Vector<T> _yTrain;

    /// <summary>
    /// Initializes a new instance of the <see cref="LocallyWeightedRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Optional configuration options for the Locally Weighted Regression algorithm.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Locally Weighted Regression model with the specified options and regularization
    /// strategy. If no options are provided, default values are used. If no regularization is specified, no regularization
    /// is applied.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Locally Weighted Regression model.
    /// 
    /// The most important option is the "bandwidth", which controls how quickly the influence of training points
    /// drops off with distance:
    /// - Smaller bandwidth: Only very nearby points have influence (more local, potentially more wiggly)
    /// - Larger bandwidth: Points farther away also have some influence (smoother, potentially less accurate for complex patterns)
    /// 
    /// If you don't specify these parameters, the model will use reasonable default settings.
    /// 
    /// Example:
    /// ```csharp
    /// // Create a Locally Weighted Regression model with default settings
    /// var lwr = new LocallyWeightedRegression&lt;double&gt;();
    /// 
    /// // Create a model with custom options
    /// var options = new LocallyWeightedRegressionOptions { Bandwidth = 0.5 };
    /// var customLwr = new LocallyWeightedRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public LocallyWeightedRegression(LocallyWeightedRegressionOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _xTrain = Matrix<T>.Empty();
        _yTrain = Vector<T>.Empty();

        // Seeded from the options the model was built with, and state from here on. Deserialize
        // overwrites them from the payload, which is the point: the neighbourhood is a property of the
        // fitted model, not of whatever options object it is later rebuilt beside.
        _span = _options.Span;
        _bandwidth = _options.Bandwidth;
    }

    /// <summary>
    /// Stores the training data for later use in making predictions.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <remarks>
    /// <para>
    /// This method "optimizes" the Locally Weighted Regression model by simply storing the training data for later use
    /// during prediction. Unlike global regression methods that compute a fixed set of parameters during training,
    /// LWR defers the actual model fitting until prediction time, when a unique model is created for each query point.
    /// </para>
    /// <para><b>For Beginners:</b> Unlike most regression models, LWR doesn't compute a model during training.
    /// 
    /// Instead of finding a single global model during training, LWR simply:
    /// - Stores all the training examples (both features and target values)
    /// - Waits until prediction time to create a custom model for each point
    /// 
    /// This is similar to K-Nearest Neighbors but more sophisticated, as it creates a weighted regression
    /// model for each prediction rather than just averaging nearby points.
    /// 
    /// Because it doesn't do much work during training, LWR is sometimes called a "lazy learner" - it
    /// postpones the real work until prediction time.
    /// </para>
    /// </remarks>
    /// <summary>
    /// LWR is a lazy learner — no optimizer parameter injection.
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
    /// Returns all features used during training.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        return Enumerable.Range(0, _xTrain.Columns > 0 ? _xTrain.Columns : 0);
    }

    /// <inheritdoc />
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        // In LWR, we don't pre-compute a global model. Instead, we store the training data.
        _xTrain = x;
        _yTrain = y;

        // Nothing else to do. The scale of each local fit is decided per query point from the span,
        // in LocalBandwidth, which is where Cleveland and Devlin put it.
        //
        // This used to derive one global bandwidth here and WRITE IT BACK INTO _options, which was
        // wrong three ways: a single scale is fixed-bandwidth kernel regression rather than LOESS;
        // the estimate came from the arithmetic mean of the first fifty rows' pairwise distances,
        // while the comment beside it claimed a median and the "sample" was whatever order the rows
        // arrived in; and writing to _options mutated the CALLER's object, so two models handed the
        // same options instance silently retrained each other's smoothing.
    }

    /// <summary>
    /// Predicts target values for the provided input features using the trained Locally Weighted Regression model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts target values for new input data by creating a unique weighted regression model
    /// for each input sample. It processes each input row separately, creating a custom model that gives higher
    /// weight to training examples that are closer to the query point, then uses that model to make a prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your training data to make predictions on new data.
    /// 
    /// For each input example you want to predict:
    /// 1. The method creates a custom model just for that example
    /// 2. It computes predictions using this personalized model
    /// 3. It repeats this process for each example
    /// 
    /// This approach can be more accurate than global models for complex patterns, but
    /// it's also more computationally intensive because a new model is created for each prediction.
    /// 
    /// Example:
    /// ```csharp
    /// // Make predictions
    /// var predictions = lwr.Predict(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Fail fast if the model hasn't been trained yet
        if (_xTrain.Rows == 0 || _yTrain.Length == 0)
        {
            throw new InvalidOperationException("Call Train() before Predict().");
        }

        if (input.Columns != _xTrain.Columns)
        {
            throw new ArgumentException($"The model was trained on {_xTrain.Columns} columns; got {input.Columns}.", nameof(input));
        }

        if (input.Rows == 0) return new Vector<T>(0);
        if (_options.DecompositionType != MatrixDecompositionType.Cholesky || _xTrain.Columns == 0)
        {
            return new Vector<T>(input.GetRows().Select(FitFromDesign));
        }

        // Each row is its own weighted least-squares fit.
        int columns = input.Columns, size = columns + 1;
        var (solutions, outcomes) = LocalLinearFit.Solve(Doubles(Tensor<T>.FromMatrix(input)), Doubles(Tensor<T>.FromMatrix(_xTrain)),
            Doubles(Tensor<T>.FromVector(_yTrain)), columns, FixedBandwidth(), Neighbours(_xTrain.Rows),
            MinimumStabilityStrength, ZeroWeightTolerance);
        var answers = new Vector<T>(input.Rows);
        for (int row = 0; row < answers.Length; row++)
        {
            answers[row] = outcomes[row] switch
            {
                LocalLinearFit.Outcome.NoWeight => _yTrain.Mean(),
                LocalLinearFit.Outcome.Singular => FitFromDesign(input.GetRow(row)),
                _ => Answer(new Vector<double>(solutions.AsSpan(row * size, size).ToArray()).AsTensor().Cast<T>().ToVector(), input.GetRow(row))
            };
        }

        return answers;
    }

    /// <summary>
    /// Predicts the target value for a single input feature vector.
    /// </summary>
    /// <param name="input">The feature vector of the sample to predict.</param>
    /// <returns>The predicted value for the input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts the target value for a single input feature vector by creating a weighted least squares
    /// model. First, it computes weights for each training example based on their distance to the input point,
    /// giving higher weight to closer points. Then it solves a weighted linear regression problem using these
    /// weights to find the best coefficients, and uses those coefficients to make a prediction for the input.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a personalized prediction model for a single data point.
    /// 
    /// The prediction process for a single point works like this:
    /// 1. Calculate weights for all training examples based on how close they are to the input point
    ///    (nearby examples get higher weights)
    /// 2. Use these weights to create a custom weighted regression model
    /// 3. Use this custom model to make a prediction for the input point
    /// 
    /// The bandwidth parameter controls how quickly the weights decrease with distance:
    /// - Small bandwidth: Only very close points get significant weight
    /// - Large bandwidth: Even somewhat distant points get some weight
    /// 
    /// This personalized approach allows the model to adapt to local patterns in different regions of the data.
    /// </para>
    /// </remarks>
    protected override T PredictSingle(Vector<T> input)
        => Predict(new Matrix<T>(new[] { input }))[0];

    private static double[] Doubles(Tensor<T> values) => values.Contiguous().Cast<double>().ToArray();

    // The fit of one row from the weighted rows themselves: for the other decompositions, and where the normal equations are singular.
    private T FitFromDesign(Vector<T> input)
    {
        // Compute weights for each training point
        var weights = ComputeWeights(input);

        // If all weights are zero (query point is outside bandwidth of all training data),
        // fall back to the global mean of y to avoid NaN from a zero-weight solve.
        var engine = AiDotNetEngine.Current;
        T totalWeight = engine.Sum(weights);
        if (NumOps.LessThan(totalWeight, NumOps.FromDouble(ZeroWeightTolerance)))
        {
            return _yTrain.Mean();
        }

        // Create the weighted design matrix and target vector
        // For weighted least squares, we multiply each row of X by its corresponding weight
        // This is equivalent to W^0.5 * X where W is the diagonal weight matrix
        var sqrtWeights = engine.Sqrt(weights);
        // Add intercept column to training data for bias term
        var xWithIntercept = _xTrain.AddConstantColumn(NumOps.One);
        var weightedX = engine.TensorMultiply(
            Tensor<T>.FromMatrix(xWithIntercept),
            engine.TensorBroadcastTo(new Tensor<T>(new[] { sqrtWeights.Length, 1 }, sqrtWeights),
                new[] { xWithIntercept.Rows, xWithIntercept.Columns })).ToMatrix();
        var weightedY = _yTrain.PointwiseMultiply(sqrtWeights);

        // Solve the weighted least squares problem exactly. A ridge added "for stability" used to move every
        // prediction (by 0.04 on Diabetes against statsmodels' lowess); a near-singular neighbourhood -- the
        // tricube kernel zeroes many rows -- is handled by the minimum-norm least-squares fallback instead.
        var xTx = weightedX.Transpose().Multiply(weightedX);
        var xTy = weightedX.Transpose().Multiply(weightedY);
        Vector<T> coefficients;
        try
        {
            coefficients = MatrixSolutionHelper.SolveLinearSystem(xTx, xTy, _options.DecompositionType);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or ArithmeticException)
        {
            coefficients = RegressionEngineOps2.SolveLeastSquares(weightedX, weightedY);
        }

        if (!RegressionEngineOps2.AllFinite(coefficients))
        {
            coefficients = RegressionEngineOps2.SolveLeastSquares(weightedX, weightedY);
        }

        return Answer(coefficients, input);
    }

    private T Answer(Vector<T> coefficients, Vector<T> input)
    {
        // Apply regularization to coefficients (shrinkage) if regularization is configured
        if (Regularization != null)
        {
            coefficients = Regularization.Regularize(coefficients);
        }

        // Make prediction: AddConstantColumn puts intercept at index 0
        // coefficients[0] is intercept, coefficients[1..p] are feature weights
        T intercept = coefficients[0]; // intercept (first column)
        return NumOps.Add(intercept, AiDotNetEngine.Current.DotProduct(input, RegressionEngineOps2.Slice(coefficients, 1, input.Length)));
    }

    /// <summary>
    /// Computes weights for each training example based on their distance to the input point.
    /// </summary>
    /// <param name="input">The input feature vector for which to compute weights.</param>
    /// <returns>A vector of weights for each training example.</returns>
    private Vector<T> ComputeWeights(Vector<T> input)
    {
        if (_xTrain.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // Euclidean distance from the query point to every training row at once.
        var engine = AiDotNetEngine.Current;
        var query = engine.TensorBroadcastTo(
            new Tensor<T>(new[] { 1, input.Length }, input),
            new[] { _xTrain.Rows, _xTrain.Columns });
        var diff = engine.TensorSubtract(Tensor<T>.FromMatrix(_xTrain), query);
        var distances = engine.TensorSqrt(
            engine.ReduceSum(engine.TensorSquare(diff), new[] { 1 }, keepDims: false)).ToVector();

        T bandwidth = LocalBandwidth(distances);
        if (NumOps.LessThanOrEquals(bandwidth, NumOps.Zero))
        {
            bandwidth = NumOps.FromDouble(MinimumStabilityStrength);
        }

        return KernelWeights(engine.Divide(distances, bandwidth));
    }

    /// <summary>
    /// The bandwidth for ONE query point: the distance to its q-th nearest neighbour.
    /// </summary>
    /// <param name="distances">Distances from the query point to every training sample.</param>
    /// <returns>The local bandwidth, or the configured override when one was set.</returns>
    /// <remarks>
    /// <para>
    /// This is what makes the method locally weighted. Cleveland and Devlin define the smoothing
    /// parameter as a SPAN f: each local fit uses the q = floor(f*n) nearest neighbours, and the
    /// scale at a query point is the distance to the q-th of them, so the neighbourhood is wide where
    /// the data are sparse and narrow where they are dense.
    /// </para>
    /// <para>
    /// A single global bandwidth -- which is what this used, taken from the mean of the first fifty
    /// rows' pairwise distances -- is fixed-bandwidth kernel regression instead, and it degrades
    /// exactly where LOESS is supposed to earn its keep: in regions whose density differs from the
    /// average. An explicitly configured Bandwidth still forces that older behaviour, so callers who
    /// tuned one keep their numbers.
    /// </para>
    /// </remarks>
    private T LocalBandwidth(Vector<T> distances)
    {
        // Read from the model's own state, seeded from options at construction. The override still
        // wins where it is set -- Bandwidth is kept as an escape hatch, per the design -- but both
        // values travel in the payload, so a restored model predicts from the neighbourhood it was
        // fitted with rather than from whatever the options object degraded to.
        double bandwidth = FixedBandwidth();
        if (bandwidth > 0) return NumOps.FromDouble(bandwidth);
        if (distances.Length == 0) return NumOps.FromDouble(MinimumStabilityStrength);
        // Only the q-th smallest is needed, but n is the training-set size and a sort here is clearer
        // than a selection algorithm at this scale; revisit if a profile says otherwise.
        var (ordered, _) = AiDotNetEngine.Current.TensorSort(Tensor<T>.FromVector(distances));
        return ordered[Neighbours(distances.Length) - 1];
    }

    private double FixedBandwidth() => _bandwidth > 0 ? _bandwidth : _options.Bandwidth;

    // How many of the training rows a local fit reaches.
    private int Neighbours(int rows)
    {
        var configured = _span > 0 ? _span : _options.Span;
        double span = configured > 0 ? configured : 0.75;
        return Math.Max(1, Math.Min((int)Math.Floor(span * rows), rows));
    }


    /// <summary>
    /// Applies a kernel function to transform distances into weights.
    /// </summary>
    /// <param name="u">The normalized distance values to transform.</param>
    /// <returns>The weight values after applying the kernel function.</returns>
    private Vector<T> KernelWeights(Vector<T> u)
    {
        // Tricube kernel (1 - |u|^3)^3 for |u| <= 1, else 0. Clamping |u| to 1 yields exactly 0 there.
        var engine = AiDotNetEngine.Current;
        var three = NumOps.FromDouble(3);
        var absU = engine.Clamp(engine.Abs(u), NumOps.Zero, NumOps.One);
        var temp = engine.Subtract(engine.Fill(u.Length, NumOps.One), engine.Power(absU, three));
        return engine.Power(temp, three);
    }

    /// <summary>
    /// Creates a new instance of the LocallyWeightedRegression with the same configuration as the current instance.
    /// </summary>
    /// <returns>A new LocallyWeightedRegression instance with the same options and regularization as the current instance.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the LocallyWeightedRegression model with the same configuration options
    /// and regularization settings as the current instance. This is useful for model cloning, ensemble methods, or
    /// cross-validation scenarios where multiple instances of the same model with identical configurations are needed.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a fresh copy of the model's blueprint.
    /// 
    /// When you need multiple versions of the same type of model with identical settings:
    /// - This method creates a new, empty model with the same configuration
    /// - It's like making a copy of a recipe before you start cooking
    /// - The new model has the same settings but no trained data
    /// - This is useful for techniques that need multiple models, like cross-validation
    /// 
    /// For example, when testing your model on different subsets of data,
    /// you'd want each test to use a model with identical settings.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new LocallyWeightedRegression<T>(_options, Regularization);
    }

    /// <summary>
    /// Gets or sets whether to use soft (differentiable) mode for JIT compilation support.
    /// </summary>
    /// <value><c>true</c> to enable soft mode; <c>false</c> (default) for traditional LWR behavior.</value>
    /// <remarks>
    /// <para>
    /// When enabled, LocallyWeightedRegression uses a differentiable approximation that embeds
    /// all training data as constants in the computation graph and computes attention-weighted
    /// predictions using the softmax of negative squared distances.
    /// </para>
    /// <para><b>For Beginners:</b> Soft mode allows this model to be JIT compiled for faster inference.
    /// Traditional LWR solves a new weighted least squares problem for each prediction, which
    /// cannot be represented as a static computation graph. Soft mode uses a simplified approach
    /// that enables JIT compilation while giving similar results for smooth data.
    /// </para>
    /// </remarks>
    public bool UseSoftMode
    {
        get => _options.UseSoftMode;
        set => _options.UseSoftMode = value;
    }
}
