using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a robust regression model that is resistant to outliers in the data.
/// </summary>
/// <remarks>
/// <para>
/// Robust regression provides an alternative to traditional regression methods when data contains 
/// outliers or influential observations. By using weight functions, it reduces the influence of outliers 
/// on the final model. This implementation uses an iterative reweighted least squares approach to 
/// estimate coefficients that are less affected by extreme values.
/// </para>
/// <para><b>For Beginners:</b> Traditional regression models can be heavily influenced by outliers 
/// (unusual data points that don't follow the general pattern). 
/// 
/// Think of robust regression like a smart voting system:
/// - It identifies which data points are "suspicious" (potential outliers)
/// - It gives these points less influence (lower weight) in determining the final model
/// - It focuses more on the reliable data points to find the true pattern
/// 
/// For example, if most houses in a neighborhood cost $200,000-300,000, but one special mansion costs 
/// $2 million, robust regression would recognize this as an outlier and reduce its influence when 
/// predicting house prices based on size or features.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a robust regression resistant to outliers
/// var options = new RobustRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features (may contain outliers)
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 50.0 });
///
/// // Train with iteratively reweighted least squares
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RobustRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (outliers have reduced influence)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Robust Statistics", "https://doi.org/10.1002/0471725250")]
public partial class RobustRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Gets the configuration options used by this robust regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the behavior of the robust regression algorithm, including the type of weight 
    /// function used, convergence criteria, and other parameters that affect how outliers are handled.
    /// </para>
    /// <para><b>For Beginners:</b> These settings determine how the model behaves:
    /// 
    /// - They control how the model identifies outliers
    /// - They set how many attempts (iterations) the model makes to improve its accuracy
    /// - They determine when the model decides it's "good enough" and stops improving
    /// </para>
    /// </remarks>
    private readonly RobustRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new instance of the <see cref="RobustRegression{T}"/> class with the specified options 
    /// and regularization method.
    /// </summary>
    /// <param name="options">The configuration options for the robust regression. If null, default options are used.</param>
    /// <param name="regularization">The regularization method to apply. If null, no regularization is applied.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new robust regression model with the specified configuration options and 
    /// regularization method. If options are not provided, default values are used. Regularization helps prevent 
    /// overfitting by adding penalties for model complexity.
    /// </para>
    /// <para><b>For Beginners:</b> This method sets up a new robust regression model with your chosen settings.
    /// 
    /// Think of it like configuring a new smartphone:
    /// - You can use the default settings (by not specifying options)
    /// - Or you can customize how it works (by providing specific options)
    /// - You can also add regularization, which helps prevent the model from memorizing the data
    ///   instead of learning patterns (similar to adding parental controls)
    /// </para>
    /// </remarks>
    public RobustRegression(RobustRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new RobustRegressionOptions<T>();
    }

    /// <summary>
    /// Robust regression uses IRLS internally — random parameter injection is not helpful.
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
    /// Trains the robust regression model using the provided input data and target values.
    /// </summary>
    /// <param name="x">The input matrix where rows represent observations and columns represent features.</param>
    /// <param name="y">The target vector containing the values to predict.</param>
    /// <remarks>
    /// <para>
    /// This method implements the iterative reweighted least squares algorithm for robust regression. It starts with 
    /// an initial estimate using standard regression, then iteratively recalculates weights based on residuals and 
    /// performs weighted regression until convergence or the maximum number of iterations is reached.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions based on your data.
    /// 
    /// The training process works like this:
    /// 
    /// 1. Start with a regular regression (like finding the best straight line through your data points)
    /// 2. Calculate how far each point is from this line (called "residuals")
    /// 3. Give lower weights to points that are far from the line (potential outliers)
    /// 4. Create a new line that pays more attention to points with higher weights
    /// 5. Repeat steps 2-4 until the line stops changing significantly
    /// 
    /// This way, the final model is less influenced by outliers and better represents the true pattern in your data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("In-place IRLS row weighting and residual computation into reusable buffers.")]
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int p = x.Columns;
        // Note: Robust regression achieves robustness through iteratively reweighted least squares (IRLS),
        // which down-weights outliers based on residuals. The regularization parameter from the base class
        // is not used here because IRLS already provides inherent regularization by reducing the influence
        // of extreme values. For additional regularization, use a regularized regression as the InitialRegression.

        // Initial regression estimate
        IRegression<T> initialRegression = _options.InitialRegression
            ?? new MultipleRegression<T>(new RegressionOptions<T> { UseIntercept = Options.UseIntercept });
        initialRegression.Train(x, y);
        Vector<T> parameters = ((IParameterizable<T, Matrix<T>, Vector<T>>)initialRegression).GetParameters();

        // Extract coefficients and intercept from parameters
        if (Options.UseIntercept)
        {
            // If using intercept, the last element is the intercept
            Coefficients = parameters.GetSubVector(0, parameters.Length - 1);
            Intercept = parameters[parameters.Length - 1];
        }
        else
        {
            // If not using intercept, all parameters are coefficients
            Coefficients = parameters;
            Intercept = NumOps.Zero;
        }

        // Iteratively reweighted least squares (Huber 1981; statsmodels' RLM). The weight functions are defined
        // on STANDARDIZED residuals -- the default Huber constant 1.345 means 1.345 robust standard deviations --
        // so each pass divides the residuals by the normalized median absolute deviation about zero. The weighted
        // fit is ordinary least squares on rows scaled by sqrt(w), intercept column included. (This loop used to
        // weight raw residuals, multiply the rows by w rather than sqrt(w) and leave the intercept unweighted, so
        // on Diabetes it predicted -214 where the M-estimate is 54.)
        var design = Options.UseIntercept ? x.AddConstantColumn(NumOps.One) : x;
        int designCols = design.Columns;
        var weightedDesign = new Matrix<T>(n, designCols);
        var weightedY = new Vector<T>(n);
        var residuals = new Vector<T>(n);
        var absBuffer = new double[n];
        ReadOnlySpan<T> designSpan = design.AsSpan();
        ReadOnlySpan<T> ySpan = y.AsSpan();

        for (int iter = 0; iter < _options.MaxIterations; iter++)
        {
            BuildCancellation.ThrowIfRequested();
            Vector<T> preds = Predict(x);
            ReadOnlySpan<T> predSpan = preds.AsSpan();
            Span<T> resSpan = residuals.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                T r = NumOps.Subtract(ySpan[i], predSpan[i]);
                resSpan[i] = r;
                absBuffer[i] = Math.Abs(NumOps.ToDouble(r));
            }

            T scale = NormalizedMedianAbsoluteDeviationFromBuffer(absBuffer);
            if (IsZero(scale))
            {
                break; // an exact fit: every residual is zero, so there is nothing to reweight
            }

            Vector<T> weights = WeightFunctionHelper<T>.CalculateWeights(
                Engine.Divide(residuals, scale), _options.WeightFunction, _options.TuningConstant);
            ReadOnlySpan<T> wSpan = weights.AsSpan();
            Span<T> wdSpan = weightedDesign.AsWritableSpan();
            Span<T> wySpan = weightedY.AsWritableSpan();

            // Row by row in-place into reusable buffers, avoiding broadcast & tensor allocations each iteration.
            for (int i = 0; i < n; i++)
            {
                T sw = NumOps.Sqrt(wSpan[i]);
                wySpan[i] = NumOps.Multiply(ySpan[i], sw);
                int rowOffset = i * designCols;
                for (int j = 0; j < designCols; j++)
                {
                    wdSpan[rowOffset + j] = NumOps.Multiply(designSpan[rowOffset + j], sw);
                }
            }

            var solution = RegressionEngineOps2.SolveLeastSquares(weightedDesign, weightedY);
            var (newCoefficients, newIntercept) = SplitSolution(solution, p);

            bool converged = IsConverged(Coefficients, newCoefficients, Intercept, newIntercept);
            Coefficients = newCoefficients;
            Intercept = newIntercept;
            if (converged)
            {
                break;
            }
        }
    }

    private T NormalizedMedianAbsoluteDeviationFromBuffer(double[] absBuffer)
    {
        int len = absBuffer.Length;
        if (len == 0)
        {
            return NumOps.Zero;
        }

        Array.Sort(absBuffer);
        int mid = len / 2;
        double median = (len & 1) == 1
            ? absBuffer[mid]
            : 0.5 * (absBuffer[mid - 1] + absBuffer[mid]);

        // Phi^-1(0.75): the MAD of a standard normal variable.
        return NumOps.FromDouble(median / 0.6744897501960817);
    }

    /// <summary>
    /// The residual scale used to standardize residuals: median(|r|) / 0.6745, the median absolute deviation
    /// about zero normalized to be consistent for the standard deviation of normal errors.
    /// </summary>
    private T NormalizedMedianAbsoluteDeviation(Vector<T> residuals)
    {
        if (residuals.Length == 0)
        {
            return NumOps.Zero;
        }

        var (sorted, _) = Engine.TensorSort(Engine.TensorAbs(Tensor<T>.FromVector(residuals)));
        int mid = residuals.Length / 2;
        T median = residuals.Length % 2 == 1
            ? sorted[mid]
            : NumOps.Multiply(NumOps.FromDouble(0.5), NumOps.Add(sorted[mid - 1], sorted[mid]));

        // Phi^-1(0.75): the MAD of a standard normal variable.
        return NumOps.Divide(median, NumOps.FromDouble(0.6744897501960817));
    }

    private bool IsZero(T value) => !NumOps.GreaterThan(value, NumOps.Zero);

    private (Vector<T> Coefficients, T Intercept) SplitSolution(Vector<T> solution, int featureCount)
        => Options.UseIntercept
            ? (solution.GetSubVector(1, featureCount), solution[0])
            : (solution, NumOps.Zero);

    /// <summary>
    /// Determines whether the model has converged based on changes in coefficients and intercept.
    /// </summary>
    /// <param name="oldCoefficients">The coefficients from the previous iteration.</param>
    /// <param name="newCoefficients">The coefficients from the current iteration.</param>
    /// <param name="oldIntercept">The intercept from the previous iteration.</param>
    /// <param name="newIntercept">The intercept from the current iteration.</param>
    /// <returns>
    /// <c>true</c> if the changes in coefficients and intercept are within the specified tolerance; otherwise, <c>false</c>.
    /// </returns>
    /// <remarks>
    /// <para>
    /// This method checks whether the iterative robust regression algorithm has converged by comparing the 
    /// coefficients and intercept between consecutive iterations. If the changes are smaller than the specified 
    /// tolerance, the algorithm is considered to have converged and iteration stops.
    /// </para>
    /// <para><b>For Beginners:</b> This method decides when the model has finished improving.
    /// 
    /// Think of it like baking a cake:
    /// - You check periodically to see if it's done
    /// - Instead of using a toothpick, the model checks if its values are still changing significantly
    /// - If the changes become very small (less than the tolerance), it's considered "done"
    /// - This prevents the model from running forever and saves computation time
    /// 
    /// For example, if our model's slope changed from 2.5001 to 2.5002, and our tolerance is 0.001,
    /// we would consider it converged because the change (0.0001) is smaller than our tolerance.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Zero-allocation convergence check over coefficient spans.")]
    private bool IsConverged(Vector<T> oldCoefficients, Vector<T> newCoefficients, T oldIntercept, T newIntercept)
    {
        T tolerance = NumOps.FromDouble(_options.Tolerance);

        ReadOnlySpan<T> oldSpan = oldCoefficients.AsSpan();
        ReadOnlySpan<T> newSpan = newCoefficients.AsSpan();
        for (int i = 0; i < oldSpan.Length; i++)
        {
            if (NumOps.GreaterThan(NumOps.Abs(NumOps.Subtract(oldSpan[i], newSpan[i])), tolerance))
            {
                return false;
            }
        }

        return NumOps.LessThanOrEquals(NumOps.Abs(NumOps.Subtract(oldIntercept, newIntercept)), tolerance);
    }

    /// <summary>
    /// Gets the type of this regression model.
    /// </summary>
    /// <returns>The model type enum value representing robust regression.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the enum value that identifies this model as a robust regression model. This is used 
    /// for model identification in serialization/deserialization and for logging purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method simply tells the system what kind of model this is.
    /// 
    /// It's like a name tag for the model that says "I am a robust regression model."
    /// This is useful when:
    /// - Saving the model to a file
    /// - Loading a model from a file
    /// - Logging information about the model
    /// </para>
    /// </remarks>

    // GetParameters is NOT overridden here. The override that used to be at this point built a
    // vector of Coefficients.Length + 1, adding the intercept UNCONDITIONALLY, while the count
    // it was paired with -- RegressionBase.ParameterCount -- honours Options.UseIntercept. With
    // UseIntercept = false the model reported 3 parameters and handed back 4, and its own vector
    // could not be restored into itself: SetParameters threw "Expected 3 parameters, but got 4".
    // The base implementation does exactly the same packing and respects the flag, so the
    // override was redundant as well as wrong.
    /// <summary>
    /// Creates a new model instance with the specified parameters.
    /// </summary>
    /// <param name="parameters">A vector containing all model parameters (coefficients and intercept).</param>
    /// <returns>A new model instance with the specified parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a new model using a provided set of parameters.
    /// 
    /// It takes a parameter vector (which combines coefficients and intercept) and:
    /// - Extracts the coefficients (all values except the last)
    /// - Extracts the intercept (the last value)
    /// - Creates a new model with these values
    /// 
    /// This allows you to try different parameter sets without changing the original model.
    /// </para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        int expected = Coefficients.Length + (Options.UseIntercept ? 1 : 0);
        if (parameters.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} parameters, but got {parameters.Length}");
        }

        // Create a new instance of the model
        var newModel = (RobustRegression<T>)this.Clone();

        // The coefficients, then the intercept when the model has one
        Vector<T> newCoefficients = parameters.GetSubVector(0, Coefficients.Length);
        T newIntercept = Options.UseIntercept ? parameters[parameters.Length - 1] : NumOps.Zero;

        // Set the parameters in the new model
        newModel.Coefficients = newCoefficients;
        newModel.Intercept = newIntercept;

        return newModel;
    }
}
