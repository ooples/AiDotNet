using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements an Isotonic Regression model, which fits a free-form line to data with the constraint
/// that the fitted line only goes one way: never down by default, or never up.
/// </summary>
/// <remarks>
/// <para>
/// Isotonic Regression is a form of nonlinear regression that fits a non-decreasing function to data.
/// Unlike many regression techniques, it makes minimal assumptions about the shape of the function
/// besides monotonicity (that the function doesn't decrease as the input increases). This makes it
/// particularly useful for calibrating probability estimates from other models or for situations where
/// a monotonic relationship is expected between the input and output variables.
/// </para>
/// <para><b>For Beginners:</b> Isotonic Regression fits a line that only goes up, never down (or the reverse, if you ask for it).
/// 
/// Imagine you're drawing a line through points on a graph, but with two key rules:
/// - The line can go up or stay flat, but it can never go down
/// - The line should stick as close as possible to all the data points
/// 
/// This model is useful when you know that as one value increases, the other should never decrease.
/// For example:
/// - As study time increases, test scores shouldn't decrease
/// - As price increases, demand shouldn't increase (set Direction to Decreasing)
/// - As age increases, height (for children) shouldn't decrease
/// 
/// Unlike a straight line (linear regression), Isotonic Regression can capture more complex relationships
/// while still maintaining this "never decreasing" property.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an isotonic regression with monotonically non-decreasing constraint
///
/// // Prepare training data: 5 samples with 1 feature (single sorted predictor)
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 1.2, 2.8, 2.5, 4.1, 5.3 });
///
/// // Train with pool adjacent violators algorithm
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new IsotonicRegression&lt;double&gt;())
///     .Build(features, targets);
///
/// // Predict for a new sample (output is monotonically non-decreasing)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 3.5 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("The Isotonic Regression Problem and Its Dual", "https://doi.org/10.1080/01621459.1972.10481216")]
public partial class IsotonicRegression<T> : NonLinearRegressionBase<T>
{
    private readonly IsotonicRegressionOptions _options;
    private int _trainingFeatureCount;

    /// <summary>With several features, the weights that combine them into the one the line is fitted over.</summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _olsCoefficients;
    private T _olsIntercept;

    /// <summary>
    /// Initializes a new instance of the <see cref="IsotonicRegression{T}"/> class.
    /// </summary>
    /// <param name="options">The direction, the bounds and what to do outside the training range. If null, the defaults are used.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Isotonic Regression model with the specified options and regularization
    /// strategy. If no options are provided, default values are used. If no regularization is specified, no regularization
    /// is applied.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Isotonic Regression model.
    /// 
    /// The constructor is quite simple because Isotonic Regression doesn't have many configuration options
    /// compared to more complex models. You can specify:
    /// - Options: Which way the line goes, its bounds and what to answer outside the training range
    /// - Regularization: Helps prevent the model from being too sensitive to small variations in the data
    /// 
    /// If you don't specify these parameters, the model will use reasonable default settings.
    /// 
    /// Example:
    /// ```csharp
    /// // Create an Isotonic Regression model with default settings
    /// var isoReg = new IsotonicRegression&lt;double&gt;();
    /// ```
    /// </para>
    /// </remarks>
    public IsotonicRegression(IsotonicRegressionOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(null, regularization)
    {
        _options = options ?? new IsotonicRegressionOptions();
        _olsIntercept = NumOps.Zero;
    }

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>
    /// Isotonic regression learns a monotonic step function — no optimizer parameter injection.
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
    /// Trains the Isotonic Regression model using the provided input features and target values.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature. For Isotonic Regression, typically only the first column is used.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <remarks>
    /// <para>
    /// This method trains the Isotonic Regression model by validating inputs, extracting the first column of the
    /// feature matrix (since Isotonic Regression typically works with 1D input), and optimizing the model using
    /// the Pool Adjacent Violators (PAV) algorithm. The model learns a non-decreasing function that best fits
    /// the relationship between the input feature and the target values.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model how to make predictions using your data.
    /// 
    /// During training, the model:
    /// 1. Takes your input data (typically just one feature/column)
    /// 2. Links each input value with its corresponding output value
    /// 3. Adjusts the relationship to ensure it only goes up or stays flat, never down
    /// 4. Uses a special algorithm (called Pool Adjacent Violators) to find the best-fitting monotonic function
    /// 
    /// After training, the model will be ready to make predictions on new data.
    /// 
    /// Example:
    /// ```csharp
    /// // Train the model
    /// isoReg.Train(features, targets);
    /// ```
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    /// <remarks>A row of weight 0 is left out, so it does not widen the range of the training inputs either.</remarks>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidateInputs(x, y);
        if (_options.LowerBound is { } lower && double.IsNaN(lower)) throw new ArgumentException("LowerBound is not a number.");
        if (_options.UpperBound is { } upper && double.IsNaN(upper)) throw new ArgumentException("UpperBound is not a number.");
        if (_options.LowerBound > _options.UpperBound)
            throw new ArgumentException($"LowerBound {_options.LowerBound} is above UpperBound {_options.UpperBound}.");
        if (x.Columns > 1 && _options.Direction == IsotonicDirection.Decreasing)
        {
            throw new ArgumentException(
                "Several features are combined into the one that rises with the target, so a decreasing line cannot be fitted " +
                "over it. Use Increasing or Auto, or train on one feature.");
        }

        _trainingFeatureCount = x.Columns;
        _olsCoefficients = null;
        _olsIntercept = NumOps.Zero;
        Vector<T> projection;
        if (x.Columns == 1)
        {
            projection = x.GetColumn(0);
        }
        else
        {
            var fit = PenalizedLeastSquares.Fit(x, y, fitIntercept: true, weights: sampleWeights);
            _olsIntercept = NumOps.FromDouble(fit.Intercept);
            _olsCoefficients = new Vector<T>(ConversionsHelper.FromDoubles<T>(fit.Coefficients));
            projection = ProjectRows(x, _olsCoefficients, x.Columns);
        }

        FitLine(ConversionsHelper.ToDoubles<T>(projection.ToArray()), ConversionsHelper.ToDoubles<T>(y.ToArray()),
            sampleWeights is null ? null : ConversionsHelper.ToDoubles<T>(sampleWeights.ToArray()));
    }

    /// <summary>
    /// Optimizes the Isotonic Regression model using the Pool Adjacent Violators (PAV) algorithm.
    /// </summary>
    /// <param name="x">The feature matrix of training samples.</param>
    /// <param name="y">The target vector of training samples.</param>
    /// <remarks>
    /// <para>
    /// This method implements the Pool Adjacent Violators (PAV) algorithm, which is the standard optimization
    /// technique for Isotonic Regression. The algorithm starts by assigning each target value to its corresponding
    /// input value, then repeatedly merges adjacent violators (points that violate the monotonicity constraint)
    /// by replacing them with their weighted average. This process continues until the fitted values are monotonically
    /// increasing.
    /// </para>
    /// <para><b>For Beginners:</b> This method does the actual work of finding the best "stair-step" function.
    /// 
    /// The algorithm works like this:
    /// 1. Start by assuming each input point maps directly to its output value
    /// 2. Look for any places where the function would go down (violating the "never decreasing" rule)
    /// 3. When it finds such places, it "pools" those points together by replacing them with their average value
    /// 4. It keeps doing this until there are no more violations and the function only goes up or stays flat
    /// 
    /// This approach is called the "Pool Adjacent Violators" algorithm, and it guarantees finding the
    /// monotonically increasing function that best fits your data.
    /// </para>
    /// </remarks>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <summary>Fits the line over one input and keeps its corner points.</summary>
    private void FitLine(double[] x, double[] y, double[]? weights)
    {
        double sign = _options.Direction switch
        {
            IsotonicDirection.Increasing => 1.0,
            IsotonicDirection.Decreasing => -1.0,
            IsotonicDirection.Auto => RankCovariance(x, y) >= 0.0 ? 1.0 : -1.0,
            _ => throw new ArgumentException($"Unknown direction {_options.Direction}."),
        };

        // Rows that share an input are one point: their mean, weighted by their total weight (the "secondary" treatment
        // of ties, as in scikit-learn).
        var points = new List<(double X, double Sum, double Weight)>(x.Length);
        foreach (int i in Enumerable.Range(0, x.Length).OrderBy(i => x[i]))
        {
            double weight = weights is null ? 1.0 : weights[i];
            if (weight == 0.0) continue;
            double sum = sign * weight * y[i];
            if (points.Count > 0 && points[^1].X == x[i])
            {
                points[^1] = (x[i], points[^1].Sum + sum, points[^1].Weight + weight);
            }
            else
            {
                points.Add((x[i], sum, weight));
            }
        }

        // Pool adjacent violators: scan from left to right and merge backwards while the line would go down.
        var pools = new List<(int Last, double Sum, double Weight)>(points.Count);
        for (int i = 0; i < points.Count; i++)
        {
            pools.Add((i, points[i].Sum, points[i].Weight));
            while (pools.Count > 1 && pools[^2].Sum / pools[^2].Weight > pools[^1].Sum / pools[^1].Weight)
            {
                var (last, sum, weight) = pools[^1];
                pools.RemoveAt(pools.Count - 1);
                pools[^1] = (last, pools[^1].Sum + sum, pools[^1].Weight + weight);
            }
        }

        // The line is flat within a pool, so the pool's two ends describe it.
        var corners = new List<double>();
        var values = new List<double>();
        int first = 0;
        foreach (var (last, sum, weight) in pools)
        {
            double value = sign * sum / weight;
            if (_options.LowerBound is { } lower) value = Math.Max(value, lower);
            if (_options.UpperBound is { } upper) value = Math.Min(value, upper);
            corners.Add(points[first].X);
            values.Add(value);
            if (last > first)
            {
                corners.Add(points[last].X);
                values.Add(value);
            }

            first = last + 1;
        }

        SupportVectors = RegressionEngineOps2.FromRowMajor(new Vector<T>(ConversionsHelper.FromDoubles<T>(corners.ToArray())), corners.Count, 1);
        Alphas = new Vector<T>(ConversionsHelper.FromDoubles<T>(values.ToArray()));
    }

    /// <summary>A number with the sign of the Spearman correlation, with tied values at their mean rank.</summary>
    private static double RankCovariance(double[] x, double[] y)
    {
        double[] left = Ranks(x), right = Ranks(y);
        double middle = (x.Length + 1) / 2.0;
        return left.Zip(right, (a, b) => (a - middle) * (b - middle)).Sum();
    }

    private static double[] Ranks(double[] values)
    {
        int[] order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
        var ranks = new double[values.Length];
        for (int start = 0; start < order.Length;)
        {
            int end = start;
            while (end + 1 < order.Length && values[order[end + 1]] == values[order[start]]) end++;
            for (int i = start; i <= end; i++) ranks[order[i]] = ((start + end) / 2.0) + 1.0;
            start = end + 1;
        }

        return ranks;
    }

    /// <summary>
    /// Predicts target values for the provided input features using the trained Isotonic Regression model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature. For Isotonic Regression, typically only the first column is used.</param>
    /// <returns>A vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method interpolates linearly between the fitted values of the two training points around each input, as
    /// scikit-learn does. Below the first and above the last training point
    /// <see cref="IsotonicRegressionOptions.OutOfRange"/> decides.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions on new data.
    /// 
    /// To make a prediction for a new input value, the model:
    /// 1. Looks at the input value (typically just one number)
    /// 2. Finds the training values just below and just above it
    /// 3. Returns the point on the straight line between their fitted values
    /// 
    /// This approach ensures that predictions follow the same monotonic (never decreasing) pattern
    /// that was learned during training.
    /// 
    /// Example:
    /// ```csharp
    /// // Make predictions
    /// var predictions = isoReg.Predict(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (Alphas.Length == 0 || input.Rows == 0)
        {
            return new Vector<T>(input.Rows);
        }

        if (_trainingFeatureCount > 0 && input.Columns != _trainingFeatureCount)
        {
            throw new ArgumentException(
                $"The input has {input.Columns} features, but the model was trained on {_trainingFeatureCount}.", nameof(input));
        }

        // Project every row to 1D using the same OLS projection used during training
        Vector<T> projected = _olsCoefficients is not null
            ? ProjectRows(input, _olsCoefficients, Math.Min(input.Columns, _olsCoefficients.Length))
            : AiDotNetEngine.Current.GetColumn(input, 0); // Single-feature fallback

        return PredictProjected(projected);
    }

    /// <summary>
    /// Computes intercept + X[:, 0..featureCount) * coefficients[0..featureCount) for every row.
    /// </summary>
    private Vector<T> ProjectRows(Matrix<T> x, Vector<T> coefficients, int featureCount)
    {
        var engine = AiDotNetEngine.Current;
        if (featureCount <= 0)
        {
            return engine.Fill(x.Rows, _olsIntercept);
        }

        var features = featureCount == x.Columns ? x : x.GetSubMatrix(0, 0, x.Rows, featureCount);
        var beta = featureCount == coefficients.Length ? coefficients : coefficients.GetSubVector(0, featureCount);
        return engine.Add(engine.Fill(x.Rows, _olsIntercept), engine.MatrixVectorMultiply(features, beta));
    }

    /// <summary>
    /// The fitted value at every projected input: linear interpolation between the training points on either side, and
    /// what the options say outside their range.
    /// </summary>
    private Vector<T> PredictProjected(Vector<T> xs)
    {
        var engine = AiDotNetEngine.Current;
        int last = SupportVectors.Rows - 1;
        var supportPoints = SupportVectors.GetColumn(0);

        // The first training point above each input.
        int[] above = engine.TensorSearchSorted(
            Tensor<T>.FromVector(supportPoints), Tensor<T>.FromVector(xs), right: true).ToArray();
        int[] lower = above.Select(k => Math.Max(k - 1, 0)).ToArray();
        int[] upper = above.Select(k => Math.Min(k, last)).ToArray();
        bool[] between = above.Select(k => k > 0 && k <= last).ToArray();

        var lowerX = RegressionEngineOps.Gather(supportPoints, lower);
        var lowerY = RegressionEngineOps.Gather(Alphas, lower);
        var upperX = RegressionEngineOps.Gather(supportPoints, upper);
        var upperY = RegressionEngineOps.Gather(Alphas, upper);
        var width = engine.Subtract(upperX, lowerX);
        var rise = engine.Subtract(upperY, lowerY);

        // Outside the range both neighbours are the same point: divide by one there and keep its value.
        var safeWidth = engine.TensorWhere(
            between, Tensor<T>.FromVector(width), Tensor<T>.FromVector(engine.Fill(width.Length, NumOps.One))).ToVector();
        var share = engine.Divide(engine.Subtract(xs, lowerX), safeWidth);
        var interpolated = engine.Add(lowerY, engine.Multiply(share, rise));

        // Two neighbours can be further apart than the type's largest value. Halves of them are not, and a weighted
        // mean needs no difference between the fitted values.
        if (!RegressionEngineOps2.AllFinite(width) || !RegressionEngineOps2.AllFinite(rise))
        {
            T half = NumOps.FromDouble(0.5);
            var halfLowerX = engine.Multiply(lowerX, half);
            var halfWidth = engine.Subtract(engine.Multiply(upperX, half), halfLowerX);
            var wide = engine.TensorGreaterThan(
                engine.TensorAbs(Tensor<T>.FromVector(width)), NumOps.MaxValue);
            var high = engine.TensorGreaterThan(engine.TensorAbs(Tensor<T>.FromVector(rise)), NumOps.MaxValue);
            var safeHalf = engine.TensorWhere(
                wide, Tensor<T>.FromVector(halfWidth), Tensor<T>.FromVector(engine.Fill(width.Length, NumOps.One))).ToVector();
            var wideShare = engine.Divide(engine.Subtract(engine.Multiply(xs, half), halfLowerX), safeHalf);
            share = engine.TensorWhere(wide, Tensor<T>.FromVector(wideShare), Tensor<T>.FromVector(share)).ToVector();
            var mean = Tensor<T>.FromVector(engine.Add(
                engine.Multiply(lowerY, engine.Subtract(engine.Fill(share.Length, NumOps.One), share)),
                engine.Multiply(upperY, share)));
            interpolated = engine.TensorWhere(
                high, mean, engine.TensorWhere(wide, mean, Tensor<T>.FromVector(interpolated))).ToVector();
        }

        var predictions = engine.TensorWhere(between, Tensor<T>.FromVector(interpolated), Tensor<T>.FromVector(lowerY)).ToVector();
        return _options.OutOfRange == IsotonicOutOfRange.Clip ? predictions : MarkOutside(xs, predictions, supportPoints);
    }

    private Vector<T> MarkOutside(Vector<T> xs, Vector<T> predictions, Vector<T> corners)
    {
        double[] inputs = ConversionsHelper.ToDoubles<T>(xs.ToArray());
        double[] range = ConversionsHelper.ToDoubles<T>(corners.ToArray());
        double low = range[0], high = range[^1];
        bool[] outside = inputs.Select(value => !(value >= low && value <= high)).ToArray();
        int first = Array.IndexOf(outside, true);
        if (first < 0) return predictions;
        if (_options.OutOfRange == IsotonicOutOfRange.Throw)
        {
            throw new ArgumentOutOfRangeException(
                "input", inputs[first], $"Row {first} lies outside the training range from {low} to {high}.");
        }

        T unknown = NumOps.FromDouble(double.NaN);
        if (!double.IsNaN(NumOps.ToDouble(unknown)))
            throw new NotSupportedException($"{typeof(T).Name} cannot hold NaN. Set OutOfRange to Clip or Throw.");
        return AiDotNetEngine.Current.TensorWhere(outside,
            Tensor<T>.FromVector(AiDotNetEngine.Current.Fill(predictions.Length, unknown)), Tensor<T>.FromVector(predictions)).ToVector();
    }

    /// <summary>
    /// Predicts the target value for a single input feature vector.
    /// </summary>
    /// <param name="input">The feature vector of the sample to predict.</param>
    /// <returns>The predicted value for the input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts the target value for a single input feature vector by extracting the first element
    /// (since Isotonic Regression typically works with 1D input) and interpolating between the fitted values of the two
    /// training points around it.
    /// </para>
    /// <para><b>For Beginners:</b> This is the method that makes a prediction for a single input value.
    /// 
    /// For a given input:
    /// 1. It takes just the first feature (Isotonic Regression usually works with one input variable)
    /// 2. It finds the training points just below and just above it
    /// 3. It returns the point on the straight line between their fitted values
    /// 
    /// This ensures that the prediction follows the monotonic relationship learned during training.
    /// </para>
    /// </remarks>
    protected override T PredictSingle(Vector<T> input)
    {
        if (Alphas.Length == 0)
            return NumOps.Zero;

        // Project input to 1D using the same OLS projection used during training
        T x;
        if (_olsCoefficients is not null)
        {
            int featureCount = Math.Min(input.Length, _olsCoefficients.Length);
            x = featureCount <= 0
                ? _olsIntercept
                : NumOps.Add(_olsIntercept, AiDotNetEngine.Current.DotProduct(
                    input.GetSubVector(0, featureCount), _olsCoefficients.GetSubVector(0, featureCount)));
        }
        else
        {
            x = input[0]; // Single-feature fallback
        }

        var result = PredictProjected(new Vector<T>(new[] { x }));
        return result[0];
    }

    /// <inheritdoc />
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        return new IsotonicRegression<T>(_options, Regularization);
    }
}
