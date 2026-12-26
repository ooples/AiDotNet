using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Attributes;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;

namespace AiDotNet.OnlineLearning;

/// <summary>
/// Online Passive-Aggressive regressor for epsilon-insensitive incremental regression.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Passive-Aggressive (PA) regression algorithms are a family of online learning algorithms that
/// aggressively update when the prediction error exceeds a threshold but remain passive when
/// the error is within tolerance.
/// </para>
/// <para>
/// <b>For Beginners:</b> PA regressors work like strict teachers for continuous predictions:
///
/// - Passive: When the prediction error is within ε → do nothing
/// - Aggressive: When error exceeds ε → update strongly to reduce the error
///
/// How it works:
/// 1. Compute prediction: ŷ = w·x + b
/// 2. Compute error: e = |y - ŷ|
/// 3. If e ≤ ε (epsilon): Acceptable error → stay passive
/// 4. If e > ε: Too much error → aggressively update weights
///
/// The ε (epsilon) parameter defines an "acceptable error zone" similar to
/// epsilon-insensitive loss in SVR.
///
/// PA variants:
/// - PA: Original, no regularization (can diverge with noise)
/// - PA-I: Adds slack variable, bounds the update size
/// - PA-II: Adds squared penalty, smoother updates
///
/// Advantages over standard online regression:
/// - No learning rate to tune (automatically determined)
/// - Robust to small errors (epsilon-insensitive)
/// - Fast convergence on well-behaved data
///
/// Usage:
/// <code>
/// var regressor = new OnlinePassiveAggressiveRegressor&lt;double&gt;(C: 1.0, epsilon: 0.1);
/// foreach (var (x, y) in dataStream)
/// {
///     regressor.PartialFit(x, y);
///     double prediction = regressor.PredictSingle(x);
/// }
/// </code>
///
/// References:
/// - Crammer et al. (2006). "Online Passive-Aggressive Algorithms"
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Online Passive-Aggressive Algorithms", "https://doi.org/10.1162/jmlr.2006.7.19.551", Year = 2006, Authors = "Koby Crammer, Ofer Dekel, Joseph Keshet, Shai Shalev-Shwartz, Yoram Singer")]
public partial class OnlinePassiveAggressiveRegressor<T> : OnlineLearningModelBase<T>
{

    /// <inheritdoc />
    /// <remarks>The learned weights followed by the bias, the layout the hand-written pair used. Kept as ONE component because the variable-length part comes first and only a LAST component can take the remainder. This also fixes a measured mismatch: the inherited ParameterCount was NumFeatures, which the restore sets to length - 1 to leave room for the bias, so the count reported 5 against a 6-element vector and a saved vector could not be reloaded.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => _weights is null ? 0 : _weights.Length + 1,
            () =>
            {
                if (_weights is null) return new Vector<T>(0);
                var parameters = new T[_weights.Length + 1];
                _weights.AsSpan().CopyTo(parameters);
                parameters[_weights.Length] = _bias;
                return new Vector<T>(parameters);
            },
            value =>
            {
                if (value.Length == 0) return;
                NumFeatures = value.Length - 1;
                var values = value.AsSpan();
                _weights = new Vector<T>(values.Slice(0, NumFeatures).ToArray());
                _bias = values[NumFeatures];
                IsInitialized = true;
            }));
    }
    /// <summary>
    /// The weight vector (coefficients).
    /// </summary>
    private Vector<T>? _weights;

    /// <summary>
    /// The bias (intercept) term.
    /// </summary>
    private T _bias;

    /// <summary>
    /// Regularization parameter (aggressiveness).
    /// </summary>
    private readonly double _c;

    /// <summary>
    /// Epsilon parameter for insensitivity zone.
    /// </summary>
    private readonly double _epsilon;

    /// <summary>
    /// PA variant type.
    /// </summary>
    private readonly PAType _paType;

    /// <summary>
    /// Whether to fit an intercept (bias) term.
    /// </summary>
    private readonly bool _fitIntercept;

    /// <summary>
    /// Number of passes used by the offline <see cref="Train(Matrix{T}, Vector{T})"/> wrapper.
    /// </summary>
    private readonly int _batchEpochs;

    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Initializes a new instance of the OnlinePassiveAggressiveRegressor class.
    /// </summary>
    /// <param name="c">Regularization parameter (aggressiveness). Default is 1.0.</param>
    /// <param name="epsilon">Epsilon for insensitivity zone. Default is 0.1.</param>
    /// <param name="type">PA variant type. Default is PA-I.</param>
    /// <param name="fitIntercept">Whether to fit an intercept (bias) term. Default is true.</param>
    /// <param name="batchEpochs">Number of passes made by the offline Train wrapper. The online PartialFit API always performs one update per sample.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Parameters:
    ///
    /// - C: Controls aggressiveness vs. stability tradeoff
    ///   - Higher C: More aggressive updates (faster learning, may overfit noise)
    ///   - Lower C: Smaller updates (more stable, slower learning)
    ///   - Default (1.0): Good balance for most cases
    ///
    /// - epsilon: Size of the "acceptable error" zone
    ///   - 0.0: Any error triggers an update (like standard loss)
    ///   - 0.1 (default): Errors up to 0.1 are tolerated
    ///   - Larger values: More tolerant of small errors
    ///
    /// - PA variants:
    ///   - PA: No regularization - update = loss / ||x||²
    ///   - PA_I: Bounded update - update = min(C, loss / ||x||²)
    ///   - PA_II: Smooth update - update = loss / (||x||² + 1/(2C))
    ///
    /// PA_I and PA_II are preferred for noisy data.
    /// </para>
    /// </remarks>
    public OnlinePassiveAggressiveRegressor(
        double c = 1.0,
        double epsilon = 0.1,
        PAType type = PAType.PA_I,
        bool fitIntercept = true,
        int batchEpochs = 1)
        : base(1.0, LearningRateSchedule.Constant)  // PA doesn't use learning rate
    {
        if (batchEpochs < 1)
            throw new ArgumentOutOfRangeException(nameof(batchEpochs), "Batch epochs must be at least one.");

        _c = c;
        _epsilon = epsilon;
        _paType = type;
        _fitIntercept = fitIntercept;
        _batchEpochs = batchEpochs;
        _bias = NumOps.Zero;
    }

    /// <summary>
    /// Updates the model with a single training example.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> PA regression update rule:
    /// 1. Compute prediction: ŷ = w·x + b
    /// 2. Compute epsilon-insensitive loss: L = max(0, |y - ŷ| - ε)
    /// 3. If L > 0 (error exceeds epsilon):
    ///    - Compute step size τ based on PA variant
    ///    - Update: w = w + τ × sign(y - ŷ) × x
    ///
    /// The step size τ is computed to minimize ||w_new - w_old|| while ensuring
    /// the new prediction satisfies |y - ŷ_new| ≤ ε.
    /// </para>
    /// </remarks>
    public override void PartialFit(Vector<T> x, T y)
        => PartialFitCore(x, y, _fitIntercept);

    private void PartialFitCore(Vector<T> x, T y, bool updateIntercept)
    {
        EnsureInitialized(x);

        // Ensure weights are initialized
        if (_weights is null)
        {
            var zeros = new T[NumFeatures];
            zeros.AsSpan().Fill(NumOps.Zero);
            _weights = new Vector<T>(zeros);
        }

        // Compute prediction
        double prediction = ComputePrediction(x);
        double yDouble = NumOps.ToDouble(y);

        // Compute error and epsilon-insensitive loss
        double error = yDouble - prediction;
        double absError = Math.Abs(error);
        double loss = Math.Max(0, absError - _epsilon);

        // Only update if loss > 0 (error exceeds epsilon)
        if (loss > 0)
        {
            // Compute squared norm of x (plus 1 if fitting intercept)
            var xs = ConversionsHelper.ToDoubles<T>(x.AsSpan().Slice(0, NumFeatures));
            double normSq = 0;
            for (int i = 0; i < NumFeatures; i++)
            {
                double xi = xs[i];
                normSq += xi * xi;
            }
            if (updateIntercept)
            {
                normSq += 1.0;  // intercept contributes 1 to norm squared
            }

            // Compute step size based on PA variant
            double tau = ComputeStepSize(loss, normSq);

            // Direction of update: sign of error
            double sign = error > 0 ? 1.0 : -1.0;

            // Update weights: w = w + τ × sign × x
            var weightSpan = _weights.AsWritableSpan().Slice(0, NumFeatures);
            var ws = ConversionsHelper.ToDoubles<T>(weightSpan);
            for (int i = 0; i < NumFeatures; i++)
            {
                ws[i] += tau * sign * xs[i];
            }
            ConversionsHelper.FromDoubles<T>(ws, weightSpan);

            // Update bias
            if (updateIntercept)
            {
                double b = NumOps.ToDouble(_bias);
                b += tau * sign;
                _bias = NumOps.FromDouble(b);
            }
        }

        SampleCount++;
    }

    /// <inheritdoc />
    public override void PartialFit(Matrix<T> x, Vector<T> y)
    {
        if (!_fitIntercept || x.Rows == 0)
        {
            base.PartialFit(x, y);
            return;
        }

        if (x.Rows != y.Length)
            throw new ArgumentException("X and y must have the same number of samples.");

        // Center both features and targets before applying the paper PA updates.
        // This isolates slope learning from the intercept, preserves translation
        // equivariance, and avoids biasing the slopes when feature means are nonzero.
        var ys = ConversionsHelper.ToDoubles<T>(y.AsSpan());
        var xValues = ConversionsHelper.ToDoubles<T>(x.AsSpan());
        int columns = x.Columns;
        double targetMean = 0.0;
        for (int row = 0; row < y.Length; row++)
            targetMean += ys[row];
        targetMean /= y.Length;

        var featureMeans = new double[columns];
        for (int col = 0; col < columns; col++)
        {
            for (int row = 0; row < x.Rows; row++)
                featureMeans[col] += xValues[row * columns + col];
            featureMeans[col] /= x.Rows;
        }

        var centered = new double[y.Length];
        for (int row = 0; row < y.Length; row++)
            centered[row] = ys[row] - targetMean;
        var centeredTargets = ConversionsHelper.FromDoubles<T>(centered);

        _bias = NumOps.Zero;
        var centeredRow = new double[columns];
        for (int row = 0; row < x.Rows; row++)
        {
            for (int col = 0; col < columns; col++)
                centeredRow[col] = xValues[row * columns + col] - featureMeans[col];
            PartialFitCore(new Vector<T>(ConversionsHelper.FromDoubles<T>(centeredRow)), centeredTargets[row], updateIntercept: false);
        }

        if (_weights is null)
            return;

        // For the learned centered weights, the least-squares-optimal intercept
        // is the mean uncentered residual. Assign it after the slope-only updates.
        var weights = ConversionsHelper.ToDoubles<T>(_weights.AsSpan());
        double residualSum = 0.0;
        for (int row = 0; row < x.Rows; row++)
        {
            double prediction = 0.0;
            for (int col = 0; col < NumFeatures; col++)
                prediction += weights[col] * xValues[row * columns + col];
            residualSum += ys[row] - prediction;
        }

        _bias = NumOps.FromDouble(residualSum / x.Rows);
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        AiDotNet.Helpers.RegressionTrainingRows.Validate(x, y);
        for (int epoch = 0; epoch < _batchEpochs; epoch++)
            PartialFit(x, y);
    }

    /// <summary>
    /// Computes the step size based on PA variant.
    /// </summary>
    /// <param name="loss">The epsilon-insensitive loss.</param>
    /// <param name="normSq">The squared norm of the feature vector.</param>
    /// <returns>The step size for the update.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The step size determines how much to update the weights.
    /// Different PA variants compute it differently:
    /// - PA: Exact correction (may be large)
    /// - PA-I: Bounded by C (prevents huge updates)
    /// - PA-II: Smoothly dampened by C (gentle regularization)
    /// </para>
    /// </remarks>
    private double ComputeStepSize(double loss, double normSq)
    {
        if (normSq == 0)
        {
            return 0;
        }

        return _paType switch
        {
            PAType.PA => loss / normSq,
            PAType.PA_I => Math.Min(_c, loss / normSq),
            PAType.PA_II => loss / (normSq + 1.0 / (2.0 * _c)),
            _ => loss / normSq
        };
    }

    /// <summary>
    /// Computes the prediction (before epsilon zone).
    /// </summary>
    /// <param name="x">The feature vector.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Computes ŷ = w·x + b (dot product of weights and features, plus bias).
    /// </para>
    /// </remarks>
    private double ComputePrediction(Vector<T> x)
    {
        double prediction = NumOps.ToDouble(_bias);
        if (NumFeatures == 0) return prediction;
        var weights = ConversionsHelper.ToDoubles<T>(
            (_weights ?? throw new InvalidOperationException("_weights has not been initialized.")).AsSpan().Slice(0, NumFeatures));
        var xs = ConversionsHelper.ToDoubles<T>(x.AsSpan().Slice(0, NumFeatures));
        for (int i = 0; i < NumFeatures; i++)
        {
            prediction += weights[i] * xs[i];
        }
        return prediction;
    }

    /// <summary>
    /// Predicts the value for a single sample.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns the predicted continuous value (ŷ = w·x + b).
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> x)
    {
        return NumOps.FromDouble(ComputePrediction(x));
    }

    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        _weights = null;
        _bias = NumOps.Zero;
    }

    #region IFullModel Implementation

    /// <summary>
    /// Creates a new instance with specified parameters.
    /// </summary>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = new OnlinePassiveAggressiveRegressor<T>(_c, _epsilon, _paType, _fitIntercept, _batchEpochs);
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <summary>
    /// Gets the feature importance scores (absolute weights).
    /// </summary>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var result = new Dictionary<string, T>();
        if (_weights is null) return result;

        var magnitudes = ConversionsHelper.ToDoubles<T>(_weights.AsSpan());
        for (int i = 0; i < magnitudes.Length; i++) magnitudes[i] = Math.Abs(magnitudes[i]);
        var importances = ConversionsHelper.FromDoubles<T>(magnitudes);
        for (int i = 0; i < importances.Length; i++)
        {
            string name = FeatureNames is not null && i < FeatureNames.Length
                ? FeatureNames[i]
                : $"Feature_{i}";
            result[name] = importances[i];
        }

        return result;
    }

    #endregion

    /// <summary>
    /// Gets the weights vector.
    /// </summary>
    public Vector<T>? GetWeights() => _weights;

    /// <summary>
    /// Gets the bias (intercept) term.
    /// </summary>
    public T GetBias() => _bias;

    /// <summary>
    /// Gets the epsilon parameter (insensitivity zone).
    /// </summary>
    public double Epsilon => _epsilon;

    /// <summary>Gets the number of passes used by the offline Train wrapper.</summary>
    public int BatchEpochs => _batchEpochs;

    /// <summary>
    /// Computes the epsilon-insensitive loss on the provided data.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The target values.</param>
    /// <returns>The average epsilon-insensitive loss.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Epsilon-insensitive loss is zero when the error is within ε,
    /// and equals |error| - ε when the error exceeds ε. This is the loss used by SVR.
    /// </para>
    /// </remarks>
    public T GetEpsilonInsensitiveLoss(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("X and y must have the same number of samples.");
        }

        double totalLoss = 0;
        var targets = ConversionsHelper.ToDoubles<T>(y.AsSpan());
        for (int i = 0; i < x.Rows; i++)
        {
            double prediction = ComputePrediction(new Vector<T>(x.GetRowSpan(i).ToArray()));
            double error = Math.Abs(targets[i] - prediction);
            totalLoss += Math.Max(0, error - _epsilon);
        }

        return NumOps.FromDouble(totalLoss / x.Rows);
    }

    /// <summary>
    /// Computes the mean squared error on the provided data.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The target values.</param>
    /// <returns>The mean squared error.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> MSE measures the average squared difference between
    /// predictions and actual values. Lower is better.
    /// </para>
    /// </remarks>
    public T GetMeanSquaredError(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("X and y must have the same number of samples.");
        }

        double totalSquaredError = 0;
        var targets = ConversionsHelper.ToDoubles<T>(y.AsSpan());
        for (int i = 0; i < x.Rows; i++)
        {
            double prediction = ComputePrediction(new Vector<T>(x.GetRowSpan(i).ToArray()));
            double error = targets[i] - prediction;
            totalSquaredError += error * error;
        }

        return NumOps.FromDouble(totalSquaredError / x.Rows);
    }
}
