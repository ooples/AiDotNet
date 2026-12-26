using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Attributes;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;

namespace AiDotNet.OnlineLearning;

/// <summary>
/// Online Stochastic Gradient Descent regressor for incremental learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Online SGD Regressor implements linear regression with SGD updates, allowing
/// the model to learn incrementally from streaming data.
/// </para>
/// <para>
/// <b>For Beginners:</b> This regressor predicts continuous values using a linear model,
/// updating itself one example at a time.
///
/// How it works:
/// 1. Compute prediction: ŷ = w·x + b
/// 2. Compare with true value: error = prediction - truth
/// 3. Update weights: w = w - learning_rate × error × x
///
/// Over many examples, the model converges to the best linear fit.
///
/// Supports multiple loss functions:
/// - Squared error (default): Sensitive to outliers
/// - Huber loss: Robust to outliers
/// - Epsilon-insensitive: SVR-like, ignores errors smaller than epsilon
///
/// Usage:
/// <code>
/// var regressor = new OnlineSGDRegressor&lt;double&gt;(learningRate: 0.01, loss: SGDLossType.Huber);
/// foreach (var (x, y) in dataStream)
/// {
///     regressor.PartialFit(x, y);
///     double prediction = regressor.PredictSingle(x);
/// }
/// </code>
///
/// References:
/// - Bottou, L. (2010). "Large-Scale Machine Learning with Stochastic Gradient Descent"
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Large-Scale Machine Learning with Stochastic Gradient Descent", "https://doi.org/10.1007/978-3-7908-2604-3_16", Year = 2010, Authors = "Léon Bottou")]
public partial class OnlineSGDRegressor<T> : OnlineLearningModelBase<T>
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
    /// L1 regularization strength.
    /// </summary>
    private readonly double _l1Penalty;

    /// <summary>
    /// L2 regularization strength.
    /// </summary>
    private readonly double _l2Penalty;

    /// <summary>
    /// Whether to fit an intercept (bias) term.
    /// </summary>
    private readonly bool _fitIntercept;

    /// <summary>
    /// The loss function type.
    /// </summary>
    private readonly SGDLossType _lossType;

    /// <summary>
    /// Epsilon for epsilon-insensitive and Huber loss.
    /// </summary>
    private readonly double _epsilon;

    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Initializes a new instance of the OnlineSGDRegressor class.
    /// </summary>
    /// <param name="learningRate">Initial learning rate. Default is 0.01.</param>
    /// <param name="learningRateSchedule">Learning rate schedule. Default is InverseScaling.</param>
    /// <param name="l1Penalty">L1 (lasso) regularization strength. Default is 0.</param>
    /// <param name="l2Penalty">L2 (ridge) regularization strength. Default is 0.0001.</param>
    /// <param name="fitIntercept">Whether to fit an intercept (bias) term. Default is true.</param>
    /// <param name="loss">Loss function type. Default is SquaredError.</param>
    /// <param name="epsilon">Epsilon for Huber and epsilon-insensitive loss. Default is 0.1.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Parameters:
    ///
    /// Loss functions:
    /// - SquaredError: (prediction - y)², standard MSE, sensitive to outliers
    /// - Huber: Squared for small errors, linear for large errors (robust)
    /// - EpsilonInsensitive: Ignores errors smaller than epsilon (SVR-like)
    ///
    /// Epsilon:
    /// - For Huber: transition point between squared and linear
    /// - For EpsilonInsensitive: tolerance band around prediction
    /// </para>
    /// </remarks>
    public OnlineSGDRegressor(
        double learningRate = 0.01,
        LearningRateSchedule learningRateSchedule = LearningRateSchedule.InverseScaling,
        double l1Penalty = 0.0,
        double l2Penalty = 0.0001,
        bool fitIntercept = true,
        SGDLossType loss = SGDLossType.SquaredError,
        double epsilon = 0.1)
        : base(learningRate, learningRateSchedule)
    {
        _l1Penalty = l1Penalty;
        _l2Penalty = l2Penalty;
        _fitIntercept = fitIntercept;
        _lossType = loss;
        _epsilon = epsilon;
        _bias = NumOps.Zero;
    }

    /// <summary>
    /// Updates the model with a single training example.
    /// </summary>
    public override void PartialFit(Vector<T> x, T y)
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
        double target = NumOps.ToDouble(y);

        // Compute gradient based on loss type
        double gradientMultiplier = ComputeLossGradient(prediction, target);

        // Get the scheduled learning rate, then cap it by the local quadratic curvature. For
        // 0.5 * (prediction - target)^2, an update changes the residual by the factor
        // (1 - eta * (||x||^2 + intercept)); keeping that product at most one prevents a single
        // large-scale feature from making the online update overshoot into infinity. This is the
        // normalized-LMS stability bound and leaves ordinary updates untouched whenever the
        // caller's scheduled rate is already below it.
        double lr = NumOps.ToDouble(GetLearningRate());
        var xs = ConversionsHelper.ToDoubles<T>(x.AsSpan().Slice(0, NumFeatures));
        lr = CapStep(lr, SquaredNorm(xs));

        // Update weights
        var weightSpan = _weights.AsWritableSpan().Slice(0, NumFeatures);
        var ws = ConversionsHelper.ToDoubles<T>(weightSpan);
        for (int i = 0; i < NumFeatures; i++)
        {
            double xi = xs[i];
            double wi = ws[i];

            // Gradient of loss
            double gradient = gradientMultiplier * xi;

            // Add L2 regularization gradient
            gradient += _l2Penalty * wi;

            // Update weight
            wi -= lr * gradient;

            // Apply L1 regularization (soft thresholding)
            if (_l1Penalty > 0)
            {
                double threshold = lr * _l1Penalty;
                wi = SoftThreshold(wi, threshold);
            }

            ws[i] = wi;
        }
        ConversionsHelper.FromDoubles<T>(ws, weightSpan);

        // Update bias
        if (_fitIntercept)
        {
            double b = NumOps.ToDouble(_bias);
            b -= lr * gradientMultiplier;
            _bias = NumOps.FromDouble(b);
        }

        SampleCount++;
    }

    private static double SquaredNorm(double[] values)
    {
        double sum = 0.0;
        for (int i = 0; i < values.Length; i++) sum += values[i] * values[i];
        return sum;
    }

    // The scheduled rate, limited by the stability bound 1 / (|x|^2 + intercept + l2) of one row.
    private double CapStep(double rate, double squaredNorm)
    {
        double curvature = squaredNorm + (_fitIntercept ? 1.0 : 0.0) + _l2Penalty;
        return !double.IsNaN(curvature) && !double.IsInfinity(curvature) && curvature > 0.0
            ? Math.Min(rate, 1.0 / curvature)
            : rate;
    }

    /// <summary>
    /// The squared norm of every row, and the smallest variance among the features that vary (zero when none does).
    /// </summary>
    private static (double[] RowNorms, double SmallestVariance) FeatureScales(Matrix<T> x)
    {
        var rowNorms = new double[x.Rows];
        var mean = new double[x.Columns];
        var squares = new double[x.Columns];
        for (int i = 0; i < x.Rows; i++)
        {
            var row = ConversionsHelper.ToDoubles<T>(x.GetRowSpan(i));
            rowNorms[i] = SquaredNorm(row);
            for (int j = 0; j < row.Length; j++)
            {
                double diff = row[j] - mean[j];
                mean[j] += diff / (i + 1);
                squares[j] += diff * (row[j] - mean[j]);
            }
        }

        double smallest = double.PositiveInfinity;
        for (int j = 0; j < squares.Length; j++)
        {
            double variance = squares[j] / x.Rows;
            if (variance > 0.0 && variance < smallest) smallest = variance;
        }

        return (rowNorms, double.IsInfinity(smallest) ? 0.0 : smallest);
    }

    /// <summary>
    /// The part of the remaining squared error that one epoch at the current rate removes along the slowest feature:
    /// 1 - exp(-2 * (sum of the steps) * variance). It is 1 when an epoch can converge and small for small features.
    /// </summary>
    private double EpochProgress(double[] rowNorms, double smallestVariance)
    {
        if (smallestVariance <= 0.0) return 1.0;

        double rate = NumOps.ToDouble(GetLearningRate());
        double steps = 0.0;
        for (int i = 0; i < rowNorms.Length; i++) steps += CapStep(rate, rowNorms[i]);
        return 1.0 - Math.Exp(-2.0 * steps * smallestVariance);
    }

    /// <summary>
    /// Batch training over the full dataset, following scikit-learn <c>SGDRegressor.fit</c>: run
    /// multiple epochs (up to <c>max_iter</c>) of single-pass SGD, stopping early once the mean
    /// training loss stops improving by more than <c>tol</c> for <c>n_iter_no_change</c> consecutive
    /// epochs. The base one-pass <see cref="PartialFit(Matrix{T}, Vector{T})"/> underfits — e.g. a
    /// constant shift added to every target is not cleanly absorbed by the intercept in a single
    /// pass — so the paper's multi-epoch fit is required for convergence. (For true streaming/online
    /// use, call <see cref="PartialFit(Matrix{T}, Vector{T})"/> directly for a single pass.)
    /// </summary>
    /// <remarks>
    /// For the squared error, <c>tol</c> is 0.001 of the target's variance, times the part of the remaining error one
    /// epoch can remove. scikit-learn's fixed <c>tol</c> depends on the units of the target; a share of the variance
    /// alone stops too early on small features, where every epoch improves the loss only a little.
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        AiDotNet.Helpers.RegressionTrainingRows.Validate(x, y);

        // scikit-learn SGDRegressor defaults: max_iter=1000, tol=1e-3, n_iter_no_change=5.
        const int maxIter = 1000;
        const int nIterNoChange = 5;

        double bestLoss = double.PositiveInfinity;
        int noImprovementEpochs = 0;
        var targets = ConversionsHelper.ToDoubles<T>(y.AsSpan());

        double yMean = 0.0;
        for (int i = 0; i < targets.Length; i++) yMean += targets[i];
        yMean /= Math.Max(1, targets.Length);
        if (double.IsInfinity(yMean) || double.IsNaN(yMean))
        {
            // The sum overflowed; the mean of finite targets does not.
            yMean = 0.0;
            for (int i = 0; i < targets.Length; i++) yMean += targets[i] / targets.Length;
        }

        double targetVariance = 0.0;
        for (int i = 0; i < targets.Length; i++)
        {
            double diff = targets[i] - yMean;
            targetVariance += diff * diff;
        }
        targetVariance /= Math.Max(1, targets.Length);

        // Initialize the intercept at the target mean on a fresh SquaredError fit so shifting targets
        // by a constant c produces identical centered residuals from step 0 (exact translation equivariance).
        if (SampleCount == 0 && _fitIntercept && _lossType == SGDLossType.SquaredError)
        {
            _bias = NumOps.FromDouble(yMean);
        }

        // Scale the early-stopping tolerance with target variance so multiplying targets by a scalar k
        // (which scales MSE by k^2) stops at the exact same epoch (exact scaling equivariance). Only the squared error's
        // steps grow with the targets: Huber and epsilon-insensitive steps are bounded, so far targets take many epochs
        // whose improvement is small against the variance.
        bool relativeTolerance = _lossType == SGDLossType.SquaredError && targetVariance > 0.0 && !double.IsInfinity(targetVariance);
        double tol = relativeTolerance ? 1e-3 * targetVariance : 1e-3;
        var (rowNorms, smallestVariance) = relativeTolerance ? FeatureScales(x) : (Array.Empty<double>(), 0.0);

        for (int epoch = 0; epoch < maxIter; epoch++)
        {
            PartialFit(x, y);

            // Mean squared training loss over the full dataset.
            var predictions = ConversionsHelper.ToDoubles<T>(Predict(x).AsSpan());
            double sumSquared = 0.0;
            for (int i = 0; i < y.Length; i++)
            {
                double residual = predictions[i] - targets[i];
                sumSquared += residual * residual;
            }
            double loss = sumSquared / y.Length;

            // Early stop when the loss fails to improve by more than tol for n_iter_no_change epochs. An epoch that can
            // only remove a small part of the remaining error is held to that part of the tolerance: a small
            // improvement then means little is left, not that the steps are short.
            double epochTol = relativeTolerance ? tol * EpochProgress(rowNorms, smallestVariance) : tol;
            if (loss > bestLoss - epochTol || loss == bestLoss)
            {
                if (++noImprovementEpochs >= nIterNoChange) break;
            }
            else
            {
                noImprovementEpochs = 0;
            }

            if (loss < bestLoss) bestLoss = loss;
        }
    }

    /// <summary>
    /// Computes the gradient of the loss function.
    /// </summary>
    private double ComputeLossGradient(double prediction, double target)
    {
        double residual = prediction - target;

        // Gradients follow the scikit-learn SGDRegressor convention: the squared-error loss is
        // 0.5 * (prediction - target)^2, so its gradient w.r.t. the prediction is exactly the
        // residual (no factor of 2). The previous 2.0 * residual doubled the effective learning
        // rate, pushing the paper-default eta0 = 0.01 past the stability bound and diverging on
        // unstandardized features.
        return _lossType switch
        {
            SGDLossType.SquaredError => residual,
            SGDLossType.Huber => ComputeHuberGradient(residual),
            SGDLossType.EpsilonInsensitive => ComputeEpsilonInsensitiveGradient(residual),
            _ => residual
        };
    }

    /// <summary>
    /// Huber loss gradient: linear for large errors, quadratic for small.
    /// </summary>
    private double ComputeHuberGradient(double residual)
    {
        // scikit-learn Huber convention: quadratic region gradient is the residual, linear region
        // gradient is epsilon * sign(residual) (no factor of 2), consistent with the 0.5 * r^2 /
        // epsilon * (|r| - 0.5 * epsilon) loss definition.
        double absRes = Math.Abs(residual);
        if (absRes <= _epsilon)
        {
            return residual;
        }
        else
        {
            return _epsilon * Math.Sign(residual);
        }
    }

    /// <summary>
    /// Epsilon-insensitive loss gradient: zero for small errors.
    /// </summary>
    private double ComputeEpsilonInsensitiveGradient(double residual)
    {
        double absRes = Math.Abs(residual);
        if (absRes <= _epsilon)
        {
            return 0.0;
        }
        else
        {
            return Math.Sign(residual);
        }
    }

    /// <summary>
    /// Soft thresholding operator for L1 regularization.
    /// </summary>
    private static double SoftThreshold(double x, double threshold)
    {
        if (x > threshold)
            return x - threshold;
        if (x < -threshold)
            return x + threshold;
        return 0.0;
    }

    /// <summary>
    /// Computes the prediction for a sample.
    /// </summary>
    private double ComputePrediction(Vector<T> x)
    {
        double linearPred = NumOps.ToDouble(_bias);
        if (NumFeatures == 0) return linearPred;
        var weights = ConversionsHelper.ToDoubles<T>(
            (_weights ?? throw new InvalidOperationException("_weights has not been initialized.")).AsSpan().Slice(0, NumFeatures));
        var xs = ConversionsHelper.ToDoubles<T>(x.AsSpan().Slice(0, NumFeatures));
        for (int i = 0; i < NumFeatures; i++)
        {
            linearPred += weights[i] * xs[i];
        }
        return linearPred;
    }

    /// <summary>
    /// Predicts the target value for a single sample.
    /// </summary>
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
        var newModel = new OnlineSGDRegressor<T>(
            InitialLearningRate, LearningRateScheduleType, _l1Penalty, _l2Penalty,
            _fitIntercept, _lossType, _epsilon);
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
    /// Gets the R-squared score on the provided data.
    /// </summary>
    public T Score(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("X and y must have the same number of samples.");
        }

        // Compute predictions
        var predictions = ConversionsHelper.ToDoubles<T>(Predict(x).AsSpan());
        var targets = ConversionsHelper.ToDoubles<T>(y.AsSpan());

        // Compute mean of y
        double meanY = 0;
        for (int i = 0; i < y.Length; i++)
        {
            meanY += targets[i];
        }
        meanY /= y.Length;

        // Compute SS_res and SS_tot
        double ssRes = 0, ssTot = 0;
        for (int i = 0; i < y.Length; i++)
        {
            double yi = targets[i];
            double pi = predictions[i];
            ssRes += (yi - pi) * (yi - pi);
            ssTot += (yi - meanY) * (yi - meanY);
        }

        double r2 = ssTot > 0 ? 1.0 - ssRes / ssTot : 0;
        return NumOps.FromDouble(Math.Max(0, r2)); // Clamp to non-negative
    }
}

/// <summary>
/// Loss function types for SGD regression.
/// </summary>
public enum SGDLossType
{
    /// <summary>
    /// Squared error loss: (y - ŷ)². Standard MSE, sensitive to outliers.
    /// </summary>
    SquaredError,

    /// <summary>
    /// Huber loss: Squared for small errors, linear for large errors. Robust to outliers.
    /// </summary>
    Huber,

    /// <summary>
    /// Epsilon-insensitive loss: Zero for errors smaller than epsilon. SVR-like behavior.
    /// </summary>
    EpsilonInsensitive
}
