using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.Ordinal;

/// <summary>
/// Ordinal Logistic Regression (Proportional Odds Model).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Ordinal logistic regression is the standard approach for ordinal data.
/// It's also known as the "proportional odds model" or "cumulative link model".</para>
///
/// <para><b>How it works:</b> Instead of predicting the class directly, it models the cumulative
/// probability of being in class k or lower:
/// <code>
/// log(P(Y ≤ k) / P(Y &gt; k)) = θₖ - β·X
/// </code>
/// Where:
/// <list type="bullet">
/// <item><b>θₖ</b> = threshold (cutpoint) for class k</item>
/// <item><b>β</b> = coefficient vector (same for all classes - "proportional odds")</item>
/// <item><b>X</b> = feature vector</item>
/// </list>
/// </para>
///
/// <para><b>Key assumption - Proportional Odds:</b> The effect of each feature is the same
/// regardless of which threshold we're considering. This means moving from 1→2 stars has
/// the same relationship with features as moving from 4→5 stars.</para>
///
/// <para><b>Example:</b> Rating prediction for a restaurant review:
/// <code>
/// // Train on review features (sentiment, length, etc.) and ratings (1-5)
/// var model = new OrdinalLogisticRegression&lt;double&gt;();
/// model.Train(features, ratings);
///
/// // Predict most likely rating
/// var predicted = model.Predict(newFeatures);
///
/// // Get probability distribution over ratings
/// var probs = model.PredictProbabilities(newFeatures);
/// </code>
/// </para>
///
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>McCullagh, P. (1980). "Regression Models for Ordinal Data"</item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Regression Models for Ordinal Data", "https://doi.org/10.1111/j.2517-6161.1980.tb01109.x", Year = 1980, Authors = "Peter McCullagh")]
public partial class OrdinalLogisticRegression<T> : OrdinalClassifierBase<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>, IGradientComputable<T, Matrix<T>, Vector<T>>
{

    /// <inheritdoc />
    /// <remarks>The coefficients followed by the ordinal cut points. PackParameters and UnpackParameters ARE the previous
    /// GetParameters and SetParameters, renamed rather than rewritten, so the layout is
    /// byte-for-byte unchanged. What changes is that the COUNT now folds this same
    /// component instead of ClassifierBase's NumFeatures * NumClasses formula, which
    /// described the classifier's shape rather than what it serializes.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }
    /// <summary>
    /// The learned coefficient vector (β).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> These coefficients tell us how each feature affects the
    /// ordinal outcome. A positive coefficient means higher values of that feature push
    /// predictions toward higher classes (e.g., more stars).</para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _coefficients;

    /// <summary>
    /// Maximum Newton iterations.
    /// </summary>
    private readonly int _maxIterations;

    /// <summary>
    /// Convergence tolerance on half the Newton decrement of the mean negative log-likelihood.
    /// </summary>
    private readonly double _tolerance;

    /// <summary>
    /// L2 regularization strength.
    /// </summary>
    private readonly double _regularizationStrength;

    /// <summary>
    /// The learning rate the model was constructed with, kept so that <see cref="WithParameters"/> rebuilds the same
    /// configuration. The Newton fit does not use it.
    /// </summary>
    private readonly double _learningRate;

    /// <summary>
    /// Initializes a new instance of OrdinalLogisticRegression.
    /// </summary>
    /// <param name="optimizer">Not used: the model is fitted by Newton's method on the exact likelihood (see
    /// <see cref="Train"/>), which needs no step size or optimizer. Kept so existing calls compile.</param>
    /// <param name="maxIterations">Maximum Newton iterations. Default is 1000; a fit normally converges in under 20.</param>
    /// <param name="tolerance">Convergence tolerance on half the Newton decrement of the mean negative
    /// log-likelihood. Default is 1e-6.</param>
    /// <param name="regularization">L2 penalty 0.5 * regularization * ||β||² on the summed negative log-likelihood
    /// (the thresholds are not penalized). Default is 0.0, the plain maximum-likelihood fit.</param>
    /// <param name="seed">Not used: the fit is deterministic. Kept so existing calls compile.</param>
    public OrdinalLogisticRegression(
        IGradientBasedOptimizer<T, Matrix<T>, Vector<T>>? optimizer = null,
        int maxIterations = 1000,
        double tolerance = 1e-6,
        double regularization = 0.0,
        int? seed = null)
        : base()
    {
        if (maxIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(maxIterations), "Must be >= 1.");
        if (double.IsNaN(tolerance) || double.IsInfinity(tolerance) || tolerance <= 0)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Must be a positive finite number.");
        if (double.IsNaN(regularization) || double.IsInfinity(regularization) || regularization < 0)
            throw new ArgumentOutOfRangeException(nameof(regularization), "Must be a non-negative finite number.");

        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _regularizationStrength = regularization;
        _learningRate = 0.01;
    }

    /// <summary>
    /// Legacy constructor for backward compatibility with existing code and serialization.
    /// </summary>
    /// <param name="learningRate">Not used by the Newton fit (validated and kept for <see cref="WithParameters"/>).</param>
    /// <param name="maxIterations">Maximum Newton iterations.</param>
    /// <param name="tolerance">Convergence tolerance on half the Newton decrement of the mean negative log-likelihood.</param>
    /// <param name="regularization">L2 penalty strength on the coefficients.</param>
    /// <param name="seed">Not used: the fit is deterministic.</param>
    public OrdinalLogisticRegression(
        double learningRate,
        int maxIterations = 1000,
        double tolerance = 1e-6,
        double regularization = 0.0,
        int? seed = null)
        : base()
    {
        if (double.IsNaN(learningRate) || double.IsInfinity(learningRate) || learningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), "Must be a positive finite number.");
        if (maxIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(maxIterations), "Must be >= 1.");
        if (double.IsNaN(tolerance) || double.IsInfinity(tolerance) || tolerance <= 0)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Must be a positive finite number.");
        if (double.IsNaN(regularization) || double.IsInfinity(regularization) || regularization < 0)
            throw new ArgumentOutOfRangeException(nameof(regularization), "Must be a non-negative finite number.");

        _learningRate = learningRate;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _regularizationStrength = regularization;
    }

    /// <summary>
    /// Trains the ordinal logistic regression model.
    /// </summary>
    /// <param name="x">Feature matrix [n_samples, n_features].</param>
    /// <param name="y">Ordinal class labels.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Training finds:
    /// <list type="number">
    /// <item>Coefficients (β) that show how features affect the ordinal outcome</item>
    /// <item>Thresholds (θ) that separate the ordered classes</item>
    /// </list>
    /// that minimize the negative log-likelihood -Σᵢ log P(Yᵢ = yᵢ | Xᵢ) (plus the L2 penalty, if any).
    /// </para>
    /// <para>The problem is convex in the coefficients and the ordered thresholds, so it is solved by Newton's method
    /// with the exact Hessian and step halving, as statsmodels' OrderedModel and R's polr do, and it reaches the
    /// maximum-likelihood estimate wherever the features sit: shifting a feature by a constant only moves the
    /// thresholds. A step that would put the thresholds out of order makes a class probability non-positive and is
    /// halved, so the thresholds stay strictly increasing.</para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples must match number of labels.");
        }

        NumFeatures = x.Columns;
        ExtractOrderedClasses(y);

        int K = NumClasses;
        int P = NumFeatures;
        int n = x.Rows;
        if (K <= 1 || n == 0)
        {
            _coefficients = new Vector<T>(P);
            _thresholds = new Vector<T>(Math.Max(0, K - 1));
            return;
        }

        double[] features = P == 0 ? Array.Empty<double>() : Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        int[] classes = GetOrdinalClassIndices(y).ToArray();
        var (coefficients, thresholds) = new CumulativeLogitNewton(features, classes, n, P, K, _regularizationStrength)
            .Fit(_maxIterations, _tolerance);

        _coefficients = P == 0 ? new Vector<T>(0) : new Vector<double>(coefficients).AsTensor().Cast<T>().ToVector();
        _thresholds = new Vector<double>(thresholds).AsTensor().Cast<T>().ToVector();
    }

    /// <summary>
    /// Newton's method for the cumulative-logit (proportional odds) likelihood on plain doubles.
    /// </summary>
    /// <remarks>
    /// The features are centred internally (β·(x - m) + θ = β·x + (θ - β·m)), which leaves the model, the
    /// likelihood and the coefficient penalty unchanged and only keeps the Hessian well conditioned when the
    /// features sit far from zero; the thresholds are moved back by β·m at the end.
    /// </remarks>
    private sealed class CumulativeLogitNewton
    {
        // The most times one iteration halves its step looking for a decrease of the objective.
        private const int MaxStepHalvings = 60;

        private readonly double[] _x;
        private readonly int[] _y;
        private readonly int _n;
        private readonly int _p;
        private readonly int _k;
        private readonly int _m;
        private readonly double _lambda;
        private readonly double[] _mean;

        public CumulativeLogitNewton(double[] features, int[] classes, int n, int p, int k, double lambda)
        {
            _n = n;
            _p = p;
            _k = k;
            _m = p + k - 1;
            _y = classes;
            _lambda = lambda;
            _mean = new double[p];
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < p; c++) _mean[c] += features[i * p + c] / n;
            }

            _x = new double[features.Length];
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < p; c++) _x[i * p + c] = features[i * p + c] - _mean[c];
            }
        }

        public (double[] Coefficients, double[] Thresholds) Fit(int maxIterations, double tolerance)
        {
            // Start where statsmodels does: no slope, thresholds at the logits of the cumulative class shares
            var theta = new double[_m];
            var counts = new double[_k];
            for (int i = 0; i < _n; i++) counts[_y[i]]++;
            double cumulative = 0;
            for (int j = 0; j < _k - 1; j++)
            {
                cumulative += counts[j];
                double share = Math.Min(Math.Max(cumulative / _n, 1e-6), 1 - 1e-6);
                theta[_p + j] = Math.Log(share / (1 - share));
            }

            // Equal shares would give equal starting thresholds (a class with no rows): keep them strictly increasing
            for (int j = 1; j < _k - 1; j++)
            {
                if (theta[_p + j] <= theta[_p + j - 1]) theta[_p + j] = theta[_p + j - 1] + 1e-3;
            }

            var gradient = new double[_m];
            var hessian = new double[_m * _m];
            double objective = Evaluate(theta, gradient, hessian);
            var direction = new double[_m];
            var candidate = new double[_m];
            for (int iteration = 0; iteration < maxIterations && !double.IsInfinity(objective); iteration++)
            {
                if (!SolveDamped(hessian, gradient, direction))
                {
                    break;
                }

                // Newton decrement: -g.d is twice the predicted decrease of the (convex) objective
                double slope = 0;
                for (int j = 0; j < _m; j++) slope += gradient[j] * direction[j];
                if (!(slope < 0))
                {
                    break;
                }

                bool converged = -slope / 2 / _n < tolerance;
                double step = 1.0;
                double accepted = double.NaN;
                for (int attempt = 0; attempt < MaxStepHalvings; attempt++, step /= 2)
                {
                    for (int j = 0; j < _m; j++) candidate[j] = theta[j] + step * direction[j];
                    double value = Evaluate(candidate, null, null);

                    // Armijo decrease, or (at a full step next to the optimum) no rise beyond rounding
                    if (value <= objective + 1e-4 * step * slope
                        || (step == 1.0 && value - objective <= 1e-13 * Math.Max(1.0, Math.Abs(objective))))
                    {
                        accepted = value;
                        break;
                    }
                }

                if (double.IsNaN(accepted))
                {
                    // No step along the Newton direction lowers the objective: the optimum to rounding
                    break;
                }

                Array.Copy(candidate, theta, _m);
                objective = Evaluate(theta, gradient, hessian);
                if (converged)
                {
                    break;
                }
            }

            var coefficients = new double[_p];
            Array.Copy(theta, coefficients, _p);
            double shift = 0;
            for (int c = 0; c < _p; c++) shift += coefficients[c] * _mean[c];
            var thresholds = new double[_k - 1];
            for (int j = 0; j < _k - 1; j++) thresholds[j] = theta[_p + j] + shift;
            return (coefficients, thresholds);
        }

        /// <summary>
        /// The penalized negative log-likelihood at <paramref name="theta"/> (coefficients, then thresholds), with its
        /// gradient and Hessian when the buffers are given. Infinite when a class probability is not positive, which
        /// includes thresholds out of order.
        /// </summary>
        private double Evaluate(double[] theta, double[]? gradient, double[]? hessian)
        {
            int m = _m;
            if (gradient is not null)
            {
                Array.Clear(gradient, 0, m);
                Array.Clear(hessian!, 0, m * m);
            }

            double objective = 0;
            for (int i = 0; i < _n; i++)
            {
                int row = i * _p;
                double eta = 0;
                for (int c = 0; c < _p; c++) eta += theta[c] * _x[row + c];

                // Upper cut point (index y) and lower cut point (index y - 1) of the row's class
                int cls = _y[i];
                bool hasUpper = cls < _k - 1;
                bool hasLower = cls > 0;
                double zu = hasUpper ? theta[_p + cls] - eta : 0;
                double zl = hasLower ? theta[_p + cls - 1] - eta : 0;

                // P(Y = y) = F(zu) - F(zl), written as F(-zl) - F(-zu) when both are in the upper tail
                double probability;
                if (hasUpper && hasLower)
                {
                    probability = zl > 0 ? Sigmoid(-zl) - Sigmoid(-zu) : Sigmoid(zu) - Sigmoid(zl);
                }
                else if (hasUpper)
                {
                    probability = Sigmoid(zu);
                }
                else
                {
                    probability = Sigmoid(-zl);
                }

                if (!(probability > 0))
                {
                    return double.PositiveInfinity;
                }

                objective -= Math.Log(probability);
                if (gradient is null)
                {
                    continue;
                }

                // Density f = F(1 - F) and its derivative g = f(1 - 2F) at each cut point
                double fu = 0, gu = 0, fl = 0, gl = 0;
                if (hasUpper)
                {
                    double s = Sigmoid(zu), t = Sigmoid(-zu);
                    fu = s * t;
                    gu = fu * (t - s);
                }

                if (hasLower)
                {
                    double s = Sigmoid(zl), t = Sigmoid(-zl);
                    fl = s * t;
                    gl = fl * (t - s);
                }

                // Derivatives of log P: d/dθu = au, d/dθl = -al, d/dη = -(au - al)
                double au = fu / probability;
                double al = fl / probability;
                double de = -(au - al);
                double huu = gu / probability - au * au;
                double hll = -gl / probability - al * al;
                double hul = au * al;
                double hee = (gu - gl) / probability - (au - al) * (au - al);
                double heu = -gu / probability + au * (au - al);
                double hel = gl / probability - al * (au - al);

                int u = _p + cls;
                int l = _p + cls - 1;
                for (int c = 0; c < _p; c++)
                {
                    double xc = _x[row + c];
                    gradient[c] -= de * xc;
                    for (int d = 0; d <= c; d++) hessian![c * m + d] -= hee * xc * _x[row + d];
                    if (hasUpper) hessian![u * m + c] -= heu * xc;
                    if (hasLower) hessian![l * m + c] -= hel * xc;
                }

                if (hasUpper)
                {
                    gradient[u] -= au;
                    hessian![u * m + u] -= huu;
                }

                if (hasLower)
                {
                    gradient[l] += al;
                    hessian![l * m + l] -= hll;
                }

                if (hasUpper && hasLower)
                {
                    hessian![u * m + l] -= hul;
                }
            }

            for (int c = 0; c < _p; c++)
            {
                objective += 0.5 * _lambda * theta[c] * theta[c];
                if (gradient is not null)
                {
                    gradient[c] += _lambda * theta[c];
                    hessian![c * m + c] += _lambda;
                }
            }

            if (hessian is not null)
            {
                // Only the lower triangle was accumulated (thresholds come after coefficients, and u > l)
                for (int r = 0; r < m; r++)
                {
                    for (int c = r + 1; c < m; c++) hessian[r * m + c] = hessian[c * m + r];
                }
            }

            return objective;
        }

        /// <summary>
        /// Solves H d = -g by Cholesky, adding a growing multiple of the identity when H is not numerically positive
        /// definite (a constant feature, or classes the features separate).
        /// </summary>
        private bool SolveDamped(double[] hessian, double[] gradient, double[] direction)
        {
            int m = _m;
            double scale = 0;
            for (int j = 0; j < m; j++) scale = Math.Max(scale, Math.Abs(hessian[j * m + j]));
            if (!(scale > 0) || double.IsInfinity(scale))
            {
                return false;
            }

            var factor = new double[m * m];
            for (double damping = 0; damping <= scale * 1e6; damping = damping == 0 ? scale * 1e-12 : damping * 100)
            {
                if (TryCholesky(hessian, damping, factor))
                {
                    // Forward then back substitution with L Lᵀ d = -g
                    for (int r = 0; r < m; r++)
                    {
                        double sum = -gradient[r];
                        for (int c = 0; c < r; c++) sum -= factor[r * m + c] * direction[c];
                        direction[r] = sum / factor[r * m + r];
                    }

                    for (int r = m - 1; r >= 0; r--)
                    {
                        double sum = direction[r];
                        for (int c = r + 1; c < m; c++) sum -= factor[c * m + r] * direction[c];
                        direction[r] = sum / factor[r * m + r];
                    }

                    return true;
                }
            }

            return false;
        }

        private bool TryCholesky(double[] hessian, double damping, double[] factor)
        {
            int m = _m;
            Array.Clear(factor, 0, m * m);
            for (int r = 0; r < m; r++)
            {
                for (int c = 0; c <= r; c++)
                {
                    double sum = hessian[r * m + c] + (r == c ? damping : 0);
                    for (int q = 0; q < c; q++) sum -= factor[r * m + q] * factor[c * m + q];
                    if (r == c)
                    {
                        if (!(sum > 1e-300) || double.IsInfinity(sum))
                        {
                            return false;
                        }

                        factor[r * m + r] = Math.Sqrt(sum);
                    }
                    else
                    {
                        factor[r * m + c] = sum / factor[c * m + c];
                    }
                }
            }

            return true;
        }

        private static double Sigmoid(double z)
        {
            if (z >= 0)
            {
                return 1.0 / (1.0 + Math.Exp(-z));
            }

            double e = Math.Exp(z);
            return e / (1.0 + e);
        }
    }

    /// <summary>
    /// Raises every threshold that does not exceed its predecessor to predecessor + <paramref name="gap"/>
    /// (a sequential scan, since each fix depends on the previous one).
    /// </summary>
    private Vector<T> EnforceIncreasing(Vector<T> thresholds, T gap)
    {
        int count = thresholds.Length;
        if (count < 2)
        {
            return Vector<T>.Wrap(thresholds.ToArray());
        }

        // Each [1] slice depends on the already-fixed previous one
        var engine = Engine;
        var source = thresholds.AsTensor();
        var previous = source.Slice(0, 0, 1);
        var fixedValues = new List<Tensor<T>>(count) { previous };
        for (int k = 1; k < count; k++)
        {
            var current = source.Slice(0, k, k + 1);
            previous = engine.TensorWhere(engine.TensorLessEqual(current, previous), engine.TensorAddScalar(previous, gap), current);
            fixedValues.Add(previous);
        }

        return engine.TensorConcatenate(fixedValues.ToArray(), 0).ToVector();
    }

    /// <summary>
    /// Summed negative log-likelihood gradients of the cumulative logit model over all samples.
    /// </summary>
    /// <param name="features">The [N, P] features.</param>
    /// <param name="classIndices">The class index of every sample.</param>
    /// <param name="coefficients">The P coefficients.</param>
    /// <param name="thresholds">The K - 1 thresholds.</param>
    /// <returns>The coefficient gradient, the threshold gradient and the summed loss.</returns>
    private (Vector<T> GradCoef, Vector<T> GradThresh, T Loss) ComputeNegativeLogLikelihoodGradients(
        Tensor<T> features, Tensor<int> classIndices, Vector<T> coefficients, Vector<T> thresholds)
    {
        var engine = Engine;
        int n = features.Shape[0];
        int p = features.Shape[1];
        int k = thresholds.Length + 1;
        if (n == 0)
        {
            return (new Vector<T>(p), new Vector<T>(k - 1), NumOps.Zero);
        }

        // Linear predictors eta = X * coef and cumulative probabilities P(Y <= j) = sigmoid(alpha_j - eta)
        var eta = engine.TensorMatMul(features, coefficients.AsTensor().Reshape(p, 1));
        var cumulative = engine.TensorSigmoid(engine.TensorSubtract(thresholds.AsTensor().Reshape(1, k - 1), eta));

        // Padded cumulative probabilities [0, P(Y<=0), ..., P(Y<=K-2), 1] and their derivatives gamma = c(1-c)
        var zeros = new Tensor<T>(new[] { n, 1 });
        var ones = new Tensor<T>(new[] { n, 1 });
        engine.TensorFill(ones, NumOps.One);
        var padded = engine.TensorConcatenate(new[] { zeros, cumulative, ones }, 1).Reshape(n * (k + 1));
        var gammas = engine.TensorMultiply(padded, engine.ScalarMinusTensor(NumOps.One, padded));

        // Row-wise picks at the sample's class: lo = P(Y <= y-1), hi = P(Y <= y)
        var rowStarts = engine.TensorMultiplyScalar(engine.TensorArange<int>(0, n), k + 1);
        var lo = engine.TensorAdd(rowStarts, classIndices.Reshape(n));
        var hi = engine.TensorAddScalar(lo, 1);
        var cumLo = engine.TensorGather(padded, lo, 0);
        var cumHi = engine.TensorGather(padded, hi, 0);
        var gammaLo = engine.TensorGather(gammas, lo, 0);
        var gammaHi = engine.TensorGather(gammas, hi, 0);

        // Class probabilities P(Y = y), kept away from zero
        var probs = engine.TensorClampMin(engine.TensorSubtract(cumHi, cumLo), Tolerance(1e-15));
        T loss = engine.TensorSum(engine.TensorNegate(engine.TensorLog(probs)));

        // Coefficient factor per sample: first class 1 - P(Y<=0), last class -P(Y<=K-2),
        // middle classes (gamma_y - gamma_{y-1}) / P(Y=y). With P(Y=y) = sigmoid(alpha_y - eta) - sigmoid(alpha_{y-1} - eta),
        // dP/deta = gamma_{y-1} - gamma_y, so d(-log P)/deta = (gamma_y - gamma_{y-1}) / P, which also reduces to the
        // first- and last-class factors when gamma_{-1} = gamma_{K-1} = 0.
        var firstClass = engine.TensorGather(OneHotVector(0, k), classIndices.Reshape(n), 0);
        var lastClass = engine.TensorGather(OneHotVector(k - 1, k), classIndices.Reshape(n), 0);
        var middleClass = engine.ScalarMinusTensor(NumOps.One, engine.TensorAdd(firstClass, lastClass));
        var factor = engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorMultiply(firstClass, engine.ScalarMinusTensor(NumOps.One, cumHi)),
                engine.TensorMultiply(lastClass, engine.TensorNegate(cumLo))),
            engine.TensorMultiply(middleClass, engine.TensorDivide(engine.TensorSubtract(gammaHi, gammaLo), probs)));
        var gradCoef = engine.TensorMatMul(engine.TensorTranspose(features), factor.Reshape(n, 1)).Reshape(p);

        // Threshold gradients: -gamma_y / P at threshold y, +gamma_{y-1} / P at threshold y-1
        var padIndex = engine.TensorSubtract(lo, rowStarts);
        var thresholdGrad = new Tensor<T>(new[] { k + 1 });
        thresholdGrad = engine.TensorScatterAdd(thresholdGrad, engine.TensorAddScalar(padIndex, 1),
            engine.TensorNegate(engine.TensorDivide(gammaHi, probs)), 0);
        thresholdGrad = engine.TensorScatterAdd(thresholdGrad, padIndex, engine.TensorDivide(gammaLo, probs), 0);

        return (gradCoef.ToVector(), thresholdGrad.Slice(0, 1, k).ToVector(), loss);
    }

    /// <summary>
    /// A length-<paramref name="length"/> vector that is 1 at <paramref name="index"/> and 0 elsewhere.
    /// </summary>
    private Tensor<T> OneHotVector(int index, int length)
    {
        return Engine.TensorOneHot<T>(new Tensor<int>(new[] { index }, new[] { 1 }), length).Reshape(length);
    }

    /// <summary>
    /// Predicts ordinal class labels.
    /// </summary>
    /// <param name="input">Feature matrix.</param>
    /// <returns>Predicted class labels.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method predicts the most likely class for each sample
    /// by finding the class with the highest probability from the probability distribution.</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        var probs = PredictProbabilities(input);
        return input.Rows == 0 ? new Vector<T>(0) : ClassIndicesToLabels(ArgMaxRows(probs));
    }

    /// <summary>
    /// Predicts cumulative probabilities P(Y ≤ k).
    /// </summary>
    /// <param name="features">Feature matrix.</param>
    /// <returns>Cumulative probability matrix.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> For each sample and each threshold, this computes the
    /// probability of being in that class or lower. Uses the logistic function to convert
    /// the linear predictor (threshold - β·X) into a probability.</para>
    /// </remarks>
    public override Matrix<T> PredictCumulativeProbabilities(Matrix<T> features)
    {
        if (_coefficients is null || _thresholds is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int n = features.Rows;
        int K = NumClasses;
        if (n == 0 || K <= 1)
        {
            return new Matrix<T>(n, Math.Max(0, K - 1));
        }

        // P(Y <= k) = sigmoid(threshold_k - x * coef)
        var engine = Engine;
        var x = Tensor<T>.FromMatrix(features);
        if (features.Columns != NumFeatures)
        {
            x = x.Slice(1, 0, NumFeatures);
        }

        var eta = engine.TensorMatMul(x, _coefficients.AsTensor().Reshape(NumFeatures, 1));
        var thresholds = _thresholds.AsTensor().Reshape(1, K - 1);
        return engine.TensorSigmoid(engine.TensorSubtract(thresholds, eta)).ToMatrix();
    }

    /// <summary>
    /// Gets the model parameters (coefficients and thresholds).
    /// </summary>
    /// <returns>Vector containing all model parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This packs all learned parameters into a single vector
    /// for serialization or optimization purposes. The coefficients come first, followed
    /// by the thresholds.</para>
    /// </remarks>
    private Vector<T> PackParameters()
    {
        if (_coefficients is null || _thresholds is null)
        {
            return new Vector<T>(0);
        }

        return Vector<T>.Concatenate(_coefficients, _thresholds);
    }

    /// <summary>
    /// Sets the model parameters.
    /// </summary>
    /// <param name="parameters">Vector containing all model parameters.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This unpacks parameters from a single vector and sets
    /// the internal coefficients and thresholds. Used when loading a saved model.</para>
    /// </remarks>
    private void UnpackParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0)
        {
            return;
        }

        // If we have NumFeatures set, use it to determine split
        if (NumFeatures > 0 && NumClasses > 0)
        {
            int numCoef = NumFeatures;
            int numThresh = NumClasses - 1;

            if (parameters.Length == numCoef + numThresh)
            {
                _coefficients = parameters.GetSubVector(0, numCoef);
                _thresholds = parameters.GetSubVector(numCoef, numThresh);
                return;
            }
        }

        // Fallback: assume roughly equal split between coefficients and thresholds
        int numThresholds = (parameters.Length + 1) / 2;
        int numCoefs = parameters.Length - numThresholds;

        _coefficients = parameters.GetSubVector(0, numCoefs);
        _thresholds = parameters.GetSubVector(numCoefs, numThresholds);

        NumFeatures = numCoefs;
    }

    /// <summary>
    /// Creates a new instance with the specified parameters.
    /// </summary>
    /// <param name="parameters">Parameters for the new instance.</param>
    /// <returns>New model instance with the specified parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a fresh copy of the model with specific parameter
    /// values. Useful for optimization algorithms that explore different parameter settings.</para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var model = new OrdinalLogisticRegression<T>(_learningRate, _maxIterations, _tolerance, _regularizationStrength);
        model.NumFeatures = NumFeatures;
        model.NumClasses = NumClasses;
        if (ClassLabels is not null)
        {
            model.ClassLabels = ClassLabels.Clone();
        }
        model.SetParameters(parameters);
        return model;
    }

    /// <summary>
    /// Sanitizes random parameters to ensure ordinal constraints are satisfied.
    /// Thresholds (parameters after coefficients) must be monotonically increasing.
    /// </summary>
    public override Vector<T> SanitizeParameters(Vector<T> parameters)
    {
        if (parameters.Length <= NumFeatures) return parameters;

        // Copy coefficients as-is
        var coefficients = parameters.GetSubVector(0, NumFeatures);

        // Sort thresholds to ensure monotonically increasing order, then ensure a minimum gap between them
        int numThresholds = parameters.Length - NumFeatures;
        var sorted = Engine.TensorSort(parameters.GetSubVector(NumFeatures, numThresholds).AsTensor()).Values.ToVector();
        var thresholds = EnforceIncreasing(sorted, NumOps.FromDouble(0.1));

        return Vector<T>.Concatenate(coefficients, thresholds);
    }

    /// <summary>
    /// Computes gradients for the model parameters.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <param name="target">Target labels.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <returns>Gradient vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Gradients indicate how changing each parameter would
    /// affect the prediction error. The optimizer uses these to improve the model.
    /// This computes the derivative of the negative log-likelihood with respect to
    /// each parameter.</para>
    /// </remarks>
    public Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (_coefficients is null || _thresholds is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int K = NumClasses;
        int P = NumFeatures;
        var features = Tensor<T>.FromMatrix(input);
        if (input.Columns != P)
        {
            features = features.Slice(1, 0, P);
        }

        // NLL gradients (same sign convention as Train())
        var (gradCoef, gradThresh, _) = ComputeNegativeLogLikelihoodGradients(
            features, GetOrdinalClassIndices(target), FitToLength(_coefficients, P), FitToLength(_thresholds, K - 1));

        // Normalize by batch size
        T n = NumOps.FromDouble(input.Rows);
        return Vector<T>.Concatenate(Engine.Divide(gradCoef, n), Engine.Divide(gradThresh, n));
    }

    /// <summary>
    /// Applies gradients to update model parameters.
    /// </summary>
    /// <param name="gradients">Gradient vector.</param>
    /// <param name="learningRate">Learning rate for the update.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This updates the model parameters by moving them in the
    /// opposite direction of the gradients (to reduce error). The learning rate controls
    /// how big the step is.</para>
    /// </remarks>
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (_coefficients is null || _thresholds is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        var engine = Engine;
        int numCoefficients = _coefficients.Length;

        // Update coefficients and thresholds: w = w - lr * g
        _coefficients = engine.Subtract(_coefficients,
            engine.Multiply(gradients.GetSubVector(0, numCoefficients), learningRate));
        _thresholds = engine.Subtract(_thresholds,
            engine.Multiply(gradients.GetSubVector(numCoefficients, _thresholds.Length), learningRate));

        // Ensure thresholds are monotonically increasing
        _thresholds = EnforceIncreasing(_thresholds, NumOps.FromDouble(0.001));
    }

    /// <summary>
    /// Gets feature importance based on coefficient magnitude.
    /// </summary>
    /// <returns>Dictionary mapping feature names to importance scores.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Feature importance tells you which features have the
    /// biggest impact on predictions. Features with larger absolute coefficient values
    /// are more important. Values are normalized to sum to 1.</para>
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        if (_coefficients is null)
        {
            return base.GetFeatureImportance();
        }

        return NormalizedCoefficientImportance(_coefficients);
    }
}
