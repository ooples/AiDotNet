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
    /// The feature means the fit was centred on: the model is P(Y ≤ k) = sigmoid(θₖ - β·(x - mean)).
    /// </summary>
    /// <remarks>
    /// Keeping the centre in the model, instead of folding it into the cut points as θₖ + β·mean, is what keeps
    /// distinct cut points distinct when the features sit far from zero: at a mean of 2^53 adjacent doubles are 1
    /// apart, so the folded cut points of a fit whose centred cut points differ by less than that would round to
    /// one value and give a middle class zero probability. Every fitted model with features has it; a payload without
    /// it is rejected on load (it is <see cref="RequiredStateAttribute"/>), never read in raw coordinates.
    /// </remarks>
    [Buffer(Availability = ParameterAvailability.Fit)]
    [RequiredState]
    private Vector<T>? _featureMeans;

    /// <summary>
    /// The Newton settings.
    /// </summary>
    private readonly OrdinalLogisticRegressionOptions<T> _options;

    /// <summary>
    /// Initializes a new instance of OrdinalLogisticRegression.
    /// </summary>
    /// <param name="options">The Newton settings (maximum iterations, tolerance and L2 regularization); null for
    /// the defaults, the plain maximum-likelihood fit.</param>
    /// <remarks>
    /// The model is fitted by Newton's method on the exact likelihood (see <see cref="Train"/>), which is
    /// deterministic and needs no optimizer, learning rate or seed.
    /// </remarks>
    public OrdinalLogisticRegression(OrdinalLogisticRegressionOptions<T>? options = null)
        : base(options)
    {
        _options = options ?? new OrdinalLogisticRegressionOptions<T>();
        ValidateOptions(_options);
    }

    /// <inheritdoc />
    public override ModelOptions GetOptions() => _options;

    private static void ValidateOptions(OrdinalLogisticRegressionOptions<T> options)
    {
        if (options.MaxIterations < 1)
            throw new ArgumentOutOfRangeException(nameof(options), $"{nameof(options.MaxIterations)} must be >= 1.");
        if (double.IsNaN(options.Tolerance) || double.IsInfinity(options.Tolerance) || options.Tolerance <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"{nameof(options.Tolerance)} must be a positive finite number.");
        if (double.IsNaN(options.Regularization) || double.IsInfinity(options.Regularization) || options.Regularization < 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"{nameof(options.Regularization)} must be a non-negative finite number.");
    }

    /// <summary>
    /// Trains the ordinal logistic regression model.
    /// </summary>
    /// <param name="x">Feature matrix [n_samples, n_features].</param>
    /// <param name="y">Ordinal class labels.</param>
    /// <exception cref="ArgumentException">The shapes disagree, or a feature or label is not finite.</exception>
    /// <exception cref="InvalidOperationException">The likelihood could not be optimized in floating point; the
    /// model keeps its previous state.</exception>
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
    /// maximum-likelihood estimate wherever the features sit: the features are centred and the centre is kept in the
    /// model, so shifting a feature by a constant only moves the centre. A step that would put the thresholds out of
    /// order makes a class probability non-positive and is halved, so the thresholds stay strictly increasing. When
    /// the Hessian and its factor would not fit the dense workspace budget (very many features), the same objective
    /// is minimized by L-BFGS instead.</para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples must match number of labels.");
        }

        ValidateOptions(_options);
        int P = x.Columns;
        int n = x.Rows;
        double[] features = P == 0 || n == 0 ? Array.Empty<double>() : Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        if (Array.Exists(features, v => double.IsNaN(v) || double.IsInfinity(v)))
        {
            throw new ArgumentException("Features must be finite.", nameof(x));
        }

        double[] labels = n == 0 ? Array.Empty<double>() : y.AsTensor().Contiguous().Cast<double>().ToArray();
        if (Array.Exists(labels, v => double.IsNaN(v) || double.IsInfinity(v)))
        {
            throw new ArgumentException("Labels must be finite.", nameof(y));
        }

        // Nothing is committed until the fit has succeeded: a failure leaves the previous model intact
        var previousLabels = ClassLabels;
        int previousClasses = NumClasses;
        int previousFeatures = NumFeatures;
        try
        {
            NumFeatures = P;
            ExtractOrderedClasses(y);
            int K = NumClasses;
            if (K <= 1 || n == 0)
            {
                _coefficients = new Vector<T>(P);
                _thresholds = new Vector<T>(Math.Max(0, K - 1));
                _featureMeans = P == 0 ? null : new Vector<T>(P);
                return;
            }

            int[] classes = GetOrdinalClassIndices(y).ToArray();
            var fit = new CumulativeLogitFit(features, classes, n, P, K, _options.Regularization)
                .Fit(_options.MaxIterations, _options.Tolerance);

            _coefficients = P == 0 ? new Vector<T>(0) : new Vector<double>(fit.Coefficients).AsTensor().Cast<T>().ToVector();
            _thresholds = new Vector<double>(fit.Thresholds).AsTensor().Cast<T>().ToVector();
            _featureMeans = P == 0 ? null : new Vector<double>(fit.Means).AsTensor().Cast<T>().ToVector();
        }
        catch
        {
            ClassLabels = previousLabels;
            NumClasses = previousClasses;
            NumFeatures = previousFeatures;
            throw;
        }
    }

    /// <summary>
    /// The penalized cumulative-logit (proportional odds) likelihood on plain doubles, minimized by damped Newton or,
    /// past the dense workspace budget, by L-BFGS.
    /// </summary>
    /// <remarks>
    /// Each feature is centred on its mean and divided by its largest centred magnitude, so every working column
    /// lies in [-1, 1] and the Hessian stays finite and well conditioned wherever the features sit. The working
    /// coefficient γ = β·scale carries the penalty 0.5·λ·(γ/scale)², which is exactly the caller's 0.5·λ·β², so the
    /// optimum is unchanged; β = γ/scale is returned, with the cut points left centred (the model keeps the means).
    /// A constant column centres to exact zeros: nothing depends on its coefficient, which stays 0.
    /// </remarks>
    private sealed class CumulativeLogitFit
    {
        // The most times one iteration halves its step looking for a decrease of the objective.
        private const int MaxStepHalvings = 60;

        // Damping 0, then scale * 1e-12 up to scale * 1e6 by factors of 100: eleven Cholesky attempts.
        private const int MaxDampingAttempts = 11;

        // The dense Newton solve holds the Hessian and its Cholesky factor, 2 m² doubles (256 MiB at this budget,
        // m ≈ 4096 parameters); a wider problem is solved by L-BFGS in O(m) memory.
        private const long MaxDenseWorkspaceElements = 1L << 25;

        // Correction pairs kept by L-BFGS.
        private const int LbfgsHistory = 10;

        private readonly double[] _x;
        private readonly int[] _y;
        private readonly int _n;
        private readonly int _p;
        private readonly int _k;
        private readonly int _m;
        private readonly double _lambda;
        private readonly double[] _mean;
        private readonly double[] _scale;
        private readonly bool[] _flat;

        public CumulativeLogitFit(double[] features, int[] classes, int n, int p, int k, double lambda)
        {
            _n = n;
            _p = p;
            _k = k;
            _m = p + k - 1;
            _y = classes;
            _lambda = lambda;
            _mean = new double[p];
            _scale = new double[p];
            _flat = new bool[p];

            // Mean in two passes (x / n cannot overflow; the second pass removes the first one's rounding)
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < p; c++) _mean[c] += features[i * p + c] / n;
            }

            var correction = new double[p];
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < p; c++) correction[c] += (features[i * p + c] - _mean[c]) / n;
            }

            for (int c = 0; c < p; c++) _mean[c] += correction[c];

            _x = new double[features.Length];
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < p; c++)
                {
                    double centred = features[i * p + c] - _mean[c];
                    if (double.IsInfinity(centred) || double.IsNaN(centred) || double.IsInfinity(_mean[c]))
                    {
                        throw new ArgumentException(
                            $"Feature {c} spans more than the double range, so it cannot be centred.", "x");
                    }

                    _x[i * p + c] = centred;
                    _scale[c] = Math.Max(_scale[c], Math.Abs(centred));
                }
            }

            for (int c = 0; c < p; c++)
            {
                _flat[c] = _scale[c] == 0;
                if (_flat[c]) _scale[c] = 1;
            }

            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < p; c++) _x[i * p + c] /= _scale[c];
            }
        }

        public (double[] Coefficients, double[] Thresholds, double[] Means) Fit(int maxIterations, double tolerance)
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

            // Sized in long: m² overflows int from m = 46,341
            long denseElements = 2L * _m * _m;
            if (denseElements <= MaxDenseWorkspaceElements)
            {
                FitNewton(theta, maxIterations, tolerance);
            }
            else
            {
                FitLbfgs(theta, maxIterations, tolerance);
            }

            var coefficients = new double[_p];
            for (int c = 0; c < _p; c++) coefficients[c] = theta[c] / _scale[c];
            var thresholds = new double[_k - 1];
            Array.Copy(theta, _p, thresholds, 0, _k - 1);
            if (!AllFinite(coefficients) || !AllFinite(thresholds))
            {
                throw Failure("the fitted parameters are not finite");
            }

            return (coefficients, thresholds, (double[])_mean.Clone());
        }

        private void FitNewton(double[] theta, int maxIterations, double tolerance)
        {
            var gradient = new double[_m];
            var hessian = new double[_m * _m];
            var factor = new double[_m * _m];
            double objective = Evaluate(theta, gradient, hessian);
            RequireFinite(objective, gradient, hessian);
            var direction = new double[_m];
            var candidate = new double[_m];
            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                if (!SolveDamped(hessian, gradient, direction, factor, out bool damped))
                {
                    if (IsStationary(gradient))
                    {
                        return;
                    }

                    throw Failure("the Newton system could not be solved at any damping");
                }

                // Newton decrement: -g.d is twice the predicted decrease of the (convex) objective
                double slope = 0;
                for (int j = 0; j < _m; j++) slope += gradient[j] * direction[j];
                if (double.IsNaN(slope) || double.IsInfinity(slope))
                {
                    throw Failure("the Newton step is not finite");
                }

                if (!(slope < 0))
                {
                    // A zero score, or a step below rounding: the optimum
                    return;
                }

                // A damped step is shorter than Newton's, so its decrement says nothing about the distance to the
                // optimum; the diagonally scaled score does, and it is zero only at a stationary point. An undamped
                // Newton step is the distance to the optimum to first order, so the fit stops only when that step is
                // below the tolerance in every (scaled) coordinate as well as the decrement; the step is then taken,
                // which leaves the error quadratically smaller. The decrement alone stopped the default fit 2.6e-6
                // short of the MLE.
                double largestStep = 0;
                for (int j = 0; j < _m; j++) largestStep = Math.Max(largestStep, Math.Abs(direction[j]));
                bool converged = damped
                    ? ScaledScore(gradient, hessian) / 2 / _n < tolerance
                    : -slope / 2 / _n < tolerance && largestStep < tolerance;
                double accepted = LineSearch(theta, direction, slope, objective, candidate);
                if (double.IsNaN(accepted))
                {
                    // No step along the Newton direction lowers the objective: the optimum to rounding
                    return;
                }

                Array.Copy(candidate, theta, _m);
                objective = Evaluate(theta, gradient, hessian);
                RequireFinite(objective, gradient, hessian);
                if (converged)
                {
                    return;
                }
            }
        }

        private void FitLbfgs(double[] theta, int maxIterations, double tolerance)
        {
            var gradient = new double[_m];
            double objective = Evaluate(theta, gradient, null);
            RequireFinite(objective, gradient, null);
            var s = new double[LbfgsHistory][];
            var yv = new double[LbfgsHistory][];
            var rho = new double[LbfgsHistory];
            var alpha = new double[LbfgsHistory];
            int stored = 0, newest = -1;
            var direction = new double[_m];
            var candidate = new double[_m];
            var previousGradient = new double[_m];
            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                // Mean score in the scaled coordinates, where every feature column lies in [-1, 1]
                double largest = 0;
                for (int j = 0; j < _m; j++) largest = Math.Max(largest, Math.Abs(gradient[j]));
                if (largest / _n < tolerance)
                {
                    return;
                }

                // Two-loop recursion: direction = -H g with H the L-BFGS inverse Hessian
                for (int j = 0; j < _m; j++) direction[j] = -gradient[j];
                for (int h = 0; h < stored; h++)
                {
                    int slot = ((newest - h) % LbfgsHistory + LbfgsHistory) % LbfgsHistory;
                    alpha[slot] = rho[slot] * Dot(s[slot], direction);
                    for (int j = 0; j < _m; j++) direction[j] -= alpha[slot] * yv[slot][j];
                }

                double gamma = stored > 0 ? Dot(s[newest], yv[newest]) / Dot(yv[newest], yv[newest]) : 1.0 / Math.Max(1.0, largest);
                for (int j = 0; j < _m; j++) direction[j] *= gamma;
                for (int h = stored - 1; h >= 0; h--)
                {
                    int slot = ((newest - h) % LbfgsHistory + LbfgsHistory) % LbfgsHistory;
                    double beta = rho[slot] * Dot(yv[slot], direction);
                    for (int j = 0; j < _m; j++) direction[j] += (alpha[slot] - beta) * s[slot][j];
                }

                double slope = Dot(gradient, direction);
                double accepted = slope < 0 ? LineSearch(theta, direction, slope, objective, candidate) : double.NaN;
                if (double.IsNaN(accepted) && stored > 0)
                {
                    // The curvature pairs misled the step: restart from the scaled steepest descent
                    stored = 0;
                    newest = -1;
                    for (int j = 0; j < _m; j++) direction[j] = -gradient[j] / Math.Max(1.0, largest);
                    slope = Dot(gradient, direction);
                    accepted = slope < 0 ? LineSearch(theta, direction, slope, objective, candidate) : double.NaN;
                }

                if (double.IsNaN(accepted))
                {
                    // No step lowers the objective: the optimum to rounding
                    return;
                }

                int next = (newest + 1) % LbfgsHistory;
                s[next] ??= new double[_m];
                yv[next] ??= new double[_m];
                Array.Copy(gradient, previousGradient, _m);
                for (int j = 0; j < _m; j++) s[next][j] = candidate[j] - theta[j];
                Array.Copy(candidate, theta, _m);
                objective = Evaluate(theta, gradient, null);
                RequireFinite(objective, gradient, null);
                for (int j = 0; j < _m; j++) yv[next][j] = gradient[j] - previousGradient[j];
                double curvature = Dot(s[next], yv[next]);
                if (curvature > 1e-12 * Math.Sqrt(Dot(s[next], s[next]) * Dot(yv[next], yv[next])))
                {
                    rho[next] = 1.0 / curvature;
                    newest = next;
                    stored = Math.Min(stored + 1, LbfgsHistory);
                }
            }
        }

        /// <summary>
        /// Armijo step halving along <paramref name="direction"/>; the accepted objective (with the point in
        /// <paramref name="candidate"/>), or NaN when no step lowers it.
        /// </summary>
        private double LineSearch(double[] theta, double[] direction, double slope, double objective, double[] candidate)
        {
            double step = 1.0;
            for (int attempt = 0; attempt < MaxStepHalvings; attempt++, step /= 2)
            {
                for (int j = 0; j < _m; j++) candidate[j] = theta[j] + step * direction[j];
                double value = Evaluate(candidate, null, null);

                // Armijo decrease, or (at a full step next to the optimum) no rise beyond rounding
                if (value <= objective + 1e-4 * step * slope
                    || (step == 1.0 && value - objective <= 1e-13 * Math.Max(1.0, Math.Abs(objective))))
                {
                    return value;
                }
            }

            return double.NaN;
        }

        /// <summary>
        /// Σ g_j² / H_jj: the Newton decrement of the diagonal model, zero only where the score is zero.
        /// </summary>
        private double ScaledScore(double[] gradient, double[] hessian)
        {
            double total = 0;
            for (int j = 0; j < _m; j++)
            {
                if (gradient[j] == 0) continue;
                double curvature = hessian[j * _m + j];
                if (!(curvature > 0)) return double.PositiveInfinity;
                total += gradient[j] * gradient[j] / curvature;
            }

            return total;
        }

        private static bool IsStationary(double[] gradient) => Array.TrueForAll(gradient, g => g == 0);

        private static bool AllFinite(double[] values) => Array.TrueForAll(values, v => !double.IsNaN(v) && !double.IsInfinity(v));

        private static double Dot(double[] a, double[] b)
        {
            double sum = 0;
            for (int j = 0; j < a.Length; j++) sum += a[j] * b[j];
            return sum;
        }

        private static void RequireFinite(double objective, double[] gradient, double[]? hessian)
        {
            if (double.IsNaN(objective) || double.IsInfinity(objective))
            {
                throw Failure("the likelihood is not finite at the iterate");
            }

            if (!AllFinite(gradient) || (hessian is not null && !AllFinite(hessian)))
            {
                throw Failure("the score or the Hessian is not finite");
            }
        }

        private static InvalidOperationException Failure(string reason) => new(
            $"OrdinalLogisticRegression could not fit the data: {reason}. No fitted state was changed.");

        /// <summary>
        /// The penalized negative log-likelihood at <paramref name="theta"/> (working coefficients, then thresholds),
        /// with its gradient and Hessian when the buffers are given. Infinite when a class probability is not
        /// positive, which includes thresholds out of order.
        /// </summary>
        private double Evaluate(double[] theta, double[]? gradient, double[]? hessian)
        {
            int m = _m;
            if (gradient is not null) Array.Clear(gradient, 0, m);
            if (hessian is not null) Array.Clear(hessian, 0, m * m);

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
                int u = _p + cls;
                int l = _p + cls - 1;
                for (int c = 0; c < _p; c++) gradient[c] -= de * _x[row + c];
                if (hasUpper) gradient[u] -= au;
                if (hasLower) gradient[l] += al;
                if (hessian is null)
                {
                    continue;
                }

                double huu = gu / probability - au * au;
                double hll = -gl / probability - al * al;
                double hul = au * al;
                double hee = (gu - gl) / probability - (au - al) * (au - al);
                double heu = -gu / probability + au * (au - al);
                double hel = gl / probability - al * (au - al);
                for (int c = 0; c < _p; c++)
                {
                    double xc = _x[row + c];
                    for (int d = 0; d <= c; d++) hessian[c * m + d] -= hee * xc * _x[row + d];
                    if (hasUpper) hessian[u * m + c] -= heu * xc;
                    if (hasLower) hessian[l * m + c] -= hel * xc;
                }

                if (hasUpper) hessian[u * m + u] -= huu;
                if (hasLower) hessian[l * m + l] -= hll;
                if (hasUpper && hasLower) hessian[u * m + l] -= hul;
            }

            // 0.5 λ β² with β = γ / scale
            for (int c = 0; c < _p; c++)
            {
                double weight = _lambda / (_scale[c] * _scale[c]);
                objective += 0.5 * weight * theta[c] * theta[c];
                if (gradient is not null) gradient[c] += weight * theta[c];
                if (hessian is not null) hessian[c * m + c] += weight;
            }

            if (hessian is not null)
            {
                // A constant column contributes nothing: unit curvature keeps its coefficient at 0 in the solve
                for (int c = 0; c < _p; c++)
                {
                    if (_flat[c] && hessian[c * m + c] == 0) hessian[c * m + c] = 1;
                }

                // Only the lower triangle was accumulated (thresholds come after coefficients, and u > l)
                for (int r = 0; r < m; r++)
                {
                    for (int c = r + 1; c < m; c++) hessian[r * m + c] = hessian[c * m + r];
                }
            }

            return objective;
        }

        /// <summary>
        /// Solves H d = -g by Cholesky, adding a growing multiple of the identity (at most
        /// <see cref="MaxDampingAttempts"/> tries) when H is not numerically positive definite (classes the features
        /// separate, or collinear features). False when no tried damping gives a factor.
        /// </summary>
        private bool SolveDamped(double[] hessian, double[] gradient, double[] direction, double[] factor, out bool damped)
        {
            int m = _m;
            damped = false;
            double scale = 0;
            for (int j = 0; j < m; j++) scale = Math.Max(scale, Math.Abs(hessian[j * m + j]));
            if (!(scale > 0) || double.IsInfinity(scale))
            {
                return false;
            }

            double damping = 0;
            for (int attempt = 0; attempt < MaxDampingAttempts && !double.IsInfinity(damping);
                attempt++, damping = damping == 0 ? scale * 1e-12 : damping * 100)
            {
                if (!TryCholesky(hessian, damping, factor))
                {
                    continue;
                }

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

                damped = damping > 0;
                return true;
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

        // P(Y <= k) = sigmoid(threshold_k - (x - mean) * coef), centred before the product so no precision is lost
        var engine = Engine;
        var x = CentredFeatures(features);
        var eta = engine.TensorMatMul(x, _coefficients.AsTensor().Reshape(NumFeatures, 1));
        var thresholds = _thresholds.AsTensor().Reshape(1, K - 1);
        return engine.TensorSigmoid(engine.TensorSubtract(thresholds, eta)).ToMatrix();
    }

    /// <summary>
    /// The first <see cref="ClassifierBase{T}.NumFeatures"/> columns of <paramref name="features"/>, minus the
    /// feature means the fit was centred on.
    /// </summary>
    private Tensor<T> CentredFeatures(Matrix<T> features)
    {
        var x = Tensor<T>.FromMatrix(features);
        if (features.Columns != NumFeatures)
        {
            x = x.Slice(1, 0, NumFeatures);
        }

        if (NumFeatures == 0)
        {
            return x;
        }

        RequireFeatureMeans();

        return Engine.TensorSubtract(x, _featureMeans!.AsTensor().Reshape(1, NumFeatures));
    }

    /// <summary>
    /// Every fitted model with features carries the feature means its centred coefficients and cut points are
    /// relative to. A model restored from a payload without them (one not written by this version) has no valid
    /// interpretation, so it is refused here rather than read in raw coordinates.
    /// </summary>
    private void RequireFeatureMeans()
    {
        if (_featureMeans is null || _featureMeans.Length != NumFeatures)
        {
            throw new InvalidOperationException(
                $"{nameof(OrdinalLogisticRegression<T>)} has {NumFeatures} feature(s) but no matching feature means, " +
                "so its centred coefficients and cut points cannot be used. The model was not fitted or saved by " +
                "this version; refit it and save it again.");
        }
    }

    /// <summary>
    /// Gets the model parameters (coefficients and thresholds).
    /// </summary>
    /// <returns>Vector containing all model parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This packs all learned parameters into a single vector
    /// for serialization or optimization purposes. The coefficients come first, followed
    /// by the thresholds.</para>
    /// <para>The thresholds are the cut points at the training feature means (the model's centre), so a model and
    /// its parameters keep distinct cut points however far the features sit from zero.</para>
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
        var model = new OrdinalLogisticRegression<T>(_options);
        model._featureMeans = _featureMeans is null ? null : Vector<T>.Wrap(_featureMeans.ToArray());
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

        // The parameters are relative to the model's centre, so the gradient is too
        var features = CentredFeatures(input);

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
