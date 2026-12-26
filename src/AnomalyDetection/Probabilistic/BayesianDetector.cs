using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Probabilistic;

/// <summary>
/// Detects anomalies using Bayesian probability estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This detector uses Bayesian probability to model normal data distribution.
/// It assumes data follows a multivariate Gaussian distribution with a Normal-Inverse-Wishart prior
/// on its mean and covariance. Points with low posterior predictive density (a multivariate Student-t)
/// are considered anomalies.
/// </para>
/// <para>
/// It combines what you expect with what the data shows. The prior is a normal-inverse-Wishart distribution: a mean and a
/// covariance, each with a weight. The training rows update both, and a row's score is minus the log of the density that
/// the updated model gives it. With few rows, or fewer rows than columns, the prior keeps the estimate usable; with many
/// rows its influence fades.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you know roughly what normal data looks like
/// - When there are few training rows
/// - When the cut-off should be a probability instead of a share of the rows
/// </para>
/// <para>
/// Reference: Murphy, K.P. (2007). "Conjugate Bayesian analysis of the Gaussian distribution", section 9.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Conjugate Bayesian analysis of the Gaussian distribution", "https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf", Year = 2007, Authors = "Kevin P. Murphy")]
public partial class BayesianDetector<T> : AnomalyDetectorBase<T>
{
    private protected override bool HasOwnThreshold => true;

    // The score at the squared distance that a new row exceeds with probability alpha.
    private protected override double OwnThreshold => ScoreAt(_criticalDistance);

    /// <inheritdoc/>
    /// <remarks>Version 1: the prior covariance enters the scores (was a zero prior scale).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    /// <remarks>Files saved after release 0.237.1 have the present score with another prior and a share of the rows as threshold.</remarks>
    private protected override bool CanLoad(int savedVersion) => !LoadedFromRelease;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (_posteriorMean is not { } mean || _posteriorPrecision is not { } precision || !(_degreesOfFreedom > 0.0)
            || precision.Rows != mean.Length || precision.Columns != mean.Length)
        {
            _isFitted = false;
            throw new System.IO.InvalidDataException("BayesianDetector: the file has no complete posterior distribution.");
        }

        (_location, _precision, _logNormalizer) = (mean, precision, NumOps.ToDouble(_logNormalization));
        (_posteriorMean, _posteriorPrecision) = (null, null);
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions scored with a normal distribution whose covariance was far too small, or ignored the prior covariance.";

    private readonly double _priorStrength;
    private readonly double? _priorDegreesOfFreedom;
    [Buffer(Availability = ParameterAvailability.Conditional)]
    private Vector<T>? _priorMean;
    [Buffer(Availability = ParameterAvailability.Conditional)]
    private Matrix<T>? _priorCovariance;
    private readonly double _alpha;
    [Buffer]
    private Vector<T>? _location;
    // The inverse of the predictive shape matrix
    [Buffer]
    private Matrix<T>? _precision;
    private double _degreesOfFreedom;
    private double _logNormalizer;

    // The mean, the inverse shape matrix and the log normalizer in a file of version 0, null and zero otherwise
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _posteriorMean;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Matrix<T>? _posteriorPrecision;
    private T _logNormalization = MathHelper.GetNumericOperations<T>().Zero;
    private double _criticalDistance;

    /// <summary>
    /// Gets how many rows the prior mean counts for.
    /// </summary>
    public double PriorStrength => _priorStrength;

    /// <summary>Gets how strongly the prior covariance counts, or null for columns + 2.</summary>
    public double? PriorDegreesOfFreedom => _priorDegreesOfFreedom;

    /// <summary>Gets the mean expected before seeing the data, or null for the training mean.</summary>
    public Vector<T>? PriorMean => _priorMean?.Clone();

    /// <summary>Gets the covariance expected before seeing the data, or null for the training variances without correlation.</summary>
    public Matrix<T>? PriorCovariance => _priorCovariance?.Clone();

    /// <summary>Gets the probability with which a normal new row is flagged.</summary>
    public double Alpha => _alpha;

    /// <summary>
    /// Creates a new Bayesian anomaly detector.
    /// </summary>
    /// <param name="priorStrength">How many rows the prior mean counts for. Default is 0.01, a weak prior.</param>
    /// <param name="priorDegreesOfFreedom">
    /// How strongly the prior covariance counts; it must exceed columns + 1, and larger values trust the prior more. Null
    /// (the default) is columns + 2, the smallest whole number for which the prior covariance is defined.
    /// </param>
    /// <param name="priorMean">The mean you expect before seeing the data. Null (the default) uses the training mean.</param>
    /// <param name="priorCovariance">
    /// The covariance you expect before seeing the data: symmetric and positive definite. Null (the default) uses the
    /// training variances without correlation, which draws the estimate towards independent columns.
    /// </param>
    /// <param name="alpha">
    /// The probability with which a normal new row is flagged. Default is 0.05. A training row has shaped the model that
    /// judges it, so training rows are flagged slightly less often.
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by <paramref name="alpha"/> instead.
    /// </param>
    /// <param name="randomSeed">Not used by the method, which has no randomness. Default is 42.</param>
    public BayesianDetector(double priorStrength = 0.01, double? priorDegreesOfFreedom = null, Vector<T>? priorMean = null,
        Matrix<T>? priorCovariance = null, double alpha = 0.05, double? contamination = null, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (!(priorStrength > 0.0 && !double.IsInfinity(priorStrength)))
        {
            throw new ArgumentOutOfRangeException(nameof(priorStrength),
                "PriorStrength must be positive. Recommended is 0.01.");
        }

        if (priorDegreesOfFreedom is double degrees && !(degrees > 2.0 && !double.IsInfinity(degrees)))
        {
            throw new ArgumentOutOfRangeException(nameof(priorDegreesOfFreedom),
                "PriorDegreesOfFreedom must exceed the number of columns plus 1, or be null.");
        }

        if (!(alpha > 0.0 && alpha < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(alpha), "Alpha must be between 0 and 1. Recommended is 0.05.");
        }

        if (priorCovariance is not null && priorCovariance.Rows != priorCovariance.Columns)
        {
            throw new ArgumentException("PriorCovariance must be a square matrix.", nameof(priorCovariance));
        }

        _priorStrength = priorStrength;
        _priorDegreesOfFreedom = priorDegreesOfFreedom;
        _priorMean = priorMean?.Clone();
        _priorCovariance = priorCovariance?.Clone();
        _alpha = alpha;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        if ((_priorMean?.Length ?? d) != d || (_priorCovariance?.Rows ?? d) != d)
        {
            throw new ArgumentException($"PriorMean and PriorCovariance must match the {d} columns of the data.", nameof(X));
        }

        double priorDegrees = _priorDegreesOfFreedom ?? d + 2.0;
        if (!(priorDegrees > d + 1.0))
        {
            throw new ArgumentException($"PriorDegreesOfFreedom must exceed {d + 1} for {d} columns.", nameof(X));
        }

        var engine = Engine;
        var data = AnomalyTensorOps.FromDoubles<double>(
            AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), n, d);
        var means = AnomalyTensorOps.ColumnMeanStd(data.ToMatrix()).Means;
        var scatter = AnomalyTensorOps.Covariance(AnomalyTensorOps.SubtractRow(data, means.AsTensor()), 1.0).ToArray();
        var mean = means.ToArray();
        var priorMean = _priorMean is null ? mean : AnomalyTensorOps.ToFiniteDoubles(_priorMean.AsTensor(), "priorMean");
        var prior = _priorCovariance is null ? TrainingVariances(scatter, n, d)
            : AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(_priorCovariance), "priorCovariance");
        if (_priorCovariance is not null) CheckCovariance(prior, d);

        // The normal-inverse-Wishart posterior (Murphy 2007, eqs. 250 to 255). The prior covariance is the expected one, so
        // its scale matrix is that times (degrees - d - 1).
        double strength = _priorStrength + n;
        double degrees = priorDegrees + n - d + 1.0;
        double shapeFactor = (strength + 1.0) / (strength * degrees);
        var location = new double[d];
        var shape = new double[d * d];
        for (int j = 0; j < d; j++)
        {
            location[j] = (_priorStrength * priorMean[j] + n * mean[j]) / strength;
            for (int k = 0; k < d; k++)
            {
                shape[j * d + k] = shapeFactor * (prior[j * d + k] * (priorDegrees - d - 1.0) + scatter[j * d + k]
                    + _priorStrength * n / strength * (mean[j] - priorMean[j]) * (mean[k] - priorMean[k]));
            }
        }

        // The posterior predictive (eq. 258) is a Student t with that shape. The matrix is inverted with unit diagonal, so
        // the units of the columns do not matter.
        var units = Enumerable.Range(0, d).Select(j => Math.Sqrt(shape[j * d + j])).ToArray();
        var scaled = new double[d * d];
        for (int j = 0; j < scaled.Length; j++) scaled[j] = shape[j] / (units[j / d] * units[j % d]);
        var correlation = AnomalyTensorOps.FromDoubles<double>(scaled, d, d);
        var precision = AnomalyTensorOps.InvertCovariance(correlation, nameof(BayesianDetector<T>)).ToArray();
        for (int j = 0; j < precision.Length; j++) precision[j] /= units[j / d] * units[j % d];
        double logDeterminant = 2.0 * AnomalyTensorOps.ToDoubles(
            LinalgDispatch<double>.Diagonal(LinalgDispatch<double>.CholeskyEx(correlation).Item1)).Sum(v => Math.Log(v))
            + 2.0 * units.Sum(u => Math.Log(u));

        _location = RowDistances.ToVector<T>(location);
        _precision = AnomalyTensorOps.FromDoubles<T>(precision, d, d).ToMatrix();
        _degreesOfFreedom = degrees;
        _logNormalizer = LogGamma((degrees + d) / 2.0) - LogGamma(degrees / 2.0)
            - 0.5 * d * Math.Log(degrees * Math.PI) - 0.5 * logDeterminant;
        _criticalDistance = CriticalDistance(d, degrees);

        SetThresholdFromContamination(Score(X));
        _isFitted = true;
    }

    private static double[] TrainingVariances(double[] scatter, int n, int d)
    {
        var result = new double[d * d];
        for (int j = 0; j < d; j++)
        {
            double variance = n > 1 ? scatter[j * d + j] / (n - 1) : 0.0;
            if (!(variance > 0.0))
            {
                throw new InvalidOperationException(
                    $"Column {j} has no variance in the training data, so the covariance is singular. " +
                    "Pass a priorCovariance that says how much it can vary, or remove the column.");
            }

            result[j * d + j] = variance;
        }

        return result;
    }

    private static void CheckCovariance(double[] values, int d)
    {
        for (int j = 0; j < d; j++)
        {
            for (int k = 0; k < j; k++)
            {
                if (Math.Abs(values[j * d + k] - values[k * d + j]) > 1e-6 * Math.Sqrt(Math.Abs(values[j * d + j] * values[k * d + k])))
                {
                    throw new ArgumentException("PriorCovariance must be symmetric.", "priorCovariance");
                }
            }
        }

        var (_, info) = LinalgDispatch<double>.CholeskyEx(AnomalyTensorOps.FromDoubles<double>(values, d, d));
        if (info.ToArray().Any(i => i != 0))
        {
            throw new ArgumentException("PriorCovariance must be positive definite.", "priorCovariance");
        }
    }

    // The squared distance / d of a new row follows F(d, degrees), so distance / (distance + degrees) follows
    // Beta(d / 2, degrees / 2). Bisection on that.
    private double CriticalDistance(int d, double degrees)
    {
        double low = 0.0;
        double high = 1.0;
        for (int i = 0; i < 200 && high - low > 1e-15 * high; i++)
        {
            double middle = 0.5 * (low + high);
            if (UpperBeta(d / 2.0, degrees / 2.0, middle) > _alpha) low = middle;
            else high = middle;
        }

        double share = 0.5 * (low + high);
        return degrees * share / (1.0 - share);
    }

    // P(B > x) for B ~ Beta(a, b): the regularized incomplete beta function by its continued fraction (Lentz's method),
    // taken on the side of the mean where it converges fast.
    private static double UpperBeta(double a, double b, double x)
    {
        if (!(x > 0.0)) return 1.0;
        if (!(x < 1.0)) return 0.0;
        if (x < (a + 1.0) / (a + b + 2.0)) return 1.0 - LowerBeta(a, b, x);
        return LowerBeta(b, a, 1.0 - x);
    }

    private static double LowerBeta(double a, double b, double x)
    {
        double c = 1.0;
        double f = 1.0 / (1.0 - (a + b) * x / (a + 1.0));
        double result = f;
        for (int m = 1; m <= 100000; m++)
        {
            double even = m * (b - m) * x / ((a + 2 * m - 1.0) * (a + 2 * m));
            f = 1.0 / (1.0 + even * f);
            c = 1.0 + even / c;
            result *= f * c;
            double odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1.0));
            f = 1.0 / (1.0 + odd * f);
            c = 1.0 + odd / c;
            result *= f * c;
            if (Math.Abs(f * c - 1.0) < 1e-15) break;
        }

        return result * Math.Exp(LogGamma(a + b) - LogGamma(a) - LogGamma(b) + a * Math.Log(x) + b * Math.Log(1.0 - x)) / a;
    }

    // Minus the log density at a squared distance.
    private double ScoreAt(double distance)
        => 0.5 * (_degreesOfFreedom + (_location?.Length ?? 0)) * Math.Log(1.0 + distance / _degreesOfFreedom) - _logNormalizer;

    // log Gamma(x) for x >= 0.5 by the Lanczos approximation (g = 7, 9 terms), relative error ~1e-15; the
    // engine's lgamma takes log|Gamma(x)|, which overflows for x > 171.
    private static double LogGamma(double x)
    {
        double[] c =
        {
            0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7,
        };
        x -= 1;
        double a = c[0];
        double t = x + 7.5;
        for (int i = 1; i < 9; i++)
        {
            a += c[i] / (x + i);
        }

        return 0.5 * Math.Log(2 * Math.PI) + (x + 0.5) * Math.Log(t) - t + Math.Log(a);
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return Score(X);
    }

    private Vector<T> Score(Matrix<T> X)
    {
        ValidateInput(X);
        if (_location is not { } location || _precision is not { } precision)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != location.Length)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {location.Length} features.", nameof(X));
        }

        var rows = AnomalyTensorOps.FromDoubles<double>(
            AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), X.Rows, X.Columns);
        var distances = AnomalyTensorOps.MahalanobisSquared(
            AnomalyTensorOps.SubtractRow(rows, location.AsTensor().Cast<double>()),
            AnomalyTensorOps.ToTensor(precision).Cast<double>()).ToArray();
        return RowDistances.ToVector<T>(distances.Select(ScoreAt).ToArray());
    }
}
