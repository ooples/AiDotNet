using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// The link of a generalized linear model: <c>eta = Scale * mu^Power</c>, or <c>eta = log(mu)</c> when
/// <see cref="Power"/> is 0, or the log-odds of the mean when <see cref="IsLogit"/> is set.
/// </summary>
internal readonly struct GeneralizedLinearLink
{
    private GeneralizedLinearLink(double power, double scale, bool isLogit = false)
    {
        Power = power;
        Scale = scale;
        IsLogit = isLogit;
    }

    /// <summary><c>eta = log(mu / (1 - mu))</c>, for means between 0 and 1.</summary>
    public static GeneralizedLinearLink Logit { get; } = new(0.0, 1.0, isLogit: true);

    public bool IsLogit { get; }

    public static GeneralizedLinearLink Log { get; } = new(0.0, 1.0);

    public static GeneralizedLinearLink Identity { get; } = new(1.0, 1.0);

    public double Power { get; }

    public double Scale { get; }

    /// <summary><c>eta = scale * mu^power</c>; a power of 0 is the log link.</summary>
    public static GeneralizedLinearLink OfPower(double power, double scale = 1.0)
        => Math.Abs(power) < 1e-10 ? Log : new GeneralizedLinearLink(power, scale);

    public double Apply(double mean) => IsLogit ? Math.Log(mean / (1.0 - mean)) : Power == 0.0 ? Math.Log(mean) : Scale * Math.Pow(mean, Power);

    /// <summary>The mean, or NaN where no mean has this linear predictor.</summary>
    public double Invert(double eta)
    {
        if (IsLogit) return 1.0 / (1.0 + Math.Exp(-eta));
        if (Power == 0.0) return Math.Exp(eta);
        double scaled = eta / Scale;
        if (Power == 1.0) return scaled;
        return scaled > 0.0 ? Math.Pow(scaled, 1.0 / Power) : double.NaN;
    }

    /// <summary>d eta / d mu.</summary>
    public double Derivative(double mean) => IsLogit ? 1.0 / (mean * (1.0 - mean)) : Power == 0.0 ? 1.0 / mean : Scale * Power * Math.Pow(mean, Power - 1.0);
}

/// <summary>
/// The distribution of a generalized linear model's target, given by its variance function: <c>mu^Power</c> (the
/// Tweedie family: 0 normal, 1 Poisson, 2 gamma, 3 inverse Gaussian), or <c>mu + Alpha mu^2</c> (negative binomial).
/// </summary>
internal readonly struct GeneralizedLinearFamily
{
    private GeneralizedLinearFamily(double power, double? alpha, bool isBinomial = false)
    {
        Power = power;
        Alpha = alpha;
        IsBinomial = isBinomial;
    }

    /// <summary>Proportions with variance <c>mu (1 - mu)</c>.</summary>
    public static GeneralizedLinearFamily Binomial { get; } = new(1.0, null, isBinomial: true);

    public bool IsBinomial { get; }

    /// <summary>Whether the variance follows from the mean alone, so that no dispersion is estimated.</summary>
    public bool HasKnownDispersion => Alpha is not null || Power == 1.0;

    public double Power { get; }

    public double? Alpha { get; }

    public static GeneralizedLinearFamily Tweedie(double power) => new(power, null);

    public static GeneralizedLinearFamily NegativeBinomial(double alpha) => new(1.0, alpha);

    /// <summary>Whether the distribution exists for this mean. Only the normal distribution allows means of 0 or less.</summary>
    public bool Allows(double mean) => IsBinomial ? mean > 0.0 && mean < 1.0 : mean > 0.0 ? !double.IsInfinity(mean) : Power == 0.0 && mean <= 0.0 && !double.IsInfinity(mean);

    public double Variance(double mean) => IsBinomial ? mean * (1.0 - mean) : Alpha is { } alpha
        ? mean * (1.0 + alpha * mean)
        : Power switch
        {
            0.0 => 1.0,
            1.0 => mean,
            2.0 => mean * mean,
            3.0 => mean * mean * mean,
            _ => Math.Pow(mean, Power),
        };

    /// <summary>Twice the log-likelihood lost by predicting <paramref name="mean"/> instead of y itself, in units of the dispersion.</summary>
    public double Deviance(double y, double mean)
    {
        if (IsBinomial)
        {
            return 2.0 * ((y > 0.0 ? y * Math.Log(y / mean) : 0.0)
                + (y < 1.0 ? (1.0 - y) * Math.Log((1.0 - y) / (1.0 - mean)) : 0.0));
        }

        if (Alpha is { } alpha)
        {
            return 2.0 * ((y > 0.0 ? y * Math.Log(y / mean) : 0.0)
                - (y + 1.0 / alpha) * Math.Log((1.0 + alpha * y) / (1.0 + alpha * mean)));
        }

        switch (Power)
        {
            case 0.0:
                return (y - mean) * (y - mean);
            case 1.0:
                return 2.0 * ((y > 0.0 ? y * Math.Log(y / mean) : 0.0) - y + mean);
            case 2.0:
                return 2.0 * (Math.Log(mean / y) + y / mean - 1.0);
            case 3.0:
                return (y - mean) * (y - mean) / (y * mean * mean);
            default:
                double first = 1.0 - Power;
                double second = 2.0 - Power;
                double own = y > 0.0 ? Math.Pow(y, second) / (first * second) : 0.0;
                return 2.0 * (own - y * Math.Pow(mean, first) / first + Math.Pow(mean, second) / second);
        }
    }
}

/// <summary>The result of <see cref="GeneralizedLinearFit.Fit"/>.</summary>
internal sealed class GeneralizedLinearFitResult
{
    public GeneralizedLinearFitResult(double[] coefficients, double intercept, double[] means, int iterations, bool converged)
    {
        Coefficients = coefficients;
        Intercept = intercept;
        Means = means;
        Iterations = iterations;
        Converged = converged;
    }

    public double[] Coefficients { get; }

    public double Intercept { get; }

    /// <summary>The fitted mean of every training row.</summary>
    public double[] Means { get; }

    public int Iterations { get; }

    public bool Converged { get; }

    /// <summary>Whether a mean lies at the end of its range, where its row fits without loss.</summary>
    public static bool FitsExactly(GeneralizedLinearFamily family, GeneralizedLinearLink link, double y, double mean)
        => link.Power == 0.0 && family.Power < 2.0 && ((mean == 0.0 && y == 0.0) || (family.IsBinomial && mean == 1.0 && y == 1.0));

    public PenalizedLeastSquaresResult ToLinearFit() => new(Coefficients, Intercept, Iterations, Converged);

    public GeneralizedLinearFitResult NotConverged() => new(Coefficients, Intercept, Means, Iterations, false);
}

/// <summary>
/// The one solver behind the generalized linear models. It minimizes
/// <c>1/2 sum_i w_i d(y_i, mu_i) + l1 ||b||_1 + l2/2 ||b||^2</c>, where d is the unit deviance, by iteratively
/// reweighted least squares (Nelder and Wedderburn 1972). The intercept is never penalized.
/// </summary>
/// <remarks>
/// <para>
/// In scikit-learn's terms <c>PoissonRegressor</c>, <c>GammaRegressor</c> and <c>TweedieRegressor</c> with
/// <c>alpha</c> are <c>l2 = alpha * sum(w)</c>.
/// </para>
/// <para>
/// Plain reweighting can overshoot, or leave the range where the mean exists. Every step is therefore halved until the
/// objective doesn't rise, which makes it a proximal Fisher scoring method that also covers the L1 penalty.
/// </para>
/// </remarks>
internal sealed class GeneralizedLinearFit
{
    private const int MaxHalvings = 60;
    private const int MaxCoordinatePasses = 100_000;
    private const double RelativeObjectiveSlack = 1e-12;
    private const double InitialFitTolerance = 1e-6;
    private const double MinimumGapTolerance = 1e-15;
    private const double MaximumGapTolerance = 1e-8;

    // log(1.6e-38): a mean that is zero for every purpose, and whose linear predictor still fits in a float.
    private const double VanishingLogMean = -87.0;

    private readonly double[] _design;
    private readonly double[] _target;
    private readonly double[]? _weights;
    private readonly Matrix<double> _features;
    private readonly int _rows;
    private readonly int _columns;
    private readonly bool _fitIntercept;
    private readonly double _l1;
    private readonly double _l2;
    private readonly Func<Matrix<double>, Vector<double>, Vector<double>>? _solver;

    // Rows r of a further penalty 1/2 sum_r (r b)^2, or empty.
    private double[] _penaltyRows = Array.Empty<double>();

    private GeneralizedLinearFit(
        double[] design, double[] target, double[]? weights, int rows, int columns, bool fitIntercept,
        double l1, double l2, Func<Matrix<double>, Vector<double>, Vector<double>>? solver)
    {
        _design = design;
        _target = target;
        _weights = weights;
        _rows = rows;
        _columns = columns;
        _features = RegressionEngineOps2.FromRowMajor(new Vector<double>(design), rows, columns);
        _fitIntercept = fitIntercept;
        _l1 = l1;
        _l2 = l2;
        _solver = solver;
    }

    /// <summary>
    /// Adds the penalty <c>1/2 ||P b||^2</c> to the objective, replacing one set before.
    /// </summary>
    /// <param name="rows">P, row by row, with one column per feature.</param>
    public void SetQuadraticPenalty(double[] rows) => _penaltyRows = rows;

    /// <summary>The targets in double precision.</summary>
    public double[] Target => _target;

    /// <summary>The row weights in double precision, or null for 1 each.</summary>
    public double[]? Weights => _weights;

    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets.</param>
    /// <param name="fitIntercept">Whether to fit an intercept.</param>
    /// <param name="l1">The weight of the L1 penalty.</param>
    /// <param name="l2">The weight of the squared L2 penalty.</param>
    /// <param name="weights">Non-negative row weights, or null for 1 each.</param>
    /// <param name="decomposition">
    /// QR factorizes the weighted features themselves; any other choice factorizes the normal equations. Without an L2
    /// penalty, columns that depend on each other leave those without a single solution, so QR is used for them too.
    /// </param>
    /// <param name="family">The distribution whose range the targets must keep to.</param>
    /// <param name="modelName">The model named in errors.</param>
    public static GeneralizedLinearFit Create<T>(
        Matrix<T> x, Vector<T> y, bool fitIntercept, double l1, double l2, Vector<T>? weights,
        MatrixDecompositionType decomposition, GeneralizedLinearFamily family, string modelName)
    {
        PenalizedLeastSquares.RequirePenalty(l1, nameof(l1));
        PenalizedLeastSquares.RequirePenalty(l2, nameof(l2));

        // Checks the shapes, the values and the weights.
        var (design, target, _, _, _) = PenalizedLeastSquares.Prepare(x, y, fitIntercept: false, weights: null);
        double[]? rowWeights = weights is null
            ? null
            : PenalizedLeastSquares.Prepare(x, y, fitIntercept: false, weights).Weights;
        bool hasSuccess = false, hasFailure = false;
        for (int i = 0; i < target.Length; i++)
        {
            if (family.Power >= 1.0 && target[i] < 0.0)
            {
                throw new ArgumentException($"{modelName} requires targets that are not negative. Found {target[i]} at row {i}.", nameof(y));
            }

            if (family.IsBinomial && target[i] > 1.0)
            {
                throw new ArgumentException($"{modelName} requires targets between 0 and 1. Found {target[i]} at row {i}.", nameof(y));
            }

            if (family.IsBinomial && (rowWeights is null || rowWeights[i] > 0.0))
            {
                hasSuccess |= target[i] > 0.0;
                hasFailure |= target[i] < 1.0;
            }

            if (family.Power >= 2.0 && target[i] == 0.0)
            {
                throw new ArgumentException($"{modelName} requires targets above 0. Found 0 at row {i}.", nameof(y));
            }
        }

        // A single-class binomial fit has no finite log-odds estimate or usable information for intervals.
        if (family.IsBinomial && (!hasSuccess || !hasFailure))
        {
            throw new ArgumentException(
                "Single-class binomial targets cannot identify the fit. Positive-weight rows must include both successes and failures.", nameof(y));
        }

        return new GeneralizedLinearFit(design, target, rowWeights, x.Rows, x.Columns, fitIntercept, l1, l2,
            decomposition == MatrixDecompositionType.Qr
                || (l2 == 0.0 && PenalizedLeastSquares.HasDependentColumns(design, x.Rows, x.Columns, fitIntercept, rowWeights))
                ? null
                : (a, b) => MatrixSolutionHelper.SolveLinearSystem(a, b, decomposition));
    }

    /// <summary>Checks a dispersion the user fixed.</summary>
    public static double? RequireDispersion(double? dispersion)
        => dispersion is null || (dispersion > 0.0 && !double.IsInfinity(dispersion.Value))
            ? dispersion
            : throw new ArgumentOutOfRangeException(nameof(dispersion), dispersion, "A fixed dispersion must be positive and finite.");

    /// <summary>The means of linear predictors, NaN where the link has none.</summary>
    public static Vector<T> Invert<T>(Vector<T> eta, GeneralizedLinearLink link)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        if (link.IsLogit)
        {
            var odds = engine.Exp(engine.Multiply(eta, ops.FromDouble(-1.0)));
            return engine.Reciprocal(RegressionEngineOps2.AddScalar(odds, ops.One));
        }

        if (link.Power == 0.0) return engine.Exp(eta);
        if (link.Power == 1.0) return eta;
        var scaled = engine.Divide(eta, ops.FromDouble(link.Scale)).AsTensor();
        var means = link.Power == -1.0
            ? engine.TensorReciprocal(scaled)
            : engine.TensorPower(engine.TensorAbs(scaled), ops.FromDouble(1.0 / link.Power));
        return engine.TensorWhere(
            engine.TensorGreaterThan(scaled, ops.Zero), means, engine.Fill(eta.Length, ops.FromDouble(double.NaN)).AsTensor()).ToVector();
    }

    /// <summary>Fits the coefficients.</summary>
    /// <param name="family">The distribution of the target.</param>
    /// <param name="link">The link function.</param>
    /// <param name="maxIterations">The most reweighting steps.</param>
    /// <param name="tolerance">
    /// The fit has converged when a step changes the linear predictor by less than this, relative to its own size (the
    /// log link: in absolute terms), measured in the weights of the least-squares problem.
    /// </param>
    /// <param name="start">A fit to start from, or null.</param>
    public GeneralizedLinearFitResult Fit(
        GeneralizedLinearFamily family, GeneralizedLinearLink link, int maxIterations, double tolerance,
        GeneralizedLinearFitResult? start = null)
    {
        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations), maxIterations, "At least one iteration is required.");
        }

        if (!(tolerance > 0.0))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance), tolerance, "The tolerance must be positive.");
        }

        if (family.Power >= 1.0 && !family.IsBinomial && _fitIntercept && AllUsedTargetsAre(0.0))
        {
            // The limiting fit for all-zero counts is the constant zero in practice.
            double vanishing = link.Power > 0.0 ? 0.0 : link.Apply(Math.Exp(VanishingLogMean));
            return new GeneralizedLinearFitResult(
                new double[_columns], vanishing, Enumerable.Repeat(link.Invert(vanishing), _rows).ToArray(), 0, true);
        }

        double[] coefficients;
        double intercept;
        double[] eta;
        double[] means;
        if (start is null)
        {
            (coefficients, intercept) = Start(family, link);
        }
        else
        {
            coefficients = start.Coefficients;
            intercept = start.Intercept;
        }

        eta = Predictor(coefficients, intercept);
        double? objective = Objective(family, link, coefficients, eta, out means);
        if (objective is null)
        {
            throw new InvalidOperationException(
                family.IsBinomial
                    ? "The binomial fit has no valid starting probabilities. Fit an intercept or use the logit link."
                    : "The fit has no starting point with a valid mean for every row. Fit an intercept or use the log link.");
        }

        var rowWeights = new double[_rows];
        var response = new double[_rows];
        for (int iteration = 1; iteration <= maxIterations; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            for (int i = 0; i < _rows; i++)
            {
                double weight = WorkingWeight(family, link, i, means[i]);
                double value = eta[i] + (_target[i] - means[i]) * link.Derivative(means[i]);
                bool usable = weight > 0.0 && !double.IsNaN(value) && !double.IsInfinity(value);
                rowWeights[i] = usable ? weight : 0.0;
                response[i] = usable ? value : 0.0;
            }

            if (Array.TrueForAll(rowWeights, w => w == 0.0))
            {
                return new GeneralizedLinearFitResult(coefficients, intercept, means, iteration, false);
            }

            var stepFit = Solve(response, rowWeights, coefficients, tolerance);
            var target = stepFit.Coefficients;
            double targetIntercept = stepFit.Intercept;
            var targetEta = Predictor(target, targetIntercept);
            double change = 0.0;
            double size = 0.0;
            for (int i = 0; i < _rows; i++)
            {
                double step = targetEta[i] - eta[i];
                change += rowWeights[i] * step * step;
                size += rowWeights[i] * (link.Power == 0.0 ? 1.0 : eta[i] * eta[i]);
            }

            // Nearly collinear columns can hide a large duality gap behind a tiny change in the predictor.
            bool small = stepFit.Converged && change <= tolerance * tolerance * size;
            double[] next = target;
            double nextIntercept = targetIntercept;
            double[] nextEta = targetEta;
            double[] nextMeans = means;
            double? nextObjective = null;
            double allowed = objective.Value + RelativeObjectiveSlack * Math.Abs(objective.Value);
            double fraction = 1.0;
            for (int halving = 0; halving <= MaxHalvings; halving++)
            {
                nextObjective = Objective(family, link, next, nextEta, out nextMeans);
                if (nextObjective <= allowed) break;
                nextObjective = null;
                fraction /= 2.0;
                next = new double[_columns];
                for (int j = 0; j < _columns; j++) next[j] = coefficients[j] + fraction * (target[j] - coefficients[j]);
                nextIntercept = intercept + fraction * (targetIntercept - intercept);
                nextEta = Predictor(next, nextIntercept);
            }

            if (nextObjective is null)
            {
                // Not even the smallest step helps: the fit is as exact as the arithmetic allows, or it is held at the
                // edge of the means the link permits.
                return new GeneralizedLinearFitResult(coefficients, intercept, means, iteration, small);
            }

            coefficients = next;
            intercept = nextIntercept;
            eta = nextEta;
            means = nextMeans;
            objective = nextObjective;
            if (small && fraction == 1.0)
            {
                return new GeneralizedLinearFitResult(coefficients, intercept, means, iteration, true);
            }
        }

        return new GeneralizedLinearFitResult(coefficients, intercept, means, maxIterations, false);
    }

    /// <summary>
    /// Pearson's estimate of the dispersion: <c>sum_i w_i (y_i - mu_i)^2 / V(mu_i)</c> over the residual degrees of
    /// freedom, where a row of weight 2 counts as two rows. NaN when no degrees of freedom are left.
    /// </summary>
    /// <param name="family">The distribution of the target.</param>
    /// <param name="fit">The fit.</param>
    /// <param name="parameters">The degrees of freedom the fit uses, or null for one per coefficient.</param>
    public double PearsonDispersion(GeneralizedLinearFamily family, GeneralizedLinearFitResult fit, double? parameters = null)
    {
        double total = 0.0;
        double count = 0.0;
        for (int i = 0; i < _rows; i++)
        {
            double weight = _weights is null ? 1.0 : _weights[i];
            if (weight == 0.0) continue;
            double residual = _target[i] - fit.Means[i];
            count += weight;
            if (residual != 0.0) total += weight * residual * residual / family.Variance(fit.Means[i]);
        }

        double freedom = count - (parameters ?? (_columns + (_fitIntercept ? 1 : 0)));
        return freedom > 0.0 ? total / freedom : double.NaN;
    }

    private bool AllUsedTargetsAre(double value)
    {
        for (int i = 0; i < _rows; i++)
        {
            if (_target[i] != value && (_weights is null || _weights[i] > 0.0)) return false;
        }

        return true;
    }

    /// <summary>The constant model at the mean of the targets, or, without an intercept, one step from the targets.</summary>
    private (double[] Coefficients, double Intercept) Start(GeneralizedLinearFamily family, GeneralizedLinearLink link)
    {
        double total = 0.0;
        double magnitude = 0.0;
        double count = 0.0;
        for (int i = 0; i < _rows; i++)
        {
            double weight = _weights is null ? 1.0 : _weights[i];
            total += weight * _target[i];
            magnitude += weight * Math.Abs(_target[i]);
            count += weight;
        }

        // Normal and extreme stable targets may have a mean below 0, where only the identity link is defined.
        double mean = total / count;
        if (family.IsBinomial) mean = (total + 0.5) / (count + 1.0);
        if (!(mean > 0.0) && !(family.Allows(mean) && link.Power == 1.0)) mean = magnitude > 0.0 ? magnitude / count : 1.0;
        if (_fitIntercept) return (new double[_columns], link.Apply(mean));
        // A zero predictor gives probability one under a binomial log link. Use the projected interior
        // means below, as with the other links whose domain excludes zero.
        if ((link.Power == 0.0 && (!family.IsBinomial || link.IsLogit)) || (link.Power == 1.0 && family.Power == 0.0))
            return (new double[_columns], 0.0);

        var weights = new double[_rows];
        var response = new double[_rows];
        for (int i = 0; i < _rows; i++)
        {
            double guess = _target[i] > 0.0 || family.IsBinomial ? (_target[i] + mean) / 2.0 : mean / 2.0;
            double slope = link.Derivative(guess);
            weights[i] = (_weights is null ? 1.0 : _weights[i]) / (family.Variance(guess) * slope * slope);
            response[i] = link.Apply(guess);
        }

        var initial = Solve(response, weights, null, InitialFitTolerance);
        return (initial.Coefficients, initial.Intercept);
    }

    private PenalizedLeastSquaresResult Solve(double[] response, double[] weights, double[]? start, double tolerance)
    {
        var y = new Vector<double>(response);
        var w = new Vector<double>(weights);

        // Coordinate descent stops at a duality gap, which is quadratic in the error.
        double gap = Math.Max(MinimumGapTolerance, Math.Min(MaximumGapTolerance, tolerance * tolerance));
        if (_penaltyRows.Length > 0) return SolveWithPenaltyRows(y, w, start, gap);
        if (_solver is null || _l1 > 0.0 || _columns == 0)
        {
            return PenalizedLeastSquares.Fit(
                _features, y, _fitIntercept, _l1, _l2, w, maxIterations: MaxCoordinatePasses, tolerance: gap, start: start);
        }

        var (design, target, columnMeans, targetMean, _) = PenalizedLeastSquares.Prepare(_features, y, _fitIntercept, w);
        var matrix = RegressionEngineOps2.FromRowMajor(new Vector<double>(design), _rows, _columns);
        var transposed = matrix.Transpose();
        var gram = RegressionEngineOps2.AddDiagonal(transposed.Multiply(matrix), _l2);
        double[] solution = _solver(gram, transposed.Multiply(new Vector<double>(target))).ToArray();
        double intercept = targetMean;
        for (int j = 0; j < _columns; j++) intercept -= columnMeans[j] * solution[j];
        return new PenalizedLeastSquaresResult(solution, _fitIntercept ? intercept : 0.0, iterations: 0, converged: true);
    }

    /// <summary>The penalty rows join the centred, weighted features as further rows with a target of 0.</summary>
    private PenalizedLeastSquaresResult SolveWithPenaltyRows(
        Vector<double> y, Vector<double> weights, double[]? start, double gap)
    {
        var (design, target, columnMeans, targetMean, _) = PenalizedLeastSquares.Prepare(_features, y, _fitIntercept, weights);
        int extra = _penaltyRows.Length / _columns;
        var rows = new double[design.Length + _penaltyRows.Length];
        Array.Copy(design, rows, design.Length);
        Array.Copy(_penaltyRows, 0, rows, design.Length, _penaltyRows.Length);
        var targets = new double[_rows + extra];
        Array.Copy(target, targets, _rows);
        var fit = PenalizedLeastSquares.Fit(
            RegressionEngineOps2.FromRowMajor(new Vector<double>(rows), _rows + extra, _columns), new Vector<double>(targets),
            fitIntercept: false, _l1, _l2, maxIterations: MaxCoordinatePasses, tolerance: gap, start: start);
        double intercept = targetMean;
        for (int j = 0; j < _columns; j++) intercept -= columnMeans[j] * fit.Coefficients[j];
        return new PenalizedLeastSquaresResult(fit.Coefficients, _fitIntercept ? intercept : 0.0, fit.Iterations, fit.Converged);
    }

    /// <summary>
    /// The least-squares problem at a fit: the features' weighted means, the sum of the weights, and the product
    /// <c>X'WX</c> of the centred features.
    /// </summary>
    public (double[] Means, double TotalWeight, Matrix<double> Gram) Information(
        GeneralizedLinearFamily family, GeneralizedLinearLink link, GeneralizedLinearFitResult fit)
    {
        var weights = new double[_rows];
        for (int i = 0; i < _rows; i++) weights[i] = WorkingWeight(family, link, i, fit.Means[i]);
        var zeros = new Vector<double>(_rows);
        var (design, _, means, _, _) = PenalizedLeastSquares.Prepare(_features, zeros, _fitIntercept, new Vector<double>(weights));
        var matrix = RegressionEngineOps2.FromRowMajor(new Vector<double>(design), _rows, _columns);
        return (means, weights.Sum(), matrix.Transpose().Multiply(matrix));
    }

    /// <summary>The weighted deviance of a fit, without any penalty.</summary>
    public double Deviance(GeneralizedLinearFamily family, GeneralizedLinearLink link, GeneralizedLinearFitResult fit)
    {
        double total = 0.0;
        for (int i = 0; i < _rows; i++)
        {
            double weight = _weights is null ? 1.0 : _weights[i];
            if (weight == 0.0 || GeneralizedLinearFitResult.FitsExactly(family, link, _target[i], fit.Means[i])) continue;
            total += weight * family.Deviance(_target[i], fit.Means[i]);
        }

        return total;
    }

    /// <summary>The number of rows, a row of weight 2 counting twice.</summary>
    public double RowCount => _weights is null ? _rows : _weights.Sum();

    /// <summary>The weight of a row in the least-squares problem, 0 where its mean is at the end of the number range.</summary>
    private double WorkingWeight(GeneralizedLinearFamily family, GeneralizedLinearLink link, int row, double mean)
    {
        double slope = link.Derivative(mean);
        double weight = (_weights is null ? 1.0 : _weights[row]) / (family.Variance(mean) * slope * slope);
        return weight > 0.0 && !double.IsInfinity(weight) ? weight : 0.0;
    }

    private double[] Predictor(double[] coefficients, double intercept)
    {
        var eta = new double[_rows];
        for (int i = 0; i < _rows; i++)
        {
            double sum = intercept;
            int offset = i * _columns;
            for (int j = 0; j < _columns; j++) sum += _design[offset + j] * coefficients[j];
            eta[i] = sum;
        }

        return eta;
    }

    /// <summary>The penalized half deviance, or null when some row has no valid mean.</summary>
    private double? Objective(
        GeneralizedLinearFamily family, GeneralizedLinearLink link, double[] coefficients, double[] eta, out double[] means)
    {
        means = new double[_rows];
        double deviance = 0.0;
        for (int i = 0; i < _rows; i++)
        {
            double weight = _weights is null ? 1.0 : _weights[i];
            means[i] = link.Invert(eta[i]);
            if (weight == 0.0) continue;

            // The log and logit links reach the end of the range only by rounding.
            if (GeneralizedLinearFitResult.FitsExactly(family, link, _target[i], means[i])) continue;
            if (!family.Allows(means[i])) return null;
            deviance += weight * family.Deviance(_target[i], means[i]);
        }

        double penalty = 0.0;
        foreach (double coefficient in coefficients)
        {
            penalty += _l1 * Math.Abs(coefficient) + 0.5 * _l2 * coefficient * coefficient;
        }

        for (int offset = 0; offset < _penaltyRows.Length; offset += _columns)
        {
            double product = 0.0;
            for (int j = 0; j < _columns; j++) product += _penaltyRows[offset + j] * coefficients[j];
            penalty += 0.5 * product * product;
        }

        double objective = 0.5 * deviance + penalty;
        return double.IsNaN(objective) || double.IsInfinity(objective) ? null : objective;
    }
}
