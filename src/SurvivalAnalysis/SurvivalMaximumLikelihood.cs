using AiDotNet.Enums;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Evaluates a log-likelihood at <paramref name="theta"/>. When <paramref name="gradient"/> and
/// <paramref name="hessian"/> are given they are overwritten with the first and second derivatives.
/// </summary>
internal delegate double SurvivalLogLikelihood(double[] theta, double[]? gradient, double[,]? hessian);

/// <summary>
/// Newton-Raphson maximum likelihood shared by the survival models (Cox partial likelihood, parametric AFT
/// likelihoods), in double precision.
/// </summary>
/// <remarks>
/// <para>
/// This is the fit lifelines and statsmodels use: a Newton step on the observed information, damped by step
/// halving whenever it would lower the likelihood, with a Levenberg shift of the information matrix when it is
/// not positive definite (far from the optimum of a likelihood that is not globally concave). Newton is
/// affine-invariant, so unscaled covariates (ages in years, counts) converge as fast as standardized ones, in a
/// handful of iterations, where fixed-step gradient ascent either diverged or stopped far from the MLE.
/// </para>
/// <para>
/// Iteration stops when the largest accepted parameter change, measured in units of the parameter's curvature
/// (|delta theta_j| * sqrt(|H_jj|), so rescaling a covariate does not change it), is below the tolerance; when no
/// step along the Newton direction improves the likelihood; or after the iteration budget.
/// </para>
/// <para>
/// Above <see cref="DenseNewtonLimit"/> parameters the k x k Hessian and its Cholesky factor would dominate memory,
/// so the fit switches to limited-memory BFGS on the gradient alone (O(k) memory per stored pair). It stops when an
/// accepted step raises the log-likelihood by less than tolerance^2 (the Newton decrement's scale), also
/// independent of covariate units, with a budget of ten iterations per Newton iteration.
/// </para>
/// </remarks>
internal static class SurvivalMaximumLikelihood
{
    /// <summary>Largest parameter count fitted by dense Newton; wider problems use limited-memory BFGS.</summary>
    internal const int DenseNewtonLimit = 256;

    internal static double[] Maximize(SurvivalLogLikelihood logLikelihood, double[] start, int maxIterations, double tolerance)
    {
        int k = start.Length;
        if (k > DenseNewtonLimit)
        {
            return MaximizeLimitedMemory(logLikelihood, start, maxIterations, tolerance);
        }

        var theta = (double[])start.Clone();
        var gradient = new double[k];
        var hessian = new double[k, k];
        double value = logLikelihood(theta, gradient, hessian);
        if (k == 0 || !IsFinite(value))
        {
            return theta;
        }

        var candidate = new double[k];
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            var direction = NewtonDirection(gradient, hessian);
            if (direction is null)
            {
                break;
            }

            double step = 1.0;
            bool accepted = false;
            double candidateValue = double.NegativeInfinity;
            for (int halving = 0; halving < 60; halving++)
            {
                for (int j = 0; j < k; j++) candidate[j] = theta[j] + step * direction[j];
                candidateValue = logLikelihood(candidate, null, null);
                if (IsFinite(candidateValue) && candidateValue >= value - 1e-12 * (1.0 + Math.Abs(value)))
                {
                    accepted = true;
                    break;
                }

                step *= 0.5;
            }

            if (!accepted)
            {
                break;
            }

            // The change of theta_j in units of 1 / sqrt(|H_jj|): rescaling covariate j by c divides its change by
            // c and multiplies sqrt(|H_jj|) by c, so the test does not depend on covariate units.
            double largestChange = 0.0;
            for (int j = 0; j < k; j++)
            {
                double curvature = Math.Abs(hessian[j, j]);
                double unit = curvature > 0.0 && IsFinite(curvature) ? Math.Sqrt(curvature) : 1.0;
                largestChange = Math.Max(largestChange, Math.Abs(candidate[j] - theta[j]) * unit);
                theta[j] = candidate[j];
            }

            value = logLikelihood(theta, gradient, hessian);
            if (!IsFinite(value) || largestChange < tolerance)
            {
                break;
            }
        }

        return theta;
    }

    /// <summary>
    /// Limited-memory BFGS ascent (Nocedal and Wright, Algorithm 7.4, ten stored pairs) with Armijo backtracking,
    /// using only the gradient, for problems too wide for a dense Hessian.
    /// </summary>
    private static double[] MaximizeLimitedMemory(SurvivalLogLikelihood logLikelihood, double[] start, int maxIterations,
        double tolerance)
    {
        const int Memory = 10;
        int k = start.Length;
        var theta = (double[])start.Clone();
        var gradient = new double[k];
        double value = logLikelihood(theta, gradient, null);
        if (!IsFinite(value))
        {
            return theta;
        }

        var steps = new List<double[]>();
        var changes = new List<double[]>();
        var rhos = new List<double>();
        var candidate = new double[k];
        var candidateGradient = new double[k];
        var alphas = new double[Memory];
        long budget = Math.Max(1L, 10L * maxIterations);
        for (long iteration = 0; iteration < budget; iteration++)
        {
            // Two-loop recursion for an ascent direction d = H * gradient (H approximates the inverse of -Hessian).
            var direction = (double[])gradient.Clone();
            for (int m = steps.Count - 1; m >= 0; m--)
            {
                alphas[m] = rhos[m] * Dot(steps[m], direction);
                for (int j = 0; j < k; j++) direction[j] += alphas[m] * changes[m][j];
            }

            double gamma;
            if (steps.Count > 0)
            {
                var lastChange = changes[changes.Count - 1];
                gamma = -Dot(steps[steps.Count - 1], lastChange) / Dot(lastChange, lastChange);
            }
            else
            {
                gamma = 1.0 / Math.Max(1.0, Math.Sqrt(Dot(gradient, gradient)));
            }

            for (int j = 0; j < k; j++) direction[j] *= gamma;
            for (int m = 0; m < steps.Count; m++)
            {
                double beta = -rhos[m] * Dot(changes[m], direction);
                for (int j = 0; j < k; j++) direction[j] += steps[m][j] * (alphas[m] - beta);
            }

            double slope = Dot(gradient, direction);
            if (!(slope > 0.0) || !IsFinite(slope))
            {
                // Not an ascent direction: restart from steepest ascent.
                steps.Clear();
                changes.Clear();
                rhos.Clear();
                gamma = 1.0 / Math.Max(1.0, Math.Sqrt(Dot(gradient, gradient)));
                for (int j = 0; j < k; j++) direction[j] = gamma * gradient[j];
                slope = Dot(gradient, direction);
                if (!(slope > 0.0) || !IsFinite(slope))
                {
                    break;
                }
            }

            double step = 1.0;
            double candidateValue = double.NegativeInfinity;
            bool accepted = false;
            for (int halving = 0; halving < 60; halving++)
            {
                for (int j = 0; j < k; j++) candidate[j] = theta[j] + step * direction[j];
                candidateValue = logLikelihood(candidate, candidateGradient, null);
                if (IsFinite(candidateValue) && candidateValue >= value + 1e-4 * step * slope)
                {
                    accepted = true;
                    break;
                }

                step *= 0.5;
            }

            if (!accepted)
            {
                break;
            }

            var s = new double[k];
            var y = new double[k];
            for (int j = 0; j < k; j++)
            {
                s[j] = candidate[j] - theta[j];
                y[j] = candidateGradient[j] - gradient[j];
                theta[j] = candidate[j];
                gradient[j] = candidateGradient[j];
            }

            double improvement = candidateValue - value;
            value = candidateValue;

            // Curvature condition for the maximized function: s'y < 0.
            double sy = Dot(s, y);
            if (sy < -1e-12 * Math.Sqrt(Dot(s, s) * Dot(y, y)))
            {
                if (steps.Count == Memory)
                {
                    steps.RemoveAt(0);
                    changes.RemoveAt(0);
                    rhos.RemoveAt(0);
                }

                steps.Add(s);
                changes.Add(y);
                rhos.Add(-1.0 / sy);
            }

            if (improvement <= tolerance * tolerance + 1e-15 * Math.Abs(value))
            {
                break;
            }
        }

        return theta;
    }

    /// <summary>The number of parameters up to which <see cref="MaximizeWithL1"/> uses the Hessian.</summary>
    internal const int DenseL1Limit = 1024;

    /// <summary>
    /// Maximizes logLikelihood(theta) - sum_j l1[j] |theta_j|, where the L1 penalty sets coefficients to exactly 0.
    /// </summary>
    /// <param name="logLikelihood">The log-likelihood, with any L2 penalty already in it.</param>
    /// <param name="start">The starting point.</param>
    /// <param name="maxIterations">The most outer steps.</param>
    /// <param name="tolerance">The convergence tolerance, in the units of <see cref="Maximize"/>.</param>
    /// <param name="l1">The penalty of each parameter; 0 for one that isn't penalized.</param>
    /// <param name="denseLimit">The number of parameters up to which the Hessian is used.</param>
    /// <remarks>
    /// Proximal Newton, as in glmnet: each step maximizes the quadratic model minus the penalty by coordinate ascent, and is
    /// halved until the penalized objective doesn't fall. Above <paramref name="denseLimit"/> parameters, where a Hessian
    /// costs too much, accelerated proximal gradient steps (Beck and Teboulle 2009) with restarts replace it.
    /// </remarks>
    internal static double[] MaximizeWithL1(SurvivalLogLikelihood logLikelihood, double[] start, int maxIterations,
        double tolerance, double[] l1, int denseLimit = DenseL1Limit)
    {
        if (Array.TrueForAll(l1, penalty => penalty == 0.0))
        {
            return Maximize(logLikelihood, start, maxIterations, tolerance);
        }

        int k = start.Length;
        if (k > denseLimit)
        {
            return MaximizeProximalGradient(logLikelihood, start, maxIterations, tolerance, l1);
        }

        var theta = (double[])start.Clone();
        var gradient = new double[k];
        var hessian = new double[k, k];
        double value = logLikelihood(theta, gradient, hessian) - AbsolutePenalty(theta, l1);
        var candidate = new double[k];
        for (int iteration = 0; iteration < maxIterations && IsFinite(value); iteration++)
        {
            if (Information(gradient, hessian) is not double[,] information)
            {
                break;
            }

            var target = PenalizedQuadraticMaximum(theta, gradient, information, l1);
            double step = 1.0;
            bool accepted = false;
            for (int halving = 0; halving < 60 && !accepted; halving++, step *= 0.5)
            {
                for (int j = 0; j < k; j++)
                {
                    candidate[j] = halving == 0 ? target[j] : theta[j] + (step * (target[j] - theta[j]));
                }

                double candidateValue = logLikelihood(candidate, null, null) - AbsolutePenalty(candidate, l1);
                accepted = IsFinite(candidateValue) && candidateValue >= value - (1e-12 * (1.0 + Math.Abs(value)));
            }

            if (!accepted)
            {
                break;
            }

            double largestChange = 0.0;
            for (int j = 0; j < k; j++)
            {
                largestChange = Math.Max(largestChange, Math.Abs(candidate[j] - theta[j]) * Math.Sqrt(information[j, j]));
                theta[j] = candidate[j];
            }

            value = logLikelihood(theta, gradient, hessian) - AbsolutePenalty(theta, l1);
            if (largestChange < tolerance || largestChange == 0.0)
            {
                break;
            }
        }

        return theta;
    }

    /// <summary>
    /// The maximum over u of g'(u - theta) - (u - theta)' A (u - theta) / 2 - sum_j l1[j] |u_j|, by cyclic coordinate ascent.
    /// </summary>
    private static double[] PenalizedQuadraticMaximum(double[] theta, double[] gradient, double[,] information, double[] l1)
    {
        int k = theta.Length;
        var u = (double[])theta.Clone();
        var residual = (double[])gradient.Clone(); // g - A (u - theta), kept up to date
        for (int sweep = 0; sweep < 10000; sweep++)
        {
            double largestChange = 0.0;
            for (int j = 0; j < k; j++)
            {
                double curvature = information[j, j];
                double next = SoftThreshold((curvature * u[j]) + residual[j], l1[j]) / curvature;
                double change = next - u[j];
                if (change == 0.0)
                {
                    continue;
                }

                u[j] = next;
                for (int r = 0; r < k; r++) residual[r] -= information[r, j] * change;
                largestChange = Math.Max(largestChange, Math.Abs(change) * Math.Sqrt(curvature));
            }

            if (largestChange < 1e-13)
            {
                break;
            }
        }

        return u;
    }

    private static double[] MaximizeProximalGradient(SurvivalLogLikelihood logLikelihood, double[] start, int maxIterations,
        double tolerance, double[] l1)
    {
        int k = start.Length;
        var theta = (double[])start.Clone();
        var point = (double[])start.Clone();
        var next = new double[k];
        var gradient = new double[k];
        double value = logLikelihood(point, gradient, null);
        double step = 1.0 / Math.Max(1.0, Math.Sqrt(Dot(gradient, gradient)));
        double momentum = 1.0;
        long budget = 100L * maxIterations;
        for (long iteration = 0; iteration < budget && IsFinite(value); iteration++)
        {
            // Halve the step until the quadratic bound that the method rests on holds.
            bool accepted = false;
            for (int halving = 0; halving < 100 && !accepted; halving++)
            {
                double linear = 0.0, squares = 0.0;
                for (int j = 0; j < k; j++)
                {
                    next[j] = SoftThreshold(point[j] + (step * gradient[j]), step * l1[j]);
                    double change = next[j] - point[j];
                    linear += gradient[j] * change;
                    squares += change * change;
                }

                double reached = logLikelihood(next, null, null);
                accepted = IsFinite(reached)
                    && reached >= value + linear - (squares / (2.0 * step)) - (1e-12 * (1.0 + Math.Abs(value)));
                if (!accepted) step *= 0.5;
            }

            if (!accepted)
            {
                break;
            }

            // The momentum points the wrong way once the step from the extrapolated point turns against it: start it again.
            double turn = 0.0, largestChange = 0.0;
            for (int j = 0; j < k; j++)
            {
                turn += (point[j] - next[j]) * (next[j] - theta[j]);
                largestChange = Math.Max(largestChange, Math.Abs(next[j] - point[j]));
            }

            double newMomentum = turn > 0.0 ? 1.0 : 0.5 * (1.0 + Math.Sqrt(1.0 + (4.0 * momentum * momentum)));
            double carry = turn > 0.0 ? 0.0 : (momentum - 1.0) / newMomentum;
            for (int j = 0; j < k; j++)
            {
                point[j] = next[j] + (carry * (next[j] - theta[j]));
                theta[j] = next[j];
            }

            momentum = newMomentum;
            if (largestChange / Math.Sqrt(step) <= tolerance)
            {
                break;
            }

            value = logLikelihood(point, gradient, null);
            step *= 1.1;
        }

        return theta;
    }

    private static double SoftThreshold(double value, double threshold)
        => value > threshold ? value - threshold : value < -threshold ? value + threshold : 0.0;

    private static double AbsolutePenalty(double[] theta, double[] l1)
    {
        double sum = 0.0;
        for (int j = 0; j < theta.Length; j++) sum += l1[j] * Math.Abs(theta[j]);
        return sum;
    }

    /// <summary>The negative Hessian, with enough added to its diagonal to make it positive definite.</summary>
    private static double[,]? Information(double[] gradient, double[,] hessian)
    {
        int k = gradient.Length;
        double scale = 1.0;
        for (int j = 0; j < k; j++)
        {
            if (!IsFinite(gradient[j])) return null;
            scale = Math.Max(scale, Math.Abs(hessian[j, j]));
        }

        var information = new double[k, k];
        double shift = 0.0;
        for (int attempt = 0; attempt < 40; attempt++)
        {
            for (int r = 0; r < k; r++)
            {
                for (int column = 0; column < k; column++)
                {
                    information[r, column] = -hessian[r, column] + (r == column ? shift : 0.0);
                }
            }

            if (CholeskySolve(information, gradient) is not null) return information;
            shift = shift == 0.0 ? 1e-8 * scale : shift * 10.0;
        }

        return null;
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0.0;
        for (int j = 0; j < a.Length; j++) sum += a[j] * b[j];
        return sum;
    }

    /// <summary>
    /// Solves (-H + lambda I) d = g for the smallest lambda in {0, 1e-8 s, 1e-7 s, ...} (s the largest diagonal
    /// magnitude) that makes the shifted information positive definite; null when the gradient is not finite.
    /// </summary>
    private static double[]? NewtonDirection(double[] gradient, double[,] hessian)
    {
        if (!Array.TrueForAll(gradient, IsFinite)) return null;

        return (Information(gradient, hessian) is double[,] information ? CholeskySolve(information, gradient) : null)
            ?? (double[])gradient.Clone();
    }

    /// <summary>Solves A x = b for symmetric positive definite A; null when A is not positive definite.</summary>
    private static double[]? CholeskySolve(double[,] a, double[] b)
    {
        int k = b.Length;
        var lower = new double[k, k];
        for (int r = 0; r < k; r++)
        {
            for (int c = 0; c <= r; c++)
            {
                double sum = a[r, c];
                for (int m = 0; m < c; m++) sum -= lower[r, m] * lower[c, m];
                if (r == c)
                {
                    if (!(sum > 0.0) || !IsFinite(sum))
                    {
                        return null;
                    }

                    lower[r, r] = Math.Sqrt(sum);
                }
                else
                {
                    lower[r, c] = sum / lower[c, c];
                }
            }
        }

        var y = new double[k];
        for (int r = 0; r < k; r++)
        {
            double sum = b[r];
            for (int m = 0; m < r; m++) sum -= lower[r, m] * y[m];
            y[r] = sum / lower[r, r];
        }

        var x = new double[k];
        for (int r = k - 1; r >= 0; r--)
        {
            double sum = y[r];
            for (int m = r + 1; m < k; m++) sum -= lower[m, r] * x[m];
            x[r] = sum / lower[r, r];
        }

        return x;
    }

    internal static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>
    /// log(1 - Phi(z)) and the inverse Mills ratio phi(z) / (1 - Phi(z)) to double precision: the erf power series
    /// for |z| &lt; 3, the Laplace continued fraction (modified Lentz) for z &gt;= 3, and the complement of the
    /// upper tail for z &lt;= -3.
    /// </summary>
    internal static void NormalUpperTail(double z, out double logSurvival, out double millsRatio)
    {
        const double LogSqrtTwoPi = 0.91893853320467274178;
        if (z >= 3.0)
        {
            // Q(z) / phi(z) = 1 / (z + 1 / (z + 2 / (z + 3 / (z + ...))))
            const double Tiny = 1e-300;
            double f = z, c = z, d = 0.0;
            for (int m = 1; m < 500; m++)
            {
                d = z + m * d;
                d = d == 0.0 ? Tiny : d;
                d = 1.0 / d;
                c = z + m / c;
                c = c == 0.0 ? Tiny : c;
                double delta = c * d;
                f *= delta;
                if (Math.Abs(delta - 1.0) < 1e-16)
                {
                    break;
                }
            }

            millsRatio = f;
            logSurvival = -0.5 * z * z - LogSqrtTwoPi - Math.Log(f);
            return;
        }

        double phi = Math.Exp(-0.5 * z * z - LogSqrtTwoPi);
        if (z <= -3.0)
        {
            NormalUpperTail(-z, out double logLower, out _);
            double lower = Math.Exp(logLower);
            logSurvival = Log1p(-lower);
            millsRatio = phi / (1.0 - lower);
            return;
        }

        // erf(x) = 2 / sqrt(pi) * sum_n (-1)^n x^(2n+1) / (n! (2n+1)), x = z / sqrt(2), |x| < 2.13
        double x = z / Math.Sqrt(2.0);
        double term = x, series = 0.0;
        for (int n = 0; n < 200; n++)
        {
            double add = term / (2 * n + 1);
            series += add;
            if (Math.Abs(add) < 1e-17 * Math.Abs(series))
            {
                break;
            }

            term *= -x * x / (n + 1);
        }

        double survival = 0.5 * (1.0 - 2.0 / Math.Sqrt(Math.PI) * series);
        logSurvival = Math.Log(survival);
        millsRatio = phi / survival;
    }

    private static double Log1p(double x) => Math.Abs(x) < 1e-4 ? x - 0.5 * x * x + x * x * x / 3.0 : Math.Log(1.0 + x);
}

/// <summary>The error distribution of a parametric accelerated failure time model, log T = eta + sigma * W.</summary>
internal enum AftErrorDistribution
{
    /// <summary>W is standard minimum extreme value: T is Weibull.</summary>
    ExtremeValue,

    /// <summary>W is standard normal: T is log-normal.</summary>
    Normal
}

/// <summary>
/// The censored log-likelihood of an accelerated failure time model with its exact gradient and Hessian, over
/// theta = [intercept, coefficients..., log sigma].
/// </summary>
/// <remarks>
/// With z = (log t - eta) / sigma, every subject adds -delta log sigma + g(z), where g is the log density (event,
/// delta = 1) or log survival (censored) of the error distribution. The chain rule through dz/d eta = -1/sigma and
/// dz/d log sigma = -z gives the derivatives used here. The constant -delta log t is left out; it does not move
/// the maximum.
/// </remarks>
internal sealed class AftLogLikelihood
{
    /// <summary>Largest |log sigma| the fit accepts: e^40 and e^-40 are finite and nonzero in single precision.</summary>
    internal const double MaxAbsLogScale = 40.0;

    /// <summary>Whether log sigma gives a scale that every supported numeric type represents as finite and nonzero.</summary>
    internal static bool IsUsableLogScale(double logScale) => Math.Abs(logScale) <= MaxAbsLogScale;

    private readonly double[] _design;
    private readonly double[] _logTimes;
    private readonly int[] _events;
    private readonly int _rows;
    private readonly int _columns;
    private readonly AftErrorDistribution _distribution;

    private readonly double _l2Penalty;

    /// <param name="design">Row-major covariates.</param>
    /// <param name="rows">Number of subjects.</param>
    /// <param name="columns">Number of covariates.</param>
    /// <param name="logTimes">The logarithm of every subject's time.</param>
    /// <param name="events">1 for an event.</param>
    /// <param name="distribution">The error distribution.</param>
    /// <param name="l2Penalty">
    /// Ridge penalty: l2Penalty / 2 * |coefficients|^2 is taken off. The intercept and log sigma aren't penalized.
    /// </param>
    internal AftLogLikelihood(double[] design, int rows, int columns, double[] logTimes, int[] events,
        AftErrorDistribution distribution, double l2Penalty)
    {
        _l2Penalty = l2Penalty;
        _design = design;
        _rows = rows;
        _columns = columns;
        _logTimes = logTimes;
        _events = events;
        _distribution = distribution;
    }

    /// <summary>
    /// The starting point: the mean log time as the intercept, zero coefficients, and the scale that matches the
    /// standard deviation of the log times (sqrt(6) / pi of it for the extreme-value error).
    /// </summary>
    internal double[] Start()
    {
        int n = _rows;
        double mean = 0.0;
        for (int i = 0; i < n; i++) mean += _logTimes[i];
        mean /= Math.Max(1, n);
        double squares = 0.0;
        for (int i = 0; i < n; i++) squares += (_logTimes[i] - mean) * (_logTimes[i] - mean);
        double sd = Math.Sqrt(squares / Math.Max(1, n - 1));
        double factor = _distribution == AftErrorDistribution.ExtremeValue ? Math.Sqrt(6.0) / Math.PI : 1.0;

        var start = new double[_columns + 2];
        start[0] = mean;
        start[_columns + 1] = Math.Log(Math.Max(1e-3, sd * factor));
        return start;
    }

    internal double Evaluate(double[] theta, double[]? gradient, double[,]? hessian)
    {
        int k = _columns + 2;
        int last = k - 1;
        double logScale = theta[last];
        if (gradient is not null) Array.Clear(gradient, 0, k);
        if (hessian is not null) Array.Clear(hessian, 0, hessian.Length);

        // A scale outside [e^-MaxAbsLogScale, e^MaxAbsLogScale] is degenerate (a perfect fit drives it to zero) and
        // would round to 0 or infinity in single precision, which prediction cannot use. Reject it, so the search
        // stops inside the range instead of returning such a scale.
        if (!IsUsableLogScale(logScale))
        {
            return double.NegativeInfinity;
        }

        double scale = Math.Exp(logScale);

        var row = new double[k - 1];
        row[0] = 1.0;
        double total = 0.0;
        for (int i = 0; i < _rows; i++)
        {
            double eta = theta[0];
            for (int j = 0; j < _columns; j++)
            {
                double value = _design[i * _columns + j];
                row[j + 1] = value;
                eta += theta[j + 1] * value;
            }

            double z = (_logTimes[i] - eta) / scale;
            int delta = _events[i] == 1 ? 1 : 0;
            double g, g1, g2;
            if (_distribution == AftErrorDistribution.ExtremeValue)
            {
                // Event: z - exp(z); censored: -exp(z). exp(700) still fits a double.
                double w = Math.Exp(Math.Min(z, 700.0));
                g = delta * z - w;
                g1 = delta - w;
                g2 = -w;
            }
            else if (delta == 1)
            {
                g = -0.5 * z * z;
                g1 = -z;
                g2 = -1.0;
            }
            else
            {
                SurvivalMaximumLikelihood.NormalUpperTail(z, out double logSurvival, out double mills);
                g = logSurvival;
                g1 = -mills;
                g2 = -mills * (mills - z);
            }

            total += g - delta * logScale;
            if (gradient is null)
            {
                continue;
            }

            double dEta = -g1 / scale;
            double dLogScale = -delta - g1 * z;
            for (int r = 0; r < k - 1; r++) gradient[r] += dEta * row[r];
            gradient[last] += dLogScale;
            if (hessian is null)
            {
                continue;
            }

            double dEtaEta = g2 / (scale * scale);
            double dEtaLogScale = (g2 * z + g1) / scale;
            double dLogScaleLogScale = g2 * z * z + g1 * z;
            for (int r = 0; r < k - 1; r++)
            {
                hessian[r, last] += dEtaLogScale * row[r];
                for (int c = 0; c <= r; c++)
                {
                    hessian[r, c] += dEtaEta * row[r] * row[c];
                }
            }

            hessian[last, last] += dLogScaleLogScale;
        }

        for (int r = 1; r < last; r++)
        {
            total -= 0.5 * _l2Penalty * theta[r] * theta[r];
            if (gradient is not null) gradient[r] -= _l2Penalty * theta[r];
            if (hessian is not null) hessian[r, r] -= _l2Penalty;
        }

        if (gradient is not null && hessian is not null)
        {
            // The loop filled the lower triangle of the coefficient block and the log-sigma column; mirror both.
            for (int r = 0; r < last; r++)
            {
                for (int c = r + 1; c < last; c++)
                {
                    hessian[r, c] = hessian[c, r];
                }

                hessian[last, r] = hessian[r, last];
            }
        }

        return total;
    }
}

/// <summary>
/// The Cox partial log-likelihood with Efron or Breslow handling of tied event times, with its exact gradient and
/// observed information, for rows sorted by descending time.
/// </summary>
internal sealed class CoxPartialLogLikelihood
{
    private readonly double[] _design;
    private readonly int[] _events;
    private readonly int[] _groupEnds;
    private readonly int _rows;
    private readonly int _columns;
    private readonly double _l2Penalty;
    private readonly CoxTieMethod _ties;

    /// <param name="design">Row-major covariates, rows sorted by descending time.</param>
    /// <param name="events">1 for an event, in the same order.</param>
    /// <param name="groupEnds">Exclusive end of every run of tied times, ascending.</param>
    /// <param name="rows">Number of subjects.</param>
    /// <param name="columns">Number of covariates.</param>
    /// <param name="l2Penalty">Ridge penalty: the objective is the partial likelihood minus l2Penalty / 2 * |beta|^2.</param>
    /// <param name="ties">How tied event times share the risk set.</param>
    internal CoxPartialLogLikelihood(double[] design, int[] events, int[] groupEnds, int rows, int columns, double l2Penalty,
        CoxTieMethod ties)
    {
        _ties = ties;
        _design = design;
        _events = events;
        _groupEnds = groupEnds;
        _rows = rows;
        _columns = columns;
        _l2Penalty = l2Penalty;
    }

    internal double Evaluate(double[] beta, double[]? gradient, double[,]? hessian)
    {
        int p = _columns;
        bool derivatives = hessian is not null;
        if (gradient is not null) Array.Clear(gradient, 0, p);
        if (hessian is not null) Array.Clear(hessian, 0, hessian.Length);

        var eta = new double[_rows];
        for (int i = 0; i < _rows; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < p; j++) sum += _design[i * p + j] * beta[j];
            eta[i] = sum;
        }

        // Risk-set sums S0 = sum w, S1 = sum w x, S2 = sum w x x^T with w = exp(eta - shift); the shift follows the
        // largest eta seen so far, so no weight overflows and the largest is exactly one.
        double shift = double.NegativeInfinity;
        double s0 = 0.0;
        var s1 = new double[p];
        var s2 = derivatives ? new double[p, p] : new double[0, 0];
        var mean = new double[p];
        double total = 0.0;
        int start = 0;
        foreach (int end in _groupEnds)
        {
            for (int i = start; i < end; i++)
            {
                if (eta[i] > shift)
                {
                    double factor = double.IsNegativeInfinity(shift) ? 0.0 : Math.Exp(shift - eta[i]);
                    s0 *= factor;
                    for (int r = 0; r < p; r++)
                    {
                        s1[r] *= factor;
                        if (derivatives)
                        {
                            for (int c = 0; c <= r; c++) s2[r, c] *= factor;
                        }
                    }

                    shift = eta[i];
                }

                double w = Math.Exp(eta[i] - shift);
                s0 += w;
                for (int r = 0; r < p; r++)
                {
                    double xr = _design[i * p + r];
                    s1[r] += w * xr;
                    if (derivatives)
                    {
                        for (int c = 0; c <= r; c++) s2[r, c] += w * xr * _design[i * p + c];
                    }
                }
            }

            int tied = 0;
            for (int i = start; i < end; i++) tied += _events[i] == 1 ? 1 : 0;
            if (tied > 0 && (_ties == CoxTieMethod.Breslow || tied == 1))
            {
                AddBreslowGroup(start, end, eta, shift, s0, s1, s2, mean, gradient, hessian, ref total);
            }
            else if (tied > 0)
            {
                AddEfronGroup(start, end, tied, eta, shift, s0, s1, s2, mean, gradient, hessian, ref total);
            }

            start = end;
        }

        double squaredNorm = 0.0;
        for (int j = 0; j < p; j++) squaredNorm += beta[j] * beta[j];
        total -= 0.5 * _l2Penalty * squaredNorm;
        if (gradient is not null)
        {
            for (int r = 0; r < p; r++) gradient[r] -= _l2Penalty * beta[r];
        }

        if (hessian is not null)
        {
            for (int r = 0; r < p; r++)
            {
                hessian[r, r] -= _l2Penalty;
                for (int c = r + 1; c < p; c++) hessian[r, c] = hessian[c, r];
            }
        }

        return total;
    }

    // Breslow: every tied event uses the whole risk set. Also the Efron term when only one event is tied.
    private void AddBreslowGroup(int start, int end, double[] eta, double shift, double s0, double[] s1, double[,] s2,
        double[] mean, double[]? gradient, double[,]? hessian, ref double total)
    {
        int p = _columns;
        double logRisk = shift + Math.Log(s0);
        for (int r = 0; r < p; r++) mean[r] = s1[r] / s0;
        for (int i = start; i < end; i++)
        {
            if (_events[i] != 1)
            {
                continue;
            }

            total += eta[i] - logRisk;
            if (gradient is null)
            {
                continue;
            }

            for (int r = 0; r < p; r++)
            {
                gradient[r] += _design[i * p + r] - mean[r];
                if (hessian is null)
                {
                    continue;
                }

                for (int c = 0; c <= r; c++)
                {
                    hessian[r, c] -= s2[r, c] / s0 - mean[r] * mean[c];
                }
            }
        }
    }

    // Efron (1977): the l-th of the d tied events (l = 0..d-1) uses the risk-set sums minus l/d of the tied events'
    // sums, phi_l = S0 - (l/d) T0, psi_l = S1 - (l/d) T1, Omega_l = S2 - (l/d) T2. Its terms are
    // log L += sum_D eta - sum_l log phi_l, gradient += sum_D x - sum_l psi_l / phi_l and
    // Hessian -= sum_l (Omega_l / phi_l - psi_l psi_l^T / phi_l^2), the formulas of lifelines and R survival.
    private void AddEfronGroup(int start, int end, int tied, double[] eta, double shift, double s0, double[] s1,
        double[,] s2, double[] mean, double[]? gradient, double[,]? hessian, ref double total)
    {
        int p = _columns;
        bool derivatives = hessian is not null;
        double t0 = 0.0;
        var t1 = new double[p];
        var t2 = derivatives ? new double[p, p] : null;
        for (int i = start; i < end; i++)
        {
            if (_events[i] != 1)
            {
                continue;
            }

            double w = Math.Exp(eta[i] - shift);
            total += eta[i];
            t0 += w;
            for (int r = 0; r < p; r++)
            {
                double xr = _design[i * p + r];
                t1[r] += w * xr;
                if (gradient is not null) gradient[r] += xr;
                if (t2 is not null)
                {
                    for (int c = 0; c <= r; c++) t2[r, c] += w * xr * _design[i * p + c];
                }
            }
        }

        for (int l = 0; l < tied; l++)
        {
            double fraction = (double)l / tied;
            double phi = s0 - fraction * t0;
            total -= shift + Math.Log(phi);
            if (gradient is null)
            {
                continue;
            }

            for (int r = 0; r < p; r++) mean[r] = (s1[r] - fraction * t1[r]) / phi;
            for (int r = 0; r < p; r++)
            {
                gradient[r] -= mean[r];
                if (hessian is null || t2 is null)
                {
                    continue;
                }

                for (int c = 0; c <= r; c++)
                {
                    hessian[r, c] -= (s2[r, c] - fraction * t2[r, c]) / phi - mean[r] * mean[c];
                }
            }
        }
    }
}
