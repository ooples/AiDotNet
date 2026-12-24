using AiDotNet.Models.Options;

namespace AiDotNet.Regression.MixedEffects;

/// <summary>
/// Maximum-likelihood estimation for <see cref="GeneralizedLinearMixedModel{T}"/> with the random effects integrated out, by
/// the Laplace approximation or adaptive Gauss-Hermite quadrature.
/// </summary>
/// <remarks>
/// <para>
/// With the random effects written u_g = L v_g, v_g ~ N(0, I) and D = L L', the marginal likelihood of one group is
/// the integral over v of f(y_g | X_g beta + Z_g L v) phi(v). The Laplace approximation (Tierney and Kadane 1986; the
/// nAGQ = 1 criterion of lme4, Bates et al. 2015) expands the log integrand to second order at its mode v_hat:
/// </para>
/// <para>
/// log L_g = sum_i log f(y_i | eta_hat_i) - v_hat'v_hat / 2 - log det(I + L'Z_g' W Z_g L) / 2,
/// </para>
/// <para>
/// with W the Fisher weights 1 / (phi V(mu) g'(mu)^2) at the mode. Quadrature (Pinheiro and Bates 1995) evaluates the
/// integrand at several points around the mode, spread by the same second-order term; with one point it is the Laplace
/// approximation. The modes of all groups are found together by Fisher scoring, and the sum over groups is maximized over
/// beta, the lower-triangular L and (for families with a free dispersion) log phi by BFGS from the PQL fit. For the Gaussian
/// family with the identity link the integrand is exactly Gaussian, so the fit is maximum likelihood.
/// </para>
/// </remarks>
public partial class GeneralizedLinearMixedModel<T>
{
    /// <summary>
    /// The approximated marginal likelihood of all groups, in double precision whatever T is.
    /// </summary>
    private sealed class MarginalLikelihood
    {
        private readonly GeneralizedLinearMixedModel<double> _family;
        private readonly Matrix<double> _x;
        private readonly Matrix<double> _z;
        private readonly Vector<double> _y;
        private readonly int[][] _rows;
        private readonly int _q;
        private readonly double[][] _nodes;
        private readonly double[] _logWeights;
        // Each search for the modes starts from the last ones.
        private double[][] _modes;

        public MarginalLikelihood(
            GeneralizedLinearMixedModel<double> family, Matrix<double> x, Matrix<double> z, Vector<double> y, int[][] rows,
            int quadraturePoints)
        {
            _family = family;
            _x = x;
            _z = z;
            _y = y;
            _rows = rows;
            _q = z.Columns;
            _modes = rows.Select(_ => new double[_q]).ToArray();
            (_nodes, _logWeights) = Nodes(quadraturePoints, _q);
        }

        /// <summary>The conditional mode of v for every group at the last evaluation.</summary>
        public IReadOnlyList<double[]> Modes => _modes;

        [AiDotNet.Attributes.ScalarKernel("Sums per-row terms into one q x q system for each group (q random effects, a handful); the link and density functions run on whole vectors.")]
        public double Evaluate(Vector<double> beta, Matrix<double> factor, double phi)
        {
            int n = _y.Length;
            var offset = _x.Multiply(beta);
            var design = _q == 0 ? new Matrix<double>(n, 0) : _z.Multiply(factor);

            Vector<double> Predictor(double[][] modes)
            {
                var eta = new Vector<double>(offset);
                for (int g = 0; g < _rows.Length; g++)
                {
                    foreach (int i in _rows[g])
                    {
                        double value = offset[i];
                        for (int k = 0; k < _q; k++) value += design[i, k] * modes[g][k];
                        eta[i] = value;
                    }
                }

                return eta;
            }

            // log f(y_g | v) - v'v / 2 of every group
            double[] Heights(double[][] modes, Vector<double> eta)
            {
                var density = _family.LogDensity(_y, _family.ApplyInverseLink(eta), phi);
                var heights = new double[_rows.Length];
                for (int g = 0; g < _rows.Length; g++)
                {
                    foreach (int i in _rows[g]) heights[g] += density[i];
                    foreach (double value in modes[g]) heights[g] -= 0.5 * value * value;
                }

                return heights;
            }

            (Matrix<double>[] Information, Vector<double>[] Gradient) Derivatives(double[][] modes, Vector<double> eta)
            {
                var (score, weight) = _family.ScoreAndWeight(_y, eta, phi);
                var information = new Matrix<double>[_rows.Length];
                var gradient = new Vector<double>[_rows.Length];
                for (int g = 0; g < _rows.Length; g++)
                {
                    var matrix = Matrix<double>.CreateIdentity(_q);
                    var slope = new Vector<double>(_q);
                    for (int k = 0; k < _q; k++) slope[k] = -modes[g][k];
                    foreach (int i in _rows[g])
                    {
                        for (int k = 0; k < _q; k++)
                        {
                            slope[k] += design[i, k] * score[i];
                            for (int m = 0; m < _q; m++) matrix[k, m] += design[i, k] * weight[i] * design[i, m];
                        }
                    }

                    information[g] = matrix;
                    gradient[g] = slope;
                }

                return (information, gradient);
            }

            var current = _modes;
            var predictor = Predictor(current);
            var heights = Heights(current, predictor);
            if (heights.Any(double.IsNaN) || heights.Any(double.IsInfinity))
            {
                current = _modes = _rows.Select(_ => new double[_q]).ToArray();
                predictor = Predictor(current);
                heights = Heights(current, predictor);
            }

            var active = Enumerable.Repeat(_q > 0, _rows.Length).ToArray();
            for (int iteration = 0; iteration < 100 && active.Any(flag => flag); iteration++)
            {
                var (information, gradient) = Derivatives(current, predictor);
                var steps = new Vector<double>[_rows.Length];
                for (int g = 0; g < _rows.Length; g++)
                {
                    if (active[g] && LinearMixedModelScoring<double>.Cholesky(information[g]) is { } lower)
                    {
                        steps[g] = LinearMixedModelScoring<double>.Solve(lower, gradient[g]);
                    }
                    else
                    {
                        active[g] = false;
                        steps[g] = new Vector<double>(_q);
                    }
                }

                // A group whose integrand falls takes half the step, the others keep theirs.
                var sizes = active.Select(flag => flag ? 1.0 : 0.0).ToArray();
                for (int halving = 0; halving <= 30; halving++)
                {
                    var candidate = current
                        .Select((mode, g) => mode.Select((value, k) => value + (sizes[g] * steps[g][k])).ToArray()).ToArray();
                    var candidatePredictor = Predictor(candidate);
                    var candidateHeights = Heights(candidate, candidatePredictor);
                    bool retry = false;
                    for (int g = 0; g < _rows.Length; g++)
                    {
                        if (sizes[g] == 0.0 || candidateHeights[g] >= heights[g] - (1e-13 * (1.0 + Math.Abs(heights[g])))) continue;
                        sizes[g] = halving == 30 ? 0.0 : 0.5 * sizes[g];
                        retry = true;
                    }

                    if (retry && halving < 30) continue;
                    if (retry)
                    {
                        // Groups without any better step stay where they are.
                        candidate = current
                            .Select((mode, g) => mode.Select((value, k) => value + (sizes[g] * steps[g][k])).ToArray()).ToArray();
                        candidatePredictor = Predictor(candidate);
                        candidateHeights = Heights(candidate, candidatePredictor);
                    }

                    (current, predictor, heights) = (candidate, candidatePredictor, candidateHeights);
                    break;
                }

                for (int g = 0; g < _rows.Length; g++)
                {
                    active[g] = active[g] && steps[g].Any(value => Math.Abs(sizes[g] * value) >= 1e-11);
                }
            }

            _modes = current;
            if (_q == 0) return heights.Sum();

            var (final, _) = Derivatives(current, predictor);
            var factors = new Matrix<double>[_rows.Length];
            double total = 0.0;
            for (int g = 0; g < _rows.Length; g++)
            {
                if (LinearMixedModelScoring<double>.Cholesky(final[g]) is not { } lower) return double.NaN;
                factors[g] = lower;
                for (int k = 0; k < _q; k++) total -= Math.Log(lower[k, k]);
            }

            if (_nodes.Length == 1) return total + heights.Sum();

            // log sum_k w_k exp(h(v_k) + |x_k|^2) with v_k = mode + sqrt(2) C^-T x_k, information = C C'
            var logTerms = new double[_nodes.Length][];
            for (int node = 0; node < _nodes.Length; node++)
            {
                var x = _nodes[node];
                var points = current.Select((mode, g) =>
                {
                    var shift = LinearMixedModelScoring<double>.SolveTransposed(factors[g], new Vector<double>(x));
                    return mode.Select((value, k) => value + (Math.Sqrt(2.0) * shift[k])).ToArray();
                }).ToArray();
                double logWeight = _logWeights[node] + x.Sum(value => value * value);
                logTerms[node] = Heights(points, Predictor(points)).Select(height => height + logWeight).ToArray();
            }

            for (int g = 0; g < _rows.Length; g++)
            {
                double largest = logTerms.Max(terms => terms[g]);
                total += largest + Math.Log(logTerms.Sum(terms => Math.Exp(terms[g] - largest)));
            }

            return total;
        }

        /// <summary>
        /// The points of the q-dimensional Gauss-Hermite rule and the logarithms of their weights divided by pi^(q/2).
        /// </summary>
        [AiDotNet.Attributes.ScalarKernel("Finds the few roots of one Hermite polynomial.")]
        private static (double[][] Nodes, double[] LogWeights) Nodes(int count, int q)
        {
            var roots = new double[count];
            var logs = new double[count];
            for (int i = 0; i < count; i++)
            {
                roots[i] = Root(count, i);
                double below = Hermite(count - 1, roots[i]);
                logs[i] = Math.Log(1.0 / (count * below * below));
            }

            double[][] nodes = { Array.Empty<double>() };
            double[] weights = { 0.0 };
            for (int k = 0; k < q; k++)
            {
                var previous = weights;
                nodes = nodes.SelectMany(node => roots.Select(root => node.Concat(new[] { root }).ToArray())).ToArray();
                weights = previous.SelectMany(weight => logs.Select(log => weight + log)).ToArray();
            }

            return (nodes, weights);
        }

        // The Hermite polynomial that is orthonormal for exp(-x^2) / sqrt(pi).
        private static double Hermite(int degree, double x)
        {
            double previous = 0.0, value = 1.0;
            for (int k = 1; k <= degree; k++)
            {
                (previous, value) = (value, (Math.Sqrt(2.0 / k) * x * value) - (Math.Sqrt((k - 1.0) / k) * previous));
            }

            return value;
        }

        private static double Root(int count, int index)
        {
            // Every root lies within +-sqrt(2 n + 1), and neighbours are at least about pi / sqrt(2 n + 1) apart.
            double limit = Math.Sqrt((2.0 * count) + 1.0);
            double step = 0.2 / limit;
            int found = -1;
            for (double left = -limit - (0.5 * step); ; left += step)
            {
                double right = left + step;
                if (Math.Sign(Hermite(count, left)) == Math.Sign(Hermite(count, right))) continue;
                if (++found < index) continue;
                for (int i = 0; i < 100; i++)
                {
                    double middle = 0.5 * (left + right);
                    if (Math.Sign(Hermite(count, middle)) == Math.Sign(Hermite(count, left))) left = middle; else right = middle;
                }

                return 0.5 * (left + right);
            }
        }
    }

    /// <summary>
    /// d log f / d eta = (y - mu) / (phi V g') and the Fisher weight 1 / (phi V g'^2) of every observation.
    /// </summary>
    private (Vector<T> Score, Vector<T> Weight) ScoreAndWeight(Vector<T> y, Vector<T> eta, T phi)
    {
        var mu = ClampUnit(ApplyInverseLink(eta));
        var gPrime = LinkDerivative(mu);
        var spread = Engine.Multiply(Engine.Multiply(VarianceFunction(mu), phi), gPrime);
        return (Engine.Divide(Engine.Subtract(y, mu), spread), Engine.Reciprocal(Engine.Multiply(spread, gPrime)));
    }

    /// <summary>
    /// Maximizes the marginal likelihood, starting from the PQL fit already stored on the model. With an L2
    /// penalty the fixed effects then minimize phi times the negative log-likelihood plus the penalty, at the variance
    /// components and the dispersion found without it.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Unpacks a parameter vector of a handful of entries (fixed effects, Cholesky factor, dispersion) and stores the fitted groups' modes.")]
    private void FitMarginalLikelihood(Matrix<T> fixedX, Matrix<T> fullX, Vector<T> y, double l2, int quadraturePoints)
    {
        int groupColumn = MixedModelDesign<T>.GroupColumn(_randomEffects);
        var z = MixedModelDesign<T>.RandomDesign(fullX, _randomEffects);
        var (ids, rows) = MixedModelDesign<T>.Groups(fullX, groupColumn);
        var mask = MixedModelDesign<T>.BlockMask(_randomEffects);
        int p = fixedX.Columns;
        int q = z.Columns;
        if (q * Math.Log(quadraturePoints) > Math.Log(100_000.0))
        {
            throw new ArgumentException(
                $"{quadraturePoints} quadrature points for each of {q} random effects are more than 100000 combinations. Set " +
                $"{nameof(GLMMOptions<T>.QuadraturePoints)} lower or use {nameof(GLMMEstimationMethod)}." +
                $"{nameof(GLMMEstimationMethod.Laplace)}.");
        }

        bool estimateDispersion = _options.Family is not (GLMMFamily.Binomial or GLMMFamily.Poisson or GLMMFamily.NegativeBinomial);
        var family = new GeneralizedLinearMixedModel<double>(new GLMMOptions<double>
        {
            Family = _options.Family, LinkFunction = _options.LinkFunction,
            NegBinomialTheta = NumOps.ToDouble(_options.NegBinomialTheta),
        });
        var likelihood = new MarginalLikelihood(
            family, Tensor<T>.FromMatrix(fixedX).Cast<double>().ToMatrix(), Tensor<T>.FromMatrix(z).Cast<double>().ToMatrix(),
            y.AsTensor().Cast<double>().ToVector(), rows, quadraturePoints);

        // Lower-triangular entries of L that the block structure leaves free (terms on the same factor are independent).
        var free = new List<(int Row, int Column)>();
        for (int i = 0; i < q; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                if (NumOps.ToDouble(mask[i, j]) != 0.0)
                {
                    free.Add((i, j));
                }
            }
        }

        // Start: PQL's beta, a Cholesky factor of its D, its phi. A standard deviation of zero is a stationary point of the
        // likelihood, so the search starts off it.
        var start = new double[p + free.Count + (estimateDispersion ? 1 : 0)];
        var beta0 = _fixedEffects ?? new Vector<T>(p);
        for (int i = 0; i < p; i++)
        {
            start[i] = NumOps.ToDouble(beta0[i]);
        }

        var d0 = Tensor<T>.FromMatrix(BuildCovariance()).Cast<double>().ToMatrix();
        for (int i = 0; i < q; i++) d0[i, i] += 1e-3;
        var l0 = LinearMixedModelScoring<double>.Cholesky(d0) ?? Matrix<double>.CreateIdentity(q);
        for (int k = 0; k < free.Count; k++)
        {
            start[p + k] = l0[free[k].Row, free[k].Column];
        }

        if (estimateDispersion)
        {
            start[^1] = Math.Log(Math.Max(NumOps.ToDouble(_dispersion), 1e-12));
        }

        (Vector<double> Beta, Matrix<double> L, double Phi) Unpack(double[] theta)
        {
            var l = new Matrix<double>(q, q);
            for (int k = 0; k < free.Count; k++)
            {
                l[free[k].Row, free[k].Column] = theta[p + k];
            }

            return (new Vector<double>(theta.Take(p).ToArray()), l, estimateDispersion ? Math.Exp(theta[^1]) : 1.0);
        }

        double Objective(double[] theta)
        {
            var (beta, l, phi) = Unpack(theta);
            double value = -likelihood.Evaluate(beta, l, phi);
            return double.IsNaN(value) ? double.PositiveInfinity : value;
        }

        var best = Minimize(Objective, start, _options.Tolerance, _options.MaxIterations);
        if (l2 > 0.0)
        {
            var found = best;
            double phi = Unpack(found).Phi;
            double[] WithBeta(double[] beta) => beta.Concat(found.Skip(p)).ToArray();

            // The intercept is the last fixed effect and has no penalty.
            best = WithBeta(Minimize(
                theta => (phi * Objective(WithBeta(theta))) + (0.5 * l2 * theta.Take(p - 1).Sum(b => b * b)),
                found.Take(p).ToArray(), _options.Tolerance, _options.MaxIterations));
        }

        // Store the optimum: beta, D = L L', phi, and each group's conditional mode u = L v.
        var (bestBeta, bestL, bestPhi) = Unpack(best);
        double logLikelihood = -Objective(best);
        _fixedEffects = bestBeta.AsTensor().Cast<T>().ToVector();
        _dispersion = NumOps.FromDouble(bestPhi);
        _logLikelihood = NumOps.FromDouble(logLikelihood);
        var fit = new MixedModelFit<T>(
            _fixedEffects, new Matrix<T>(p, p),
            Tensor<double>.FromMatrix(bestL.Multiply(bestL.Transpose())).Cast<T>().ToMatrix(), _dispersion,
            likelihood.Modes.Select(v => bestL.Multiply(new Vector<double>(v)).AsTensor().Cast<T>().ToVector()).ToArray(),
            _logLikelihood, 0, true);
        MixedModelDesign<T>.Distribute(_randomEffects, fit, ids);
    }

    /// <summary>
    /// The random-effect covariance assembled from the terms' blocks.
    /// </summary>
    private Matrix<T> BuildCovariance()
    {
        int q = _randomEffects.Sum(e => e.Dimension);
        var d = new Matrix<T>(q, q);
        int offset = 0;
        foreach (var effect in _randomEffects)
        {
            int dim = effect.Dimension;
            if (effect.CovarianceMatrix is not null && effect.CovarianceMatrix.Rows == dim)
            {
                d.SetSubMatrix(offset, offset, effect.CovarianceMatrix);
            }

            offset += dim;
        }

        return d;
    }

    /// <summary>
    /// BFGS (Nocedal and Wright 2006, algorithm 6.1) with central differences and a backtracking line search. It stops after
    /// a step that promised less than a hundredth of <paramref name="tolerance"/>, relative to the value.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Quasi-Newton steps over a handful of parameters; the cost is in the function, not in the updates.")]
    private static double[] Minimize(Func<double[], double> f, double[] start, double tolerance, int maxIterations)
    {
        int n = start.Length;
        var x = (double[])start.Clone();
        double value = f(x);

        (double[] Gradient, double[] Curvature) Slopes(double[] at, double center)
        {
            var gradient = new double[n];
            var curvature = new double[n];
            for (int j = 0; j < n; j++)
            {
                double width = 6e-6 * Math.Max(1.0, Math.Abs(at[j]));
                var probe = (double[])at.Clone();
                probe[j] = at[j] + width;
                double above = f(probe);
                probe[j] = at[j] - width;
                double below = f(probe);
                gradient[j] = (above - below) / (2.0 * width);
                curvature[j] = (above + below - (2.0 * center)) / (width * width);
            }

            return (gradient, curvature);
        }

        var (slope, bend) = Slopes(x, value);
        double[,] Scaled()
        {
            var inverse = new double[n, n];
            for (int j = 0; j < n; j++) inverse[j, j] = bend[j] > 0.1 ? 1.0 / bend[j] : 1.0 / Math.Max(1.0, Math.Abs(slope[j]));
            return inverse;
        }

        var h = Scaled();
        bool fresh = true;
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            var direction = new double[n];
            double descent = 0.0;
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) direction[i] -= h[i, j] * slope[j];
                descent += direction[i] * slope[i];
            }

            var next = x;
            double nextValue = double.PositiveInfinity;
            double size = 1.0;
            // Rounding hides smaller changes of the value.
            double noise = 1e-14 * (1.0 + Math.Abs(value));
            for (int halving = 0; descent < 0.0 && halving < 50; halving++, size *= 0.5)
            {
                next = x.Select((entry, j) => entry + (size * direction[j])).ToArray();
                nextValue = f(next);
                if (nextValue <= value + (1e-4 * size * descent) + noise) break;
                nextValue = double.PositiveInfinity;
            }

            if (double.IsInfinity(nextValue))
            {
                if (fresh) break;
                (h, fresh) = (Scaled(), true);
                continue;
            }

            var (nextSlope, nextBend) = Slopes(next, nextValue);
            var moved = next.Select((entry, j) => entry - x[j]).ToArray();
            var turned = nextSlope.Select((entry, j) => entry - slope[j]).ToArray();
            (x, value, slope, bend) = (next, nextValue, nextSlope, nextBend);
            if (-0.5 * descent <= Math.Max(0.01 * tolerance, 1e-14) * (1.0 + Math.Abs(value))) break;

            double product = moved.Zip(turned, (a, b) => a * b).Sum();
            if (product <= 1e-12 * Math.Sqrt(moved.Sum(a => a * a) * turned.Sum(b => b * b))) continue;
            fresh = false;
            var hy = new double[n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) hy[i] += h[i, j] * turned[j];
            }

            double scale = (product + turned.Zip(hy, (a, b) => a * b).Sum()) / (product * product);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) h[i, j] += (scale * moved[i] * moved[j]) - (((hy[i] * moved[j]) + (moved[i] * hy[j])) / product);
            }
        }

        return x;
    }
}
