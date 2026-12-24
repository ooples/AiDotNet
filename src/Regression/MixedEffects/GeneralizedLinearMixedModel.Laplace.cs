using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression.MixedEffects;

/// <summary>
/// Laplace-approximation estimation for <see cref="GeneralizedLinearMixedModel{T}"/>.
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
/// with W the Fisher weights 1 / (phi V(mu) g'(mu)^2) at the mode. The mode is found by Fisher scoring per group, and
/// the sum over groups is maximized over beta, the lower-triangular L and (for families with a free dispersion) log phi
/// by Nelder-Mead from the PQL fit. For the Gaussian family with the identity link the integrand is exactly Gaussian,
/// so the criterion is the exact marginal likelihood and the fit is maximum likelihood.
/// </para>
/// </remarks>
public partial class GeneralizedLinearMixedModel<T>
{
    private sealed class LaplaceGroup
    {
        public LaplaceGroup(Matrix<T> x, Matrix<T> z, Vector<T> y, int q)
        {
            X = x;
            Z = z;
            Y = y;
            Mode = new Vector<T>(q);
        }

        public Matrix<T> X { get; }
        public Matrix<T> Z { get; }
        public Vector<T> Y { get; }
        public Vector<T> Mode { get; set; }
    }

    /// <summary>
    /// Maximizes the Laplace-approximated likelihood, starting from the PQL fit already stored on the model. With an L2
    /// penalty the fixed effects then minimize phi times the negative log-likelihood plus the penalty, at the variance
    /// components and the dispersion found without it.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Unpacks a parameter vector of a handful of entries (fixed effects, Cholesky factor, dispersion) and stores the fitted groups' modes.")]
    private void FitLaplace(Matrix<T> fixedX, Matrix<T> fullX, Vector<T> y, double l2)
    {
        int groupColumn = MixedModelDesign<T>.GroupColumn(_randomEffects);
        var z = MixedModelDesign<T>.RandomDesign(fullX, _randomEffects);
        var (ids, rows) = MixedModelDesign<T>.Groups(fullX, groupColumn);
        var mask = MixedModelDesign<T>.BlockMask(_randomEffects);
        int p = fixedX.Columns;
        int q = z.Columns;
        bool estimateDispersion = _options.Family is not (GLMMFamily.Binomial or GLMMFamily.Poisson or GLMMFamily.NegativeBinomial);
        var groups = rows.Select(r => new LaplaceGroup(fixedX.GetRows(r), z.GetRows(r), RegressionEngineOps.Gather(y, r), q)).ToList();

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

        // Start: PQL's beta, a Cholesky factor of its D (diagonal square roots when D is not positive definite), its phi.
        var start = new double[p + free.Count + (estimateDispersion ? 1 : 0)];
        var beta0 = _fixedEffects ?? new Vector<T>(p);
        for (int i = 0; i < p; i++)
        {
            start[i] = NumOps.ToDouble(beta0[i]);
        }

        var d0 = BuildCovariance();
        var l0 = StartingFactor(d0, q);
        for (int k = 0; k < free.Count; k++)
        {
            start[p + k] = l0[free[k].Row, free[k].Column];
        }

        if (estimateDispersion)
        {
            start[^1] = Math.Log(Math.Max(NumOps.ToDouble(_dispersion), 1e-12));
        }

        (Vector<T> Beta, Matrix<T> L, T Phi) Unpack(double[] theta)
        {
            var beta = new Vector<T>(p);
            for (int i = 0; i < p; i++)
            {
                beta[i] = NumOps.FromDouble(theta[i]);
            }

            var l = new Matrix<T>(q, q);
            for (int k = 0; k < free.Count; k++)
            {
                l[free[k].Row, free[k].Column] = NumOps.FromDouble(theta[p + k]);
            }

            T phi = estimateDispersion ? NumOps.FromDouble(Math.Exp(theta[^1])) : NumOps.One;
            return (beta, l, phi);
        }

        double Objective(double[] theta)
        {
            var (beta, l, phi) = Unpack(theta);
            double total = 0.0;
            foreach (var group in groups)
            {
                total += GroupLaplace(group, beta, l, phi, updateMode: true);
                if (double.IsNaN(total))
                {
                    return double.PositiveInfinity;
                }
            }

            return -total;
        }

        int maxEvaluations = _options.MaxIterations * Math.Max(1, start.Length) * 4;
        var best = NelderMead(Objective, start, _options.Tolerance, maxEvaluations);

        if (l2 > 0.0)
        {
            var found = best;
            double phi = NumOps.ToDouble(Unpack(found).Phi);
            double[] WithBeta(double[] beta) => beta.Concat(found.Skip(p)).ToArray();

            // The intercept is the last fixed effect and has no penalty.
            var beta = NelderMead(
                theta => (phi * Objective(WithBeta(theta))) + (0.5 * l2 * theta.Take(p - 1).Sum(b => b * b)),
                found.Take(p).ToArray(), _options.Tolerance, _options.MaxIterations * p * 4);
            best = WithBeta(beta);
        }

        // Store the optimum: beta, D = L L', phi, and each group's conditional mode u = L v.
        var (bestBeta, bestL, bestPhi) = Unpack(best);
        double logLikelihood = -Objective(best);
        _fixedEffects = bestBeta;
        _dispersion = bestPhi;
        _logLikelihood = NumOps.FromDouble(logLikelihood);
        var fit = new MixedModelFit<T>(
            bestBeta, new Matrix<T>(p, p), bestL.Multiply(bestL.Transpose()), bestPhi,
            groups.Select(g => bestL.Multiply(g.Mode)).ToArray(), _logLikelihood, 0, true);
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

    [AiDotNet.Attributes.ScalarKernel("Reads a q x q factor (q random effects, a handful) into a double array.")]
    private static double[,] StartingFactor(Matrix<T> d, int q)
    {
        var result = new double[q, q];
        Matrix<T>? factor = null;
        try
        {
            factor = new CholeskyDecomposition<T>(d).L;
        }
        catch (ArgumentException)
        {
            factor = null;
        }
        catch (InvalidOperationException)
        {
            factor = null;
        }

        for (int i = 0; i < q; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double value = factor is not null ? NumOps.ToDouble(factor[i, j]) : 0.0;
                if (factor is null && i == j)
                {
                    value = Math.Sqrt(Math.Max(NumOps.ToDouble(d[i, i]), 1e-8));
                }

                result[i, j] = double.IsNaN(value) ? (i == j ? 1e-4 : 0.0) : value;
            }
        }

        return result;
    }

    /// <summary>
    /// One group's Laplace log-likelihood at (beta, L, phi); finds the mode of v by Fisher scoring with step halving.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Fisher-scoring iterations on one group's q-dimensional mode; each step is a q x q solve on the group's matrices.")]
    private double GroupLaplace(LaplaceGroup group, Vector<T> beta, Matrix<T> l, T phi, bool updateMode)
    {
        int q = l.Rows;
        var offset = group.X.Multiply(beta);
        var zl = q == 0 ? new Matrix<T>(group.Y.Length, 0) : group.Z.Multiply(l);
        var zlt = zl.Transpose();
        var v = new Vector<T>(group.Mode);

        double Penalized(Vector<T> candidate)
        {
            var eta = q == 0 ? offset : Engine.Add(offset, zl.Multiply(candidate));
            var mu = ApplyInverseLink(eta);
            return NumOps.ToDouble(Engine.Sum(LogDensity(group.Y, mu, phi))) - 0.5 * NumOps.ToDouble(candidate.DotProduct(candidate));
        }

        Matrix<T> Information(Vector<T> candidate, out Vector<T> gradient)
        {
            var eta = q == 0 ? offset : Engine.Add(offset, zl.Multiply(candidate));
            var mu = ClampUnit(ApplyInverseLink(eta));
            var gPrime = LinkDerivative(mu);
            var variance = Engine.Multiply(VarianceFunction(mu), phi);

            // d log f / d eta = (y - mu) / (phi V g'), Fisher weight 1 / (phi V g'^2)
            var score = Engine.Divide(Engine.Subtract(group.Y, mu), Engine.Multiply(variance, gPrime));
            var weight = Engine.Reciprocal(Engine.Multiply(variance, Engine.Multiply(gPrime, gPrime)));
            gradient = Engine.Subtract(zlt.Multiply(score), candidate);
            var weighted = Engine.TensorMultiply(
                Tensor<T>.FromMatrix(zl),
                Engine.TensorBroadcastTo(new Tensor<T>(new[] { zl.Rows, 1 }, weight), new[] { zl.Rows, q })).ToMatrix();
            return zlt.Multiply(weighted).Add(Matrix<T>.CreateIdentity(q));
        }

        double current = Penalized(v);
        Matrix<T> information = Matrix<T>.CreateIdentity(q);
        if (q > 0)
        {
            for (int iteration = 0; iteration < 100; iteration++)
            {
                information = Information(v, out var gradient);
                var step = new LuDecomposition<T>(information).Solve(gradient);
                double stepSize = 1.0;
                bool moved = false;
                for (int halving = 0; halving < 30; halving++)
                {
                    var candidate = Engine.Add(v, Engine.Multiply(step, NumOps.FromDouble(stepSize)));
                    double value = Penalized(candidate);
                    if (value >= current)
                    {
                        moved = value > current;
                        v = candidate;
                        current = value;
                        break;
                    }

                    stepSize *= 0.5;
                }

                if (!moved || NumOps.ToDouble(Engine.TensorMaxValue(Engine.TensorAbs(Tensor<T>.FromVector(Engine.Multiply(step, NumOps.FromDouble(stepSize)))))) < 1e-12)
                {
                    break;
                }
            }

            information = Information(v, out _);
        }

        if (updateMode)
        {
            group.Mode = v;
        }

        double logDet = q == 0
            ? 0.0
            : NumOps.ToDouble(Engine.Sum(Engine.Log(Engine.Abs(new LuDecomposition<T>(information).U.Diagonal()))));
        return current - 0.5 * logDet;
    }

    /// <summary>
    /// Nelder-Mead simplex minimization (Nelder and Mead 1965; standard coefficients 1, 2, 0.5, 0.5), restarted once at
    /// its result so a collapsed simplex does not stop it early.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Derivative-free simplex search over a handful of parameters; every step is scalar bookkeeping on the simplex vertices.")]
    private static double[] NelderMead(Func<double[], double> f, double[] start, double tolerance, int maxEvaluations)
    {
        var x = (double[])start.Clone();
        for (int restart = 0; restart < 2; restart++)
        {
            x = NelderMeadOnce(f, x, tolerance, maxEvaluations);
        }

        return x;
    }

    [AiDotNet.Attributes.ScalarKernel("Derivative-free simplex search over a handful of parameters; every step is scalar bookkeeping on the simplex vertices.")]
    private static double[] NelderMeadOnce(Func<double[], double> f, double[] start, double tolerance, int maxEvaluations)
    {
        int n = start.Length;
        var simplex = new double[n + 1][];
        var values = new double[n + 1];
        simplex[0] = (double[])start.Clone();
        values[0] = f(simplex[0]);
        for (int i = 0; i < n; i++)
        {
            var vertex = (double[])start.Clone();
            vertex[i] += vertex[i] != 0.0 ? 0.05 * Math.Abs(vertex[i]) : 0.00025;
            simplex[i + 1] = vertex;
            values[i + 1] = f(vertex);
        }

        int evaluations = n + 1;
        while (evaluations < maxEvaluations)
        {
            var order = Enumerable.Range(0, n + 1).OrderBy(i => values[i]).ToArray();
            simplex = order.Select(i => simplex[i]).ToArray();
            values = order.Select(i => values[i]).ToArray();

            double spread = Math.Abs(values[n] - values[0]);
            double size = 0.0;
            for (int i = 1; i <= n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    size = Math.Max(size, Math.Abs(simplex[i][j] - simplex[0][j]));
                }
            }

            if (spread <= tolerance * (Math.Abs(values[0]) + tolerance) && size <= Math.Sqrt(tolerance))
            {
                break;
            }

            var centroid = new double[n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    centroid[j] += simplex[i][j] / n;
                }
            }

            double[] Along(double coefficient)
            {
                var point = new double[n];
                for (int j = 0; j < n; j++)
                {
                    point[j] = centroid[j] + coefficient * (simplex[n][j] - centroid[j]);
                }

                return point;
            }

            var reflected = Along(-1.0);
            double fr = f(reflected);
            evaluations++;
            if (fr < values[0])
            {
                var expanded = Along(-2.0);
                double fe = f(expanded);
                evaluations++;
                (simplex[n], values[n]) = fe < fr ? (expanded, fe) : (reflected, fr);
            }
            else if (fr < values[n - 1])
            {
                (simplex[n], values[n]) = (reflected, fr);
            }
            else
            {
                var contracted = fr < values[n] ? Along(-0.5) : Along(0.5);
                double fc = f(contracted);
                evaluations++;
                if (fc < Math.Min(fr, values[n]))
                {
                    (simplex[n], values[n]) = (contracted, fc);
                }
                else
                {
                    for (int i = 1; i <= n; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            simplex[i][j] = simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]);
                        }

                        values[i] = f(simplex[i]);
                        evaluations++;
                    }
                }
            }
        }

        int bestIndex = Array.IndexOf(values, values.Min());
        return simplex[bestIndex];
    }
}
