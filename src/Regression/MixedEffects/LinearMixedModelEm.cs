using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression.MixedEffects;

/// <summary>
/// How the random-effect covariance matrix D is constrained in the M-step.
/// </summary>
internal enum MixedModelCovarianceForm
{
    /// <summary>Every variance and covariance is free.</summary>
    Unstructured,

    /// <summary>Independent effects: the off-diagonal covariances are zero.</summary>
    Diagonal,

    /// <summary>One common variance, no covariances.</summary>
    Identity,

    /// <summary>One common variance and one common covariance.</summary>
    CompoundSymmetry
}

/// <summary>
/// One group's block of a linear mixed model: y_g = X_g beta + Z_g u_g + e_g.
/// </summary>
/// <remarks>
/// Only the cross-products enter the estimating equations, so they are formed once here.
/// </remarks>
internal sealed class MixedModelGroup<T>
{
    public MixedModelGroup(Matrix<T> x, Matrix<T> z, Vector<T> y, bool hasRandomEffects = true)
    {
        HasRandomEffects = hasRandomEffects;
        var xt = x.Transpose();
        var zt = z.Transpose();
        Count = y.Length;
        XtX = xt.Multiply(x);
        XtY = xt.Multiply(y);
        ZtZ = zt.Multiply(z);
        ZtX = zt.Multiply(x);
        ZtY = zt.Multiply(y);
        YtY = y.DotProduct(y);
    }

    public int Count { get; }

    /// <summary>
    /// False for a group that enters the fixed-effects fit only (its Z is zero and it does not inform D).
    /// </summary>
    public bool HasRandomEffects { get; }
    public Matrix<T> XtX { get; }
    public Vector<T> XtY { get; }
    public Matrix<T> ZtZ { get; }
    public Matrix<T> ZtX { get; }
    public Vector<T> ZtY { get; }
    public T YtY { get; }
}

/// <summary>
/// The fitted parameters of a linear mixed model.
/// </summary>
internal sealed class MixedModelFit<T>
{
    public MixedModelFit(Vector<T> beta, Matrix<T> betaCovariance, Matrix<T> d, T sigma2, Vector<T>[] blups, T logLikelihood,
        int iterations, bool converged, Matrix<T>? bread = null)
    {
        Bread = bread ?? betaCovariance;
        BetaCovariance = betaCovariance;
        Beta = beta;
        D = d;
        Sigma2 = sigma2;
        Blups = blups;
        LogLikelihood = logLikelihood;
        Iterations = iterations;
        Converged = converged;
    }

    /// <summary>Generalized-least-squares fixed effects at the fitted variance components.</summary>
    public Vector<T> Beta { get; }

    /// <summary>
    /// Covariance of the fixed effects, (sum X_g' V_g^-1 X_g)^-1 without a penalty. Empty with an L1 penalty, whose
    /// estimates have no such covariance.
    /// </summary>
    public Matrix<T> BetaCovariance { get; }

    /// <summary>The change of the fixed effects with their score, the outer factor of the robust covariance.</summary>
    public Matrix<T> Bread { get; }

    /// <summary>Random-effect covariance matrix.</summary>
    public Matrix<T> D { get; }

    /// <summary>Residual variance.</summary>
    public T Sigma2 { get; }

    /// <summary>Best linear unbiased predictor E[u_g | y] of every group, in group order.</summary>
    public Vector<T>[] Blups { get; }

    /// <summary>Log-likelihood (ML) or restricted log-likelihood (REML) at the fitted parameters.</summary>
    public T LogLikelihood { get; }

    public int Iterations { get; }

    public bool Converged { get; }
}

/// <summary>
/// Maximum-likelihood and restricted-maximum-likelihood estimation of a linear mixed model with one
/// grouping factor, by scoring (<see cref="LinearMixedModelScoring{T}"/>) or by the EM algorithm of Laird and Ware (1982)
/// and Laird, Lange and Stram (1987).
/// </summary>
/// <remarks>
/// <para>
/// Model: y_g = X_g beta + Z_g u_g + e_g, u_g ~ N(0, D), e_g ~ N(0, sigma2 I), independent over groups,
/// so V_g = Z_g D Z_g' + sigma2 I. With the random effects treated as missing data, one EM step at the
/// current (D, sigma2) is:
/// </para>
/// <list type="bullet">
/// <item>beta = (sum X_g' V_g^-1 X_g)^-1 sum X_g' V_g^-1 y_g (generalized least squares);</item>
/// <item>u_g = D Z_g' V_g^-1 r_g with r_g = y_g - X_g beta (the BLUP), and its conditional covariance
/// D - D Z_g' V_g^-1 Z_g D; under REML beta is integrated out as well, which adds
/// D Z_g' V_g^-1 X_g A X_g' V_g^-1 Z_g D with A = (sum X_g' V_g^-1 X_g)^-1;</item>
/// <item>D = mean over groups of (u_g u_g' + Cov(u_g | y));</item>
/// <item>sigma2 = sum over groups of (|r_g - Z_g u_g|^2 + sigma2 n_g - sigma2^2 tr P_gg) / N, where P_gg is
/// V_g^-1 for ML and V_g^-1 - V_g^-1 X_g A X_g' V_g^-1 for REML.</item>
/// </list>
/// <para>
/// Each EM step cannot decrease the (restricted) likelihood, so the iteration stops when the likelihood
/// changes by less than the tolerance. V_g^-1 is never formed: with K_g = D (sigma2 I + Z_g'Z_g D)^-1,
/// V_g^-1 = (I - Z_g K_g Z_g') / sigma2, so every quantity above needs only the group's cross-products and a
/// q x q solve.
/// </para>
/// </remarks>
internal static class LinearMixedModelEm<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Fits the model.
    /// </summary>
    /// <param name="groups">The groups' blocks; every group has the same p fixed and q random columns.</param>
    /// <param name="p">Number of fixed-effect columns.</param>
    /// <param name="q">Number of random-effect columns.</param>
    /// <param name="reml">True for restricted maximum likelihood, false for maximum likelihood.</param>
    /// <param name="form">Constraint on D.</param>
    /// <param name="estimateSigma2">False holds the residual variance at <paramref name="sigma2"/> (a GLMM whose family
    /// fixes the dispersion); true estimates it.</param>
    /// <param name="sigma2">Starting (or, when held, the fixed) residual variance.</param>
    /// <param name="d">Starting random-effect covariance.</param>
    /// <param name="maxIterations">Maximum number of steps.</param>
    /// <param name="tolerance">Stop when the (restricted) log-likelihood changes by less than this.</param>
    /// <param name="blockMask">Optional 0/1 mask applied to D after each M-step: separate random-effect terms on the same
    /// grouping factor are independent, so the covariances between their blocks stay zero.</param>
    /// <param name="optimizer">The algorithm. EM needs many more steps near the maximum than the others.</param>
    /// <param name="bounded">False lets variances become negative as long as the marginal covariance stays positive; EM
    /// cannot do that.</param>
    /// <param name="useSvd">See <see cref="InvertPrecision"/>.</param>
    [AiDotNet.Attributes.ScalarKernel("Iterates over EM steps and, within a step, over groups; each group contributes one q x q solve and a few small matrix products on its own cross-products, with no element-wise array loop to vectorize.")]
    public static MixedModelFit<T> Fit(
        IReadOnlyList<MixedModelGroup<T>> groups, int p, int q, bool reml, MixedModelCovarianceForm form,
        bool estimateSigma2, T sigma2, Matrix<T> d, int maxIterations, double tolerance,
        Matrix<T>? blockMask = null, MixedEffectsOptimizer optimizer = MixedEffectsOptimizer.NewtonRaphson, bool bounded = true,
        bool useSvd = true)
    {
        int totalCount = groups.Sum(g => g.Count);
        int effectGroups = Math.Max(1, groups.Count(g => g.HasRandomEffects));

        if (q == 0)
        {
            // No random effects: V = sigma2 I, so beta is least squares whatever sigma2 is, and sigma2 has its closed
            // form RSS / N (ML) or RSS / (N - rank X) (REML). No iteration is needed, and none is attempted, because an
            // exact fit (RSS = 0) has sigma2 = 0 on the boundary where V is singular.
            var ols = Evaluate(groups, p, q, reml, NumOps.One, d, useSvd: useSvd);
            T rss = NumOps.Zero;
            foreach (var group in groups)
            {
                rss = NumOps.Add(rss, NumOps.Add(NumOps.Subtract(group.YtY,
                    NumOps.Multiply(NumOps.FromDouble(2.0), ols.Beta.DotProduct(group.XtY))), ols.Beta.DotProduct(group.XtX.Multiply(ols.Beta))));
            }

            int rank = new SvdDecomposition<T>(ols.BetaCovariance).Rank;
            T residualVariance = estimateSigma2
                ? NumOps.Divide(MathHelper.Max(rss, NumOps.Zero), NumOps.FromDouble(Math.Max(1, reml ? totalCount - rank : totalCount)))
                : sigma2;
            return new MixedModelFit<T>(ols.Beta, ols.BetaCovariance.Multiply(residualVariance), d, residualVariance, ols.Blups,
                ols.LogLikelihood, 0, true);
        }

        if (optimizer != MixedEffectsOptimizer.EM)
        {
            double start = NumOps.ToDouble(sigma2);
            var scoring = new LinearMixedModelScoring<T>(groups, p, q, reml, estimateSigma2 ? null : start, useSvd);
            var (scale, components, steps, reached) = scoring.Fit(
                d, start, form, blockMask, optimizer == MixedEffectsOptimizer.NewtonRaphson, bounded, maxIterations, tolerance);
            return At(groups, p, q, reml, estimateSigma2 ? NumOps.FromDouble(scale) : sigma2,
                Tensor<double>.FromMatrix(components).Cast<T>().ToMatrix(), steps, reached, useSvd);
        }

        if (!bounded)
        {
            throw new NotSupportedException(
                $"The EM algorithm keeps variances positive. Use {nameof(MixedEffectsOptimizer)}." +
                $"{nameof(MixedEffectsOptimizer.NewtonRaphson)} or {nameof(MixedEffectsOptimizer.FisherScoring)} for components " +
                "without that bound.");
        }

        double previous = double.NegativeInfinity;
        Step step = Evaluate(groups, p, q, reml, sigma2, d, useSvd: useSvd);
        int iteration = 0;
        bool converged = false;
        while (iteration < maxIterations)
        {
            double current = NumOps.ToDouble(step.LogLikelihood);
            if (Math.Abs(current - previous) < tolerance)
            {
                converged = true;
                break;
            }

            previous = current;
            iteration++;

            if (estimateSigma2)
            {
                sigma2 = NumOps.Divide(step.ResidualExpectation, NumOps.FromDouble(totalCount));
            }

            d = Constrain(step.EffectExpectation.Multiply(NumOps.FromDouble(1.0 / effectGroups)), form);
            if (blockMask is not null && q > 0)
            {
                d = AiDotNetEngine.Current.TensorMultiply(Tensor<T>.FromMatrix(d), Tensor<T>.FromMatrix(blockMask)).ToMatrix();
            }
            step = Evaluate(groups, p, q, reml, sigma2, d, useSvd: useSvd);
        }

        return new MixedModelFit<T>(step.Beta, step.BetaCovariance, d, sigma2, step.Blups, step.LogLikelihood, iteration, converged);
    }

    /// <summary>The fixed effects, their covariance and the random effects at given variance components.</summary>
    public static MixedModelFit<T> At(
        IReadOnlyList<MixedModelGroup<T>> groups, int p, int q, bool reml, T sigma2, Matrix<T> d, int iterations = 0,
        bool converged = true, bool useSvd = true)
    {
        var step = Evaluate(groups, p, q, reml, sigma2, d, useSvd: useSvd);
        return new MixedModelFit<T>(step.Beta, step.BetaCovariance, d, sigma2, step.Blups, step.LogLikelihood, iterations, converged);
    }

    /// <summary>
    /// The inverse of sum X_g' V_g^-1 X_g, its rank and the logarithm of its determinant.
    /// </summary>
    /// <param name="useSvd">
    /// True uses the pseudo-inverse: with collinear fixed-effect columns the matrix is singular, and the minimum-norm
    /// solution is the one least squares gives (the predictions are unique even when the coefficients are not). The
    /// determinant is then the product of the singular values above the rank cutoff. False uses the Cholesky factor, which is
    /// faster and refuses collinear columns.
    /// </param>
    public static (Matrix<T> Inverse, int Rank, double LogDeterminant) InvertPrecision(Matrix<T> precision, bool useSvd)
    {
        int p = precision.Rows;
        if (p == 0) return (new Matrix<T>(0, 0), 0, 0.0);
        var engine = AiDotNetEngine.Current;
        if (useSvd)
        {
            var svd = new SvdDecomposition<T>(precision);
            int rank = svd.Rank;
            return (svd.Invert(), rank, rank == 0 ? 0.0 : NumOps.ToDouble(engine.Sum(engine.Log(svd.S.GetSubVector(0, rank)))));
        }

        var pivots = precision.Diagonal();
        CholeskyDecomposition<T>? cholesky = null;
        try
        {
            cholesky = new CholeskyDecomposition<T>(precision);
        }
        catch (ArgumentException)
        {
            // Reported below, together with factors that only rounding kept positive.
        }

        double smallest = typeof(T) == typeof(float) ? 1e-6 : 1e-12;
        if (cholesky is null || Enumerable.Range(0, p).Any(i =>
            !(NumOps.ToDouble(cholesky.L[i, i]) * NumOps.ToDouble(cholesky.L[i, i]) > smallest * NumOps.ToDouble(pivots[i]))))
        {
            throw new InvalidOperationException(
                "Fixed-effect columns are combinations of others, so the Cholesky factorization fails. Set UseSVD to true or " +
                "remove those columns.");
        }

        return (cholesky.Invert(), p, 2.0 * NumOps.ToDouble(engine.Sum(engine.Log(cholesky.L.Diagonal()))));
    }

    /// <summary>
    /// The fixed effects that minimize sigma2 / 2 sum r_g' V_g^-1 r_g + l1 sum |b_j| + l2 / 2 sum b_j^2 at the variance
    /// components of <paramref name="fit"/>, with r = y - X b, and the random effects that go with them.
    /// </summary>
    /// <remarks>
    /// Holding the variance components at their unpenalized estimates is what statsmodels' MixedLM.fit_regularized does;
    /// its weight for a coefficient is 2 l1 / sigma2 here. Without random effects this is penalized least squares.
    /// </remarks>
    /// <param name="intercept">The column that has no penalty, or null.</param>
    public static MixedModelFit<T> Penalize(
        IReadOnlyList<MixedModelGroup<T>> groups, MixedModelFit<T> fit, bool reml, int? intercept, double l1, double l2)
    {
        PenalizedLeastSquares.RequirePenalty(l1, nameof(l1));
        PenalizedLeastSquares.RequirePenalty(l2, nameof(l2));
        int p = fit.Beta.Length;
        int q = fit.D.Rows;
        if ((l1 == 0.0 && l2 == 0.0) || p == 0) return fit;

        // Without random effects V is sigma2 I, and the solution does not depend on sigma2, which may be zero.
        T variance = q == 0 ? NumOps.One : fit.Sigma2;
        var step = Evaluate(groups, p, q, reml, variance, fit.D);
        double scale = NumOps.ToDouble(variance);
        var gram = Tensor<T>.FromMatrix(step.Precision).Cast<double>().ToMatrix().Multiply(scale);
        var right = step.Right.AsTensor().Cast<double>().ToVector().Multiply(scale);

        // The intercept that fits best for given slopes is put into the system, which leaves the penalized slopes.
        int[] slopes = Enumerable.Range(0, p).Where(j => j != intercept).ToArray();
        double pivot = intercept is int free ? gram[free, free] : 0.0;
        double Reduced(double entry, int row, double other)
            => intercept is int column && pivot > 0.0 ? entry - (gram[row, column] * other / pivot) : entry;
        var reduced = new Matrix<double>(slopes.Length, slopes.Length);
        var reducedRight = new Vector<double>(slopes.Length);
        for (int i = 0; i < slopes.Length; i++)
        {
            reducedRight[i] = Reduced(right[slopes[i]], slopes[i], intercept is int own ? right[own] : 0.0);
            for (int j = 0; j < slopes.Length; j++)
            {
                reduced[i, j] = Reduced(
                    gram[slopes[i], slopes[j]], slopes[i], intercept is int column ? gram[column, slopes[j]] : 0.0);
            }
        }

        // G = R'R and h = R'z make the quadratic a sum of squares, |z - R b|^2 / 2 up to a constant.
        var beta = new Vector<double>(p);
        if (slopes.Length > 0)
        {
            var svd = new SvdDecomposition<double>(reduced);
            var root = new Matrix<double>(slopes.Length, slopes.Length);
            var target = new Vector<double>(slopes.Length);
            for (int k = 0; k < svd.Rank; k++)
            {
                double size = Math.Sqrt(svd.S[k]);
                for (int j = 0; j < slopes.Length; j++)
                {
                    root[k, j] = size * svd.Vt[k, j];
                    target[k] += svd.U[j, k] * reducedRight[j] / size;
                }
            }

            var solution = PenalizedLeastSquares.Fit(
                root, target, fitIntercept: false, l1, l2, maxIterations: 100_000, tolerance: 1e-12).Coefficients;
            for (int j = 0; j < slopes.Length; j++) beta[slopes[j]] = solution[j];
        }

        if (intercept is int constant && pivot > 0.0)
        {
            beta[constant] = (right[constant] - slopes.Sum(j => gram[constant, j] * beta[j])) / pivot;
        }

        // Var(b) = sigma2 K G K with K = (G + l2 I)^-1, where l2 I leaves the intercept out. An L1 penalty has no counterpart.
        var covariance = new Matrix<T>(0, 0);
        var bread = covariance;
        if (l1 == 0.0)
        {
            var penalized = new Matrix<double>(p, p);
            for (int i = 0; i < p; i++)
            {
                for (int j = 0; j < p; j++) penalized[i, j] = gram[i, j] + (i == j && i != intercept ? l2 : 0.0);
            }

            var inverse = new SvdDecomposition<double>(penalized).Invert();
            double sigma2 = NumOps.ToDouble(fit.Sigma2);
            bread = ToT(inverse.Multiply(sigma2));
            covariance = ToT(inverse.Multiply(gram).Multiply(inverse).Multiply(sigma2));
        }

        var fixedEffects = beta.AsTensor().Cast<T>().ToVector();
        var atSolution = Evaluate(groups, p, q, reml, variance, fit.D, fixedEffects);
        return new MixedModelFit<T>(
            fixedEffects, covariance, fit.D, fit.Sigma2, atSolution.Blups, atSolution.LogLikelihood, fit.Iterations,
            fit.Converged, bread);

        static Matrix<T> ToT(Matrix<double> values) => Tensor<double>.FromMatrix(values).Cast<T>().ToMatrix();
    }

    /// <summary>
    /// The robust ("sandwich") covariance of the fixed effects, A (sum_g s_g s_g') A with A = (sum X_g' V_g^-1 X_g)^-1
    /// and the group scores s_g = X_g' V_g^-1 r_g (Liang and Zeger 1986). It stays valid when the assumed covariance V
    /// is wrong, given enough groups. This is SAS PROC MIXED's EMPIRICAL option, clubSandwich's CR0.
    /// </summary>
    /// <param name="groups">The independent groups. Without random effects these are the single rows.</param>
    /// <param name="fit">The fitted model.</param>
    public static Matrix<T> RobustCovariance(IEnumerable<MixedModelGroup<T>> groups, MixedModelFit<T> fit)
    {
        var a = fit.Bread;
        // An exact fit has no residuals, so every score is zero (and V is singular).
        if (!NumOps.GreaterThan(fit.Sigma2, NumOps.Zero)) return fit.BetaCovariance;
        int q = fit.D.Rows;
        var identity = Matrix<T>.CreateIdentity(q).Multiply(fit.Sigma2);
        var middle = new Matrix<T>(a.Rows, a.Rows);
        foreach (var group in groups)
        {
            var score = group.XtY.Subtract(group.XtX.Multiply(fit.Beta));
            if (q > 0 && group.HasRandomEffects)
            {
                var k = fit.D.Multiply(identity.Add(group.ZtZ.Multiply(fit.D)).Inverse());
                score = score.Subtract(group.ZtX.Transpose().Multiply(k.Multiply(group.ZtY.Subtract(group.ZtX.Multiply(fit.Beta)))));
            }
            middle = middle.Add(Outer(score));
        }

        // The scores above lack their factor 1 / sigma^2. A carries a factor sigma^2, so dividing each A once keeps
        // every number within range where 1 / sigma^4 would overflow or vanish.
        var unscaled = AiDotNetEngine.Current.TensorDivideScalar(Tensor<T>.FromMatrix(a), fit.Sigma2).ToMatrix();
        return unscaled.Multiply(middle).Multiply(unscaled);
    }

    /// <summary>
    /// The marginal (restricted, when <paramref name="reml"/>) log-likelihood of the groups at the variance components
    /// (<paramref name="sigma2"/>, <paramref name="d"/>): log N(y | X beta, V) with V_g = Z_g D Z_g' + sigma2 I, plus the
    /// REML term for the integrated fixed effects. The fixed effects are <paramref name="beta"/> when given (a fitted
    /// model evaluated on other data keeps its own coefficients), otherwise their generalized-least-squares value on
    /// these groups.
    /// </summary>
    public static T LogLikelihood(IReadOnlyList<MixedModelGroup<T>> groups, int p, int q, bool reml, T sigma2, Matrix<T> d,
        Vector<T>? beta = null)
        => Evaluate(groups, p, q, reml, sigma2, d, beta).LogLikelihood;

    /// <summary>
    /// The E-step quantities and the (restricted) log-likelihood at one (sigma2, D).
    /// </summary>
    private sealed class Step
    {
        public Vector<T> Beta = new Vector<T>(0);
        public Matrix<T> BetaCovariance = new Matrix<T>(0, 0);
        // sum X_g' V_g^-1 X_g and sum X_g' V_g^-1 y_g
        public Matrix<T> Precision = new Matrix<T>(0, 0);
        public Vector<T> Right = new Vector<T>(0);
        public Vector<T>[] Blups = Array.Empty<Vector<T>>();
        public Matrix<T> EffectExpectation = new Matrix<T>(0, 0);
        public T ResidualExpectation = MathHelper.GetNumericOperations<T>().Zero;
        public T LogLikelihood = MathHelper.GetNumericOperations<T>().Zero;
    }

    [AiDotNet.Attributes.ScalarKernel("Loops over groups; each group contributes one q x q solve and a few small matrix products on its own cross-products, with no element-wise array loop to vectorize.")]
    private static Step Evaluate(IReadOnlyList<MixedModelGroup<T>> groups, int p, int q, bool reml, T sigma2, Matrix<T> d,
        Vector<T>? fixedBeta = null, bool useSvd = true)
    {
        T inverseSigma2 = NumOps.Divide(NumOps.One, sigma2);
        var identityQ = Matrix<T>.CreateIdentity(q);
        var ks = new Matrix<T>[groups.Count];
        var xvx = new Matrix<T>(p, p);
        var xvy = new Vector<T>(p);
        double logDetV = 0.0;

        // GLS for beta: X'V^-1X = (X'X - X'Z K Z'X) / sigma2, X'V^-1y = (X'y - X'Z K Z'y) / sigma2.
        for (int g = 0; g < groups.Count; g++)
        {
            var group = groups[g];
            var inner = identityQ.Multiply(sigma2).Add(group.ZtZ.Multiply(d));
            var k = q == 0 ? new Matrix<T>(0, 0) : d.Multiply(inner.Inverse());
            ks[g] = k;
            var xtz = group.ZtX.Transpose();
            xvx = xvx.Add(group.XtX.Subtract(xtz.Multiply(k).Multiply(group.ZtX)).Multiply(inverseSigma2));
            xvy = xvy.Add(group.XtY.Subtract(xtz.Multiply(k.Multiply(group.ZtY))).Multiply(inverseSigma2));

            // log det V_g = (n_g - q) log sigma2 + log det(sigma2 I + Z'Z D)
            logDetV += (group.Count - q) * Math.Log(NumOps.ToDouble(sigma2)) + (q == 0 ? 0.0 : LogDeterminant(inner));
        }

        var (a, rank, logDetPrecision) = InvertPrecision(xvx, useSvd);
        var beta = fixedBeta is not null && fixedBeta.Length == p ? fixedBeta : a.Multiply(xvy);
        T sigma4 = NumOps.Multiply(sigma2, sigma2);

        var blups = new Vector<T>[groups.Count];
        var effectExpectation = new Matrix<T>(q, q);
        T residualExpectation = NumOps.Zero;
        double quadratic = 0.0;
        int totalCount = 0;
        for (int g = 0; g < groups.Count; g++)
        {
            var group = groups[g];
            var k = ks[g];
            totalCount += group.Count;

            // r = y - X beta through its cross-products
            var ztr = group.ZtY.Subtract(group.ZtX.Multiply(beta));
            T rtr = NumOps.Add(
                NumOps.Subtract(group.YtY, NumOps.Multiply(NumOps.FromDouble(2.0), beta.DotProduct(group.XtY))),
                beta.DotProduct(group.XtX.Multiply(beta)));

            // r'V^-1 r = (r'r - Z'r' K Z'r) / sigma2
            var kztr = k.Multiply(ztr);
            quadratic += NumOps.ToDouble(NumOps.Multiply(NumOps.Subtract(rtr, ztr.DotProduct(kztr)), inverseSigma2));

            // V^-1 r projected on Z, and the BLUP u = D Z'V^-1 r
            var zvr = ztr.Subtract(group.ZtZ.Multiply(kztr)).Multiply(inverseSigma2);
            var u = d.Multiply(zvr);
            blups[g] = u;

            // Cov(u | y) = D - D Z'V^-1 Z D (+ D Z'V^-1 X A X'V^-1 Z D under REML)
            var zvz = group.ZtZ.Subtract(group.ZtZ.Multiply(k).Multiply(group.ZtZ)).Multiply(inverseSigma2);
            var conditional = d.Subtract(d.Multiply(zvz).Multiply(d));
            var zvx = group.ZtX.Subtract(group.ZtZ.Multiply(k).Multiply(group.ZtX)).Multiply(inverseSigma2);
            if (reml)
            {
                var dzvx = d.Multiply(zvx);
                conditional = conditional.Add(dzvx.Multiply(a).Multiply(dzvx.Transpose()));
            }

            if (group.HasRandomEffects)
            {
                effectExpectation = effectExpectation.Add(Outer(u)).Add(conditional);
            }

            // |r - Z u|^2 = r'r - 2 u'Z'r + u'Z'Z u
            T conditionalResidual = NumOps.Add(
                NumOps.Subtract(rtr, NumOps.Multiply(NumOps.FromDouble(2.0), u.DotProduct(ztr))),
                u.DotProduct(group.ZtZ.Multiply(u)));

            // tr V^-1 = (n_g - tr(K Z'Z)) / sigma2; under REML subtract tr(A X'V^-2 X)
            T traceP = NumOps.Multiply(
                NumOps.Subtract(NumOps.FromDouble(group.Count), q == 0 ? NumOps.Zero : Trace(k.Multiply(group.ZtZ))),
                inverseSigma2);
            if (reml)
            {
                // X'V^-2X = (V^-1 X)'(V^-1 X), V^-1 X = (X - Z K Z'X) / sigma2
                var xtz = group.ZtX.Transpose();
                var kztx = k.Multiply(group.ZtX);
                var cross = xtz.Multiply(kztx);
                var xv2x = group.XtX.Subtract(cross).Subtract(cross.Transpose())
                    .Add(kztx.Transpose().Multiply(group.ZtZ).Multiply(kztx))
                    .Multiply(NumOps.Divide(inverseSigma2, sigma2));
                traceP = NumOps.Subtract(traceP, Trace(a.Multiply(xv2x)));
            }

            residualExpectation = NumOps.Add(residualExpectation, NumOps.Add(conditionalResidual,
                NumOps.Subtract(NumOps.Multiply(sigma2, NumOps.FromDouble(group.Count)), NumOps.Multiply(sigma4, traceP))));
        }

        double logLikelihood = -0.5 * (totalCount * Math.Log(2.0 * Math.PI) + logDetV + quadratic);
        if (reml)
        {
            logLikelihood += (0.5 * rank * Math.Log(2.0 * Math.PI)) - (0.5 * logDetPrecision);
        }

        return new Step
        {
            Beta = beta,
            BetaCovariance = a,
            Precision = xvx,
            Right = xvy,
            Blups = blups,
            EffectExpectation = effectExpectation,
            ResidualExpectation = residualExpectation,
            LogLikelihood = NumOps.FromDouble(logLikelihood)
        };
    }

    /// <summary>
    /// Applies the covariance form to the M-step's unconstrained D.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Rewrites the entries of a q x q covariance matrix (q random effects, a handful).")]
    private static Matrix<T> Constrain(Matrix<T> d, MixedModelCovarianceForm form)
    {
        int q = d.Rows;
        if (form == MixedModelCovarianceForm.Unstructured || q <= 1)
        {
            return d;
        }

        double diagonalMean = 0.0, offDiagonalMean = 0.0;
        for (int i = 0; i < q; i++)
        {
            diagonalMean += NumOps.ToDouble(d[i, i]) / q;
            for (int j = 0; j < q; j++)
            {
                if (i != j)
                {
                    offDiagonalMean += NumOps.ToDouble(d[i, j]) / (q * (q - 1));
                }
            }
        }

        var result = new Matrix<T>(q, q);
        for (int i = 0; i < q; i++)
        {
            for (int j = 0; j < q; j++)
            {
                result[i, j] = form switch
                {
                    MixedModelCovarianceForm.Diagonal => i == j ? d[i, i] : NumOps.Zero,
                    MixedModelCovarianceForm.Identity => i == j ? NumOps.FromDouble(diagonalMean) : NumOps.Zero,
                    _ => NumOps.FromDouble(i == j ? diagonalMean : offDiagonalMean)
                };
            }
        }

        return result;
    }

    private static Matrix<T> Outer(Vector<T> u)
    {
        var column = new Tensor<T>(new[] { u.Length, 1 }, u).ToMatrix();
        return column.Multiply(column.Transpose());
    }

    private static T Trace(Matrix<T> m)
    {
        return m.Rows == 0 ? NumOps.Zero : AiDotNetEngine.Current.Sum(m.Diagonal());
    }

    /// <summary>
    /// log |det M| from an LU factorization (every matrix passed here has a positive determinant).
    /// </summary>
    private static double LogDeterminant(Matrix<T> m)
    {
        if (m.Rows == 0)
        {
            return 0.0;
        }

        var engine = AiDotNetEngine.Current;
        var lu = new LuDecomposition<T>(m);
        return NumOps.ToDouble(engine.Sum(engine.Log(engine.Abs(lu.U.Diagonal()))));
    }
}

/// <summary>
/// Builds the per-group blocks of a linear mixed model from random-effect terms that name their grouping column and
/// slope columns in the input matrix.
/// </summary>
internal static class MixedModelDesign<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The single grouping column every term uses.
    /// </summary>
    /// <exception cref="NotSupportedException">Terms group by different columns (crossed or nested factors).</exception>
    public static int GroupColumn(IReadOnlyList<RandomEffect<T>> effects)
    {
        int column = effects[0].GroupColumnIndex;
        if (effects.Any(e => e.GroupColumnIndex != column))
        {
            throw new NotSupportedException(
                "All random effects must share one grouping column: the estimator factors V by group, which needs a " +
                "single grouping factor. Crossed or nested factors are not supported.");
        }

        return column;
    }

    /// <summary>
    /// Z: for each term in order, a column of ones for its random intercept, then its slope columns of the input.
    /// </summary>
    public static Matrix<T> RandomDesign(Matrix<T> x, IReadOnlyList<RandomEffect<T>> effects)
    {
        var engine = AiDotNetEngine.Current;
        var columns = new List<Vector<T>>();
        foreach (var effect in effects)
        {
            if (effect.IsRandomIntercept)
            {
                columns.Add(engine.Fill(x.Rows, NumOps.One));
            }

            foreach (int column in effect.RandomSlopeColumns ?? Array.Empty<int>())
            {
                if (column < 0 || column >= x.Columns)
                {
                    throw new ArgumentException(
                        $"Random effect '{effect.Name}' has slope column {column}, outside the {x.Columns} input columns.");
                }

                columns.Add(engine.GetColumn(x, column));
            }
        }

        if (columns.Count == 0 || x.Rows == 0)
        {
            return new Matrix<T>(x.Rows, columns.Count);
        }

        return engine.TensorConcatenate(
            columns.Select(c => new Tensor<T>(new[] { x.Rows, 1 }, c)).ToArray(), 1).ToMatrix();
    }

    /// <summary>
    /// Group ids in ascending order and the rows of each.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Reads one grouping value per row to bucket the rows; a hash lookup per row, no arithmetic to vectorize.")]
    public static (double[] Ids, int[][] Rows) Groups(Matrix<T> x, int groupColumn)
    {
        var rows = new SortedDictionary<double, List<int>>();
        for (int i = 0; i < x.Rows; i++)
        {
            double id = NumOps.ToDouble(x[i, groupColumn]);
            if (!rows.TryGetValue(id, out var list))
            {
                list = new List<int>();
                rows[id] = list;
            }

            list.Add(i);
        }

        return (rows.Keys.ToArray(), rows.Values.Select(l => l.ToArray()).ToArray());
    }

    /// <summary>
    /// One block per group.
    /// </summary>
    public static List<MixedModelGroup<T>> Blocks(Matrix<T> fixedX, Matrix<T> z, Vector<T> y, int[][] rows)
    {
        return rows.Select(r => new MixedModelGroup<T>(
            fixedX.GetRows(r), z.GetRows(r), RegressionEngineOps.Gather(y, r))).ToList();
    }

    /// <summary>
    /// 1 inside each term's diagonal block of D, 0 between terms.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Fills a q x q indicator matrix (q random effects, a handful).")]
    public static Matrix<T> BlockMask(IReadOnlyList<RandomEffect<T>> effects)
    {
        int q = effects.Sum(e => e.Dimension);
        var mask = new Matrix<T>(q, q);
        int offset = 0;
        foreach (var effect in effects)
        {
            for (int i = 0; i < effect.Dimension; i++)
            {
                for (int j = 0; j < effect.Dimension; j++)
                {
                    mask[offset + i, offset + j] = NumOps.One;
                }
            }

            offset += effect.Dimension;
        }

        return mask;
    }

    /// <summary>
    /// Stores the fitted covariance block and every group's BLUP slice on each term.
    /// </summary>
    public static void Distribute(IReadOnlyList<RandomEffect<T>> effects, MixedModelFit<T> fit, double[] ids)
    {
        int offset = 0;
        foreach (var effect in effects)
        {
            int dim = effect.Dimension;
            effect.CovarianceMatrix = fit.D.GetSubMatrix(offset, offset, dim, dim);
            effect.GroupCoefficients = new Dictionary<double, Vector<T>>();
            for (int g = 0; g < ids.Length; g++)
            {
                effect.SetGroupEffect(ids[g], fit.Blups[g].GetSubVector(offset, dim));
            }

            offset += dim;
        }
    }

    /// <summary>
    /// sum over terms of Z_term(row) u_term(group of row); groups not seen in training contribute zero.
    /// </summary>
    public static Vector<T> Contributions(Matrix<T> x, IReadOnlyList<RandomEffect<T>> effects)
    {
        var engine = AiDotNetEngine.Current;
        int groupColumn = GroupColumn(effects);
        var z = RandomDesign(x, effects);
        var (ids, rows) = Groups(x, groupColumn);
        var result = engine.FillZero<T>(x.Rows);
        var allRows = new List<int>(x.Rows);
        var values = new List<Vector<T>>();
        for (int g = 0; g < ids.Length; g++)
        {
            var u = Vector<T>.Concatenate(effects.Select(e => e.GetGroupEffect(ids[g])).ToList());
            if (u.Length == 0)
            {
                continue;
            }

            allRows.AddRange(rows[g]);
            values.Add(z.GetRows(rows[g]).Multiply(u));
        }

        if (allRows.Count == 0)
        {
            return result;
        }

        return engine.TensorScatterAdd(
            Tensor<T>.FromVector(result),
            new Tensor<int>(allRows.ToArray(), new[] { allRows.Count }),
            Tensor<T>.FromVector(Vector<T>.Concatenate(values)),
            0).ToVector();
    }
}
