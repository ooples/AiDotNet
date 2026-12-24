using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression.MixedEffects;

/// <summary>
/// Newton-Raphson and Fisher scoring for the variance components of a linear mixed model with one grouping factor
/// (Lindstrom and Bates 1988; Jennrich and Schluchter 1986).
/// </summary>
/// <remarks>
/// <para>
/// With D = sigma2 Delta the marginal covariance of a group is sigma2 (I + Z Delta Z'), so sigma2 has a closed form for
/// given Delta and the search is over Delta alone. Let N_g = I + Z_g'Z_g Delta, S_g = N_g^-1 Z_g'Z_g,
/// T_g = N_g^-1 Z_g'X_g, u_g = N_g^-1 Z_g'(y_g - X_g beta) and C the unscaled covariance of beta. For a symmetric
/// direction E the derivative of the restricted log-likelihood is
/// -1/2 [tr(E sum(S_g - T_g C T_g')) - sum u_g'E u_g / sigma2]; maximum likelihood leaves the term with C out. The second
/// derivatives need the same small matrices, so a step costs as much as one of the EM algorithm.
/// </para>
/// <para>
/// Bounded components are searched as D = L L' (or as squares for the constrained forms), which reaches a variance of
/// exactly zero. A step that lowers the likelihood is repeated with more damping (Levenberg and Marquardt).
/// </para>
/// </remarks>
internal sealed class LinearMixedModelScoring<T>
{
    /// <summary>
    /// The smallest pivot of I + Z Delta Z' down to which an unbounded estimate counts as one: the likelihood can grow
    /// without limit where that matrix becomes singular.
    /// </summary>
    private const double SmallestScale = 1e-4;

    private readonly Group[] _groups;
    private readonly int _p;
    private readonly int _q;
    private readonly int _count;
    private readonly bool _reml;
    private readonly bool _useSvd;
    private readonly double? _heldSigma2;
    private readonly double _smallestSigma2;

    private sealed class Group
    {
        public Matrix<double> XtX = new Matrix<double>(0, 0);
        public Vector<double> XtY = new Vector<double>(0);
        public Matrix<double> ZtZ = new Matrix<double>(0, 0);
        public Matrix<double> ZtX = new Matrix<double>(0, 0);
        public Vector<double> ZtY = new Vector<double>(0);
        public double YtY;
        // R'R = Z'Z
        public Matrix<double> Root = new Matrix<double>(0, 0);
    }

    private sealed class Point
    {
        public Matrix<double> Delta = new Matrix<double>(0, 0);
        public double LogLikelihood;
        public double Sigma2;
        public double Quadratic;
        public int Freedom;
        public double SmallestPivot;
        public Matrix<double> C = new Matrix<double>(0, 0);
        public Matrix<double>[] S = Array.Empty<Matrix<double>>();
        public Matrix<double>[] W = Array.Empty<Matrix<double>>();
        public Vector<double>[] U = Array.Empty<Vector<double>>();
        // sum of S_g (- T_g C T_g') and of u_g u_g'
        public Matrix<double> Projected = new Matrix<double>(0, 0);
        public Matrix<double> Effects = new Matrix<double>(0, 0);
        // The gradient with respect to Delta: d logL = tr(Gradient dDelta).
        public Matrix<double> Gradient = new Matrix<double>(0, 0);
    }

    public LinearMixedModelScoring(
        IReadOnlyList<MixedModelGroup<T>> groups, int p, int q, bool reml, double? heldSigma2, bool useSvd)
    {
        _p = p;
        _q = q;
        _reml = reml;
        _useSvd = useSvd;
        _heldSigma2 = heldSigma2;
        _count = groups.Sum(g => g.Count);
        _groups = groups.Select(g => new Group
        {
            XtX = ToDouble(g.XtX), XtY = ToDouble(g.XtY), ZtZ = ToDouble(g.ZtZ), ZtX = ToDouble(g.ZtX), ZtY = ToDouble(g.ZtY),
            YtY = MathHelper.GetNumericOperations<T>().ToDouble(g.YtY),
        }).ToArray();
        foreach (var group in _groups) group.Root = Root(group.ZtZ);
        _smallestSigma2 = Math.Max(1e-300, 1e-20 * _groups.Sum(g => g.YtY) / Math.Max(1, _count));
    }

    /// <summary>
    /// Maximizes the likelihood from <paramref name="start"/> (a D at <paramref name="startSigma2"/>).
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// Without the bound the likelihood has no maximum on these data.
    /// </exception>
    public (double Sigma2, Matrix<double> D, int Iterations, bool Converged) Fit(
        Matrix<T> start, double startSigma2, MixedModelCovarianceForm form, Matrix<T>? blockMask, bool observed, bool bounded,
        int maxIterations, double tolerance)
    {
        var delta = ToDouble(start).Multiply(1.0 / startSigma2);
        // A variance of zero is a stationary point of the bounded search, so every start is moved off it.
        double lift = 0.0;
        for (int i = 0; i < _q; i++) lift += Math.Abs(delta[i, i]) / _q;
        lift = Math.Max(0.01 * lift, 1e-4);
        for (int i = 0; i < _q; i++) delta[i, i] += lift;

        var search = Parameters(form, blockMask, bounded: true);
        var (point, iterations, converged) = Search(search, search.From(delta), observed, maxIterations, tolerance);
        if (!bounded)
        {
            // The bounded estimate is where the unbounded one starts: it stays there when no bound was in the way.
            var free = Parameters(form, blockMask, bounded: false);
            (point, int more, converged) = Search(free, free.From(point.Delta), observed, maxIterations, tolerance);
            iterations += more;
            if (!converged || point.SmallestPivot < SmallestScale)
            {
                throw new InvalidOperationException(
                    "Without the bound on the variance components the likelihood of these data has no maximum: it keeps growing " +
                    "towards a singular covariance matrix. Set BoundVarianceComponents to true or use fewer random effects.");
            }
        }

        return (point.Sigma2, point.Delta.Multiply(point.Sigma2), iterations, converged);
    }

    /// <summary>
    /// Standard errors of the residual variance and of the diagonal of D from the observed information. They are not a
    /// number where an estimate lies on the boundary, on which the information says nothing about them.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Arranges the second derivatives of a handful of variance components in one small matrix.")]
    public (double Sigma2, double[] Variances) StandardErrors(Matrix<T> d, double sigma2, Matrix<T>? blockMask)
    {
        var undefined = (double.NaN, Enumerable.Repeat(double.NaN, _q).ToArray());
        var delta = ToDouble(d).Multiply(1.0 / sigma2);
        var parameters = Parameters(MixedModelCovarianceForm.Unstructured, blockMask, bounded: false);
        if (Evaluate(delta) is not { } point) return undefined;
        var directions = parameters.Directions(new double[parameters.Count]);
        var (information, cross, own) = Information(point, directions, observed: true);
        int n = directions.Length, offset = _heldSigma2 is null ? 1 : 0;
        var full = new Matrix<double>(n + offset, n + offset);
        if (offset == 1) full[0, 0] = own;
        for (int i = 0; i < n; i++)
        {
            if (offset == 1) full[0, i + 1] = full[i + 1, 0] = cross[i];
            for (int j = 0; j < n; j++) full[i + offset, j + offset] = information[i, j];
        }

        if (Cholesky(full) is not { } factor) return undefined;
        // Inside the bounds the estimate is a maximum and has no slope. On the boundary the likelihood would go on rising;
        // half of g'H^-1 g is about how much.
        var gradient = new Vector<double>(n + offset);
        for (int a = 0; a < n; a++) gradient[a + offset] = InnerProduct(point.Gradient, directions[a]);
        if (0.5 * gradient.DotProduct(Solve(factor, gradient)) > 0.01) return undefined;

        var errors = new double[_q];
        for (int i = 0; i < _q; i++)
        {
            // D_ii = sigma2 Delta_ii
            var slope = new Vector<double>(n + offset);
            if (offset == 1) slope[0] = delta[i, i];
            for (int a = 0; a < n; a++) slope[a + offset] = point.Sigma2 * directions[a][i, i];
            errors[i] = Math.Sqrt(slope.DotProduct(Solve(factor, slope)));
        }

        double residual = 0.0;
        if (offset == 1)
        {
            var unit = new Vector<double>(n + 1);
            unit[0] = 1.0;
            residual = Math.Sqrt(Solve(factor, unit)[0]);
        }

        return (residual, errors);
    }

    /// <summary>How the search's parameters make up Delta.</summary>
    private sealed class Parameterization
    {
        public int Count;
        public Func<Matrix<double>, double[]> From = _ => Array.Empty<double>();
        public Func<double[], Matrix<double>> Delta = _ => new Matrix<double>(0, 0);
        public Func<double[], Matrix<double>[]> Directions = _ => Array.Empty<Matrix<double>>();
        // tr(G d2 Delta / da db)
        public Func<Matrix<double>, int, int, double> Curvature = (_, _, _) => 0.0;
    }

    [AiDotNet.Attributes.ScalarKernel("Maps a handful of parameters to the entries of a small covariance matrix.")]
    private Parameterization Parameters(MixedModelCovarianceForm form, Matrix<T>? blockMask, bool bounded)
    {
        int q = _q;
        if (q > 1 && form is MixedModelCovarianceForm.Identity or MixedModelCovarianceForm.CompoundSymmetry)
        {
            // Both forms are weighted sums of projections, whose weights are the eigenvalues of Delta.
            var mean = new Matrix<double>(q, q);
            for (int i = 0; i < q; i++)
            {
                for (int j = 0; j < q; j++) mean[i, j] = 1.0 / q;
            }

            var identity = Matrix<double>.CreateIdentity(q);
            var parts = form == MixedModelCovarianceForm.Identity ? new[] { identity } : new[] { identity.Subtract(mean), mean };
            var sizes = parts.Select(part => part.Diagonal().Sum()).ToArray();
            return new Parameterization
            {
                Count = parts.Length,
                From = delta => parts.Select((part, a) => InnerProduct(part, delta) / sizes[a])
                    .Select(weight => bounded ? Math.Sqrt(Math.Max(weight, 0.0)) : weight).ToArray(),
                Delta = x => parts.Select((part, a) => part.Multiply(bounded ? x[a] * x[a] : x[a]))
                    .Aggregate((left, right) => left.Add(right)),
                Directions = x => parts.Select((part, a) => part.Multiply(bounded ? 2.0 * x[a] : 1.0)).ToArray(),
                Curvature = (gradient, a, b) => bounded && a == b ? 2.0 * InnerProduct(gradient, parts[a]) : 0.0,
            };
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var free = new List<(int Row, int Column)>();
        for (int j = 0; j < q; j++)
        {
            for (int i = j; i < q; i++)
            {
                bool allowed = blockMask is null || ops.ToDouble(blockMask[i, j]) != 0.0;
                if (i == j || (allowed && form == MixedModelCovarianceForm.Unstructured)) free.Add((i, j));
            }
        }

        Matrix<double> Lower(double[] x)
        {
            var lower = new Matrix<double>(q, q);
            for (int a = 0; a < free.Count; a++) lower[free[a].Row, free[a].Column] = x[a];
            return lower;
        }

        double[] Read(Matrix<double> source) => free.Select(entry => source[entry.Row, entry.Column]).ToArray();

        if (!bounded)
        {
            return new Parameterization
            {
                Count = free.Count,
                From = Read,
                Delta = x =>
                {
                    var lower = Lower(x);
                    for (int i = 0; i < q; i++)
                    {
                        for (int j = 0; j < i; j++) lower[j, i] = lower[i, j];
                    }

                    return lower;
                },
                Directions = _ => free.Select(entry =>
                {
                    var direction = new Matrix<double>(q, q);
                    direction[entry.Row, entry.Column] = direction[entry.Column, entry.Row] = 1.0;
                    return direction;
                }).ToArray(),
            };
        }

        return new Parameterization
        {
            Count = free.Count,
            From = delta => Read(Cholesky(delta) ?? throw new ArgumentException("The starting covariance is not positive definite.")),
            Delta = x =>
            {
                var lower = Lower(x);
                return lower.Multiply(lower.Transpose());
            },
            Directions = x =>
            {
                var lower = Lower(x);
                return free.Select(entry =>
                {
                    var direction = new Matrix<double>(q, q);
                    for (int k = 0; k < q; k++)
                    {
                        direction[entry.Row, k] += lower[k, entry.Column];
                        direction[k, entry.Row] += lower[k, entry.Column];
                    }

                    return direction;
                }).ToArray();
            },
            Curvature = (gradient, a, b) => free[a].Column == free[b].Column ? 2.0 * gradient[free[a].Row, free[b].Row] : 0.0,
        };
    }

    [AiDotNet.Attributes.ScalarKernel("Solves for a step of a handful of variance components.")]
    private (Point Point, int Iterations, bool Converged) Search(
        Parameterization parameters, double[] x, bool observed, int maxIterations, double tolerance)
    {
        var point = Evaluate(parameters.Delta(x))
            ?? throw new InvalidOperationException("The likelihood is not defined at the starting variance components.");
        int n = parameters.Count;
        double damping = 0.0;
        for (int iteration = 1; iteration <= maxIterations; iteration++)
        {
            var directions = parameters.Directions(x);
            var (information, cross, own) = Information(point, directions, observed);
            var gradient = new Vector<double>(n);
            for (int a = 0; a < n; a++)
            {
                gradient[a] = InnerProduct(point.Gradient, directions[a]);
                for (int b = 0; b < n; b++)
                {
                    // sigma2 follows Delta, which takes its share of the information away.
                    if (_heldSigma2 is null) information[a, b] -= cross[a] * cross[b] / own;
                    information[a, b] -= parameters.Curvature(point.Gradient, a, b);
                }
            }

            // Rounding in the log-likelihood hides smaller gains.
            double noise = 1e-12 * (1.0 + Math.Abs(point.LogLikelihood));
            double enough = Math.Max(tolerance, noise);
            Point? next = null;
            double[] candidate = x;
            double predicted = 0.0;
            while (true)
            {
                var damped = information.Clone();
                for (int a = 0; a < n; a++) damped[a, a] += damping * Math.Max(Math.Abs(information[a, a]), 1e-12);
                if (Cholesky(damped) is { } factor)
                {
                    var step = Solve(factor, gradient);
                    predicted = 0.5 * Math.Abs(gradient.DotProduct(step));
                    candidate = x.Select((value, a) => value + step[a]).ToArray();
                    next = Evaluate(parameters.Delta(candidate));
                    if (next is not null && next.LogLikelihood >= point.LogLikelihood - noise) break;
                }

                damping = Math.Max(10.0 * damping, 1e-3);
                // No step in the direction of the gradient, however short, does better.
                if (damping > 1e12) return (point, iteration, true);
            }

            double gain = Math.Abs(next.LogLikelihood - point.LogLikelihood);
            (x, point) = (candidate, next);
            damping = damping > 1e-3 ? damping / 10.0 : 0.0;
            if (gain <= enough && predicted <= enough) return (point, iteration, true);
        }

        return (point, maxIterations, false);
    }

    [AiDotNet.Attributes.ScalarKernel("Loops over groups; each group contributes one q x q solve and a few small matrix products on its own cross-products.")]
    private Point? Evaluate(Matrix<double> delta)
    {
        var identity = Matrix<double>.CreateIdentity(_q);
        var inverses = new Matrix<double>[_groups.Length];
        var precision = new Matrix<double>(_p, _p);
        var right = new Vector<double>(_p);
        double logDeterminant = 0.0, squares = 0.0, smallest = double.PositiveInfinity;
        for (int g = 0; g < _groups.Length; g++)
        {
            var group = _groups[g];
            var scale = identity.Add(group.Root.Multiply(delta).Multiply(group.Root.Transpose()));
            if (Cholesky(scale) is not { } factor) return null;
            for (int i = 0; i < _q; i++)
            {
                logDeterminant += 2.0 * Math.Log(factor[i, i]);
                smallest = Math.Min(smallest, factor[i, i] * factor[i, i]);
            }

            var inverse = identity.Add(group.ZtZ.Multiply(delta)).Inverse();
            var k = delta.Multiply(inverse);
            inverses[g] = inverse;
            var xtz = group.ZtX.Transpose();
            var kzty = k.Multiply(group.ZtY);
            precision = precision.Add(group.XtX.Subtract(xtz.Multiply(k).Multiply(group.ZtX)));
            right = right.Add(group.XtY.Subtract(xtz.Multiply(kzty)));
            squares += group.YtY - group.ZtY.DotProduct(kzty);
        }

        var (c, rank, logDeterminantX) = LinearMixedModelEm<double>.InvertPrecision(precision, _useSvd);
        var beta = c.Multiply(right);
        double quadratic = Math.Max(0.0, squares - beta.DotProduct(right));
        int freedom = Math.Max(1, _count - (_reml ? rank : 0));
        double sigma2 = _heldSigma2 ?? Math.Max(quadratic / freedom, _smallestSigma2);
        double logLikelihood = -0.5 * ((_count * Math.Log(2.0 * Math.PI * sigma2)) + logDeterminant + (quadratic / sigma2));
        if (_reml) logLikelihood += 0.5 * ((rank * Math.Log(2.0 * Math.PI * sigma2)) - logDeterminantX);
        if (double.IsNaN(logLikelihood) || double.IsInfinity(logLikelihood)) return null;

        var point = new Point
        {
            Delta = delta, LogLikelihood = logLikelihood, Sigma2 = sigma2, Quadratic = quadratic, Freedom = freedom,
            SmallestPivot = smallest, C = c,
            S = new Matrix<double>[_groups.Length], W = new Matrix<double>[_groups.Length], U = new Vector<double>[_groups.Length],
        };
        var projected = new Matrix<double>(_q, _q);
        var effects = new Matrix<double>(_q, _q);
        for (int g = 0; g < _groups.Length; g++)
        {
            var group = _groups[g];
            var s = point.S[g] = inverses[g].Multiply(group.ZtZ);
            var t = point.W[g] = inverses[g].Multiply(group.ZtX);
            var u = point.U[g] = inverses[g].Multiply(group.ZtY.Subtract(group.ZtX.Multiply(beta)));
            projected = projected.Add(_reml ? s.Subtract(t.Multiply(c).Multiply(t.Transpose())) : s);
            for (int i = 0; i < _q; i++)
            {
                for (int j = 0; j < _q; j++) effects[i, j] += u[i] * u[j];
            }
        }

        point.Projected = projected;
        point.Effects = effects;
        point.Gradient = effects.Multiply(1.0 / sigma2).Subtract(projected).Multiply(0.5);
        return point;
    }

    /// <summary>
    /// The information about Delta along the directions, the information they share with sigma2, and that of sigma2.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Fills a matrix with one entry for each pair of a handful of variance components.")]
    private (Matrix<double> Information, double[] Cross, double Own) Information(
        Point point, Matrix<double>[] directions, bool observed)
    {
        int n = directions.Length;
        double sigma2 = point.Sigma2;
        var fixedParts = directions.Select(e => Sum(point.W, t => t.Transpose().Multiply(e).Multiply(t), _p)).ToArray();
        var fixedEffects = directions.Select(e =>
        {
            var total = new Vector<double>(_p);
            for (int g = 0; g < point.W.Length; g++) total = total.Add(point.W[g].Transpose().Multiply(e.Multiply(point.U[g])));
            return total;
        }).ToArray();
        var information = new Matrix<double>(n, n);
        for (int a = 0; a < n; a++)
        {
            for (int b = 0; b <= a; b++)
            {
                double traces = 0.0, quadratics = 0.0;
                for (int g = 0; g < point.S.Length; g++)
                {
                    var left = directions[a].Multiply(point.S[g]).Multiply(directions[b]);
                    traces += InnerProduct(left, point.S[g].Transpose());
                    if (_reml)
                    {
                        var shared = point.W[g].Multiply(point.C).Multiply(point.W[g].Transpose());
                        traces -= InnerProduct(left, shared);
                        traces -= InnerProduct(directions[b].Multiply(point.S[g]).Multiply(directions[a]), shared);
                    }

                    if (observed) quadratics += point.U[g].DotProduct(left.Multiply(point.U[g]));
                }

                if (_reml)
                {
                    traces += InnerProduct(
                        point.C.Multiply(fixedParts[a]), point.C.Multiply(fixedParts[b]).Transpose());
                }

                if (observed) quadratics -= fixedEffects[a].DotProduct(point.C.Multiply(fixedEffects[b]));
                information[a, b] = information[b, a] = observed ? (quadratics / sigma2) - (0.5 * traces) : 0.5 * traces;
            }
        }

        var cross = directions.Select(e => observed
            ? 0.5 * InnerProduct(e, point.Effects) / (sigma2 * sigma2)
            : 0.5 * InnerProduct(e, point.Projected) / sigma2).ToArray();
        double own = observed
            ? (point.Quadratic / (sigma2 * sigma2 * sigma2)) - (0.5 * point.Freedom / (sigma2 * sigma2))
            : 0.5 * point.Freedom / (sigma2 * sigma2);
        return (information, cross, own);
    }

    private static Matrix<double> Sum(Matrix<double>[] parts, Func<Matrix<double>, Matrix<double>> term, int size)
    {
        var total = new Matrix<double>(size, size);
        foreach (var part in parts) total = total.Add(term(part));
        return total;
    }

    /// <summary>The sum of the products of matching entries.</summary>
    [AiDotNet.Attributes.ScalarKernel("Runs over the entries of a small covariance matrix.")]
    private static double InnerProduct(Matrix<double> left, Matrix<double> right)
    {
        double total = 0.0;
        for (int i = 0; i < left.Rows; i++)
        {
            for (int j = 0; j < left.Columns; j++) total += left[i, j] * right[i, j];
        }

        return total;
    }

    /// <summary>A matrix R with R'R = m for a symmetric matrix without negative eigenvalues.</summary>
    [AiDotNet.Attributes.ScalarKernel("Scales the rows of a small matrix of eigenvectors.")]
    private static Matrix<double> Root(Matrix<double> m)
    {
        var root = new Matrix<double>(m.Rows, m.Rows);
        if (m.Rows == 0) return root;
        var svd = new SvdDecomposition<double>(m);
        for (int i = 0; i < svd.S.Length; i++)
        {
            double size = Math.Sqrt(Math.Max(svd.S[i], 0.0));
            for (int j = 0; j < m.Rows; j++) root[i, j] = size * svd.Vt[i, j];
        }

        return root;
    }

    /// <summary>The lower Cholesky factor, or null for a matrix that is not positive definite.</summary>
    [AiDotNet.Attributes.ScalarKernel("Factors a small matrix; a failure is an expected answer here, not an error.")]
    internal static Matrix<double>? Cholesky(Matrix<double> m)
    {
        int n = m.Rows;
        var lower = new Matrix<double>(n, n);
        for (int j = 0; j < n; j++)
        {
            for (int i = j; i < n; i++)
            {
                double value = m[i, j];
                for (int k = 0; k < j; k++) value -= lower[i, k] * lower[j, k];
                if (i > j)
                {
                    lower[i, j] = value / lower[j, j];
                }
                else if (value > 0.0 && !double.IsInfinity(value))
                {
                    lower[j, j] = Math.Sqrt(value);
                }
                else
                {
                    return null;
                }
            }
        }

        return lower;
    }

    /// <summary>Solves L L' x = b.</summary>
    [AiDotNet.Attributes.ScalarKernel("Substitutes through a small triangular matrix.")]
    internal static Vector<double> Solve(Matrix<double> lower, Vector<double> b)
    {
        int n = b.Length;
        var x = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double value = b[i];
            for (int k = 0; k < i; k++) value -= lower[i, k] * x[k];
            x[i] = value / lower[i, i];
        }

        return SolveTransposed(lower, x);
    }

    /// <summary>Solves L' x = b.</summary>
    [AiDotNet.Attributes.ScalarKernel("Substitutes through a small triangular matrix.")]
    internal static Vector<double> SolveTransposed(Matrix<double> lower, Vector<double> b)
    {
        int n = b.Length;
        var x = new Vector<double>(n);
        for (int i = n - 1; i >= 0; i--)
        {
            double value = b[i];
            for (int k = i + 1; k < n; k++) value -= lower[k, i] * x[k];
            x[i] = value / lower[i, i];
        }

        return x;
    }

    private static Matrix<double> ToDouble(Matrix<T> m)
        => m.Rows == 0 || m.Columns == 0 ? new Matrix<double>(m.Rows, m.Columns) : Tensor<T>.FromMatrix(m).Cast<double>().ToMatrix();

    private static Vector<double> ToDouble(Vector<T> v)
        => v.Length == 0 ? new Vector<double>(0) : v.AsTensor().Cast<double>().ToVector();
}
