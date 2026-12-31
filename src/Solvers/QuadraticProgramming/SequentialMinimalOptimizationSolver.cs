using System.Runtime.CompilerServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Solvers.QuadraticProgramming;

/// <summary>
/// Solves the support-vector-machine dual with Sequential Minimal Optimization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Solves the quadratic program every support-vector formulation reduces to:
/// <code>
///   minimize    ½·αᵀQα + pᵀα
///   subject to  yᵀα = constant
///               0 ≤ α_i ≤ C_i
/// </code>
/// with <c>Q_ij = y_i·y_j·K(x_i, x_j)</c>. Classification, ν-classification, ε-regression and
/// one-class detection all differ only in what <c>p</c>, <c>y</c>, <c>C</c> and the starting point
/// are — the solver itself is the same, which is why this is written once here rather than
/// separately inside each model.
/// </para>
/// <para>
/// A general-purpose quadratic-programming solver is the wrong tool for this particular QP.
/// <c>Q</c> is dense and <c>n × n</c> in the number of <b>training points</b>, so an active-set or
/// interior-point method factorizes an <c>n × n</c> system per iteration — cubic in dataset size,
/// and it must hold the whole kernel matrix in memory. SMO (Platt, 1998) avoids both: it optimizes
/// exactly <b>two</b> multipliers at a time, the smallest number the equality constraint permits,
/// and each such subproblem has a closed-form answer.
/// </para>
/// <para>
/// This implements the modern formulation used by LIBSVM (Chang and Lin, 2011; Fan, Chen and Lin,
/// 2005) rather than the original error-cache presentation:
/// <list type="bullet">
/// <item>the <b>gradient</b> <c>G_i = Σ_j Q_ij·α_j + p_i</c> is maintained incrementally, which
/// generalizes the classification-only "prediction error" to every formulation above;</item>
/// <item><b>second-order working-set selection</b> (LIBSVM's WSS 2, Fan, Chen and Lin 2005): the first
/// multiplier is the one with the largest KKT violation that can still increase, the second the one whose
/// pairing with it decreases the objective the most, <c>argmin −b²/a</c> over the multipliers that can
/// decrease, where <c>b</c> is the pair's violation and <c>a</c> its curvature. Ties go to the later index,
/// as in LIBSVM;</item>
/// <item>the stopping test is LIBSVM's: stop once the maximal violation <c>m(α) − M(α)</c> falls below the
/// tolerance, a real measure of distance from optimality rather than a count of unchanged sweeps.</item>
/// </list>
/// With the same tolerance, this follows LIBSVM's own iterates (up to its single-precision kernel cache), so
/// a model built on it stops where scikit-learn's <c>SVC</c>, <c>SVR</c>, <c>NuSVC</c> and <c>OneClassSVM</c> stop.
/// Maximal-violating-pair selection (WSS 1) also converges, but takes far more iterations, and stopped at
/// the same violation it lands measurably further from the optimum (issue #2819).
/// The simplified variant taught in course notes picks the partner multiplier at random and stops
/// after a fixed number of quiet passes; it converges far more slowly and can stall.
/// </para>
/// <para><b>For Beginners:</b> Training a support-vector machine means choosing one number per
/// training example, subject to a rule tying them together — so you cannot adjust one alone without
/// breaking the rule. Two is the smallest number you can move while keeping it satisfied, and
/// moving exactly two has a formula. The method repeatedly picks the pair that is furthest from
/// being correct, fixes that pair exactly, and repeats until nothing is meaningfully wrong.
/// </para>
/// </remarks>
public sealed class SequentialMinimalOptimizationSolver<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => SolverTensorOps<T>.Engine;

    private readonly SequentialMinimalOptimizationOptions _options;

    /// <summary>
    /// Creates an SMO solver.
    /// </summary>
    /// <param name="options">
    /// Solver configuration. When omitted, the documented defaults on
    /// <see cref="SequentialMinimalOptimizationOptions"/> are used.
    /// </param>
    public SequentialMinimalOptimizationSolver(SequentialMinimalOptimizationOptions? options = null)
    {
        _options = options ?? new SequentialMinimalOptimizationOptions();
    }

    /// <summary>
    /// Solves the dual, returning the multipliers and the bias term.
    /// </summary>
    /// <param name="kernel">
    /// The kernel evaluation <c>K(x_i, x_j)</c>, without label signs. Called on demand so the full
    /// kernel matrix is never materialized; supply a caching implementation when evaluations are
    /// expensive.
    /// </param>
    /// <param name="labels">
    /// The value <c>y_i</c> multiplying each multiplier in the equality constraint, which must be
    /// +1 or −1. Classification uses the class labels; regression uses +1 for the first half of the
    /// multipliers and −1 for the second; one-class problems use all +1.
    /// </param>
    /// <param name="linear">
    /// The linear term <c>p</c>. Classification uses all −1; ε-regression uses
    /// <c>[ε − y ; ε + y]</c>; one-class uses all zeros.
    /// </param>
    /// <param name="upperBounds">The per-multiplier upper bound <c>C_i</c>.</param>
    /// <param name="initialAlphas">
    /// Starting multipliers, which must already satisfy the constraints. When omitted, all zeros
    /// are used — feasible whenever the equality constant is zero. One-class formulations, whose
    /// multipliers must sum to a positive constant, must supply a feasible start.
    /// </param>
    /// <param name="kernelIndex">
    /// Maps a multiplier index to the training point it refers to. Regression duplicates every
    /// training point (one multiplier for each side of the ε-tube), so its map is
    /// <c>i =&gt; i % n</c>. When omitted, multipliers map to points one-to-one.
    /// </param>
    /// <returns>The optimized multipliers, the bias, and the number of pairs optimized.</returns>
    /// <exception cref="ArgumentNullException">Thrown when a required argument is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the argument lengths disagree.</exception>
    public (Vector<T> Alphas, T Bias, int Iterations) Solve(
        Func<int, int, T> kernel,
        Vector<T> labels,
        Vector<T> linear,
        Vector<T> upperBounds,
        Vector<T>? initialAlphas = null,
        Func<int, int>? kernelIndex = null)
    {
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (linear is null) throw new ArgumentNullException(nameof(linear));
        if (upperBounds is null) throw new ArgumentNullException(nameof(upperBounds));

        int n = labels.Length;
        if (linear.Length != n || upperBounds.Length != n)
        {
            throw new ArgumentException(
                "labels, linear and upperBounds must all have the same length.", nameof(linear));
        }
        if (n > 0)
        {
            var labelValues = SolverTensorOps<T>.AsTensor(labels);
            var notPlusOne = Engine.TensorNotEquals(labelValues, NumOps.One);
            var notMinusOne = Engine.TensorNotEquals(labelValues, NumOps.Negate(NumOps.One));
            var invalid = SolverTensorOps<T>.First(Engine.TensorMultiply(notPlusOne, notMinusOne));
            if (invalid is not null)
            {
                throw new ArgumentException(
                    $"labels[{invalid[0]}] must be exactly +1 or -1.", nameof(labels));
            }
        }

        kernelIndex ??= static i => i;

        var alphas = new T[n];
        if (initialAlphas is not null)
        {
            if (initialAlphas.Length != n)
            {
                throw new ArgumentException(
                    "initialAlphas must have the same length as labels.", nameof(initialAlphas));
            }

            initialAlphas.AsSpan().CopyTo(alphas);
        }

        // Q_ij = y_i · y_j · K(point(i), point(j)).
        var labelArray = labels.ToArray();
        Func<int, int, T> qFunc;
        if (typeof(T) == typeof(double))
        {
            double[] labelD = Unsafe.As<T[], double[]>(ref labelArray);
            qFunc = (i, j) =>
            {
                T kv = kernel(kernelIndex(i), kernelIndex(j));
                double val = labelD[i] * labelD[j] * Unsafe.As<T, double>(ref kv);
                return Unsafe.As<double, T>(ref val);
            };
        }
        else
        {
            qFunc = (i, j) => NumOps.Multiply(
                NumOps.Multiply(labelArray[i], labelArray[j]), kernel(kernelIndex(i), kernelIndex(j)));
        }

        // Rows of Q are computed once and kept, up to the configured memory (LIBSVM's kernel cache): an iteration
        // reads the rows of its two multipliers, and the same multipliers come back again and again, so without the
        // cache every entry of Q was evaluated more than once (1.5 to 2.4 * n^2 kernel calls, #2952). Q is symmetric
        // (K is, and the labels are +-1), so row i also serves column i.
        var rows = new KernelRowCache(n, _options.KernelCacheMegabytes, qFunc);

        // Gradient of the dual: G_i = Σ_j Q_ij·α_j + p_i. This is the quantity every decision
        // below is made from, and it is what generalizes the classification "error" to the other
        // formulations.
        var gradient = linear.ToArray();

        // Columns are folded in one at a time, in column order, exactly as the per-entry update
        // G_i += Q_ij * alpha_j did; columns whose multiplier is exactly zero are skipped.
        if (n > 0)
        {
            var gradientTensor = new Tensor<T>(new[] { n }, new Vector<T>(gradient));
            var startingAlphas = new Tensor<T>(new[] { n }, new Vector<T>(alphas));
            foreach (int j in Engine.TensorNonzero(Engine.TensorNotEquals(startingAlphas, NumOps.Zero)).ToArray())
            {
                var column = rows.Row(j);
                gradientTensor = Engine.TensorAdd(
                    gradientTensor, Engine.TensorMultiplyScalar(new Tensor<T>(new[] { n }, new Vector<T>(column)), alphas[j]));
            }

            gradientTensor.AsSpan().CopyTo(gradient);
        }

        var epsilon = NumOps.FromDouble(_options.StepEpsilon);
        int iterations = 0;

        // Labels, bounds and the kernel diagonal Q_tt are fixed for the whole solve.
        double[] labelDoubles = ToDoubles(labels.ToArray());
        double[] upperValues = ToDoubles(upperBounds.ToArray());
        var diagonalEntries = new T[n];
        for (int t = 0; t < n; t++) diagonalEntries[t] = qFunc(t, t);
        double[] diagonal = ToDoubles(diagonalEntries);

        // LIBSVM's shrinking: every min(n, 1000) iterations the multipliers that sit at a bound and cannot be chosen
        // by the working-set rule are set aside, and selection runs over the rest. The gradient here is kept exact
        // for every multiplier (each step updates it in full from the cached rows), so un-shrinking needs no
        // gradient reconstruction; it happens once the violation falls below 10 * tolerance, as in LIBSVM, and again
        // when the shrunk problem is solved, to confirm the whole problem is.
        bool sameLabel = _options.RestrictPairsToSameLabel;
        bool[]? active = _options.Shrinking && n > 0 ? new bool[n] : null;
        if (active is not null)
        {
            for (int t = 0; t < n; t++) active[t] = true;
        }

        int activeCount = n;
        int counter = Math.Min(n, 1000);
        bool unshrunk = false;

        // Reuse double[] views of alphas and gradient across iterations instead of allocating two new double[n]
        // arrays on every single SMO step. When T is double, alias directly with zero copies.
        bool isDouble = typeof(T) == typeof(double);
        double[] alphaDoubles = isDouble ? Unsafe.As<T[], double[]>(ref alphas) : ToDoubles(alphas);
        double[] gradientDoubles = isDouble ? Unsafe.As<T[], double[]>(ref gradient) : ToDoubles(gradient);

        while (iterations < _options.MaxIterations)
        {
            BuildCancellation.ThrowIfRequested();
            if (!isDouble && iterations > 0)
            {
                alphaDoubles = ToDoubles(alphas);
                gradientDoubles = ToDoubles(gradient);
            }

            if (active is not null && --counter == 0)
            {
                counter = Math.Min(n, 1000);
                activeCount = Shrink(
                    alphaDoubles, labelDoubles, gradientDoubles, upperValues, active, sameLabel,
                    _options.Tolerance, ref unshrunk);
            }

            var pair = SelectWorkingSet(
                alphaDoubles, labelDoubles, gradientDoubles, upperValues, diagonal, rows, n, sameLabel, active);

            // LIBSVM's stopping rule: stop once the maximal violation is below the tolerance, or when no
            // pair can decrease the objective at all.
            if (!pair.Found || pair.Gap < _options.Tolerance)
            {
                if (active is null || activeCount == n)
                {
                    break;
                }

                // The shrunk problem is solved; the whole one may not be.
                for (int t = 0; t < n; t++) active[t] = true;
                activeCount = n;
                pair = SelectWorkingSet(
                    alphaDoubles, labelDoubles, gradientDoubles, upperValues, diagonal, rows, n, sameLabel, active);
                if (!pair.Found || pair.Gap < _options.Tolerance)
                {
                    break;
                }

                counter = 1;
            }

            int i = pair.Up;
            int j = pair.Down;

            if (!TakeStep(i, j, diagonalEntries, rows, alphas, labels, gradient, upperBounds, epsilon, n))
            {
                break;
            }

            iterations++;
        }

        var result = new Vector<T>(alphas);

        if (_options.RestrictPairsToSameLabel)
        {
            // A nu problem has a margin of its own for each class. The decision function is the solution
            // rescaled so that margin is 1, as LIBSVM's solve_nu_svc returns it.
            var (bias, scale) = ComputeNuBiasAndScale(alphas, labels, gradient, upperBounds, n);
            return (Engine.Multiply(result, NumOps.FromDouble(1.0 / scale)), NumOps.FromDouble(bias / scale), iterations);
        }

        return (result, ComputeBias(alphas, labels, gradient, upperBounds, n), iterations);
    }

    /// <summary>
    /// LIBSVM's <c>do_shrinking</c> (and <c>Solver_NU::do_shrinking</c> when <paramref name="sameLabel"/>): marks
    /// inactive every active multiplier at a bound whose gradient says the working-set rule cannot pick it, after
    /// re-activating everything once the violation first falls to 10 * <paramref name="tolerance"/>.
    /// </summary>
    /// <returns>The number of active multipliers.</returns>
    private static int Shrink(
        double[] alpha, double[] y, double[] g, double[] upper, bool[] active, bool sameLabel, double tolerance,
        ref bool unshrunk)
    {
        int n = alpha.Length;

        // gmax1/gmax2: the largest violations that can move up / down (per label for nu: 1, 2 positive; 4, 3 negative).
        double gmax1 = double.NegativeInfinity, gmax2 = double.NegativeInfinity;
        double gmax3 = double.NegativeInfinity, gmax4 = double.NegativeInfinity;
        for (int t = 0; t < n; t++)
        {
            if (!active[t]) continue;
            bool atUpper = alpha[t] >= upper[t];
            bool atLower = alpha[t] <= 0.0;
            bool positive = y[t] > 0.0;
            if (sameLabel)
            {
                if (!atUpper)
                {
                    if (positive) gmax1 = Math.Max(gmax1, -g[t]);
                    else gmax4 = Math.Max(gmax4, -g[t]);
                }

                if (!atLower)
                {
                    if (positive) gmax2 = Math.Max(gmax2, g[t]);
                    else gmax3 = Math.Max(gmax3, g[t]);
                }
            }
            else if (positive)
            {
                if (!atUpper) gmax1 = Math.Max(gmax1, -g[t]);
                if (!atLower) gmax2 = Math.Max(gmax2, g[t]);
            }
            else
            {
                if (!atUpper) gmax2 = Math.Max(gmax2, -g[t]);
                if (!atLower) gmax1 = Math.Max(gmax1, g[t]);
            }
        }

        double gap = sameLabel ? Math.Max(gmax1 + gmax2, gmax3 + gmax4) : gmax1 + gmax2;
        if (!unshrunk && gap <= tolerance * 10.0)
        {
            unshrunk = true;
            for (int t = 0; t < n; t++) active[t] = true;
        }

        int count = 0;
        for (int t = 0; t < n; t++)
        {
            if (!active[t]) continue;
            bool positive = y[t] > 0.0;
            bool shrunk;
            if (alpha[t] >= upper[t])
            {
                shrunk = positive ? -g[t] > gmax1 : -g[t] > (sameLabel ? gmax4 : gmax2);
            }
            else if (alpha[t] <= 0.0)
            {
                shrunk = positive ? g[t] > gmax2 : g[t] > (sameLabel ? gmax3 : gmax1);
            }
            else
            {
                shrunk = false;
            }

            if (shrunk) active[t] = false;
            else count++;
        }

        return count;
    }

    /// <summary>
    /// LIBSVM's second-order working-set selection (Fan, Chen and Lin 2005, WSS 2), with its stopping quantity.
    /// </summary>
    /// <param name="sameLabel">
    /// When true, the pair is taken within one label (LIBSVM's <c>Solver_NU</c>): nu-parameterized problems carry
    /// a second equality (Σ αᵢ = ν·n) that only a same-label step preserves. Each label then has its own first
    /// multiplier, and the stopping quantity is the larger of the two labels' violations.
    /// </param>
    /// <returns>
    /// The index to move up (<c>i</c>), the index to move down (<c>j</c>), the maximal KKT violation
    /// <c>m(α) − M(α)</c>, and whether any pair can decrease the objective.
    /// </returns>
    /// <remarks>
    /// <c>i</c> maximizes <c>−y_t·G_t</c> over the multipliers that can increase; <c>j</c> minimizes
    /// <c>−b²/a</c> over the multipliers that can decrease with <c>b = −y_i·G_i + y_t·G_t &gt; 0</c> and
    /// <c>a = Q_ii + Q_tt − 2·y_i·y_t·Q_it</c> (a non-positive <c>a</c> is replaced by 1e-12, LIBSVM's TAU).
    /// Ties go to the later index, as LIBSVM's <c>&gt;=</c> and <c>&lt;=</c> comparisons do.
    /// </remarks>
    private static (int Up, int Down, double Gap, bool Found) SelectWorkingSet(
        double[] alpha, double[] y, double[] g, double[] upper, double[] diagonal,
        KernelRowCache q, int n, bool sameLabel, bool[]? active)
    {
        if (n == 0) return (-1, -1, 0.0, false);

        // First multiplier: the largest -y_t G_t among those that can increase (per label when sameLabel).
        int upPositive = -1, upNegative = -1;
        double maxPositive = double.NegativeInfinity, maxNegative = double.NegativeInfinity;
        for (int t = 0; t < n; t++)
        {
            if (active is not null && !active[t]) continue;
            bool positive = y[t] > 0.0;
            bool canIncrease = positive ? alpha[t] < upper[t] : alpha[t] > 0.0;
            if (!canIncrease) continue;
            double violation = -y[t] * g[t];
            if (sameLabel && !positive)
            {
                if (violation >= maxNegative) { maxNegative = violation; upNegative = t; }
            }
            else if (violation >= maxPositive)
            {
                maxPositive = violation; upPositive = t;
            }
        }

        double[]? rowPositive = upPositive >= 0 ? q.RowAsDoubles(upPositive) : null;
        double[]? rowNegative = sameLabel && upNegative >= 0 ? q.RowAsDoubles(upNegative) : null;

        // Second multiplier: the largest objective decrease -b^2/a among those that can decrease.
        int down = -1;
        double bestDecrease = double.PositiveInfinity;
        double minPositive = double.NegativeInfinity, minNegative = double.NegativeInfinity;
        for (int t = 0; t < n; t++)
        {
            if (active is not null && !active[t]) continue;
            bool positive = y[t] > 0.0;
            bool canDecrease = positive ? alpha[t] > 0.0 : alpha[t] < upper[t];
            if (!canDecrease) continue;

            bool negativeSide = sameLabel && !positive;
            int i = negativeSide ? upNegative : upPositive;
            double[]? row = negativeSide ? rowNegative : rowPositive;
            double opposite = y[t] * g[t];
            if (negativeSide)
            {
                if (opposite >= minNegative) minNegative = opposite;
            }
            else if (opposite >= minPositive)
            {
                minPositive = opposite;
            }

            if (i < 0 || row is null) continue;
            double b = (-y[i] * g[i]) + opposite;
            if (!(b > 0.0)) continue;

            double a = diagonal[i] + diagonal[t] - (2.0 * y[i] * y[t] * row[t]);
            if (!(a > 0.0)) a = 1e-12;
            double decrease = -(b * b) / a;
            if (decrease <= bestDecrease)
            {
                bestDecrease = decrease;
                down = t;
            }
        }

        double gap = sameLabel
            ? Math.Max(maxPositive + minPositive, maxNegative + minNegative)
            : maxPositive + minPositive;
        if (down < 0) return (-1, -1, gap, false);

        int up = sameLabel && y[down] < 0.0 ? upNegative : upPositive;
        return (up, down, gap, true);
    }

    private static double[] ToDoubles(T[] values)
        => new Tensor<T>(new[] { values.Length }, new Vector<T>(values)).Cast<double>().ToArray();

    // -y_k * G_k for every k.
    private static Tensor<T> Violations(Tensor<T> y, T[] gradient, int n)
        => Engine.TensorNegate(Engine.TensorMultiply(y, new Tensor<T>(new[] { n }, new Vector<T>(gradient))));

    /// <summary>
    /// Whether a step moves a multiplier onto its lower (0) or upper bound when it was not already there.
    /// </summary>
    private static bool ReachesNewBound(T oldAlpha, T newAlpha, T upperBound)
        => (NumOps.Equals(newAlpha, NumOps.Zero) && !NumOps.Equals(oldAlpha, NumOps.Zero))
            || (NumOps.Equals(newAlpha, upperBound) && !NumOps.Equals(oldAlpha, upperBound));

    /// <summary>
    /// Optimizes one pair exactly and updates the gradient incrementally.
    /// </summary>
    /// <returns><c>false</c> when the step is too small to represent progress.</returns>
    private bool TakeStep(
        int i,
        int j,
        T[] diagonal,
        KernelRowCache rows,
        T[] alphas,
        Vector<T> labels,
        T[] gradient,
        Vector<T> upperBounds,
        T epsilon,
        int n)
    {
        T oldAlphaI = alphas[i];
        T oldAlphaJ = alphas[j];
        T yi = labels[i];
        T yj = labels[j];

        // Curvature along the constraint line. The feasible direction is Δα_i = y_i·t,
        // Δα_j = −y_j·t, so the curvature is dᵀQd/t² = Q_ii + Q_jj − 2·y_i·y_j·Q_ij, which reduces
        // to K_ii + K_jj − 2·K_ij in the raw kernel. The y_i·y_j factor on the cross term is
        // essential: without it, a pair with OPPOSITE labels produces exactly zero curvature (the
        // two label signs cancel), the step falls back to the degenerate-curvature branch, and the
        // solver thrashes against its iteration limit instead of taking the one exact step that
        // solves a two-point problem outright.
        //
        // A non-positive value after that means the kernel is genuinely not positive definite;
        // LIBSVM substitutes a small positive number so the step stays well defined.
        // Both rows are held for the whole step (the cache never evicts the two most recent rows).
        T[] columnI = rows.Row(i);
        T[] columnJ = rows.Row(j);
        T curvature = NumOps.Subtract(
            NumOps.Add(diagonal[i], diagonal[j]),
            NumOps.Multiply(
                NumOps.FromDouble(2.0),
                NumOps.Multiply(NumOps.Multiply(yi, yj), columnI[j])));

        if (!NumOps.GreaterThan(curvature, NumOps.Zero))
        {
            curvature = NumOps.FromDouble(1e-12);
        }

        // Unconstrained step along the line, then clipped to the box exactly as LIBSVM's Solver::Solve does: a
        // multiplier that hits a bound is set to the bound itself and its partner to the value the equality then
        // fixes. Clipping by reconstructing each multiplier from the other (old + y * delta) left a multiplier one
        // rounding error inside its bound; it was then still eligible to move, the next step on it was ~1e-14,
        // and the tiny-step guard below ended the whole solve far from the optimum -- after 131 steps with a KKT
        // violation of 67 on issue #2819's data, 24% off libsvm.
        T delta = NumOps.Divide(
            NumOps.Subtract(
                NumOps.Negate(NumOps.Multiply(yi, gradient[i])),
                NumOps.Negate(NumOps.Multiply(yj, gradient[j]))),
            curvature);

        T ci = upperBounds[i];
        T cj = upperBounds[j];
        T newAlphaI;
        T newAlphaJ;
        if (!NumOps.Equals(yi, yj))
        {
            // Opposite labels: both move by y_i * delta; their difference is conserved.
            T step = NumOps.Multiply(yi, delta);
            T diff = NumOps.Subtract(oldAlphaI, oldAlphaJ);
            newAlphaI = NumOps.Add(oldAlphaI, step);
            newAlphaJ = NumOps.Add(oldAlphaJ, step);
            if (NumOps.GreaterThan(diff, NumOps.Zero))
            {
                if (NumOps.LessThan(newAlphaJ, NumOps.Zero)) { newAlphaJ = NumOps.Zero; newAlphaI = diff; }
            }
            else if (NumOps.LessThan(newAlphaI, NumOps.Zero))
            {
                newAlphaI = NumOps.Zero; newAlphaJ = NumOps.Negate(diff);
            }

            if (NumOps.GreaterThan(diff, NumOps.Subtract(ci, cj)))
            {
                if (NumOps.GreaterThan(newAlphaI, ci)) { newAlphaI = ci; newAlphaJ = NumOps.Subtract(ci, diff); }
            }
            else if (NumOps.GreaterThan(newAlphaJ, cj))
            {
                newAlphaJ = cj; newAlphaI = NumOps.Add(cj, diff);
            }
        }
        else
        {
            // Equal labels: alpha_i rises by y_i * delta and alpha_j falls by it; their sum is conserved.
            T step = NumOps.Multiply(yi, delta);
            T sum = NumOps.Add(oldAlphaI, oldAlphaJ);
            newAlphaI = NumOps.Add(oldAlphaI, step);
            newAlphaJ = NumOps.Subtract(oldAlphaJ, step);
            if (NumOps.GreaterThan(sum, ci))
            {
                if (NumOps.GreaterThan(newAlphaI, ci)) { newAlphaI = ci; newAlphaJ = NumOps.Subtract(sum, ci); }
            }
            else if (NumOps.LessThan(newAlphaJ, NumOps.Zero))
            {
                newAlphaJ = NumOps.Zero; newAlphaI = sum;
            }

            if (NumOps.GreaterThan(sum, cj))
            {
                if (NumOps.GreaterThan(newAlphaJ, cj)) { newAlphaJ = cj; newAlphaI = NumOps.Subtract(sum, cj); }
            }
            else if (NumOps.LessThan(newAlphaI, NumOps.Zero))
            {
                newAlphaI = NumOps.Zero; newAlphaJ = sum;
            }
        }

        T changeI = NumOps.Subtract(newAlphaI, oldAlphaI);
        T changeJ = NumOps.Subtract(newAlphaJ, oldAlphaJ);

        // A sub-epsilon step is noise unless it puts a multiplier onto a bound it was not on. Earlier steps can
        // leave a rounding residue (1.7e-18 where 0 was meant); working-set selection still sees that multiplier
        // as free and picks it, and the step that clears it is tiny. Rejecting that step ended the whole solve
        // with the violation still 4x the tolerance (Iris nu-SVC, 0.018 off scikit-learn's decision values).
        // LIBSVM takes the step, which moves the multiplier to its bound and out of the working set.
        if (NumOps.LessThan(NumOps.Abs(changeI), epsilon)
            && NumOps.LessThan(NumOps.Abs(changeJ), epsilon)
            && !ReachesNewBound(oldAlphaI, newAlphaI, ci)
            && !ReachesNewBound(oldAlphaJ, newAlphaJ, cj))
        {
            return false;
        }

        alphas[i] = newAlphaI;
        alphas[j] = newAlphaJ;

        // Incremental gradient update — the reason each iteration costs O(n) rather than O(n²).
        // Column i of the symmetric Q is its row i.
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && typeof(T) == typeof(double))
        {
            double[] g = Unsafe.As<T[], double[]>(ref gradient);
            double[] colI = Unsafe.As<T[], double[]>(ref columnI);
            double[] colJ = Unsafe.As<T[], double[]>(ref columnJ);
            double dI = Unsafe.As<T, double>(ref changeI);
            double dJ = Unsafe.As<T, double>(ref changeJ);
            int t = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int width = System.Numerics.Vector<double>.Count;
                var vDI = new System.Numerics.Vector<double>(dI);
                var vDJ = new System.Numerics.Vector<double>(dJ);
                for (; t <= n - width; t += width)
                {
                    var vg = new System.Numerics.Vector<double>(g, t);
                    var vi = new System.Numerics.Vector<double>(colI, t);
                    var vj = new System.Numerics.Vector<double>(colJ, t);
                    (vg + (vDI * vi + vDJ * vj)).CopyTo(g, t);
                }
            }
            for (; t < n; t++)
            {
                g[t] += dI * colI[t] + dJ * colJ[t];
            }
        }
        else if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && typeof(T) == typeof(float))
        {
            float[] g = Unsafe.As<T[], float[]>(ref gradient);
            float[] colI = Unsafe.As<T[], float[]>(ref columnI);
            float[] colJ = Unsafe.As<T[], float[]>(ref columnJ);
            float dI = Unsafe.As<T, float>(ref changeI);
            float dJ = Unsafe.As<T, float>(ref changeJ);
            int t = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int width = System.Numerics.Vector<float>.Count;
                var vDI = new System.Numerics.Vector<float>(dI);
                var vDJ = new System.Numerics.Vector<float>(dJ);
                for (; t <= n - width; t += width)
                {
                    var vg = new System.Numerics.Vector<float>(g, t);
                    var vi = new System.Numerics.Vector<float>(colI, t);
                    var vj = new System.Numerics.Vector<float>(colJ, t);
                    (vg + (vDI * vi + vDJ * vj)).CopyTo(g, t);
                }
            }
            for (; t < n; t++)
            {
                g[t] += dI * colI[t] + dJ * colJ[t];
            }
        }
        else
        {
            var change = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(new Tensor<T>(new[] { n }, new Vector<T>(columnI)), changeI),
                Engine.TensorMultiplyScalar(new Tensor<T>(new[] { n }, new Vector<T>(columnJ)), changeJ));
            Engine.TensorAdd(new Tensor<T>(new[] { n }, new Vector<T>(gradient)), change).AsSpan().CopyTo(gradient);
        }

        return true;
    }

    /// <summary>
    /// The bias and the margin of a nu-parameterized solution (LIBSVM's Solver_NU::calculate_rho).
    /// </summary>
    /// <remarks>
    /// Each class has its own threshold on the gradient: the mean over its free multipliers, or the midpoint of
    /// the bounds its multipliers at 0 and at the upper bound allow when none is free. With r1 for the positive
    /// class and r2 for the negative one, the bias is (r2 - r1) / 2 and the margin (r1 + r2) / 2. Pooling the two
    /// classes into one mean, as the single-constraint bias does, is only right when both have the same number
    /// of free multipliers.
    /// </remarks>
    private static (double Bias, double Scale) ComputeNuBiasAndScale(
        T[] alphas, Vector<T> labels, T[] gradient, Vector<T> upperBounds, int n)
    {
        if (n == 0) return (0.0, 1.0);

        double[] alpha = new Tensor<T>(new[] { n }, new Vector<T>(alphas)).Cast<double>().ToArray();
        double[] g = new Tensor<T>(new[] { n }, new Vector<T>(gradient)).Cast<double>().ToArray();
        double[] y = SolverTensorOps<T>.AsTensor(labels).Contiguous().Cast<double>().ToArray();
        double[] upper = SolverTensorOps<T>.AsTensor(upperBounds).Contiguous().Cast<double>().ToArray();

        double Threshold(bool positive)
        {
            int free = 0;
            double sum = 0.0;
            double upperLimit = double.PositiveInfinity, lowerLimit = double.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                if (y[i] > 0.0 != positive) continue;
                if (alpha[i] >= upper[i]) lowerLimit = Math.Max(lowerLimit, g[i]);
                else if (alpha[i] <= 0.0) upperLimit = Math.Min(upperLimit, g[i]);
                else
                {
                    free++;
                    sum += g[i];
                }
            }

            if (free > 0) return sum / free;
            if (!double.IsInfinity(upperLimit) && !double.IsInfinity(lowerLimit)) return (upperLimit + lowerLimit) / 2.0;
            if (!double.IsInfinity(upperLimit)) return upperLimit;
            return double.IsInfinity(lowerLimit) ? 0.0 : lowerLimit;
        }

        double r1 = Threshold(positive: true);
        double r2 = Threshold(positive: false);
        double scale = (r1 + r2) / 2.0;
        // A degenerate solution (no margin) is left unscaled rather than divided by zero.
        if (!(Math.Abs(scale) > 1e-300) || double.IsNaN(scale) || double.IsInfinity(scale)) scale = 1.0;
        return ((r2 - r1) / 2.0, scale);
    }

    /// <summary>
    /// Computes the bias of the decision function from the free multipliers.
    /// </summary>
    /// <remarks>
    /// Multipliers strictly between their bounds sit exactly on the margin, so each pins the bias
    /// precisely; averaging over them is the standard, numerically stable choice. With none free,
    /// any value between the two boundary quantities satisfies the conditions, so the midpoint is
    /// taken.
    /// </remarks>
    private static T ComputeBias(
        T[] alphas, Vector<T> labels, T[] gradient, Vector<T> upperBounds, int n)
    {
        if (n == 0) return NumOps.Zero;

        var y = SolverTensorOps<T>.AsTensor(labels);
        var alpha = new Tensor<T>(new[] { n }, new Vector<T>(alphas));
        var upper = SolverTensorOps<T>.AsTensor(upperBounds);
        var violation = Violations(y, gradient, n);

        var free = Engine.TensorMultiply(
            Engine.TensorGreaterThan(alpha, NumOps.Zero), Engine.TensorLessThan(alpha, upper));
        int freeCount = Engine.TensorNonzero(free).Shape[0];
        if (freeCount > 0)
        {
            T sum = Engine.TensorSum(Engine.TensorWhere(free, violation, Tensor<T>.CreateDefault(new[] { n }, NumOps.Zero)));
            return NumOps.Divide(sum, NumOps.FromDouble(freeCount));
        }

        // No free multiplier: the largest violation that can still increase and the smallest that can
        // still decrease (first eligible taken, then strictly better).
        int upperIndex = SolverTensorOps<T>.ScanArgMin(Engine.TensorNegate(violation), CanIncreaseAlongConstraint(y, alpha, upper));
        int lowerIndex = SolverTensorOps<T>.ScanArgMin(violation, CanDecreaseAlongConstraint(y, alpha, upper));
        bool hasUpper = upperIndex >= 0, hasLower = lowerIndex >= 0;

        if (hasUpper && hasLower)
        {
            return NumOps.Divide(
                NumOps.Add(violation.GetFlat(upperIndex), violation.GetFlat(lowerIndex)), NumOps.FromDouble(2.0));
        }

        if (hasUpper) return violation.GetFlat(upperIndex);
        if (hasLower) return violation.GetFlat(lowerIndex);

        return NumOps.Zero;
    }

    /// <summary>
    /// Whether the multiplier can move in the direction that increases <c>y_i·α_i</c> without
    /// leaving its box: 1 where alpha_k is below its bound for y &gt; 0, above zero otherwise.
    /// </summary>
    private static Tensor<T> CanIncreaseAlongConstraint(Tensor<T> label, Tensor<T> alpha, Tensor<T> upperBound)
        => Engine.TensorWhere(
            Engine.TensorGreaterThan(label, NumOps.Zero),
            Engine.TensorLessThan(alpha, upperBound),
            Engine.TensorGreaterThan(alpha, NumOps.Zero));

    /// <summary>
    /// Whether the multiplier can move in the direction that decreases <c>y_i·α_i</c> without
    /// leaving its box: 1 where alpha_k is above zero for y &gt; 0, below its bound otherwise.
    /// </summary>
    private static Tensor<T> CanDecreaseAlongConstraint(Tensor<T> label, Tensor<T> alpha, Tensor<T> upperBound)
        => Engine.TensorWhere(
            Engine.TensorGreaterThan(label, NumOps.Zero),
            Engine.TensorGreaterThan(alpha, NumOps.Zero),
            Engine.TensorLessThan(alpha, upperBound));

    private static T Min(T left, T right) => NumOps.LessThan(left, right) ? left : right;

    private static T Max(T left, T right) => NumOps.GreaterThan(left, right) ? left : right;

    private static T Clamp(T value, T low, T high) => Min(Max(value, low), high);
    /// <summary>
    /// Rows of Q kept in least-recently-used order within a memory budget, each with its double copy for the
    /// working-set selection. Arrays of evicted rows are reused, so a solve allocates only while the cache fills.
    /// </summary>
    private sealed class KernelRowCache
    {
        private readonly int _n;
        private readonly int _capacity;
        private readonly Func<int, int, T> _q;
        private readonly Dictionary<int, LinkedListNode<Entry>> _byRow = new();
        private readonly LinkedList<Entry> _recency = new();

        private sealed class Entry
        {
            internal Entry(int row, T[] values, double[] doubles)
            {
                Row = row;
                Values = values;
                Doubles = doubles;
            }

            internal int Row;
            internal readonly T[] Values;
            internal readonly double[] Doubles;
        }

        internal KernelRowCache(int n, double megabytes, Func<int, int, T> q)
        {
            _n = n;
            _q = q;
            // Bytes per cached row: the T values and their double copy.
            long perRow = Math.Max(1L, (long)n * (ElementBytes() + sizeof(double)));
            double budget = double.IsNaN(megabytes) || megabytes < 0.0 ? 0.0 : megabytes * 1024.0 * 1024.0;
            long rows = (long)Math.Min(budget / perRow, int.MaxValue);
            // Two rows are always kept: a step reads the rows of both of its multipliers at once.
            _capacity = (int)Math.Max(2L, Math.Min(rows, Math.Max(n, 2)));
        }

        internal T[] Row(int i) => Fetch(i).Values;

        internal double[] RowAsDoubles(int i) => Fetch(i).Doubles;

        private Entry Fetch(int i)
        {
            if (_byRow.TryGetValue(i, out var node))
            {
                if (!ReferenceEquals(_recency.First, node))
                {
                    _recency.Remove(node);
                    _recency.AddFirst(node);
                }

                return node.Value;
            }

            Entry entry;
            if (_byRow.Count >= _capacity && _recency.Last is { } oldest)
            {
                _recency.RemoveLast();
                _byRow.Remove(oldest.Value.Row);
                entry = oldest.Value;
                entry.Row = i;
                node = oldest;
            }
            else
            {
                entry = new Entry(i, new T[_n], new double[_n]);
                node = new LinkedListNode<Entry>(entry);
            }

            var values = entry.Values;
            for (int t = 0; t < _n; t++) values[t] = _q(i, t);
            if (_n > 0)
            {
                new Tensor<T>(new[] { _n }, new Vector<T>(values)).Cast<double>().AsSpan().CopyTo(entry.Doubles);
            }

            _recency.AddFirst(node);
            _byRow[i] = node;
            return entry;
        }

        private static int ElementBytes()
            => typeof(T) == typeof(float) || typeof(T) == typeof(int) ? 4
                : typeof(T) == typeof(decimal) ? 16
                : typeof(T) == typeof(Half) ? 2
                : 8;
    }
}
