using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Quantile Regression, a technique that estimates the conditional quantiles of a response variable
/// distribution in the linear model, providing a more complete view of the relationship between variables.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Unlike ordinary least squares regression which estimates the conditional mean of the response variable,
/// quantile regression estimates the conditional median or other quantiles of the response variable.
/// This makes it robust to outliers and useful for modeling heterogeneous conditional distributions.
/// </para>
/// <para>
/// The algorithm solves the Koenker-Bassett linear-program formulation of quantile loss exactly.
/// </para>
/// <para>
/// <b>For Beginners:</b> While standard regression tells you about the average relationship between variables, quantile regression
/// lets you explore different parts of the data distribution. For example, median regression (quantile=0.5)
/// tells you about the middle of the distribution, while quantile=0.9 tells you about the upper end.
/// This is useful when you suspect that the relationship between variables might be different for different
/// ranges of the outcome.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a quantile regression model (e.g., median regression with tau=0.5)
/// var options = new QuantileRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.5, 5.3, 8.1, 10.9, 13.7 });
///
/// // Train to estimate conditional quantile of the response
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new QuantileRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict the specified quantile for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Regression Quantiles", "https://doi.org/10.2307/1913643", Year = 1978, Authors = "Roger Koenker, Gilbert Bassett Jr.")]
public partial class QuantileRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the quantile regression model.
    /// </summary>
    /// <value>
    /// Contains the quantile, exact-solver settings, and a dense-memory safety budget.
    /// </value>
    private readonly QuantileRegressionOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new instance of the QuantileRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the quantile regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the quantile regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public QuantileRegression(QuantileRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options ?? new QuantileRegressionOptions<T>();
    }

    /// <summary>
    /// Trains the quantile regression model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This method builds and solves the exact linear-program formulation of quantile regression.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Training is the process where the model learns from your data. The algorithm starts with initial guesses
    /// for the coefficients and then iteratively improves them. At each step, it calculates how far off its
    /// predictions are, but unlike standard regression, it penalizes over-predictions and under-predictions
    /// differently based on the quantile you specified. It then adjusts the coefficients to reduce these errors.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int p = x.Columns;
        TrainingFeatureCount = p;

        if (n == 0)
        {
            throw new ArgumentException("Quantile regression requires at least one observation.", nameof(x));
        }

        if (y.Length != n)
        {
            throw new ArgumentException("Expected one target per feature row.", nameof(y));
        }

        // Quantile regression is solved EXACTLY as a linear program (Koenker and Bassett, 1978 —
        // the paper that introduced the method). Splitting each residual into its positive and
        // negative parts, u_i - v_i = y_i - (b0 + x_i . b) with u_i, v_i >= 0, turns the pinball
        // loss into something linear:
        //
        //     minimize  sum_i [ tau * u_i + (1 - tau) * v_i ]
        //     subject to  b0 + x_i . b + u_i - v_i = y_i     for every i
        //                 u_i >= 0,  v_i >= 0,  b0 and b free
        //
        // At the optimum exactly one of u_i, v_i is non-zero for each observation, so the objective
        // really is the asymmetric absolute loss: over-predictions are charged (1 - tau) and
        // under-predictions tau.
        //
        // Two things were wrong before. First, the method returned the ORDINARY LEAST SQUARES fit
        // whenever there was at least one feature — the quantile-specific code below that early
        // return was unreachable — so it estimated the conditional MEAN regardless of the requested
        // quantile, which is the one thing quantile regression exists not to do. Second, the
        // unreachable code ran gradient descent on the pinball loss, which is not differentiable at
        // zero, exactly where the optimum sits.
        // Koenker and Bassett's DUAL formulation, not the primal. The primal has one equality row
        // per observation and two slack variables per observation, so a 200-row fit builds a
        // 200-by-600 tableau and takes thousands of pivots — which at this library's generic
        // arithmetic (every add and multiply is a virtual call) runs for minutes. The dual has one
        // row per REGRESSION PARAMETER, typically two or three, and one bounded variable per
        // observation:
        //
        //     maximize  yᵀa   subject to  Zᵀa = 0,  τ−1 ≤ a ≤ τ,   Z = [1 | X]
        //
        // which is a 3-by-200 tableau for the same fit. This is the formulation Koenker's own
        // software solves, and it is why quantile regression is practical at all at scale.
        int regressionParameterCount = p + (Options.UseIntercept ? 1 : 0);

        // The solver allocates a k-by-(n + k) tableau (one column per observation plus one artificial per row), so
        // the budget is checked against that allocation, not just the k-by-n design: one row with 10,000 features
        // would otherwise pass a 10,000-entry check and then allocate 100 million doubles. It also bounds the k-by-k
        // coefficient-recovery system, since k * k never exceeds the tableau's entry count.
        long denseEntries = checked((long)regressionParameterCount * (n + (long)regressionParameterCount));
        if (denseEntries > _options.MaximumDenseLinearProgramEntries)
        {
            throw new InvalidOperationException(
                $"Exact quantile regression requires {denseEntries:N0} dense matrix entries for {n:N0} rows and {p:N0} features, " +
                $"which exceeds the configured budget of {_options.MaximumDenseLinearProgramEntries:N0}. " +
                "Use fewer rows, raise MaximumDenseLinearProgramEntries when sufficient memory is available, " +
                "or choose a large-scale quantile estimator.");
        }

        if (denseEntries > MaximumArrayLength)
        {
            throw new InvalidOperationException(
                $"Exact quantile regression requires {denseEntries:N0} dense matrix entries for {n:N0} rows and {p:N0} features, " +
                $"which exceeds the largest supported array length of {MaximumArrayLength:N0}. " +
                "Use fewer rows or features, or choose a large-scale quantile estimator.");
        }

        double quantile = _options.Quantile;

        // Z = [1 | X], the design matrix including the intercept column when one is fitted.
        int coefficientColumn = Options.UseIntercept ? 1 : 0;
        var design = Options.UseIntercept ? x.AddConstantColumn(NumOps.One) : x.Clone();

        // The dual is solved by a bounded-variable simplex (the upper-bounding technique): each a_i stays a single
        // column whose bounds the ratio test respects, instead of the general solver's extra row per bound. The
        // tableau is k-by-(n + k) rather than (n + k)-by-(2n + k), so a pivot touches k rows instead of n, and the
        // 200-row model-family fits take milliseconds instead of a minute. Substituting b = a - (tau - 1) gives
        // b in [0, 1] with Z'b = (1 - tau) Z'1, and the objective max y'a becomes max y'b.
        var designValues = DecisionTreeRegression<T>.ToDoubles(Tensor<T>.FromMatrix(design).ToVector());
        var targetValues = DecisionTreeRegression<T>.ToDoubles(y);
        if (Array.Exists(designValues, v => double.IsNaN(v) || double.IsInfinity(v)))
        {
            throw new ArgumentException("Quantile regression requires finite feature values.", nameof(x));
        }

        if (Array.Exists(targetValues, v => double.IsNaN(v) || double.IsInfinity(v)))
        {
            throw new ArgumentException("Quantile regression requires finite target values.", nameof(y));
        }

        var basicRows = SolveDualBasis(
            designValues,
            targetValues,
            n,
            regressionParameterCount,
            quantile,
            _options.SolverOptions.MaxIterations,
            _options.SolverOptions.Tolerance,
            _options.SolverOptions.DegeneratePivotsBeforeBlandsRule);

        if (basicRows is null)
        {
            throw new InvalidOperationException(
                "The quantile regression linear program did not solve within the iteration budget of " +
                $"{_options.SolverOptions.MaxIterations:N0} pivots and bound flips. Raise SolverOptions.MaxIterations.");
        }

        var fitted = RecoverCoefficients(design, y, basicRows, regressionParameterCount);

        Intercept = Options.UseIntercept ? fitted[0] : NumOps.Zero;
        var coefficients = fitted.GetSubVector(coefficientColumn, p);

        // Regularization is applied to the fitted coefficients, matching every other regression in
        // the library; the intercept is deliberately left unpenalized.
        Coefficients = Regularization.Regularize(coefficients);
    }

    /// <summary>
    /// Recovers the regression coefficients from the optimal basis of the dual.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A quantile regression fit passes exactly through <c>k</c> of the observations, where <c>k</c> is the number of
    /// estimated parameters: the observations whose dual variables are basic. Their reduced costs are zero, which is
    /// <c>z_i . beta = y_i</c> for every basic row, so the coefficients are the solution of that k-by-k system - the
    /// simplex multipliers of the dual, obtained without depending on the solver's sign convention.
    /// </para>
    /// <para>
    /// When the design is rank-deficient an artificial variable stays basic and fewer than <c>k</c> rows are basic;
    /// the SVD pseudoinverse of those rows then gives the minimum-norm coefficients that still interpolate them
    /// exactly, without the bias a ridge on the normal equations would add.
    /// </para>
    /// </remarks>
    private Vector<T> RecoverCoefficients(Matrix<T> design, Vector<T> responses, List<int> rows, int parameterCount)
    {
        if (rows.Count == 0)
        {
            // Every constraint row was redundant, which happens only for an all-zero design: every coefficient vector
            // predicts the same, and the minimum-norm solution over all rows is the zero vector.
            rows = BuildAllRows(design.Rows);
        }

        var selectedDesign = RegressionEngineOps2.GatherRows(design, rows);
        var selectedResponses = RegressionEngineOps2.Gather(responses, rows);
        if (rows.Count == parameterCount)
        {
            try
            {
                return new AiDotNet.DecompositionMethods.MatrixDecomposition.LuDecomposition<T>(selectedDesign)
                    .Solve(selectedResponses);
            }
            catch (AiDotNet.Exceptions.MatrixFactorizationException)
            {
                // The basis matrix is non-singular in double precision, but rounding to T (float) can make
                // near-duplicate columns exactly singular; the rank-revealing solve below handles that case.
            }
        }

        return new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(selectedDesign)
            .Solve(selectedResponses);
    }

    /// <summary>The largest element count a <c>double[]</c> may have on every supported runtime.</summary>
    private const long MaximumArrayLength = 0x7FEFFFFF;

    /// <summary>
    /// Tableau entries at or below this multiple of the entering column's largest entry are treated as zero in the
    /// ratio test. The constraint rows are normalized to unit scale, so this is independent of the feature units.
    /// </summary>
    private const double RelativePivotTolerance = 1e-11;

    /// <summary>
    /// The smallest feasibility tolerance used for the scaled equality residuals and variable bounds (the square
    /// root of double machine epsilon): Gauss-Jordan pivoting cannot be expected to reproduce the constraints more
    /// accurately than that, so a tighter user tolerance would reject correct bases.
    /// </summary>
    private const double FeasibilityToleranceFloor = 1.4901161193847656e-8;

    /// <summary>
    /// Solves the quantile regression dual <c>max y'b</c> subject to <c>Z'b = (1 - tau) Z'1</c>, <c>0 &lt;= b &lt;= 1</c>
    /// by a two-phase bounded-variable primal simplex, and returns the observations whose <c>b</c> is basic at the
    /// optimum (null when the iteration budget runs out).
    /// </summary>
    /// <param name="z">The design, row-major, <paramref name="n"/> by <paramref name="k"/>.</param>
    /// <param name="y">The responses.</param>
    /// <param name="n">Observations.</param>
    /// <param name="k">Regression parameters (columns of <paramref name="z"/>).</param>
    /// <param name="tau">The quantile.</param>
    /// <param name="maxIterations">Pivot and bound-flip budget shared by both phases and the cleanup between them.</param>
    /// <param name="tolerance">Optimality and feasibility tolerance, in the units of the scaled problem.</param>
    /// <param name="degenerateStepsBeforeBland">Degenerate steps in a row after which pricing switches to Bland's rule.</param>
    /// <remarks>
    /// <para>
    /// Columns <c>0..n-1</c> are the observations' <c>b_i</c> (bounds [0, 1]); columns <c>n..n+k-1</c> are one
    /// artificial per row (bounds [0, inf)), the starting basis with every <c>b_i</c> at 0. Phase one drives the
    /// artificials to zero, phase two maximizes <c>y'b</c>. Entering columns are priced by Dantzig's rule, switching to
    /// Bland's rule after a run of degenerate steps so the highly degenerate dual cannot cycle.
    /// </para>
    /// <para>
    /// Each constraint row is divided by its largest design entry and the objective by the largest response before
    /// solving. Neither changes the feasible set or the optimal basis, but together they make every tolerance a
    /// pure number, so features measured in 1e-10 or 1e12 units select the same basis as unit features.
    /// </para>
    /// </remarks>
    private static List<int>? SolveDualBasis(
        double[] z, double[] y, int n, int k, double tau, int maxIterations, double tolerance, int degenerateStepsBeforeBland)
    {
        int m = n + k;
        var tableau = new double[k * m];
        var basic = new double[k];
        var basis = new int[k];
        var atUpper = new bool[m];
        var isBasic = new bool[m];

        var rowMax = new double[k];
        for (int j = 0; j < k; j++)
        {
            double largest = 0.0;
            for (int i = 0; i < n; i++)
            {
                largest = Math.Max(largest, Math.Abs(z[i * k + j]));
            }

            rowMax[j] = largest > 0.0 ? largest : 1.0;
        }

        double yScale = 0.0;
        for (int i = 0; i < n; i++)
        {
            yScale = Math.Max(yScale, Math.Abs(y[i]));
        }

        if (yScale == 0.0)
        {
            yScale = 1.0;
        }

        // The signed right-hand side of each row, kept to recompute the basic values from the tableau's inverse.
        var rhs = new double[k];
        for (int j = 0; j < k; j++)
        {
            double sum = 0.0;
            for (int i = 0; i < n; i++)
            {
                sum += z[i * k + j] / rowMax[j];
            }

            sum *= 1.0 - tau;
            double sign = sum < 0 ? -1.0 : 1.0;
            for (int i = 0; i < n; i++)
            {
                tableau[j * m + i] = sign * z[i * k + j] / rowMax[j];
            }

            tableau[j * m + n + j] = 1.0;
            rhs[j] = sign * sum;
            basic[j] = rhs[j];
            basis[j] = n + j;
            isBasic[n + j] = true;
        }

        double feasibilityTolerance = Math.Max(tolerance, FeasibilityToleranceFloor);
        int remaining = maxIterations;
        var cost = new double[m];
        for (int j = 0; j < k; j++)
        {
            cost[n + j] = 1.0;
        }

        if (!RunBoundedSimplex(tableau, basic, basis, atUpper, isBasic, cost, n, k, m,
                ref remaining, tolerance, degenerateStepsBeforeBland))
        {
            return null;
        }

        // Phase one's optimality alone does not prove the artificials reached zero: confirm the equality residuals
        // and bounds before treating the basis as feasible.
        RefreshBasicValues(tableau, basic, atUpper, isBasic, rhs, n, k, m);
        EnsureFeasible(z, rowMax, tau, basic, basis, atUpper, n, k, feasibilityTolerance, "phase one");

        // Basic artificials (now known to be zero) are pivoted out on the structural column with the largest entry
        // in their row - a zero-step pivot; one whose row has none marks a redundant row (a rank-deficient design)
        // and stays, at zero.
        for (int r = 0; r < k; r++)
        {
            if (basis[r] < n)
            {
                continue;
            }

            int best = -1;
            double bestMagnitude = RelativePivotTolerance;
            for (int q = 0; q < n; q++)
            {
                double magnitude = Math.Abs(tableau[r * m + q]);
                if (!isBasic[q] && magnitude > bestMagnitude)
                {
                    best = q;
                    bestMagnitude = magnitude;
                }
            }

            if (best < 0)
            {
                continue;
            }

            if (remaining <= 0)
            {
                return null;
            }

            remaining--;
            isBasic[basis[r]] = false;
            atUpper[basis[r]] = false;
            Pivot(tableau, k, m, r, best);
            basis[r] = best;
            isBasic[best] = true;
            atUpper[best] = false;
        }

        RefreshBasicValues(tableau, basic, atUpper, isBasic, rhs, n, k, m);

        Array.Clear(cost, 0, m);
        for (int i = 0; i < n; i++)
        {
            cost[i] = -y[i] / yScale;
        }

        if (!RunBoundedSimplex(tableau, basic, basis, atUpper, isBasic, cost, n, k, m,
                ref remaining, tolerance, degenerateStepsBeforeBland))
        {
            return null;
        }

        RefreshBasicValues(tableau, basic, atUpper, isBasic, rhs, n, k, m);
        EnsureFeasible(z, rowMax, tau, basic, basis, atUpper, n, k, feasibilityTolerance, "phase two");

        var rows = new List<int>(k);
        for (int r = 0; r < k; r++)
        {
            if (basis[r] < n)
            {
                rows.Add(basis[r]);
            }
        }

        rows.Sort();
        return rows;
    }

    /// <summary>
    /// Recomputes the basic values from the tableau: the artificial columns hold the basis inverse, so the basic
    /// values are that inverse times the right-hand side, less the columns of the non-basic variables at their upper
    /// bound of 1. This discards the drift the incremental updates accumulate.
    /// </summary>
    private static void RefreshBasicValues(
        double[] tableau, double[] basic, bool[] atUpper, bool[] isBasic, double[] rhs, int n, int k, int m)
    {
        for (int r = 0; r < k; r++)
        {
            double value = 0.0;
            for (int j = 0; j < k; j++)
            {
                value += tableau[r * m + n + j] * rhs[j];
            }

            for (int q = 0; q < n; q++)
            {
                if (!isBasic[q] && atUpper[q])
                {
                    value -= tableau[r * m + q];
                }
            }

            basic[r] = value;
        }
    }

    /// <summary>
    /// Throws when the current solution violates a bound or a row-scaled equality <c>Z'b = (1 - tau) Z'1</c> by more
    /// than the feasibility tolerance, evaluated on the original design rather than the pivoted tableau.
    /// </summary>
    private static void EnsureFeasible(
        double[] z, double[] rowMax, double tau, double[] basic, int[] basis, bool[] atUpper, int n, int k,
        double feasibilityTolerance, string phase)
    {
        var values = new double[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = atUpper[i] ? 1.0 : 0.0;
        }

        bool feasible = true;
        for (int r = 0; r < k; r++)
        {
            if (basis[r] < n)
            {
                values[basis[r]] = basic[r];
                feasible &= basic[r] >= -feasibilityTolerance && basic[r] <= 1.0 + feasibilityTolerance;
            }
        }

        // A basic artificial is not a structural value: a positive one shows up below as the residual of its row,
        // measured against that row's scale.

        for (int j = 0; j < k && feasible; j++)
        {
            double residual = 0.0, magnitude = 0.0;
            for (int i = 0; i < n; i++)
            {
                double entry = z[i * k + j] / rowMax[j];
                residual += entry * (values[i] - (1.0 - tau));
                magnitude += Math.Abs(entry);
            }

            feasible = Math.Abs(residual) <= feasibilityTolerance * Math.Max(1.0, magnitude);
        }

        if (!feasible)
        {
            throw new InvalidOperationException(
                $"The quantile regression linear program lost feasibility in {phase}: the design is too " +
                "ill-conditioned for the exact solver. Rescale or remove nearly collinear features.");
        }
    }

    /// <summary>
    /// Minimizes <c>cost'x</c> from the current basic solution of the tableau, with structural columns
    /// (<c>&lt; n</c>) bounded to [0, 1]; artificial columns never re-enter. Each pivot or bound flip consumes one
    /// unit of <paramref name="remaining"/>; returns false when the budget is spent before optimality.
    /// </summary>
    /// <remarks>
    /// A reduced cost counts as improving only when it exceeds <paramref name="tolerance"/> times the magnitude of
    /// the cost terms that produced it, and a ratio-test entry counts as non-zero only above
    /// <see cref="RelativePivotTolerance"/> times the entering column's largest entry, so both decisions depend on
    /// the current tableau rather than on the raw data's units.
    /// </remarks>
    private static bool RunBoundedSimplex(
        double[] tableau, double[] basic, int[] basis, bool[] atUpper, bool[] isBasic, double[] cost,
        int n, int k, int m, ref int remaining, double tolerance, int degenerateStepsBeforeBland)
    {
        int degenerateSteps = 0;
        while (true)
        {
            BuildCancellation.ThrowIfRequested();
            bool bland = degenerateSteps >= degenerateStepsBeforeBland;
            int entering = -1;
            double enteringDirection = 0.0, bestScore = 0.0;
            for (int q = 0; q < n; q++)
            {
                if (isBasic[q])
                {
                    continue;
                }

                double reduced = cost[q];
                double magnitude = Math.Abs(cost[q]);
                for (int r = 0; r < k; r++)
                {
                    double term = cost[basis[r]] * tableau[r * m + q];
                    reduced -= term;
                    magnitude += Math.Abs(term);
                }

                double threshold = tolerance * magnitude;
                double direction = !atUpper[q] && reduced < -threshold ? 1.0
                    : atUpper[q] && reduced > threshold ? -1.0
                    : 0.0;
                if (direction == 0.0)
                {
                    continue;
                }

                if (bland)
                {
                    entering = q;
                    enteringDirection = direction;
                    break;
                }

                if (Math.Abs(reduced) > bestScore)
                {
                    bestScore = Math.Abs(reduced);
                    entering = q;
                    enteringDirection = direction;
                }
            }

            if (entering < 0)
            {
                return true;
            }

            if (remaining <= 0)
            {
                return false;
            }

            remaining--;

            double columnMax = 0.0;
            for (int r = 0; r < k; r++)
            {
                columnMax = Math.Max(columnMax, Math.Abs(tableau[r * m + entering]));
            }

            double pivotTolerance = RelativePivotTolerance * columnMax;

            // The entering variable is structural, so its own bound caps the step at 1 (a bound flip).
            double step = 1.0;
            int leavingRow = -1;
            bool leavesAtUpper = false;
            for (int r = 0; r < k; r++)
            {
                double change = enteringDirection * tableau[r * m + entering];
                double limit;
                bool toUpper;
                if (change > pivotTolerance)
                {
                    limit = basic[r] / change;
                    toUpper = false;
                }
                else if (change < -pivotTolerance && basis[r] < n)
                {
                    limit = (1.0 - basic[r]) / -change;
                    toUpper = true;
                }
                else
                {
                    continue;
                }

                limit = Math.Max(limit, 0.0);
                if (limit < step || (bland && limit == step && leavingRow >= 0 && basis[r] < basis[leavingRow]))
                {
                    step = limit;
                    leavingRow = r;
                    leavesAtUpper = toUpper;
                }
            }

            for (int r = 0; r < k; r++)
            {
                basic[r] -= enteringDirection * step * tableau[r * m + entering];
            }

            degenerateSteps = step <= 1e-12 ? degenerateSteps + 1 : 0;
            if (leavingRow < 0)
            {
                atUpper[entering] = !atUpper[entering];
                continue;
            }

            double enteringValue = atUpper[entering] ? 1.0 - step : step;
            int leaving = basis[leavingRow];
            isBasic[leaving] = false;
            atUpper[leaving] = leavesAtUpper;
            Pivot(tableau, k, m, leavingRow, entering);
            basis[leavingRow] = entering;
            isBasic[entering] = true;
            atUpper[entering] = false;
            basic[leavingRow] = enteringValue;
        }
    }

    /// <summary>Gauss-Jordan pivot of the k-by-m tableau on (<paramref name="row"/>, <paramref name="column"/>).</summary>
    private static void Pivot(double[] tableau, int k, int m, int row, int column)
    {
        double pivot = tableau[row * m + column];
        for (int c = 0; c < m; c++)
        {
            tableau[row * m + c] /= pivot;
        }

        for (int r = 0; r < k; r++)
        {
            double factor = tableau[r * m + column];
            if (r == row || factor == 0.0)
            {
                continue;
            }

            for (int c = 0; c < m; c++)
            {
                tableau[r * m + c] -= factor * tableau[row * m + c];
            }
        }
    }

    private static List<int> BuildAllRows(int count)
    {
        var rows = new List<int>(count);
        for (int i = 0; i < count; i++) rows.Add(i);
        return rows;
    }

    /// <summary>
    /// Makes predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A vector of predicted values for each input example.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts the specified quantile of the conditional distribution for each input example.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> After training, this method is used to make predictions on new data. For each example in your input data,
    /// it calculates the predicted value at the quantile you specified. For instance, if you set quantile=0.5,
    /// it predicts the median value; if you set quantile=0.9, it predicts the value below which 90% of the
    /// observations would fall.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (Coefficients.Length > 0 && input.Columns != Coefficients.Length)
        {
            throw new ArgumentException(
                $"Input has {input.Columns} features, but model was trained with {Coefficients.Length} features.",
                nameof(input));
        }

        // Coefficients . row + Intercept for every row at once.
        return Engine.Add(
            Engine.MatrixVectorMultiply(input, Coefficients), Engine.Fill(input.Rows, Intercept));
    }

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type and the quantile being estimated.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Model metadata provides information about the model itself, rather than the predictions it makes.
    /// For quantile regression, this includes which quantile the model is estimating (e.g., median, 90th percentile).
    /// This information can be useful for understanding and comparing different models.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Quantile"] = _options.Quantile;

        return metadata;
    }
}
