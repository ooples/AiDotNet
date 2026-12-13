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
        long denseEntries = checked((long)regressionParameterCount * n);
        if (denseEntries > _options.MaximumDenseLinearProgramEntries)
        {
            throw new InvalidOperationException(
                $"Exact quantile regression requires {denseEntries:N0} dense matrix entries for {n:N0} rows and {p:N0} features, " +
                $"which exceeds the configured budget of {_options.MaximumDenseLinearProgramEntries:N0}. " +
                "Use fewer rows, raise MaximumDenseLinearProgramEntries when sufficient memory is available, " +
                "or choose a large-scale quantile estimator.");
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
        var basicRows = SolveDualBasis(
            DecisionTreeRegression<T>.ToDoubles(Tensor<T>.FromMatrix(design).ToVector()),
            DecisionTreeRegression<T>.ToDoubles(y),
            n,
            regressionParameterCount,
            quantile,
            _options.SolverOptions.MaxIterations,
            _options.SolverOptions.Tolerance,
            _options.SolverOptions.DegeneratePivotsBeforeBlandsRule);

        if (basicRows is null)
        {
            throw new InvalidOperationException(
                "The quantile regression linear program did not solve within the iteration budget. " +
                "This usually means the design matrix contains non-finite values.");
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
    /// least squares over those rows (with a negligible ridge) then gives the minimum-norm interpolation.
    /// </para>
    /// </remarks>
    private Vector<T> RecoverCoefficients(Matrix<T> design, Vector<T> responses, List<int> rows, int parameterCount)
    {
        if (rows.Count == 0)
        {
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
            catch (Exception)
            {
                // A singular basis (exact ties in the design) falls through to the ridge-stabilized normal equations.
            }
        }

        var selectedDesignT = Engine.MatrixTranspose(selectedDesign);
        var normal = RegressionEngineOps2.AddDiagonal(
            Engine.MatrixMultiply(selectedDesignT, selectedDesign), NumOps.FromDouble(1e-12));
        var rightHandSide = Engine.MatrixVectorMultiply(selectedDesignT, selectedResponses);
        try
        {
            return new AiDotNet.DecompositionMethods.MatrixDecomposition.LuDecomposition<T>(normal).Solve(rightHandSide);
        }
        catch (Exception)
        {
            return new Vector<T>(parameterCount);
        }
    }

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
    /// <param name="maxIterations">Pivot and bound-flip budget per phase.</param>
    /// <param name="tolerance">Optimality and feasibility tolerance, relative to the data's scale.</param>
    /// <param name="degenerateStepsBeforeBland">Degenerate steps in a row after which pricing switches to Bland's rule.</param>
    /// <remarks>
    /// Columns <c>0..n-1</c> are the observations' <c>b_i</c> (bounds [0, 1]); columns <c>n..n+k-1</c> are one
    /// artificial per row (bounds [0, inf)), the starting basis with every <c>b_i</c> at 0. Phase one drives the
    /// artificials to zero, phase two maximizes <c>y'b</c>. Entering columns are priced by Dantzig's rule, switching to
    /// Bland's rule after a run of degenerate steps so the highly degenerate dual cannot cycle.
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

        double yScale = 1.0, zScale = 1.0;
        for (int i = 0; i < n; i++)
        {
            yScale = Math.Max(yScale, Math.Abs(y[i]));
            for (int j = 0; j < k; j++)
            {
                zScale = Math.Max(zScale, Math.Abs(z[i * k + j]));
            }
        }

        double pivotTolerance = 1e-11 * zScale;
        for (int j = 0; j < k; j++)
        {
            double rhs = 0.0;
            for (int i = 0; i < n; i++)
            {
                rhs += z[i * k + j];
            }

            rhs *= 1.0 - tau;
            double sign = rhs < 0 ? -1.0 : 1.0;
            for (int i = 0; i < n; i++)
            {
                tableau[j * m + i] = sign * z[i * k + j];
            }

            tableau[j * m + n + j] = 1.0;
            basic[j] = sign * rhs;
            basis[j] = n + j;
            isBasic[n + j] = true;
        }

        var cost = new double[m];
        for (int j = 0; j < k; j++)
        {
            cost[n + j] = 1.0;
        }

        if (!RunBoundedSimplex(tableau, basic, basis, atUpper, isBasic, cost, n, k, m, allowArtificialEntry: false,
                maxIterations, tolerance * Math.Max(1.0, n * zScale), pivotTolerance, degenerateStepsBeforeBland))
        {
            return null;
        }

        // Basic artificials left at zero are pivoted out on any structural column with a non-zero entry; one that
        // has none marks a redundant row (a rank-deficient design) and stays, at zero.
        for (int r = 0; r < k; r++)
        {
            if (basis[r] < n)
            {
                continue;
            }

            for (int q = 0; q < n; q++)
            {
                if (!isBasic[q] && Math.Abs(tableau[r * m + q]) > pivotTolerance)
                {
                    double enteringValue = atUpper[q] ? 1.0 : 0.0;
                    isBasic[basis[r]] = false;
                    atUpper[basis[r]] = false;
                    Pivot(tableau, k, m, r, q);
                    basis[r] = q;
                    isBasic[q] = true;
                    atUpper[q] = false;
                    basic[r] = enteringValue;
                    break;
                }
            }
        }

        Array.Clear(cost, 0, m);
        for (int i = 0; i < n; i++)
        {
            cost[i] = -y[i];
        }

        if (!RunBoundedSimplex(tableau, basic, basis, atUpper, isBasic, cost, n, k, m, allowArtificialEntry: false,
                maxIterations, tolerance * yScale * zScale, pivotTolerance, degenerateStepsBeforeBland))
        {
            return null;
        }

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
    /// Minimizes <c>cost'x</c> from the current basic solution of the tableau, with structural columns
    /// (<c>&lt; n</c>) bounded to [0, 1] and artificial columns to [0, inf). Returns false when the iteration budget
    /// runs out or the problem is unbounded.
    /// </summary>
    private static bool RunBoundedSimplex(
        double[] tableau, double[] basic, int[] basis, bool[] atUpper, bool[] isBasic, double[] cost,
        int n, int k, int m, bool allowArtificialEntry, int maxIterations, double costTolerance, double pivotTolerance,
        int degenerateStepsBeforeBland)
    {
        int degenerateSteps = 0;
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            bool bland = degenerateSteps >= degenerateStepsBeforeBland;
            int entering = -1;
            double enteringDirection = 0.0, bestScore = 0.0;
            int columns = allowArtificialEntry ? m : n;
            for (int q = 0; q < columns; q++)
            {
                if (isBasic[q])
                {
                    continue;
                }

                double reduced = cost[q];
                for (int r = 0; r < k; r++)
                {
                    reduced -= cost[basis[r]] * tableau[r * m + q];
                }

                double direction = !atUpper[q] && reduced < -costTolerance ? 1.0
                    : atUpper[q] && reduced > costTolerance ? -1.0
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

            double upperOfEntering = entering < n ? 1.0 : double.PositiveInfinity;
            double step = upperOfEntering;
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

            if (double.IsPositiveInfinity(step))
            {
                return false;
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

            double enteringValue = atUpper[entering] ? upperOfEntering - step : step;
            int leaving = basis[leavingRow];
            isBasic[leaving] = false;
            atUpper[leaving] = leavesAtUpper;
            Pivot(tableau, k, m, leavingRow, entering);
            basis[leavingRow] = entering;
            isBasic[entering] = true;
            atUpper[entering] = false;
            basic[leavingRow] = enteringValue;
        }

        return false;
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
