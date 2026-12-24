using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression.MixedEffects;

/// <summary>
/// Linear Mixed-Effects Model for hierarchical and clustered data.
/// </summary>
/// <remarks>
/// <para>
/// Linear Mixed-Effects (LME) models extend linear regression to handle grouped or
/// nested data by including both fixed effects (population-level parameters) and
/// random effects (group-level deviations from the population).
/// </para>
/// <para>
/// The model has the form: y = X*beta + Z*u + epsilon
/// where:
/// - X*beta: Fixed effects (same for all observations)
/// - Z*u: Random effects (vary by group)
/// - epsilon: Residual error
/// </para>
/// <para>
/// <b>For Beginners:</b> Mixed models are essential when your data has natural grouping:
///
/// Example: Student test scores across 50 schools
/// - Fixed effect: Effect of study time on scores (same for all schools)
/// - Random intercept: Each school may have a different baseline score level
/// - Random slope: Effect of study time might differ by school
///
/// Benefits over simple regression:
/// 1. Correct standard errors (not underestimated)
/// 2. Borrowing strength across groups (shrinkage)
/// 3. Quantify between-group variation
/// 4. Handle unbalanced data naturally
///
/// When to use mixed models:
/// - Repeated measures on individuals
/// - Students in classrooms in schools
/// - Patients in hospitals
/// - Longitudinal/panel data
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Linear Mixed-Effects model for grouped/clustered data
/// var options = new LinearMixedModelOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 fixed-effect features
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with REML estimation for fixed and random effects
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LinearMixedModel&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new observation
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.Regression)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Linear Mixed Models for Longitudinal Data", "https://doi.org/10.1007/b98969")]
public partial class LinearMixedModel<T> : RegressionBase<T>
{
    /// <summary>
    /// Numeric operations for type T.
    /// </summary>
    protected new static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly LinearMixedModelOptions<T> _options;

    /// <summary>
    /// List of random effect specifications.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private readonly List<RandomEffect<T>> _randomEffects;

    /// <summary>
    /// Fixed effects coefficients.
    /// </summary>
    [AiDotNet.Attributes.Buffer(
        Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _fixedEffects;

    /// <summary>
    /// Standard errors of the fixed effects, null when they do not exist.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _fixedEffectStandardErrors;

    /// <summary>
    /// Variance decomposition results.
    /// </summary>
    private VarianceDecomposition<T>? _varianceDecomposition;

    /// <summary>
    /// Residual variance estimate.
    /// </summary>


    private T _residualVariance;

    /// <summary>
    /// Log-likelihood of the fitted model.
    /// </summary>
    private T _logLikelihood;


    /// <summary>
    /// Number of observations.
    /// </summary>
    private int _nObservations;

    /// <summary>
    /// Number of fixed effect parameters.
    /// </summary>
    private int _nFixedParams;

    /// <summary>
    /// Gets the fixed effects coefficients.
    /// </summary>
    public Vector<T> FixedEffects => _fixedEffects ?? throw new InvalidOperationException("Model not trained.");

    /// <summary>
    /// The standard errors of <see cref="FixedEffects"/>, in the same order.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The model is not trained, or it was trained with an L1 penalty, whose estimates have no standard errors.
    /// </exception>
    public Vector<T> FixedEffectStandardErrors => _fixedEffectStandardErrors ?? throw new InvalidOperationException(
        _fixedEffects is null
            ? "Model not trained."
            : "This model has no standard errors of its fixed effects. It was trained with an L1 penalty or saved by a release " +
              "that did not compute them.");

    /// <summary>
    /// Confidence intervals of <see cref="FixedEffects"/> at the level of the options, from the normal distribution.
    /// </summary>
    /// <exception cref="InvalidOperationException">As for <see cref="FixedEffectStandardErrors"/>.</exception>
    public (Vector<T> Lower, Vector<T> Upper) FixedEffectConfidenceIntervals
        => MixedModelInference<T>.Intervals(FixedEffects, FixedEffectStandardErrors, _options.ConfidenceLevel);

    /// <summary>
    /// Gets the random effects specifications with estimated values.
    /// </summary>
    public IReadOnlyList<RandomEffect<T>> RandomEffects => _randomEffects;

    /// <summary>
    /// Gets the variance decomposition.
    /// </summary>
    public VarianceDecomposition<T> VarianceComponents =>
        _varianceDecomposition ?? throw new InvalidOperationException("Model not trained.");

    /// <summary>
    /// Gets the log-likelihood of the fitted model.
    /// </summary>
    public T LogLikelihood => _logLikelihood;

    /// <summary>
    /// Gets the AIC (Akaike Information Criterion).
    /// </summary>
    public T AIC => NumOps.Add(NumOps.Multiply(NumOps.FromDouble(-2), _logLikelihood), NumOps.FromDouble(2 * GetNumberOfParameters()));

    /// <summary>
    /// Gets the BIC (Bayesian Information Criterion).
    /// </summary>
    public T BIC => NumOps.Add(NumOps.Multiply(NumOps.FromDouble(-2), _logLikelihood), NumOps.FromDouble(Math.Log(_nObservations) * GetNumberOfParameters()));

    /// <summary>
    /// Marginal R-squared (fixed effects only).
    /// </summary>

    public T MarginalRSquared { get; private set; }

    /// <summary>
    /// Conditional R-squared (fixed + random effects).
    /// </summary>
    public T ConditionalRSquared { get; private set; }

    /// <summary>
    /// Initializes a new Linear Mixed-Effects Model.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <param name="regularization">
    /// The penalty on the fixed effects except the intercept, or null for none. The variance components are estimated
    /// without it. None, L1, L2 and Elastic Net are supported.
    /// </param>
    public LinearMixedModel(
        LinearMixedModelOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new LinearMixedModelOptions<T>(), regularization)
    {
        ConditionalRSquared = NumOps.Zero;
        MarginalRSquared = NumOps.Zero;
        _logLikelihood = NumOps.Zero;
        _residualVariance = NumOps.Zero;
        _options = options;
        _randomEffects = [];
    }

    /// <summary>
    /// Adds a random intercept effect to the model.
    /// </summary>
    /// <param name="name">Name for this random effect.</param>
    /// <param name="groupColumnIndex">Column index of the grouping variable.</param>
    /// <returns>This instance for fluent chaining.</returns>
    public LinearMixedModel<T> AddRandomIntercept(string name, int groupColumnIndex)
    {
        _randomEffects.Add(new RandomEffect<T>(name, groupColumnIndex));
        return this;
    }

    /// <summary>
    /// Adds a random slope effect to the model.
    /// </summary>
    /// <param name="name">Name for this random effect.</param>
    /// <param name="groupColumnIndex">Column index of the grouping variable.</param>
    /// <param name="slopeColumns">Column indices for random slopes.</param>
    /// <param name="includeIntercept">Whether to also include random intercept.</param>
    /// <returns>This instance for fluent chaining.</returns>
    public LinearMixedModel<T> AddRandomSlope(
        string name,
        int groupColumnIndex,
        int[] slopeColumns,
        bool includeIntercept = true)
    {
        _randomEffects.Add(new RandomEffect<T>(name, groupColumnIndex, slopeColumns, includeIntercept));
        return this;
    }

    /// <summary>
    /// Trains the Linear Mixed-Effects Model with the optimizer of the options.
    /// </summary>
    /// <param name="x">Feature matrix (including grouping variables).</param>
    /// <param name="y">Response vector.</param>
    /// <summary>LMM doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    private bool _useOLS;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (_randomEffects.Count == 0)
        {
            throw new InvalidOperationException("At least one random effect must be specified. Use AddRandomIntercept() or AddRandomSlope().");
        }

        // This method previously fitted ORDINARY LEAST SQUARES and returned immediately —
        // `_useOLS = true` was set unconditionally, making the mixed-effects (REML) estimation below
        // unreachable. A caller asking for a linear mixed model received a fixed-effects-only fit, so the random effects they declared were estimated as nothing at all.
        // The real estimation now runs.
        //
        // `_useOLS` is retained (always false for newly trained models) purely so that models
        // serialized before this fix still deserialize and predict through their stored
        // coefficients rather than silently changing behaviour on load.
        _useOLS = false;
        TrainingFeatureCount = x.Columns;

        // Validate grouping column indices are within bounds
        foreach (var re in _randomEffects)
        {
            if (re.GroupColumnIndex >= x.Columns)
            {
                throw new ArgumentException(
                    $"Random effect '{re.Name}' references group column index {re.GroupColumnIndex}, " +
                    $"but input matrix only has {x.Columns} columns (valid indices: 0 to {x.Columns - 1}). " +
                    $"The group column must be included in the input matrix.");
            }
        }

        _nObservations = x.Rows;
        _nFixedParams = x.Columns - GetGroupingColumnCount() + (_options.UseIntercept ? 1 : 0);

        // Extract fixed effects design matrix (exclude grouping columns)
        var fixedX = ExtractFixedEffectsMatrix(x);

        // Fit by ML or REML, per EstimationMethod; see LinearMixedModelEm and LinearMixedModelScoring for the algorithms.
        FitVarianceComponents(fixedX, x, y);

        // Compute R-squared if requested
        if (_options.ComputeRSquared)
        {
            ComputeRSquaredValues(fixedX, x, y);
        }

        if (!_options.ComputeBLUPs)
        {
            foreach (var effect in _randomEffects) effect.GroupCoefficients = [];
        }

        // Surface the fit through the base class's Intercept/Coefficients contract. The first
        // fixed effect is the intercept when there is one, so it is reported as the intercept
        // rather than as a coefficient belonging to a feature that does not exist.
        var fitted = _fixedEffects ?? new Vector<T>(_nFixedParams);

        if (_options.UseIntercept && fitted.Length > 0)
        {
            Intercept = fitted[0];

            Coefficients = RegressionEngineOps2.Slice(fitted, 1, fitted.Length - 1);
        }
        else
        {
            Intercept = NumOps.Zero;
            Coefficients = fitted;
        }
    }

    /// <summary>
    /// Makes predictions for new data.
    /// </summary>
    /// <param name="input">Input features.</param>
    /// <returns>Predicted values.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // OLS path
        if (_useOLS)
        {
            return base.Predict(input);
        }

        if (_fixedEffects == null)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        int n = input.Rows;
        var fixedX = ExtractFixedEffectsMatrix(input);

        // Fixed effects contribution
        var predictions = FixedPredictions(fixedX, _fixedEffects);

        // Add each group's random effects (BLUPs); a group not seen in training gets none
        if (_randomEffects.Count > 0 && _randomEffects[0].GroupColumnIndex < input.Columns)
        {
            predictions = Engine.Add(predictions, MixedModelDesign<T>.Contributions(input, _randomEffects));
        }

        return predictions;
    }

    /// <summary>
    /// fixedX * fixedEffects over the first _nFixedParams columns.
    /// </summary>
    private Vector<T> FixedPredictions(Matrix<T> fixedX, Vector<T> fixedEffects)
    {
        if (fixedX.Rows == 0 || _nFixedParams == 0)
        {
            return new Vector<T>(fixedX.Rows);
        }

        var design = fixedX.Columns == _nFixedParams ? fixedX : fixedX.GetSubMatrix(0, 0, fixedX.Rows, _nFixedParams);
        return Engine.MatrixVectorMultiply(design, fixedEffects.GetSubVector(0, _nFixedParams));
    }

    /// <summary>
    /// Gets the number of parameters in the model.
    /// </summary>
    private int GetNumberOfParameters()
    {
        int nParams = _nFixedParams; // Fixed effects
        nParams++; // Residual variance

        foreach (var re in _randomEffects)
        {
            int dim = re.Dimension;
            nParams += (dim * (dim + 1)) / 2; // Unique elements of variance-covariance matrix
        }

        return nParams;
    }

    /// <summary>
    /// Gets the number of grouping columns.
    /// </summary>
    private int GetGroupingColumnCount()
    {
        var groupCols = new HashSet<int>();
        foreach (var re in _randomEffects)
        {
            groupCols.Add(re.GroupColumnIndex);
        }
        return groupCols.Count;
    }

    /// <summary>
    /// Extracts the fixed effects design matrix.
    /// </summary>
    private Matrix<T> ExtractFixedEffectsMatrix(Matrix<T> x)
    {
        var groupCols = new HashSet<int>();
        foreach (var re in _randomEffects)
        {
            groupCols.Add(re.GroupColumnIndex);
        }

        // The leading column of ones is the FIXED intercept (Laird and Ware: y = X b + Z u + e puts it
        // in X and makes the random effects mean-zero deviations around it); the non-group feature
        // columns follow in order.
        var columns = new List<Vector<T>>();
        if (_options.UseIntercept)
        {
            columns.Add(Engine.Fill(x.Rows, NumOps.One));
        }

        for (int j = 0; j < x.Columns; j++)
        {
            if (!groupCols.Contains(j))
            {
                columns.Add(Engine.GetColumn(x, j));
            }
        }

        if (columns.Count == 0 || x.Rows == 0)
        {
            return new Matrix<T>(x.Rows, columns.Count);
        }

        return Engine.TensorConcatenate(
            columns.Select(column => new Tensor<T>(new[] { x.Rows, 1 }, column)).ToArray(), 1).ToMatrix();
    }

    /// <summary>
    /// Fits the fixed effects, the variance components and the BLUPs by EM (see <see cref="LinearMixedModelEm{T}"/>).
    /// </summary>
    /// <remarks>
    /// Starts from the ordinary-least-squares fit with its residual variance split evenly between the residual and
    /// the random effects. No algorithm leaves a zero variance, so the start must be positive.
    /// </remarks>
    private void FitVarianceComponents(Matrix<T> fixedX, Matrix<T> fullX, Vector<T> y)
    {
        int groupColumn = MixedModelDesign<T>.GroupColumn(_randomEffects);
        var z = MixedModelDesign<T>.RandomDesign(fullX, _randomEffects);
        var (ids, rows) = MixedModelDesign<T>.Groups(fullX, groupColumn);
        var groups = MixedModelDesign<T>.Blocks(fixedX, z, y, rows);
        int q = z.Columns;

        var olsResiduals = ComputeResiduals(fixedX, y, SolveOLS(fixedX, y));
        T halfVariance = NumOps.Multiply(ComputeVariance(olsResiduals), NumOps.FromDouble(0.5));
        var mask = MixedModelDesign<T>.BlockMask(_randomEffects);
        var startD = Matrix<T>.CreateDiagonal(Engine.Fill(q, NumOps.Divide(halfVariance, NumOps.FromDouble(Math.Max(1, q)))));

        bool reml = _options.EstimationMethod == MixedEffectsEstimationMethod.REML;
        var fit = LinearMixedModelEm<T>.Fit(
            groups, fixedX.Columns, q, reml, MixedModelCovarianceForm.Unstructured, estimateSigma2: true, halfVariance, startD,
            _options.MaxIterations, _options.Tolerance, mask, _options.Optimizer, _options.BoundVarianceComponents, _options.UseSVD);
        (double, double[])? errors = _options.ComputeVarianceCI
            ? new LinearMixedModelScoring<T>(groups, fixedX.Columns, q, reml, heldSigma2: null, _options.UseSVD)
                .StandardErrors(fit.D, NumOps.ToDouble(fit.Sigma2), mask)
            : null;
        var (l1, l2) = GetPenalty();
        fit = LinearMixedModelEm<T>.Penalize(
            groups, fit, reml, _options.UseIntercept ? 0 : null, l1, l2);

        if (_options.Verbose)
        {
            Console.WriteLine($"{_options.Optimizer} stopped after {fit.Iterations} iterations (converged: {fit.Converged}); log-likelihood = {fit.LogLikelihood}");
        }

        _fixedEffects = fit.Beta;
        _residualVariance = fit.Sigma2;
        _logLikelihood = fit.LogLikelihood;
        MixedModelDesign<T>.Distribute(_randomEffects, fit, ids);
        _varianceDecomposition = MixedModelInference<T>.Components(
            _randomEffects, fit.Sigma2, errors, _options.ConfidenceLevel, _options.BoundVarianceComponents);
        _fixedEffectStandardErrors = l1 > 0.0 ? null : Engine.Sqrt(fit.BetaCovariance.Diagonal());
    }

    /// <summary>
    /// Computes marginal and conditional R-squared.
    /// </summary>
    private void ComputeRSquaredValues(Matrix<T> fixedX, Matrix<T> fullX, Vector<T> y)
    {
        if (_fixedEffects == null) return;

        int n = y.Length;
        T yMean = NumOps.Divide(n == 0 ? NumOps.Zero : Engine.Sum(y), NumOps.FromDouble(n));
        var meanVector = Engine.Fill(n, yMean);

        // Total sum of squares
        T ssTot = SumOfSquaredDeviations(y, meanVector);

        // Marginal R^2: variance explained by the fixed effects
        var fixedPred = FixedPredictions(fixedX, _fixedEffects).GetSubVector(0, n);
        MarginalRSquared = NumOps.Divide(SumOfSquaredDeviations(fixedPred, meanVector), ssTot);

        // Conditional R^2: variance explained by fixed + random effects
        var fullPred = Predict(fullX).GetSubVector(0, n);
        ConditionalRSquared = NumOps.Divide(SumOfSquaredDeviations(fullPred, meanVector), ssTot);
    }

    /// <summary>
    /// sum_i (values[i] - reference[i])^2.
    /// </summary>
    private T SumOfSquaredDeviations(Vector<T> values, Vector<T> reference)
    {
        if (values.Length == 0)
        {
            return NumOps.Zero;
        }

        var deviations = Engine.Subtract(values, reference);
        return Engine.DotProduct(deviations, deviations);
    }

    /// <summary>
    /// Solves ordinary least squares.
    /// </summary>
    private static Vector<T> SolveOLS(Matrix<T> x, Vector<T> y)
    {
        // Minimum-norm least squares (SVD), so collinear columns do not make the start fail
        return new AiDotNet.DecompositionMethods.MatrixDecomposition.SvdDecomposition<T>(x).Solve(y);
    }

    /// <summary>
    /// Computes residuals.
    /// </summary>
    private Vector<T> ComputeResiduals(Matrix<T> x, Vector<T> y, Vector<T> beta)
    {
        var pred = x.Multiply(beta);
        return Engine.Subtract(y, pred);
    }

    /// <summary>
    /// Computes variance of a vector.
    /// </summary>
    private T ComputeVariance(Vector<T> v)
    {
        // Sample variance (two-pass: mean, then deviations), divided by n - 1
        int n = v.Length;
        T mean = NumOps.Divide(n == 0 ? NumOps.Zero : Engine.Sum(v), NumOps.FromDouble(n));
        T variance = SumOfSquaredDeviations(v, Engine.Fill(n, mean));
        return NumOps.Divide(variance, NumOps.FromDouble(n - 1));
    }
}
