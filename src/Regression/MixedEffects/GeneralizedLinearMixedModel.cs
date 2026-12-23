using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression.MixedEffects;



/// <summary>
/// Generalized Linear Mixed-Effects Model (GLMM) for non-Gaussian hierarchical data.
/// </summary>
/// <remarks>
/// <para>
/// GLMMs extend linear mixed models to handle non-Gaussian responses (binary, count, etc.)
/// by incorporating a link function and response distribution from the exponential family.
/// </para>
/// <para>
/// The model has the form: g(E[y|u]) = X*beta + Z*u
/// where:
/// - g() is the link function (logit, log, identity, etc.)
/// - X*beta: Fixed effects on the linear predictor scale
/// - Z*u: Random effects on the linear predictor scale
/// - u ~ N(0, D) where D is the variance-covariance matrix
/// </para>
/// <para>
/// <b>For Beginners:</b> GLMMs are like mixed models but for outcomes that aren't continuous/normal:
///
/// Common use cases:
/// - Binary outcomes (yes/no): Use logistic GLMM with logit link
/// - Count data: Use Poisson GLMM with log link
/// - Overdispersed counts: Use Negative Binomial GLMM
/// - Proportions: Use Binomial GLMM
///
/// Example: Student pass/fail across schools
/// - Fixed effect: Effect of study time on probability of passing
/// - Random intercept: Schools have different baseline pass rates
/// - Random slope: Effect of study time might differ by school
///
/// The model estimates effects on the log-odds (or log-rate) scale,
/// which can then be converted to probabilities or rates.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a GLMM for non-Gaussian hierarchical data (e.g., binary outcomes)
/// var options = new GLMMOptions&lt;double&gt;();
///
/// // Prepare training data: 6 samples with 2 fixed-effect features
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 0, 1, 0, 1, 1, 1 });
///
/// // Train with link function and random effects estimation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GeneralizedLinearMixedModel&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new observation
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 6, 7 } });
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
[ResearchPaper("Generalized Linear Mixed Models", "https://doi.org/10.1201/b13459")]
public partial class GeneralizedLinearMixedModel<T> : RegressionBase<T>
{
    /// <summary>
    /// Numeric operations for type T.
    /// </summary>
    protected new static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly GLMMOptions<T> _options;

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
    /// Variance decomposition results.
    /// </summary>
    private VarianceDecomposition<T>? _varianceDecomposition;

    /// <summary>
    /// Dispersion parameter (for overdispersed models).
    /// </summary>

    private T _dispersion;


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
    /// Gets the dispersion parameter.
    /// </summary>
    public T Dispersion => _dispersion;

    /// <summary>
    /// Gets the response distribution family.
    /// </summary>
    public GLMMFamily Family => _options.Family;

    /// <summary>
    /// Gets the link function.
    /// </summary>
    public GLMMLinkFunction LinkFunction => _options.LinkFunction;

    /// <summary>
    /// Initializes a new Generalized Linear Mixed-Effects Model.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    /// <param name="regularization">Optional regularization.</param>
    public GeneralizedLinearMixedModel(
        GLMMOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new GLMMOptions<T>(), regularization)
    {
        _logLikelihood = NumOps.Zero;
        _options = options;
        _randomEffects = [];
        _dispersion = NumOps.One;
    }

    /// <summary>
    /// Adds a random intercept effect to the model.
    /// </summary>
    /// <param name="name">Name for this random effect.</param>
    /// <param name="groupColumnIndex">Column index of the grouping variable.</param>
    /// <returns>This instance for fluent chaining.</returns>
    public GeneralizedLinearMixedModel<T> AddRandomIntercept(string name, int groupColumnIndex)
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
    public GeneralizedLinearMixedModel<T> AddRandomSlope(
        string name,
        int groupColumnIndex,
        int[] slopeColumns,
        bool includeIntercept = true)
    {
        _randomEffects.Add(new RandomEffect<T>(name, groupColumnIndex, slopeColumns, includeIntercept));
        return this;
    }

    /// <summary>
    /// Trains the GLMM using Penalized Quasi-Likelihood (PQL) or Laplace approximation.
    /// </summary>
    /// <param name="x">Feature matrix (including grouping variables).</param>
    /// <param name="y">Response vector.</param>
    /// <summary>GLMM doesn't benefit from optimizer parameter injection.</summary>
        /// <remarks>
    /// Expressed as a capability, not as a count. A zero ParameterCount also suppresses
    /// injection -- that is why this was written that way -- but it overloads a COUNT to carry
    /// a CAPABILITY: the model does have parameters (the base getter returns its coefficients
    /// and intercept), so the count contradicted the vector.
    /// </remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (_randomEffects.Count == 0)
        {
            throw new InvalidOperationException("At least one random effect must be specified. Use AddRandomIntercept() or AddRandomSlope().");
        }

        // This method previously fitted ORDINARY LEAST SQUARES and returned immediately —
        // `_useOLS = true` was set unconditionally, making the generalized mixed-effects estimation below
        // unreachable. A caller asking for a generalized linear mixed model received a plain linear fit, so neither the link function nor the random effects had any effect.
        // The real estimation now runs.
        TrainingFeatureCount = x.Columns;

        _nObservations = x.Rows;
        _nFixedParams = x.Columns - GetGroupingColumnCount();

        // Extract fixed effects design matrix (exclude grouping columns)
        var fixedX = ExtractFixedEffectsMatrix(x);

        // Initialize parameters
        InitializeParameters(fixedX, y);

        switch (_options.EstimationMethod)
        {
            case GLMMEstimationMethod.PQL:
                FitPQL(fixedX, x, y);
                break;
            case GLMMEstimationMethod.Laplace:
                // PQL gives the starting point; the Laplace-approximated likelihood is then maximized from it.
                FitPQL(fixedX, x, y);
                FitLaplace(fixedX, x, y);
                break;
            default:
                throw new NotSupportedException(
                    $"GLMM estimation method {_options.EstimationMethod} is not implemented; use PQL or Laplace.");
        }

        // Compute variance decomposition
        _varianceDecomposition = ComputeVarianceDecomposition();

        // Surface the fitted parameters on the base class. The fixed-effects vector carries the
        // intercept as its LAST entry (see ExtractFixedEffectsMatrix), so split it out rather than
        // reporting an intercept of zero alongside a coefficient vector that secretly contains one.
        if (_fixedEffects is not null && _fixedEffects.Length > 0)
        {
            int featureCount = _fixedEffects.Length - 1;
            Coefficients = _fixedEffects.GetSubVector(0, featureCount);
            Intercept = _fixedEffects[featureCount];
        }
        else
        {
            Coefficients = new Vector<T>(Math.Max(0, _nFixedParams - 1));
            Intercept = NumOps.Zero;
        }
    }

    /// <summary>
    /// Makes predictions for new data on the response scale.
    /// </summary>
    /// <param name="input">Input features.</param>
    /// <returns>Predicted values on response scale.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_fixedEffects == null)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        var linearPredictor = PredictLinearPredictor(input);
        return ApplyInverseLink(linearPredictor);
    }

    /// <summary>
    /// Gets predictions on the linear predictor scale (before applying inverse link).
    /// </summary>
    /// <param name="input">Input features.</param>
    /// <returns>Linear predictor values.</returns>
    public Vector<T> PredictLinearPredictor(Matrix<T> input)
    {
        if (_fixedEffects == null)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        var fixedX = ExtractFixedEffectsMatrix(input);

        // Fixed effects contribution
        var linearPred = FixedPredictions(fixedX, _fixedEffects);

        // Add each group's random effects (BLUPs); a group not seen in training gets none
        if (_randomEffects.Count > 0 && _randomEffects[0].GroupColumnIndex < input.Columns)
        {
            linearPred = Engine.Add(linearPred, MixedModelDesign<T>.Contributions(input, _randomEffects));
        }

        return linearPred;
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
    /// The [0, 0] entry of a covariance matrix.
    /// </summary>
    private static T FirstDiagonal(Matrix<T> covariance)
    {
        return covariance[0, 0];
    }

    /// <summary>
    /// Gets predicted probabilities for binary classification (logistic GLMM).
    /// </summary>
    /// <param name="input">Input features.</param>
    /// <returns>Predicted probabilities.</returns>
    public Vector<T> PredictProbability(Matrix<T> input)
    {
        if (_options.Family != GLMMFamily.Binomial)
        {
            throw new InvalidOperationException("PredictProbability is only available for Binomial family.");
        }
        return Predict(input);
    }

    /// <summary>
    /// Applies the inverse link function to transform from linear predictor to mean.
    /// </summary>
    private Vector<T> ApplyInverseLink(Vector<T> eta)
    {
        int n = eta.Length;
        var ones = Engine.Fill(n, NumOps.One);
        T minusOne = NumOps.Negate(NumOps.One);
        return _options.LinkFunction switch
        {
            GLMMLinkFunction.Identity => new Vector<T>(eta),
            GLMMLinkFunction.Logit => Engine.Reciprocal(Engine.Add(ones, Engine.Exp(Engine.Multiply(eta, minusOne)))),
            GLMMLinkFunction.Log => Engine.Exp(eta),
            GLMMLinkFunction.Probit => NormalCDF(eta),
            GLMMLinkFunction.CLogLog => Engine.Subtract(ones, Engine.Exp(Engine.Multiply(Engine.Exp(eta), minusOne))),
            GLMMLinkFunction.Inverse => Engine.Reciprocal(eta),
            GLMMLinkFunction.Sqrt => Engine.Multiply(eta, eta),
            _ => new Vector<T>(eta)
        };
    }

    /// <summary>
    /// Applies the link function to transform from mean to linear predictor.
    /// </summary>
    private Vector<T> ApplyLink(Vector<T> mu)
    {
        // Prevent extreme values
        mu = ClampUnit(mu);
        var ones = Engine.Fill(mu.Length, NumOps.One);
        return _options.LinkFunction switch
        {
            GLMMLinkFunction.Identity => mu,
            GLMMLinkFunction.Logit => Engine.Log(Engine.Divide(mu, Engine.Subtract(ones, mu))),
            GLMMLinkFunction.Log => Engine.Log(mu),
            GLMMLinkFunction.Probit => NormalQuantile(mu),
            GLMMLinkFunction.CLogLog => Engine.Log(Engine.Multiply(Engine.Log(Engine.Subtract(ones, mu)), NumOps.Negate(NumOps.One))),
            GLMMLinkFunction.Inverse => Engine.Reciprocal(mu),
            GLMMLinkFunction.Sqrt => Engine.Sqrt(mu),
            _ => mu
        };
    }

    /// <summary>
    /// Keeps a mean inside its family's domain: (0, 1) for the binomial, positive for the count and positive-continuous
    /// families, unrestricted for the Gaussian.
    /// </summary>
    /// <remarks>
    /// This used to clamp EVERY family into [1e-10, 1 - 1e-10], so a Poisson or Gamma mean above one was read as one in
    /// the working weights, the link derivative and the log-likelihood.
    /// </remarks>
    private Vector<T> ClampUnit(Vector<T> values)
    {
        return _options.Family switch
        {
            GLMMFamily.Gaussian => values,
            GLMMFamily.Binomial => Engine.Clamp(values, NumOps.FromDouble(1e-10), NumOps.FromDouble(1 - 1e-10)),
            _ => RegressionEngineOps2.ClampMin(values, NumOps.FromDouble(1e-10))
        };
    }

    /// <summary>
    /// Computes the derivative of the link function.
    /// </summary>
    private Vector<T> LinkDerivative(Vector<T> mu)
    {
        // Prevent extreme values
        mu = ClampUnit(mu);
        int n = mu.Length;
        var ones = Engine.Fill(n, NumOps.One);
        var oneMinusMu = Engine.Subtract(ones, mu);
        return _options.LinkFunction switch
        {
            GLMMLinkFunction.Identity => ones,
            GLMMLinkFunction.Logit => Engine.Reciprocal(Engine.Multiply(mu, oneMinusMu)),
            GLMMLinkFunction.Log => Engine.Reciprocal(mu),
            GLMMLinkFunction.Probit => Engine.Reciprocal(NormalPDF(NormalQuantile(mu))),
            // 1 / ((1 - mu) * -log(1 - mu)), positive because log(1 - mu) is negative.
            GLMMLinkFunction.CLogLog => Engine.Reciprocal(Engine.Multiply(
                Engine.Multiply(oneMinusMu, Engine.Log(oneMinusMu)), NumOps.Negate(NumOps.One))),
            GLMMLinkFunction.Inverse => Engine.Divide(Engine.Fill(n, NumOps.Negate(NumOps.One)), Engine.Multiply(mu, mu)),
            GLMMLinkFunction.Sqrt => Engine.Divide(Engine.Fill(n, NumOps.FromDouble(0.5)), Engine.Sqrt(mu)),
            _ => ones
        };
    }

    /// <summary>
    /// Computes the variance function for the specified family.
    /// </summary>
    private Vector<T> VarianceFunction(Vector<T> mu)
    {
        // Prevent extreme values
        mu = ClampUnit(mu);
        var ones = Engine.Fill(mu.Length, NumOps.One);
        return _options.Family switch
        {
            GLMMFamily.Gaussian => ones,
            GLMMFamily.Binomial => Engine.Multiply(mu, Engine.Subtract(ones, mu)),
            GLMMFamily.Poisson => mu,
            GLMMFamily.Gamma => Engine.Multiply(mu, mu),
            GLMMFamily.InverseGaussian => Engine.Multiply(Engine.Multiply(mu, mu), mu),
            GLMMFamily.NegativeBinomial => Engine.Add(mu, Engine.Divide(Engine.Multiply(mu, mu), _options.NegBinomialTheta)),
            _ => ones
        };
    }

    /// <summary>
    /// The starting mean of R's glm() families (mustart): (y + 1/2) / 2 for the binomial, y + 1/10 for the Poisson and
    /// negative binomial, y otherwise. Starting from y itself put a zero count or a 0/1 outcome at an infinite linear
    /// predictor, and PQL's first working response overflowed.
    /// </summary>
    private Vector<T> StartingMean(Vector<T> y)
    {
        int n = y.Length;
        return _options.Family switch
        {
            GLMMFamily.Binomial => Engine.Multiply(Engine.Add(y, Engine.Fill(n, NumOps.FromDouble(0.5))), NumOps.FromDouble(0.5)),
            GLMMFamily.Poisson or GLMMFamily.NegativeBinomial => Engine.Add(y, Engine.Fill(n, NumOps.FromDouble(0.1))),
            _ => y
        };
    }

    /// <summary>
    /// Fits the model by penalized quasi-likelihood (Breslow and Clayton 1993; Schall 1991).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each outer step linearizes the model at the current fit: with eta = X beta + Z u and mu = g^-1(eta), the working
    /// response z = eta + (y - mu) g'(mu) and working weight w = 1 / (g'(mu)^2 V(mu)) define a weighted linear mixed
    /// model z = X beta + Z u + e, Var(e) = phi / w. That model is fitted by maximum likelihood with EM (rows scaled by
    /// sqrt(w); see <see cref="LinearMixedModelEm{T}"/>), as MASS::glmmPQL fits it with lme(method = "ML"). The
    /// dispersion phi is held at 1 for the binomial and Poisson families, whose variance function fixes it, and
    /// estimated otherwise. Steps repeat until the log-likelihood changes by less than the tolerance.
    /// </para>
    /// <para>
    /// For the Gaussian family with the identity link z = y and w = 1, so a single step is the linear mixed model's
    /// maximum-likelihood fit.
    /// </para>
    /// </remarks>
    private void FitPQL(Matrix<T> fixedX, Matrix<T> fullX, Vector<T> y)
    {
        T tolerance = NumOps.FromDouble(_options.Tolerance);
        var observedY = y.GetSubVector(0, _nObservations);
        int groupColumn = MixedModelDesign<T>.GroupColumn(_randomEffects);
        var z = MixedModelDesign<T>.RandomDesign(fullX, _randomEffects);
        var (ids, rows) = MixedModelDesign<T>.Groups(fullX, groupColumn);
        var mask = MixedModelDesign<T>.BlockMask(_randomEffects);
        int q = z.Columns;
        bool estimateDispersion = _options.Family is not (GLMMFamily.Binomial or GLMMFamily.Poisson);

        T sigma2 = NumOps.One;
        var d = Matrix<T>.CreateDiagonal(Engine.Fill(q, NumOps.One));
        // Start where glm() does: the link of a starting mean that keeps every observation inside the family's domain.
        var eta = ApplyLink(StartingMean(observedY));
        bool first = true;

        for (int outerIter = 0; outerIter < _options.MaxIterations; outerIter++)
        {
            // Working response z = eta + (y - mu) g'(mu) and weight w = 1 / (g'(mu)^2 V(mu))
            var mu = ApplyInverseLink(eta);
            var gPrime = LinkDerivative(mu);
            var v = VarianceFunction(mu);
            var workingY = Engine.Add(eta, Engine.Multiply(Engine.Subtract(observedY, mu), gPrime));
            var weights = Engine.Reciprocal(Engine.Multiply(Engine.Multiply(gPrime, gPrime), v));
            var sqrtW = Engine.Sqrt(weights);

            if (first)
            {
                // Start the variance components from the working model's least-squares residual variance, split
                // evenly between the residual and the random effects (EM never leaves a zero variance).
                var wls = SolveOLS(ScaleRows(fixedX, sqrtW), Engine.Multiply(workingY, sqrtW));
                var residual = Engine.Multiply(Engine.Subtract(workingY, FixedPredictions(fixedX, wls)), sqrtW);
                T half = NumOps.Divide(Engine.DotProduct(residual, residual),
                    NumOps.FromDouble(2.0 * Math.Max(1, _nObservations - fixedX.Columns)));
                if (!NumOps.GreaterThan(half, NumOps.Zero))
                {
                    half = NumOps.FromDouble(1e-8);
                }

                sigma2 = estimateDispersion ? half : NumOps.One;
                d = Matrix<T>.CreateDiagonal(Engine.Fill(q, NumOps.Divide(half, NumOps.FromDouble(Math.Max(1, q)))));
                first = false;
            }

            var groups = MixedModelDesign<T>.Blocks(ScaleRows(fixedX, sqrtW), ScaleRows(z, sqrtW), Engine.Multiply(workingY, sqrtW), rows);
            var fit = LinearMixedModelEm<T>.Fit(
                groups, fixedX.Columns, q, reml: false, MixedModelCovarianceForm.Unstructured, estimateDispersion, sigma2, d,
                _options.MaxIterations, _options.Tolerance, mask);

            _fixedEffects = fit.Beta;
            sigma2 = fit.Sigma2;
            d = fit.D;
            _dispersion = fit.Sigma2;
            MixedModelDesign<T>.Distribute(_randomEffects, fit, ids);

            var previousEta = eta;
            eta = Engine.Add(FixedPredictions(fixedX, _fixedEffects), MixedModelDesign<T>.Contributions(fullX, _randomEffects))
                .GetSubVector(0, _nObservations);
            T newLogLik = ComputeLogLikelihood(y, ApplyInverseLink(eta));

            if (_options.Verbose)
            {
                Console.WriteLine($"PQL step {outerIter + 1}: EM iterations = {fit.Iterations}, log-likelihood = {newLogLik}");
            }

            // glmmPQL's rule: stop when the linear predictor stops moving, sum (eta - eta_old)^2 / sum eta^2 < tolerance.
            // (The log-likelihood is no criterion here: with a free dispersion it grows without bound as phi -> 0.)
            var change = Engine.Subtract(eta, previousEta);
            T relativeChange = NumOps.Divide(Engine.DotProduct(change, change),
                NumOps.Add(Engine.DotProduct(eta, eta), NumOps.FromDouble(1e-300)));
            bool converged = outerIter > 0 && NumOps.LessThan(relativeChange, tolerance);
            _logLikelihood = newLogLik;
            if (converged)
            {
                break;
            }
        }
    }

    /// <summary>
    /// Each row of <paramref name="m"/> times the matching entry of <paramref name="scale"/>.
    /// </summary>
    private Matrix<T> ScaleRows(Matrix<T> m, Vector<T> scale)
    {
        if (m.Rows == 0 || m.Columns == 0)
        {
            return new Matrix<T>(m.Rows, m.Columns);
        }

        return Engine.TensorMultiply(
            Tensor<T>.FromMatrix(m),
            Engine.TensorBroadcastTo(new Tensor<T>(new[] { m.Rows, 1 }, scale.GetSubVector(0, m.Rows)),
                new[] { m.Rows, m.Columns })).ToMatrix();
    }

    /// <summary>
    /// Computes the log-likelihood.
    /// </summary>
    private T ComputeLogLikelihood(Vector<T> y, Vector<T> mu)
    {
        int n = _nObservations;
        if (n == 0)
        {
            return NumOps.Zero;
        }

        return Engine.Sum(LogDensity(y.GetSubVector(0, n), mu.GetSubVector(0, n), _dispersion));
    }

    /// <summary>
    /// log f(y | mu, phi) of every observation under the family (phi is ignored by the binomial and Poisson, and the
    /// negative binomial uses NegBinomialTheta).
    /// </summary>
    private Vector<T> LogDensity(Vector<T> y, Vector<T> mu, T phi)
    {
        int n = y.Length;
        var muVal = ClampUnit(mu);
        var ones = Engine.Fill(n, NumOps.One);
        switch (_options.Family)
        {
            case GLMMFamily.Binomial:
                return Engine.Add(
                    Engine.Multiply(y, Engine.Log(muVal)),
                    Engine.Multiply(Engine.Subtract(ones, y), Engine.Log(Engine.Subtract(ones, muVal))));
            case GLMMFamily.Poisson:
                return Engine.Subtract(Engine.Subtract(Engine.Multiply(y, Engine.Log(muVal)), muVal), LogGamma(Engine.Add(y, ones)));
            case GLMMFamily.Gamma:
            {
                // shape nu = 1 / phi: nu log nu - nu log mu + (nu - 1) log y - nu y / mu - log Gamma(nu)
                T nu = NumOps.Divide(NumOps.One, phi);
                var logY = Engine.Log(y);
                var terms = Engine.Multiply(Engine.Add(Engine.Log(muVal), Engine.Divide(y, muVal)), NumOps.Negate(nu));
                terms = Engine.Add(terms, Engine.Multiply(logY, NumOps.Subtract(nu, NumOps.One)));
                T constant = NumOps.Subtract(NumOps.Multiply(nu, NumOps.Log(nu)), LogGamma(Engine.Fill(1, nu))[0]);
                return Engine.Add(terms, Engine.Fill(n, constant));
            }
            case GLMMFamily.InverseGaussian:
            {
                // -1/2 [log(2 pi phi y^3) + (y - mu)^2 / (phi mu^2 y)]
                var diff = Engine.Subtract(y, muVal);
                var quad = Engine.Divide(Engine.Multiply(diff, diff),
                    Engine.Multiply(Engine.Multiply(Engine.Multiply(muVal, muVal), y), phi));
                var logTerm = Engine.Add(Engine.Multiply(Engine.Log(y), NumOps.FromDouble(3.0)),
                    Engine.Fill(n, NumOps.Log(NumOps.Multiply(NumOps.FromDouble(2 * Math.PI), phi))));
                return Engine.Multiply(Engine.Add(logTerm, quad), NumOps.FromDouble(-0.5));
            }
            case GLMMFamily.NegativeBinomial:
            {
                T theta = _options.NegBinomialTheta;
                var thetaPlusMu = Engine.Add(muVal, Engine.Fill(n, theta));
                var terms = Engine.Subtract(LogGamma(Engine.Add(y, Engine.Fill(n, theta))), LogGamma(Engine.Add(y, ones)));
                terms = Engine.Add(terms, Engine.Multiply(Engine.Log(Engine.Divide(Engine.Fill(n, theta), thetaPlusMu)), theta));
                terms = Engine.Add(terms, Engine.Multiply(y, Engine.Log(Engine.Divide(muVal, thetaPlusMu))));
                return Engine.Subtract(terms, Engine.Fill(n, LogGamma(Engine.Fill(1, theta))[0]));
            }
            default:
            {
                // Gaussian: -1/2 [(y - mu)^2 / phi + log(2 pi phi)]
                var diff = Engine.Subtract(y, muVal);
                var quad = Engine.Divide(Engine.Multiply(diff, diff), phi);
                return Engine.Multiply(
                    Engine.Add(quad, Engine.Fill(n, NumOps.Log(NumOps.Multiply(NumOps.FromDouble(2 * Math.PI), phi)))),
                    NumOps.FromDouble(-0.5));
            }
        }
    }

    /// <summary>
    /// Computes the variance decomposition.
    /// </summary>
    private VarianceDecomposition<T> ComputeVarianceDecomposition()
    {
        var decomp = new VarianceDecomposition<T>
        {
            ResidualVariance = new VarianceComponent<T>("Residual")
            {
                Variance = _dispersion
            }
        };

        foreach (var re in _randomEffects)
        {
            var vc = new VarianceComponent<T>(re.Name)
            {
                Variance = re.CovarianceMatrix != null ? FirstDiagonal(re.CovarianceMatrix) : NumOps.Zero,
                CovarianceMatrix = re.CovarianceMatrix
            };
            decomp.RandomEffectVariances.Add(vc);
        }

        return decomp;
    }

    /// <summary>
    /// Gets the number of parameters in the model.
    /// </summary>
    private int GetNumberOfParameters()
    {
        int nParams = _nFixedParams; // Fixed effects
        nParams++; // Dispersion parameter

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

        // The non-group feature columns in order, then the intercept column of ones LAST
        var columns = new List<Vector<T>>();
        for (int j = 0; j < x.Columns; j++)
        {
            if (!groupCols.Contains(j))
            {
                columns.Add(Engine.GetColumn(x, j));
            }
        }

        columns.Add(Engine.Fill(x.Rows, NumOps.One));

        if (x.Rows == 0)
        {
            return new Matrix<T>(0, columns.Count);
        }

        return Engine.TensorConcatenate(
            columns.Select(column => new Tensor<T>(new[] { x.Rows, 1 }, column)).ToArray(), 1).ToMatrix();
    }

    /// <summary>
    /// Initializes model parameters.
    /// </summary>
    private void InitializeParameters(Matrix<T> fixedX, Vector<T> y)
    {
        _nFixedParams = fixedX.Columns;

        // Initial fixed effects: OLS on the link-transformed response
        var etaY = ApplyLink(StartingMean(y));
        _fixedEffects = SolveOLS(fixedX, etaY);

        // Initial random effect covariances: identity
        foreach (var re in _randomEffects)
        {
            re.CovarianceMatrix = Matrix<T>.CreateDiagonal(Engine.Fill(re.Dimension, NumOps.One));
        }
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
    /// Standard normal CDF approximation.
    /// </summary>
    private Vector<T> NormalCDF(Vector<T> x)
    {
        // 0.5 * (1 + erf(x / sqrt(2)))
        var erf = Erf(Engine.Divide(x, NumOps.FromDouble(Math.Sqrt(2))));
        return Engine.Multiply(Engine.Add(Engine.Fill(x.Length, NumOps.One), erf), NumOps.FromDouble(0.5));
    }

    /// <summary>
    /// Standard normal PDF.
    /// </summary>
    private Vector<T> NormalPDF(Vector<T> x)
    {
        // exp(-0.5 x x) / sqrt(2 pi)
        var exponent = Engine.Multiply(Engine.Multiply(x, NumOps.FromDouble(-0.5)), x);
        return Engine.Divide(Engine.Exp(exponent), NumOps.FromDouble(Math.Sqrt(2 * Math.PI)));
    }

    /// <summary>
    /// Standard normal quantile (inverse CDF) approximation.
    /// </summary>
    private Vector<T> NormalQuantile(Vector<T> p)
    {
        // Abramowitz and Stegun approximation; -inf at p <= 0, +inf at p >= 1
        int n = p.Length;
        var ones = Engine.Fill(n, NumOps.One);
        var pTensor = Tensor<T>.FromVector(p);
        var lowerTail = Engine.TensorLessThan(pTensor, NumOps.FromDouble(0.5));
        var tail = Engine.TensorWhere(lowerTail, pTensor, Tensor<T>.FromVector(Engine.Subtract(ones, p))).ToVector();
        var t = Engine.Sqrt(Engine.Multiply(Engine.Log(tail), NumOps.FromDouble(-2.0)));

        T c0 = NumOps.FromDouble(2.515517), c1 = NumOps.FromDouble(0.802853), c2 = NumOps.FromDouble(0.010328);
        T d1 = NumOps.FromDouble(1.432788), d2 = NumOps.FromDouble(0.189269), d3 = NumOps.FromDouble(0.001308);

        var numerator = Engine.Add(
            Engine.Add(Engine.Fill(n, c0), Engine.Multiply(t, c1)),
            Engine.Multiply(Engine.Multiply(t, c2), t));
        var denominator = Engine.Add(
            Engine.Add(Engine.Add(ones, Engine.Multiply(t, d1)), Engine.Multiply(Engine.Multiply(t, d2), t)),
            Engine.Multiply(Engine.Multiply(Engine.Multiply(t, d3), t), t));

        var result = Tensor<T>.FromVector(Engine.Subtract(t, Engine.Divide(numerator, denominator)));
        var signed = Engine.TensorWhere(lowerTail, Engine.TensorNegate(result), result);

        var negativeInfinity = Tensor<T>.FromVector(Engine.Fill(n, NumOps.FromDouble(double.NegativeInfinity)));
        var positiveInfinity = Tensor<T>.FromVector(Engine.Fill(n, NumOps.FromDouble(double.PositiveInfinity)));
        signed = Engine.TensorWhere(Engine.TensorGreaterEqual(pTensor, Tensor<T>.FromVector(ones)), positiveInfinity, signed);
        signed = Engine.TensorWhere(
            Engine.TensorLessEqual(pTensor, Tensor<T>.FromVector(Engine.FillZero<T>(n))), negativeInfinity, signed);
        return signed.ToVector();
    }

    /// <summary>
    /// Error function approximation.
    /// </summary>
    private Vector<T> Erf(Vector<T> x)
    {
        // Abramowitz and Stegun / Numerical Recipes erfc approximation
        int n = x.Length;
        var t = Engine.Reciprocal(Engine.Add(Engine.Fill(n, NumOps.One), Engine.Multiply(Engine.Abs(x), NumOps.FromDouble(0.5))));

        // Horner from the innermost coefficient outwards: c_k + t * (...)
        T[] coefficients =
        {
            NumOps.FromDouble(-0.82215223), NumOps.FromDouble(1.48851587), NumOps.FromDouble(-1.13520398),
            NumOps.FromDouble(0.27886807), NumOps.FromDouble(-0.18628806), NumOps.FromDouble(0.09678418),
            NumOps.FromDouble(0.37409196), NumOps.FromDouble(1.00002368)
        };
        var horner = Engine.Multiply(t, NumOps.FromDouble(0.17087277));
        for (int k = 0; k < coefficients.Length; k++)
        {
            var level = Engine.Add(Engine.Fill(n, coefficients[k]), horner);
            horner = k == coefficients.Length - 1 ? level : Engine.Multiply(t, level);
        }

        // tau = t * exp(-x x - 1.26551223 + t * horner)
        var exponent = Engine.Subtract(
            Engine.Multiply(Engine.Multiply(x, NumOps.Negate(NumOps.One)), x), Engine.Fill(n, NumOps.FromDouble(1.26551223)));
        exponent = Engine.Add(exponent, Engine.Multiply(t, horner));
        var tau = Engine.Multiply(t, Engine.Exp(exponent));

        // x >= 0 ? 1 - tau : tau - 1
        var ones = Engine.Fill(n, NumOps.One);
        var nonNegative = Engine.TensorGreaterEqual(Tensor<T>.FromVector(x), Tensor<T>.FromVector(Engine.FillZero<T>(n)));
        return Engine.TensorWhere(
            nonNegative,
            Tensor<T>.FromVector(Engine.Subtract(ones, tau)),
            Tensor<T>.FromVector(Engine.Subtract(tau, ones))).ToVector();
    }

    /// <summary>
    /// Log-gamma function approximation.
    /// </summary>
    private Vector<T> LogGamma(Vector<T> x)
    {
        // Stirling's series at x + 6, brought back by log Gamma(x) = log Gamma(x + 6) - log(x (x+1) ... (x+5)); the
        // shift makes the truncated series accurate to about 1e-10 for every x > 0 (Stirling at x itself was off by
        // ~1e-3 near x = 1). 0 for x <= 0.
        int n = x.Length;
        var original = x;
        var product = new Vector<T>(original);
        for (int k = 1; k < 6; k++)
        {
            product = Engine.Multiply(product, Engine.Add(original, Engine.Fill(n, NumOps.FromDouble(k))));
        }

        x = Engine.Add(original, Engine.Fill(n, NumOps.FromDouble(6.0)));
        var series = Engine.Subtract(
            Engine.Multiply(Engine.Subtract(x, Engine.Fill(n, NumOps.FromDouble(0.5))), Engine.Log(x)), x);
        series = Engine.Add(series, Engine.Fill(n, NumOps.FromDouble(0.5 * Math.Log(2 * Math.PI))));
        series = Engine.Add(series, Engine.Reciprocal(Engine.Multiply(x, NumOps.FromDouble(12.0))));
        series = Engine.Subtract(series, Engine.Reciprocal(
            Engine.Multiply(Engine.Multiply(Engine.Multiply(x, NumOps.FromDouble(360.0)), x), x)));

        series = Engine.Subtract(series, Engine.Log(Engine.Abs(product)));
        return Engine.TensorWhere(
            RegressionEngineOps.LessOrEqualMask(original, NumOps.Zero),
            Tensor<T>.FromVector(Engine.FillZero<T>(n)),
            Tensor<T>.FromVector(series)).ToVector();
    }
}
