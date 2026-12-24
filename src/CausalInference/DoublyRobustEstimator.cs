using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;

using AiDotNet.Models.Parameters;

namespace AiDotNet.CausalInference;

/// <summary>
/// Implements the Doubly Robust (DR) estimator for causal effect estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Doubly Robust estimator combines outcome regression with propensity score weighting,
/// providing consistent estimates if EITHER the outcome model OR the propensity model is correct.
/// </para>
/// <para>
/// <b>For Beginners:</b> The DR estimator is like having two insurance policies:
///
/// 1. Outcome Model: Predicts outcomes based on features and treatment
/// 2. Propensity Model: Predicts who gets treated
///
/// If either model is correct, you get unbiased treatment effect estimates.
/// This "double protection" makes DR very popular in practice.
///
/// The formula combines:
/// - Predicted outcomes (if we trust the outcome model)
/// - IPW-adjusted residuals (correction if outcome model is wrong)
///
/// DR estimator:
/// τ̂ = (1/n) Σ [μ₁(Xᵢ) - μ₀(Xᵢ)]  +  (1/n) Σ [Tᵢ(Yᵢ - μ₁(Xᵢ))/e(Xᵢ) - (1-Tᵢ)(Yᵢ - μ₀(Xᵢ))/(1-e(Xᵢ))]
///
/// Where:
/// - μ₁(X), μ₀(X) = predicted outcomes under treatment/control
/// - e(X) = propensity score
/// - T = treatment indicator
/// - Y = observed outcome
///
/// The first term uses the outcome model predictions.
/// The second term "corrects" using IPW when the outcome model is wrong.
///
/// Advantages:
/// - Doubly robust: consistent if either model is correct
/// - More efficient than IPW alone when both models are good
/// - Semiparametric efficiency (achieves best possible variance)
///
/// References:
/// - Robins, Rotnitzky &amp; Zhao (1994). "Estimation of Regression Coefficients"
/// - Bang &amp; Robins (2005). "Doubly Robust Estimation"
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// var covariates = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }
/// });
/// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1, 0, 1 });   // who was treated
/// var outcome = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 2.8, 8.0, 3.4, 7.6 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DoublyRobustEstimator&lt;double&gt;(trimMin: 0.01, trimMax: 0.99))
///     .Build(covariates, treatment, outcome);
///
/// var (ate, se) = result.EstimateATE(covariates, treatment, outcome);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Doubly Robust Estimation in Missing Data and Causal Inference Models", "https://doi.org/10.1111/j.0006-341X.2005.031007.x")]
public partial class DoublyRobustEstimator<T> : CausalModelBase<T>
{
    /// <summary>
    /// Stores the logistic regression coefficients for propensity score estimation.
    /// </summary>
    private Vector<T>? _propensityCoefficients;

    /// <summary>
    /// Stores the outcome regression coefficients for treated group.
    /// </summary>
    private Vector<T>? _outcomeCoefficients1;

    /// <summary>
    /// Stores the outcome regression coefficients for control group.
    /// </summary>
    private Vector<T>? _outcomeCoefficients0;

    // The estimator's configuration. Not readonly: LoadAdditionalModelData restores it, because the estimates and
    // their bootstrap refits read it, and a restored estimator must estimate the way it was saved.

    /// <summary>
    /// Minimum propensity score to avoid extreme weights.
    /// </summary>
    private double _trimMin;

    /// <summary>
    /// Maximum propensity score to avoid extreme weights.
    /// </summary>
    private double _trimMax;

    /// <summary>
    /// Whether to use cross-fitting for debiased estimation.
    /// </summary>
    private bool _useCrossFitting;

    /// <summary>
    /// Number of folds for cross-fitting.
    /// </summary>
    private int _numFolds;

    /// <summary>
    /// Initializes a new instance of the DoublyRobustEstimator class.
    /// </summary>
    /// <param name="trimMin">Minimum propensity score. Default is 0.01.</param>
    /// <param name="trimMax">Maximum propensity score. Default is 0.99.</param>
    /// <param name="useCrossFitting">Whether to use cross-fitting for debiased estimation. Default is false.</param>
    /// <param name="numFolds">Number of folds for cross-fitting. Default is 5.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Parameters:
    ///
    /// - trimMin/trimMax: Clip propensity scores to avoid extreme weights
    ///
    /// - useCrossFitting: When true, uses "cross-fitting" which:
    ///   1. Splits data into K folds
    ///   2. For each fold, fits models on other folds and predicts on this fold
    ///   3. Combines predictions to avoid overfitting bias
    ///   This is recommended for large datasets and is required for valid inference
    ///   with flexible machine learning models.
    ///
    /// - numFolds: Number of cross-fitting folds (typically 5-10)
    ///
    /// Usage:
    /// <code>
    /// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
    /// var outcome = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
    /// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1 });   // who was treated
    /// var dr = new DoublyRobustEstimator&lt;double&gt;(useCrossFitting: true);
    /// var (ate, se) = dr.EstimateATE(features, treatment, outcome);
    /// </code>
    /// </para>
    /// </remarks>
    public DoublyRobustEstimator(
        double trimMin = 0.01,
        double trimMax = 0.99,
        bool useCrossFitting = false,
        int numFolds = 5,
        int? randomSeed = null)
        : base(randomSeed)
    {
        // Validate trimming bounds to prevent divide-by-zero in DR/IPW corrections
        if (trimMin <= 0 || trimMin >= 1)
            throw new ArgumentOutOfRangeException(nameof(trimMin),
                "trimMin must be in (0, 1) to avoid infinite weights.");
        if (trimMax <= 0 || trimMax >= 1)
            throw new ArgumentOutOfRangeException(nameof(trimMax),
                "trimMax must be in (0, 1) to avoid infinite weights.");
        if (trimMin >= trimMax)
            throw new ArgumentException("trimMin must be less than trimMax.");
        if (useCrossFitting && numFolds < 2)
            throw new ArgumentOutOfRangeException(nameof(numFolds),
                "numFolds must be at least 2 when using cross-fitting.");

        _trimMin = trimMin;
        _trimMax = trimMax;
        _useCrossFitting = useCrossFitting;
        _numFolds = numFolds;
    }

    /// <summary>
    /// Fits both propensity score and outcome models to the data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This fits two types of models:
    /// 1. Propensity score model: P(treatment | features)
    /// 2. Outcome models: E[outcome | features] separately for treated and control
    /// </para>
    /// </remarks>
    public void Fit(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        ValidateCausalData(x, treatment, outcome);
        NumFeatures = x.Columns;
        // Cross-fitting assigns the folds at random; without it, only a standard error draws anything.
        UsedSeed = _useCrossFitting ? AiDotNet.Helpers.FitSeed.Choose(RandomSeed) : null;

        if (_useCrossFitting)
        {
            // With cross-fitting, we fit models on the full data for GetParameters
            // but use cross-fit predictions for estimation
            _propensityCoefficients = FitLogisticRegression(x, treatment);
            (_outcomeCoefficients1, _outcomeCoefficients0) = FitOutcomeModels(x, treatment, outcome);
        }
        else
        {
            // Fit propensity score model
            _propensityCoefficients = FitLogisticRegression(x, treatment);

            // Fit outcome regression models separately for treated and control
            (_outcomeCoefficients1, _outcomeCoefficients0) = FitOutcomeModels(x, treatment, outcome);
        }

        IsFitted = true;
    }

    /// <summary>
    /// Fits the causal model using the ICausalModel interface signature.
    /// </summary>
    /// <param name="features">The feature matrix (covariates).</param>
    /// <param name="treatment">Treatment indicators as generic type (0 or 1).</param>
    /// <param name="outcome">The outcome variable.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method converts the generic treatment vector to integer format
    /// and fits both the propensity score model and outcome regression models. The doubly robust
    /// estimator combines these to provide consistent estimates even if one model is misspecified.
    /// </para>
    /// </remarks>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
    {
        // Convert treatment vector to int
        var treatmentInt = Engine.TensorRound(treatment.AsTensor()).Cast<int>().ToVector();

        // Call the original fit method
        Fit(features, treatmentInt, outcome);
    }

    /// <summary>
    /// Estimates treatment effects for individuals using the doubly robust estimator.
    /// </summary>
    /// <param name="features">The feature matrix for which to estimate effects.</param>
    /// <returns>A vector of estimated treatment effects.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The doubly robust estimator provides treatment effect estimates
    /// by combining outcome model predictions (what we expect to happen) with propensity score
    /// weighting (who is likely to be treated). This gives you robust estimates even if one
    /// of the models is somewhat wrong.
    /// </para>
    /// </remarks>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features)
    {
        return PredictTreatmentEffect(features);
    }

    /// <summary>
    /// Predicts outcomes under treatment for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if treated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This predicts what each individual's outcome would be if they
    /// received treatment. The doubly robust estimator has separate outcome models for
    /// treated and control groups, so this uses the treated outcome model μ₁(X).
    /// </para>
    /// </remarks>
    public override Vector<T> PredictTreated(Matrix<T> features)
    {
        EnsureFitted();

        if (_outcomeCoefficients1 is null)
        {
            throw new InvalidOperationException("Outcome models not fitted.");
        }

        return PredictOutcome(features, _outcomeCoefficients1);
    }

    /// <summary>
    /// Predicts outcomes under control for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if not treated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This predicts what each individual's outcome would be if they
    /// did NOT receive treatment. The doubly robust estimator has separate outcome models for
    /// treated and control groups, so this uses the control outcome model μ₀(X).
    /// </para>
    /// </remarks>
    public override Vector<T> PredictControl(Matrix<T> features)
    {
        EnsureFitted();

        if (_outcomeCoefficients0 is null)
        {
            throw new InvalidOperationException("Outcome models not fitted.");
        }

        return PredictOutcome(features, _outcomeCoefficients0);
    }

    /// <summary>
    /// Fits separate linear regression models for treated and control groups.
    /// </summary>
    private (Vector<T> coef1, Vector<T> coef0) FitOutcomeModels(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        // Separate data by treatment group (anything but 1 is a control, as before)
        var treatedIndices = GroupIndices(treatment, 1);
        var controlMask = Engine.TensorNotEquals(treatment.AsTensor(), 1);
        var controlCoordinates = Engine.TensorNonzero(controlMask);
        var controlIndices = Engine.Reshape(controlCoordinates, new[] { controlCoordinates.Length });

        var coef1 = FitLinearRegressionOLS(x, outcome, treatedIndices);
        var coef0 = FitLinearRegressionOLS(x, outcome, controlIndices);
        return (coef1, coef0);
    }

    /// <summary>
    /// Least-squares outcome model of the given rows: intercept first, then one slope per covariate.
    /// </summary>
    private Vector<T> FitLinearRegressionOLS(Matrix<T> x, Vector<T> outcome, Tensor<int> rows)
    {
        // [intercept, slopes...]; a group with no rows gets all-zero coefficients, as before
        int n = rows.Length;
        if (n == 0)
        {
            return new Vector<T>(x.Columns + 1);
        }

        // Least squares with a 1e-6 ridge for numerical stability: (A'A + 1e-6·I)c = A'y in the data's own units,
        // which is the base ridge fit with λ = 1e-6 / n (the intercept is left unpenalised).
        var (slopes, intercept) = FitRidgeRegression(SelectRows(x, rows), SelectElements(outcome, rows), 1e-6 / n);
        return Engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateDefault(new[] { 1 }, intercept),
            slopes.AsTensor(),
        }, 0).ToVector();
    }

    /// <summary>
    /// Predicts outcomes using the outcome regression model.
    /// </summary>
    private Vector<T> PredictOutcome(Matrix<T> x, Vector<T> coefficients)
    {
        if (coefficients.Length == 0)
        {
            return new Vector<T>(x.Rows);
        }

        // The coefficients are [intercept, one slope per covariate]. A [treatment | covariates] matrix (the layout
        // Train and Predict use) drops its treatment column first; any other width is an error. Truncating to the
        // shorter of the two shifted every covariate onto its neighbour's slope without a word.
        var covariates = x.Columns == coefficients.Length - 1 ? x : ExtractCovariates(x);
        if (covariates.Columns != coefficients.Length - 1)
        {
            throw new ArgumentException(
                $"The outcome model has {coefficients.Length - 1} slope(s) but the input has {x.Columns} column(s).",
                nameof(x));
        }

        return PredictLinear(covariates, coefficients.GetSubVector(1, covariates.Columns), coefficients[0]);
    }

    /// <summary>
    /// Estimates propensity scores using the fitted model.
    /// </summary>
    protected override Vector<T> EstimatePropensityScoresCore(Matrix<T> x)
    {
        if (_propensityCoefficients is null)
        {
            throw new InvalidOperationException("Model must be fitted first.");
        }

        var rawScores = PredictPropensityWithCoefficients(x, _propensityCoefficients);

        // Apply trimming
        return Engine.Clamp(rawScores, NumOps.FromDouble(_trimMin), NumOps.FromDouble(_trimMax));
    }

    /// <summary>
    /// Estimates the Average Treatment Effect using the Doubly Robust estimator.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The DR-ATE combines outcome model predictions with IPW corrections:
    ///
    /// τ̂_DR = (1/n) Σ [μ̂₁(X) - μ̂₀(X)] + (1/n) Σ [T(Y - μ̂₁(X))/e(X) - (1-T)(Y - μ̂₀(X))/(1-e(X))]
    ///
    /// The first term is the predicted treatment effect from the outcome model.
    /// The second term corrects for errors in the outcome model using IPW.
    /// </para>
    /// </remarks>
    public override (T estimate, T standardError) EstimateATE(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        ValidateCausalData(x, treatment, outcome);

        T ate;
        if (_useCrossFitting)
        {
            ate = ComputeDRATE_CrossFit(x, treatment, outcome);
        }
        else
        {
            ate = ComputeDRATE(x, treatment, outcome);
        }

        // Each resample refits the outcome and propensity models and repeats the same estimate (cross-fitted when
        // the point estimate is), issue #2842
        T se = RefitBootstrapStandardError<DoublyRobustEstimator<T>>(
            (model, xB, tB, oB) => model._useCrossFitting
                ? model.ComputeDRATE_CrossFit(xB, tB, oB)
                : model.ComputeDRATE(xB, tB, oB),
            x, treatment, outcome);

        return (ate, se);
    }

    private T ComputeDRATE(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var propensityScores = EstimatePropensityScores(x);
        var mu1 = PredictOutcome(x, (_outcomeCoefficients1 ?? throw new InvalidOperationException("_outcomeCoefficients1 is null where it is required.")));
        var mu0 = PredictOutcome(x, (_outcomeCoefficients0 ?? throw new InvalidOperationException("_outcomeCoefficients0 is null where it is required.")));

        return MeanDoublyRobustScore(propensityScores.AsTensor(), mu1.AsTensor(), mu0.AsTensor(), treatment, outcome);
    }

    /// <summary>
    /// Mean of the AIPW scores (μ₁ − μ₀) + T(Y − μ₁)/e − (1 − T)(Y − μ₀)/(1 − e).
    /// </summary>
    private T MeanDoublyRobustScore(Tensor<T> e, Tensor<T> mu1, Tensor<T> mu0, Vector<int> treatment, Vector<T> outcome)
    {
        var t = treatment.AsTensor().Cast<T>();
        var y = outcome.AsTensor();
        var ones = Engine.TensorOnesLike(t);

        // DR estimator: outcome model + IPW correction
        var outcomeModel = Engine.TensorSubtract(mu1, mu0);
        var treatedCorrection = Engine.TensorDivide(Engine.TensorMultiply(t, Engine.TensorSubtract(y, mu1)), e);
        var controlCorrection = Engine.TensorDivide(
            Engine.TensorMultiply(Engine.TensorSubtract(ones, t), Engine.TensorSubtract(y, mu0)),
            Engine.TensorSubtract(Engine.TensorOnesLike(e), e));
        return Engine.TensorMean(Engine.TensorAdd(outcomeModel, Engine.TensorSubtract(treatedCorrection, controlCorrection)));
    }

    private T ComputeDRATE_CrossFit(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        int n = x.Rows;
        // The fit's seed, so the same fitted model always gives the same cross-fit estimate.
        var random = AiDotNet.Helpers.FitSeed.Start(RandomSeed ?? UsedSeed, out int usedSeed);
        UsedSeed = usedSeed;

        // Create fold assignments
        var indices = Enumerable.Range(0, n).OrderBy(i => random.Next()).ToArray();
        var foldAssignment = new int[n];
        for (int i = 0; i < n; i++)
        {
            foldAssignment[indices[i]] = i % _numFolds;
        }
        var folds = new Tensor<int>(foldAssignment, new[] { n });

        // Cross-fit predictions per fold, with the rows they belong to
        var testRows = new List<Tensor<int>>();
        var mu1Parts = new List<Tensor<T>>();
        var mu0Parts = new List<Tensor<T>>();
        var propensityParts = new List<Tensor<T>>();
        T trimMin = NumOps.FromDouble(_trimMin);
        T trimMax = NumOps.FromDouble(_trimMax);

        for (int fold = 0; fold < _numFolds; fold++)
        {
            // Create train/test split
            var trainCoordinates = Engine.TensorNonzero(Engine.TensorNotEquals(folds, fold));
            var testCoordinates = Engine.TensorNonzero(Engine.TensorEquals(folds, fold));
            var trainIndices = Engine.Reshape(trainCoordinates, new[] { trainCoordinates.Length });
            var testIndices = Engine.Reshape(testCoordinates, new[] { testCoordinates.Length });
            if (testIndices.Length == 0)
            {
                continue;
            }

            // Fit models on training data
            var xTrain = SelectRows(x, trainIndices);
            var tTrain = Engine.TensorIndexSelect(treatment.AsTensor(), trainIndices, 0).ToVector();
            var yTrain = SelectElements(outcome, trainIndices);
            var propCoefs = FitLogisticRegression(xTrain, tTrain);
            var (outCoefs1, outCoefs0) = FitOutcomeModels(xTrain, tTrain, yTrain);

            // Predict on test data
            var xTest = SelectRows(x, testIndices);
            testRows.Add(testIndices);
            propensityParts.Add(Engine.Clamp(PredictPropensityWithCoefficients(xTest, propCoefs), trimMin, trimMax).AsTensor());
            mu1Parts.Add(PredictOutcome(xTest, outCoefs1).AsTensor());
            mu0Parts.Add(PredictOutcome(xTest, outCoefs0).AsTensor());
        }

        // Every row is in exactly one test fold; put the predictions back in row order
        var order = Engine.TensorArgsort(Engine.TensorConcatenate(testRows.ToArray(), 0), 0, false);
        var e = Engine.TensorIndexSelect(Engine.TensorConcatenate(propensityParts.ToArray(), 0), order, 0);
        var mu1 = Engine.TensorIndexSelect(Engine.TensorConcatenate(mu1Parts.ToArray(), 0), order, 0);
        var mu0 = Engine.TensorIndexSelect(Engine.TensorConcatenate(mu0Parts.ToArray(), 0), order, 0);

        // Compute DR estimate using cross-fit predictions
        return MeanDoublyRobustScore(e, mu1, mu0, treatment, outcome);
    }

    /// <summary>
    /// Estimates the Average Treatment Effect on the Treated.
    /// </summary>
    public override (T estimate, T standardError) EstimateATT(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        ValidateCausalData(x, treatment, outcome);

        T att = ComputeDRATT(x, treatment, outcome);
        T se = RefitBootstrapStandardError<DoublyRobustEstimator<T>>(
            (model, xB, tB, oB) => model.ComputeDRATT(xB, tB, oB),
            x, treatment, outcome);

        return (att, se);
    }

    private T ComputeDRATT(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var e = EstimatePropensityScores(x).AsTensor();
        var mu0 = PredictOutcome(x, (_outcomeCoefficients0 ?? throw new InvalidOperationException("_outcomeCoefficients0 is null where it is required."))).AsTensor();

        var treated = Engine.TensorEquals(treatment.AsTensor(), 1).Cast<T>();
        int nTreated = Engine.TensorCountNonzero(treated);
        if (nTreated == 0)
        {
            return NumOps.Zero;
        }

        var control = Engine.TensorSubtract(Engine.TensorOnesLike(treated), treated);
        var residual = Engine.TensorSubtract(outcome.AsTensor(), mu0);

        // Treated residuals minus the odds-weighted (e / (1 - e)) control residuals, over the treated count
        var odds = Engine.TensorDivide(e, Engine.TensorSubtract(Engine.TensorOnesLike(e), e));
        var contribution = Engine.TensorMultiply(Engine.TensorSubtract(treated, Engine.TensorMultiply(control, odds)), residual);
        return NumOps.Divide(Engine.TensorSum(contribution), NumOps.FromDouble(nTreated));
    }

    /// <summary>
    /// Estimates individual treatment effects.
    /// </summary>
    public override Vector<T> EstimateCATEPerIndividual(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        ValidateCausalData(x, treatment, outcome);

        var mu1 = PredictOutcome(x, (_outcomeCoefficients1 ?? throw new InvalidOperationException("_outcomeCoefficients1 is null where it is required.")));
        var mu0 = PredictOutcome(x, (_outcomeCoefficients0 ?? throw new InvalidOperationException("_outcomeCoefficients0 is null where it is required.")));

        return Engine.Subtract(mu1, mu0);
    }

    /// <summary>
    /// Predicts treatment effects for new individuals.
    /// </summary>
    public override Vector<T> PredictTreatmentEffect(Matrix<T> x)
    {
        EnsureFitted();

        if (_outcomeCoefficients1 is null || _outcomeCoefficients0 is null)
        {
            throw new InvalidOperationException("Outcome models not fitted.");
        }

        var mu1 = PredictOutcome(x, _outcomeCoefficients1);
        var mu0 = PredictOutcome(x, _outcomeCoefficients0);

        return Engine.Subtract(mu1, mu0);
    }

    /// <summary>
    /// Standard prediction - returns predicted treatment effects.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        return PredictTreatmentEffect(input);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The configuration and seed: the estimates and their bootstrap refits read them, so an estimator loaded into a
    /// default-constructed instance must keep the trimming, cross-fitting and resamples it was saved with.
    /// </remarks>
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        data["TrimMin"] = _trimMin;
        data["TrimMax"] = _trimMax;
        data["UseCrossFitting"] = _useCrossFitting;
        data["NumFolds"] = _numFolds;
        // Written as an empty string when unset, as the meta-learners write theirs.
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        return data;
    }

    /// <inheritdoc />
    /// <remarks>A legacy payload without a setting keeps this instance's value for it.</remarks>
    protected override void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        base.LoadAdditionalModelData(modelDataObj);
        if (modelDataObj["TrimMin"] is { } trimMin) _trimMin = trimMin.ToObject<double>();
        if (modelDataObj["TrimMax"] is { } trimMax) _trimMax = trimMax.ToObject<double>();
        if (modelDataObj["UseCrossFitting"] is { } useCrossFitting) _useCrossFitting = useCrossFitting.ToObject<bool>();
        if (modelDataObj["NumFolds"] is { } numFolds) _numFolds = numFolds.ToObject<int>();
        if (modelDataObj["RandomSeed"] is { } seed)
        {
            RestoreRandomSeed(seed.Type == Newtonsoft.Json.Linq.JTokenType.Integer ? seed.ToObject<int>() : null);
        }
    }

    #region IFullModel Implementation

    /// <inheritdoc />
    protected override void RegisterGeneratedParameterComponents(ParameterComponentRegistry<T> registry)
        => base.RegisterGeneratedParameterComponents(registry);

    /// <inheritdoc />
    /// <remarks>
    /// The propensity coefficients followed by both outcome models, packed exactly as before --
    /// PackParameters and UnpackParameters ARE the previous GetParameters and SetParameters,
    /// renamed rather than rewritten, so the layout is byte-for-byte unchanged.
    /// <para>
    /// What changes is where the COUNT comes from. It was inherited from CausalModelBase as
    /// NumFeatures, which the restore derives from a third of the vector length, so the estimator
    /// reported 1 parameter while holding 6 and a saved vector could not be reloaded. All three
    /// surfaces now read this one component.
    /// </para>
    /// </remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }

    /// <summary>
    /// Gets the model parameters (propensity + outcome coefficients).
    /// </summary>
    private Vector<T> PackParameters()
    {
        if (_propensityCoefficients is null ||
            _outcomeCoefficients1 is null ||
            _outcomeCoefficients0 is null)
        {
            return new Vector<T>(0);
        }

        return Engine.TensorConcatenate(new[]
        {
            _propensityCoefficients.AsTensor(),
            _outcomeCoefficients1.AsTensor(),
            _outcomeCoefficients0.AsTensor(),
        }, 0).ToVector();
    }

    /// <summary>
    /// Sets the model parameters.
    /// </summary>
    private void UnpackParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0) return;

        // Three blocks of NumFeatures + 1 (intercept and slopes): propensity, treated outcome, control outcome.
        // A vector that does not split into three equal blocks of at least an intercept is rejected rather than
        // zero-padded, which silently zeroed the trailing control-outcome coefficients.
        if (parameters.Length % 3 != 0)
        {
            throw new ArgumentException(
                $"A doubly robust parameter vector holds three equal coefficient blocks; {parameters.Length} " +
                "values do not split into three.", nameof(parameters));
        }

        int propLength = parameters.Length / 3;
        int outLength = propLength;
        _propensityCoefficients = parameters.GetSubVector(0, propLength);
        _outcomeCoefficients1 = parameters.GetSubVector(propLength, outLength);
        _outcomeCoefficients0 = parameters.GetSubVector(propLength + outLength, outLength);

        NumFeatures = propLength - 1;
        IsFitted = true;
    }

    /// <summary>
    /// Creates a new instance with specified parameters.
    /// </summary>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = new DoublyRobustEstimator<T>(_trimMin, _trimMax, _useCrossFitting, _numFolds);
        newModel.SetParameters(parameters);
        return newModel;
    }

    #endregion
}
