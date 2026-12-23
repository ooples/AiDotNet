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
/// The effect per person is a linear regression of each person's term of that formula on the features, which is the DR-learner
/// (Kennedy 2020) and what EconML's LinearDRLearner does. The average effect is the mean of the same terms.
///
/// References:
/// - Robins, Rotnitzky &amp; Zhao (1994). "Estimation of Regression Coefficients"
/// - Bang &amp; Robins (2005). "Doubly Robust Estimation"
/// - Kennedy (2020). "Towards optimal doubly robust estimation of heterogeneous causal effects"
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
///     .ConfigureModel(new DoublyRobustEstimator&lt;double&gt;())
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
    /// <summary>The intercept and slopes of the logistic regression of the treatment; zero with a supplied propensity model.</summary>
    private Vector<T>? _propensityCoefficients;

    /// <summary>The intercept, slopes and treatment slope of the linear outcome model; zero with a supplied outcome model.</summary>
    private Vector<T>? _outcomeCoefficients;

    /// <summary>The intercept and slopes of the effect per person.</summary>
    private Vector<T>? _effectCoefficients;

    /// <summary>The supplied models, which every fit copies; null uses the built-in ones.</summary>
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _outcomeModel;
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _propensityModel;

    /// <summary>The copies of the supplied models trained on all rows; empty with the built-in models.</summary>
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedOutcomeModel = new();
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedPropensityModel = new();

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

    /// <summary>Draws the folds. Drawn once, so that every call splits the same rows alike.</summary>
    private int _foldSeed;

    /// <summary>
    /// Initializes a new instance of the DoublyRobustEstimator class.
    /// </summary>
    /// <param name="trimMin">Propensity scores below this count as this. Default is 0.000001, as in EconML.</param>
    /// <param name="trimMax">Propensity scores above this count as this. Default is 0.999999, as in EconML.</param>
    /// <param name="useCrossFitting">
    /// Whether each person's terms come from models trained on other people, so that a flexible model cannot fit the person it
    /// corrects. Default is true.
    /// </param>
    /// <param name="numFolds">
    /// The number of parts the people are split into for cross-fitting, with the same share of treated people in each. Default
    /// is 2, as in EconML.
    /// </param>
    /// <param name="randomSeed">Draws the parts and the resamples of the standard errors; null draws a new one.</param>
    /// <param name="outcomeModel">
    /// Predicts the outcome from the covariates followed by the 0/1 treatment. Every fit trains copies of it. Null uses linear
    /// regression.
    /// </param>
    /// <param name="propensityModel">
    /// Gives the probability of treatment from the covariates: a classifier with probabilities, or a model that predicts the
    /// probability. Null uses logistic regression with scikit-learn's default penalty.
    /// </param>
    /// <remarks>
    /// <para>
    /// EconML's DRLearner picks a random forest or a penalized linear model by cross-validation when no models are given. Here
    /// the default is a linear and a logistic regression, so give both the same models to compare the results.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The defaults are a good start. Supply a flexible outcome model, such as a random forest, when you
    /// expect curved relations.
    ///
    /// Usage:
    /// <code>
    /// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
    /// var outcome = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
    /// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1 });   // who was treated
    /// var dr = new DoublyRobustEstimator&lt;double&gt;();
    /// var (ate, se) = dr.EstimateATE(features, treatment, outcome);
    /// </code>
    /// </para>
    /// </remarks>
    public DoublyRobustEstimator(
        double trimMin = 1e-6,
        double trimMax = 0.999999,
        bool useCrossFitting = true,
        int numFolds = 2,
        int? randomSeed = null,
        IFullModel<T, Matrix<T>, Vector<T>>? outcomeModel = null,
        IFullModel<T, Matrix<T>, Vector<T>>? propensityModel = null)
        : base(randomSeed)
    {
        // Validate trimming bounds to prevent divide-by-zero in DR/IPW corrections
        if (!(trimMin > 0 && trimMin < 1))
            throw new ArgumentOutOfRangeException(nameof(trimMin),
                "trimMin must be in (0, 1) to avoid infinite weights.");
        if (!(trimMax > 0 && trimMax < 1))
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
        _outcomeModel = outcomeModel;
        _propensityModel = propensityModel;
        _foldSeed = randomSeed ?? RandomHelper.CreateSecureRandom().Next();
    }

    /// <summary>
    /// Fits the propensity model, the outcome model and the effect per person.
    /// </summary>
    public void Fit(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        ValidateCausalData(x, treatment, outcome);
        FitWithFolds(x, treatment, outcome, DrawFolds(treatment));
    }

    /// <summary>Fits with a given fold per row; null trains and predicts on all rows.</summary>
    internal void FitWithFolds(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[]? folds)
    {
        NumFeatures = x.Columns;
        var models = FitModels(x, treatment, outcome);
        _propensityCoefficients = models.PropensityCoefficients;
        _outcomeCoefficients = models.OutcomeCoefficients;
        _fittedOutcomeModel = AsList(models.Outcome);
        _fittedPropensityModel = AsList(models.Propensity);

        var (slopes, intercept) = FitRidgeRegression(x, Terms(Nuisances(x, treatment, outcome, folds), treatment, outcome), 0);
        _effectCoefficients = WithIntercept(intercept, slopes);
        IsFitted = true;

        static List<IFullModel<T, Matrix<T>, Vector<T>>> AsList(IFullModel<T, Matrix<T>, Vector<T>>? model)
            => model is null ? new() : new() { model };
    }

    /// <summary>
    /// Fits the causal model using the ICausalModel interface signature.
    /// </summary>
    /// <param name="features">The feature matrix (covariates).</param>
    /// <param name="treatment">Treatment indicators as generic type (0 or 1).</param>
    /// <param name="outcome">The outcome variable.</param>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
        => Fit(features, Engine.TensorRound(treatment.AsTensor()).Cast<int>().ToVector(), outcome);

    /// <summary>The models of one training set: coefficients for the built-in ones, trained copies for supplied ones.</summary>
    private readonly record struct Models(
        Vector<T> PropensityCoefficients,
        Vector<T> OutcomeCoefficients,
        IFullModel<T, Matrix<T>, Vector<T>>? Propensity,
        IFullModel<T, Matrix<T>, Vector<T>>? Outcome);

    private Models FitModels(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var labels = treatment.AsTensor().Cast<T>();
        var design = WithTreatment(x, Engine.Reshape(labels, new[] { x.Rows, 1 }));
        var propensity = _propensityModel is null ? null : TrainCopy(_propensityModel, x, labels.ToVector());
        var outcomes = _outcomeModel is null ? null : TrainCopy(_outcomeModel, design, outcome);
        var propensityCoefficients = propensity is null ? FitLogisticRegression(x, treatment) : new Vector<T>(x.Columns + 1);
        var outcomeCoefficients = new Vector<T>(x.Columns + 2);
        if (outcomes is null)
        {
            var (slopes, intercept) = FitRidgeRegression(design, outcome, 0);
            outcomeCoefficients = WithIntercept(intercept, slopes);
        }

        return new Models(propensityCoefficients, outcomeCoefficients, propensity, outcomes);
    }

    private Matrix<T> WithTreatment(Matrix<T> x, Tensor<T> treatment)
        => Engine.TensorConcatenate(new[] { Tensor<T>.FromMatrix(x), treatment }, 1).ToMatrix();

    private Vector<T> WithIntercept(T intercept, Vector<T> slopes)
        => Engine.TensorConcatenate(new[] { Tensor<T>.CreateDefault(new[] { 1 }, intercept), slopes.AsTensor() }, 0).ToVector();

    private Vector<T> PredictOutcome(Models models, Matrix<T> x, T treatment)
    {
        var design = WithTreatment(x, Tensor<T>.CreateDefault(new[] { x.Rows, 1 }, treatment));
        return models.Outcome?.Predict(design)
            ?? PredictLinear(design, models.OutcomeCoefficients.GetSubVector(1, design.Columns), models.OutcomeCoefficients[0]);
    }

    private Vector<T> PredictPropensity(Models models, Matrix<T> x)
        => Engine.Clamp(
            models.Propensity is null
                ? PredictPropensityWithCoefficients(x, models.PropensityCoefficients)
                : PredictProbability(models.Propensity, x),
            NumOps.FromDouble(_trimMin), NumOps.FromDouble(_trimMax));

    /// <summary>The models fitted on all rows.</summary>
    private Models Fitted
    {
        get
        {
            EnsureFitted();
            if (_propensityCoefficients is null || _outcomeCoefficients is null)
                throw new InvalidOperationException("The propensity and outcome models are not fitted.");
            return new Models(_propensityCoefficients, _outcomeCoefficients,
                _fittedPropensityModel.Count > 0 ? _fittedPropensityModel[0] : null,
                _fittedOutcomeModel.Count > 0 ? _fittedOutcomeModel[0] : null);
        }
    }

    /// <inheritdoc/>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features) => PredictTreatmentEffect(features);

    /// <summary>
    /// Predicts outcomes under treatment for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if treated.</returns>
    public override Vector<T> PredictTreated(Matrix<T> features) => PredictOutcome(Fitted, Covariates(features), NumOps.One);

    /// <summary>
    /// Predicts outcomes under control for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if not treated.</returns>
    public override Vector<T> PredictControl(Matrix<T> features) => PredictOutcome(Fitted, Covariates(features), NumOps.Zero);

    /// <summary>The covariates of an input that may hold the treatment in its first column.</summary>
    private Matrix<T> Covariates(Matrix<T> x)
    {
        var covariates = x.Columns == NumFeatures ? x : ExtractCovariates(x);
        if (covariates.Columns == NumFeatures) return covariates;
        throw new ArgumentException(
            $"The model was fitted on {NumFeatures} covariate(s) but the input has {x.Columns} column(s).", nameof(x));
    }

    /// <summary>
    /// Estimates propensity scores using the fitted model.
    /// </summary>
    protected override Vector<T> EstimatePropensityScoresCore(Matrix<T> x) => PredictPropensity(Fitted, x);

    /// <summary>The propensity score and both outcomes of each row.</summary>
    private readonly record struct Predictions(Tensor<T> Propensity, Tensor<T> Treated, Tensor<T> Control);

    private Predictions Predict(Models models, Matrix<T> x) => new(
        PredictPropensity(models, x).AsTensor(),
        PredictOutcome(models, x, NumOps.One).AsTensor(),
        PredictOutcome(models, x, NumOps.Zero).AsTensor());

    /// <summary>Predictions for each row by models trained on the other folds, or on all rows without folds.</summary>
    private Predictions Nuisances(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[]? folds)
    {
        if (folds is null) return Predict(FitModels(x, treatment, outcome), x);

        var rows = new List<Tensor<int>>();
        var parts = new List<Predictions>();
        foreach (int fold in folds.Distinct())
        {
            var training = RowsWhere(folds.Length, row => folds[row] != fold);
            var held = RowsWhere(folds.Length, row => folds[row] == fold);
            var models = FitModels(SelectRows(x, training),
                Engine.TensorIndexSelect(treatment.AsTensor(), training, 0).ToVector(), SelectElements(outcome, training));
            rows.Add(held);
            parts.Add(Predict(models, SelectRows(x, held)));
        }

        // Every row is in exactly one fold; put the predictions back in row order.
        var order = Engine.TensorArgsort(Engine.TensorConcatenate(rows.ToArray(), 0), 0, false);
        return new Predictions(InOrder(part => part.Propensity), InOrder(part => part.Treated), InOrder(part => part.Control));

        Tensor<T> InOrder(Func<Predictions, Tensor<T>> part)
            => Engine.TensorIndexSelect(Engine.TensorConcatenate(parts.Select(part).ToArray(), 0), order, 0);
    }

    /// <summary>
    /// A random fold for each row, with the treated and the untreated rows each spread evenly; null without cross-fitting.
    /// </summary>
    private int[]? DrawFolds(Vector<int> treatment)
        => _useCrossFitting ? StratifiedFolds(treatment, _numFolds, RandomHelper.CreateSeededRandom(_foldSeed)) : null;

    /// <summary>
    /// Estimates the Average Treatment Effect, the mean of the doubly robust terms.
    /// </summary>
    public override (T estimate, T standardError) EstimateATE(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        ValidateCausalData(x, treatment, outcome);
        T ate = AverageEffect(x, treatment, outcome);

        // Each resample refits the outcome and propensity models and repeats the same estimate (issue #2842).
        T se = RefitBootstrapStandardError<DoublyRobustEstimator<T>>(
            (model, xB, tB, oB) => model.AverageEffect(xB, tB, oB), x, treatment, outcome);
        return (ate, se);
    }

    private T AverageEffect(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
        => Engine.Mean(Terms(DataPredictions(x, treatment, outcome), treatment, outcome));

    /// <summary>Cross-fitted predictions, or without cross-fitting those of the fitted models.</summary>
    private Predictions DataPredictions(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
        => DrawFolds(treatment) is { } folds ? Nuisances(x, treatment, outcome, folds) : Predict(Fitted, x);

    /// <summary>
    /// The doubly robust term of each row: the difference of the predicted outcomes plus the prediction error of the row's own
    /// group, weighted by the inverse of the propensity score.
    /// </summary>
    private Vector<T> Terms(Predictions predicted, Vector<int> treatment, Vector<T> outcome)
    {
        var t = treatment.AsTensor().Cast<T>();
        var y = outcome.AsTensor();
        var ones = Engine.TensorOnesLike(t);
        var treatedCorrection = Engine.TensorDivide(
            Engine.TensorMultiply(t, Engine.TensorSubtract(y, predicted.Treated)), predicted.Propensity);
        var controlCorrection = Engine.TensorDivide(
            Engine.TensorMultiply(Engine.TensorSubtract(ones, t), Engine.TensorSubtract(y, predicted.Control)),
            Engine.TensorSubtract(ones, predicted.Propensity));
        return Engine.TensorAdd(Engine.TensorSubtract(predicted.Treated, predicted.Control),
            Engine.TensorSubtract(treatedCorrection, controlCorrection)).ToVector();
    }

    /// <summary>
    /// Estimates the Average Treatment Effect on the Treated using doubly robust estimation.
    /// </summary>
    public override (T estimate, T standardError) EstimateATT(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        ValidateCausalData(x, treatment, outcome);
        T att = AverageEffectOnTreated(x, treatment, outcome);
        T se = RefitBootstrapStandardError<DoublyRobustEstimator<T>>(
            (model, xB, tB, oB) => model.AverageEffectOnTreated(xB, tB, oB), x, treatment, outcome);
        return (att, se);
    }

    private T AverageEffectOnTreated(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var predicted = DataPredictions(x, treatment, outcome);
        var treated = treatment.AsTensor().Cast<T>();
        var ones = Engine.TensorOnesLike(treated);

        // Treated residuals minus the odds-weighted (e / (1 - e)) control residuals, over the treated count
        var odds = Engine.TensorDivide(predicted.Propensity, Engine.TensorSubtract(ones, predicted.Propensity));
        var weights = Engine.TensorSubtract(treated, Engine.TensorMultiply(Engine.TensorSubtract(ones, treated), odds));
        var contribution = Engine.TensorMultiply(weights, Engine.TensorSubtract(outcome.AsTensor(), predicted.Control));
        return NumOps.Divide(Engine.TensorSum(contribution), Engine.TensorSum(treated));
    }

    /// <summary>
    /// Estimates the effect of the treatment on each person.
    /// </summary>
    public override Vector<T> EstimateCATEPerIndividual(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        ValidateCausalData(x, treatment, outcome);
        return PredictTreatmentEffect(x);
    }

    /// <summary>
    /// Predicts the effect of the treatment on new people from the linear regression of the doubly robust terms.
    /// </summary>
    public override Vector<T> PredictTreatmentEffect(Matrix<T> x)
    {
        EnsureFitted();
        var coefficients = _effectCoefficients ?? throw new InvalidOperationException("The effect model is not fitted.");
        return PredictLinear(Covariates(x), coefficients.GetSubVector(1, NumFeatures), coefficients[0]);
    }

    /// <summary>
    /// Standard prediction - returns treatment effects.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input) => PredictTreatmentEffect(input);

    /// <inheritdoc />
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        data["TrimMin"] = _trimMin;
        data["TrimMax"] = _trimMax;
        data["UseCrossFitting"] = _useCrossFitting;
        data["NumFolds"] = _numFolds;
        data["FoldSeed"] = _foldSeed;
        // Written as an empty string when unset, as the meta-learners write theirs.
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        return data;
    }

    /// <inheritdoc />
    /// <remarks>A payload without a setting keeps this instance's value for it.</remarks>
    protected override void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        base.LoadAdditionalModelData(modelDataObj);
        if (modelDataObj["TrimMin"] is { } trimMin) _trimMin = trimMin.ToObject<double>();
        if (modelDataObj["TrimMax"] is { } trimMax) _trimMax = trimMax.ToObject<double>();
        if (modelDataObj["UseCrossFitting"] is { } useCrossFitting) _useCrossFitting = useCrossFitting.ToObject<bool>();
        if (modelDataObj["NumFolds"] is { } numFolds) _numFolds = numFolds.ToObject<int>();
        if (modelDataObj["FoldSeed"] is { } foldSeed) _foldSeed = foldSeed.ToObject<int>();
        if (modelDataObj["RandomSeed"] is { } seed)
        {
            RestoreRandomSeed(seed.Type == Newtonsoft.Json.Linq.JTokenType.Integer ? seed.ToObject<int>() : null);
        }
    }

    #region IFullModel Implementation

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }

    /// <summary>The coefficients of the propensity, outcome and effect models, in that order.</summary>
    private Vector<T> PackParameters()
    {
        if (_propensityCoefficients is null || _outcomeCoefficients is null || _effectCoefficients is null)
            return new Vector<T>(0);

        return Engine.TensorConcatenate(new[]
        {
            _propensityCoefficients.AsTensor(),
            _outcomeCoefficients.AsTensor(),
            _effectCoefficients.AsTensor(),
        }, 0).ToVector();
    }

    private void UnpackParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0) return;

        // p + 1 propensity, p + 2 outcome and p + 1 effect coefficients.
        int p = (parameters.Length - 4) / 3;
        if (parameters.Length < 4 || parameters.Length != (3 * p) + 4)
        {
            throw new ArgumentException(
                "The parameters of a doubly robust estimator are the coefficients of three models, 3p + 4 values for p covariates; "
                + $"{parameters.Length} values fit no number of covariates.", nameof(parameters));
        }

        _propensityCoefficients = parameters.GetSubVector(0, p + 1);
        _outcomeCoefficients = parameters.GetSubVector(p + 1, p + 2);
        _effectCoefficients = parameters.GetSubVector((2 * p) + 3, p + 1);
        NumFeatures = p;
        IsFitted = true;
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = (DoublyRobustEstimator<T>)DeepCopy();
        newModel.SetParameters(parameters);
        return newModel;
    }

    #endregion
}
