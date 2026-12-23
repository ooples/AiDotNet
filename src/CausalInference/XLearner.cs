using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.CausalInference;

/// <summary>
/// Implements the X-Learner (Cross-learner) for treatment effect estimation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> X-Learner is a sophisticated meta-learner that adapts to the data
/// by using cross-fitting. It's especially effective when treatment and control groups have
/// different sizes, as it leverages information from both groups more efficiently.</para>
///
/// <para><b>How it works (5 stages):</b>
/// <list type="number">
/// <item>Train μ₀(X) and μ₁(X) using T-Learner approach</item>
/// <item>Impute treatment effects: D₁ᵢ = Y₁ᵢ - μ₀(X₁ᵢ) for treated, D₀ᵢ = μ₁(X₀ᵢ) - Y₀ᵢ for control</item>
/// <item>Train τ₁(X) on D₁ (treated imputed effects) and τ₀(X) on D₀ (control imputed effects)</item>
/// <item>Estimate propensity score e(X) = P(T=1|X)</item>
/// <item>Combine: τ(X) = e(X)·τ₀(X) + (1-e(X))·τ₁(X)</item>
/// </list>
/// </para>
///
/// <para><b>Key Insight:</b> The weighted combination uses propensity scores to give more weight
/// to the model trained on the larger group, making X-Learner robust to imbalanced data.</para>
///
/// <para><b>Pros and Cons:</b>
/// <list type="bullet">
/// <item><b>Pro:</b> Excellent for imbalanced treatment groups</item>
/// <item><b>Pro:</b> Can outperform T-Learner when one group is much smaller</item>
/// <item><b>Pro:</b> Adapts to the data structure through propensity weighting</item>
/// <item><b>Con:</b> More complex, requires fitting 5 models</item>
/// <item><b>Con:</b> Propensity estimation can be sensitive</item>
/// </list>
/// </para>
///
/// <para><b>When to use:</b>
/// <list type="bullet">
/// <item>When treatment/control groups are imbalanced</item>
/// <item>When you want state-of-the-art CATE estimation</item>
/// <item>When you have sufficient data for multiple model fitting</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Künzel et al., "Metalearners for Estimating Heterogeneous Treatment Effects" (2019)</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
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
///     .ConfigureModel(new XLearner&lt;double&gt;())
///     .Build(covariates, treatment, outcome);
///
/// // One effect per person, over the covariates alone.
/// Vector&lt;double&gt; cate = result.EstimateTreatmentEffect(covariates);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Metalearners for estimating heterogeneous treatment effects using machine learning", "https://doi.org/10.1073/pnas.1804597116", Year = 2019, Authors = "Sören R. Künzel, Jasjeet S. Sekhon, Peter J. Bickel, Bin Yu")]
public partial class XLearner<T> : CausalModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Derived from the getter, which is what ModelBase already does. The inherited override
    /// computes NumFeatures x NumClasses, and this model has no such dense weight matrix -- it is
    /// a forest / ensemble / AFT fit -- so the formula answered 0 while the getter returned real
    /// values. SetParameters pairs the two by length, so the disagreement is not cosmetic.
    /// </remarks>
    private const int ControlModel = 0;
    private const int TreatedModel = 1;
    private const int Tau0Model = 2;
    private const int Tau1Model = 3;
    private const int PropensityModel = 4;
    private const int ModelCount = 5;

    /// <summary>
    /// One row per X-Learner regression: control outcome, treated outcome, the two imputed-effect
    /// models, and propensity. The fixed leading axis makes ownership explicit while the deferred
    /// feature axis is inferred from fitted data or a restore payload.
    /// </summary>
    [TrainableParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Fit)]
    private Tensor<T> _weights = new([ModelCount, 0]);

    /// <summary>
    /// Bias terms for each model.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly Tensor<T> _biases = new([ModelCount]);

    private T BiasControl { get => _biases[ControlModel]; set => _biases[ControlModel] = value; }
    private T BiasTreated { get => _biases[TreatedModel]; set => _biases[TreatedModel] = value; }
    private T BiasTau0 { get => _biases[Tau0Model]; set => _biases[Tau0Model] = value; }
    private T BiasTau1 { get => _biases[Tau1Model]; set => _biases[Tau1Model] = value; }
    private T BiasPropensity { get => _biases[PropensityModel]; set => _biases[PropensityModel] = value; }

    /// <summary>The fitted slopes of one of the five models.</summary>
    private Vector<T> WeightRow(int model)
        => Engine.Reshape(Engine.TensorNarrow(_weights, 0, model, 1), new[] { _weights.Shape[1] }).ToVector();

    /// <summary>The supplied models, which every fit copies; null uses the built-in ones.</summary>
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _outcomeModel;
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _effectModel;
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _propensityModel;

    /// <summary>The trained copies of the supplied models, untreated rows before treated ones; empty with the built-in models.</summary>
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedOutcomeModels = new();
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedEffectModels = new();
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedPropensityModel = new();

    /// <summary>
    /// Gets the L2 regularization strength.
    /// </summary>
    public double Lambda { get; private set; }

    /// <summary>
    /// Creates a new X-Learner.
    /// </summary>
    /// <param name="outcomeModel">
    /// Predicts the outcome from the covariates. Every fit trains one copy on the treated rows and one on the others. Null uses
    /// linear regression.
    /// </param>
    /// <param name="effectModel">
    /// Predicts the imputed effects from the covariates, with one copy per group. Null uses the same kind of model as the outcome.
    /// </param>
    /// <param name="propensityModel">
    /// Gives the probability of treatment from the covariates: a classifier with probabilities, or a model that predicts the
    /// probability. Null uses logistic regression with scikit-learn's default penalty.
    /// </param>
    /// <param name="lambda">L2 penalty of the linear regressions. The default, 0, is none.</param>
    /// <param name="randomSeed">Seed of the bootstrap that resamples the rows for the standard errors of EstimateATE and EstimateATT; null draws a fresh one each call. The same seed gives the same standard error, bit for bit.</param>
    /// <remarks>
    /// EconML has no default for these models; the ones here are the linear regression and the logistic regression of its
    /// examples. Supply a more flexible model, such as a random forest, when effects or outcomes are not linear.
    /// </remarks>
    public XLearner(
        IFullModel<T, Matrix<T>, Vector<T>>? outcomeModel = null,
        IFullModel<T, Matrix<T>, Vector<T>>? effectModel = null,
        IFullModel<T, Matrix<T>, Vector<T>>? propensityModel = null,
        double lambda = 0,
        int? randomSeed = null)
        : base(randomSeed)
    {
        Lambda = CheckedLambda(lambda, outcomeModel);
        _outcomeModel = outcomeModel;
        _effectModel = effectModel;
        _propensityModel = propensityModel;
    }

    /// <summary>
    /// Fits the X-Learner model.
    /// </summary>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
    {
        int p = features.Columns;
        NumFeatures = p;

        var treatmentInt = BinarizeTreatment(treatment);
        ValidateCausalData(features, treatmentInt, outcome);

        // Split by treatment status
        var treatedIndices = GroupIndices(treatmentInt, 1);
        var controlIndices = GroupIndices(treatmentInt, 0);
        var treatedFeatures = SelectRows(features, treatedIndices);
        var controlFeatures = SelectRows(features, controlIndices);
        var treatedOutcome = SelectElements(outcome, treatedIndices);
        var controlOutcome = SelectElements(outcome, controlIndices);

        var rows = new Vector<T>[ModelCount];
        for (int model = 0; model < ModelCount; model++) rows[model] = new Vector<T>(p);
        _fittedOutcomeModels = new List<IFullModel<T, Matrix<T>, Vector<T>>>();
        _fittedEffectModels = new List<IFullModel<T, Matrix<T>, Vector<T>>>();
        _fittedPropensityModel = new List<IFullModel<T, Matrix<T>, Vector<T>>>();

        // Stage 1: the outcome of each group
        FitPair(_outcomeModel, _fittedOutcomeModels, ControlModel, TreatedModel, controlOutcome, treatedOutcome);
        _weights = StackRows(rows);

        // Stage 2: the imputed effects, the treated outcome minus the untreated prediction, and for the others the treated
        // prediction minus the outcome
        var imputedTreated = Engine.Subtract(treatedOutcome, PredictWith(treatedFeatures, _fittedOutcomeModels, 0, ControlModel));
        var imputedControl = Engine.Subtract(PredictWith(controlFeatures, _fittedOutcomeModels, 1, TreatedModel), controlOutcome);

        // Stage 3: the effect in each group
        FitPair(_effectModel ?? _outcomeModel, _fittedEffectModels, Tau0Model, Tau1Model, imputedControl, imputedTreated);

        // Stage 4: the propensity
        if (_propensityModel is not null)
        {
            _fittedPropensityModel.Add(TrainCopy(_propensityModel, features, treatmentInt.AsTensor().Cast<T>().ToVector()));
            BiasPropensity = NumOps.Zero;
        }
        else
        {
            // The intercept comes first.
            var propensity = FitLogisticRegression(features, treatmentInt);
            rows[PropensityModel] = propensity.GetSubVector(1, p);
            BiasPropensity = propensity[0];
        }

        _weights = StackRows(rows);

        void FitPair(IFullModel<T, Matrix<T>, Vector<T>>? template, List<IFullModel<T, Matrix<T>, Vector<T>>> fitted,
            int controlRow, int treatedRow, Vector<T> controlTarget, Vector<T> treatedTarget)
        {
            if (template is not null)
            {
                fitted.Add(TrainCopy(template, controlFeatures, controlTarget));
                fitted.Add(TrainCopy(template, treatedFeatures, treatedTarget));
                _biases[controlRow] = NumOps.Zero;
                _biases[treatedRow] = NumOps.Zero;
                return;
            }

            (rows[controlRow], _biases[controlRow]) = FitRidgeRegression(controlFeatures, controlTarget, Lambda);
            (rows[treatedRow], _biases[treatedRow]) = FitRidgeRegression(treatedFeatures, treatedTarget, Lambda);
        }

        IsFitted = true;
    }

    /// <summary>The prediction of a trained copy of a supplied model, or of the linear model in a row of the weights.</summary>
    private Vector<T> PredictWith(Matrix<T> x, List<IFullModel<T, Matrix<T>, Vector<T>>> fitted, int copy, int row)
        => fitted.Count > 0 ? fitted[copy].Predict(x) : PredictLinear(x, WeightRow(row), _biases[row]);

    /// <summary>Stacks the five models' slopes into the [5, p] weight tensor.</summary>
    private Tensor<T> StackRows(Vector<T>[] rows)
    {
        var tensors = new Tensor<T>[ModelCount];
        for (int model = 0; model < ModelCount; model++)
        {
            if (rows[model].Length != NumFeatures)
                throw new InvalidOperationException(
                    $"Model row has {rows[model].Length} weights; expected {NumFeatures}.");
            tensors[model] = rows[model].AsTensor();
        }

        return Engine.TensorStack(tensors, 0);
    }

    /// <summary>
    /// Estimates the Conditional Average Treatment Effect (CATE).
    /// </summary>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features)
    {
        EnsureFitted();
        features = NormalizeFeatureInput(features, nameof(features));

        // Propensity score e(X), and τ₀(X), τ₁(X) estimated from the control and treated groups
        var propensity = EstimatePropensityScoresCore(features).AsTensor();
        var tau0 = PredictWith(features, _fittedEffectModels, 0, Tau0Model).AsTensor();
        var tau1 = PredictWith(features, _fittedEffectModels, 1, Tau1Model).AsTensor();

        // Combine: τ(X) = e(X)·τ₀(X) + (1-e(X))·τ₁(X) = τ₁(X) + e(X)·(τ₀(X) − τ₁(X))
        return Engine.TensorAdd(tau1, Engine.TensorMultiply(propensity, Engine.TensorSubtract(tau0, tau1))).ToVector();
    }

    /// <summary>
    /// Predicts outcome under treatment.
    /// </summary>
    public override Vector<T> PredictTreated(Matrix<T> features)
    {
        EnsureFitted();
        features = NormalizeFeatureInput(features, nameof(features));
        return PredictWith(features, _fittedOutcomeModels, 1, TreatedModel);
    }

    /// <summary>
    /// Predicts outcome under control.
    /// </summary>
    public override Vector<T> PredictControl(Matrix<T> features)
    {
        EnsureFitted();
        features = NormalizeFeatureInput(features, nameof(features));
        return PredictWith(features, _fittedOutcomeModels, 0, ControlModel);
    }

    /// <summary>
    /// Standard prediction - returns treatment effects.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        return EstimateTreatmentEffect(input);
    }

    private Matrix<T> NormalizeFeatureInput(Matrix<T> input, string paramName)
    {
        if (input.Columns == NumFeatures)
            return input;

        if (input.Columns == NumFeatures + 1)
            return DropLeadingColumn(input);

        throw new ArgumentException(
            $"Input must have {NumFeatures} covariate columns, or {NumFeatures + 1} " +
            $"columns where the first is the treatment indicator. Got {input.Columns}.",
            paramName);
    }

    /// <inheritdoc />
    public override (T estimate, T standardError) EstimateATE(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        // The standard error is the bootstrap over refitted learners, not sd(CATE)/sqrt(n), the spread of the
        // predicted effects across people (issue #2842). The refits take x as covariates, so a [treatment |
        // covariates] matrix is reduced to its covariates first; refitting on it would count the treatment twice.
        x = ExtractCovariates(x);
        T ate = Engine.Mean(EstimateTreatmentEffect(x));
        T se = RefitBootstrapStandardError<XLearner<T>>(
            (model, xB, tB, oB) => Engine.Mean(model.EstimateTreatmentEffect(xB)), x, treatment, outcome);
        return (ate, se);
    }

    /// <inheritdoc />
    public override (T estimate, T standardError) EstimateATT(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var treatedIndices = GroupIndices(treatment, 1);
        if (treatedIndices.Length == 0)
            return (NumOps.Zero, NumOps.Zero);

        x = ExtractCovariates(x);
        T att = Engine.Mean(EstimateTreatmentEffect(SelectRows(x, treatedIndices)));
        T se = RefitBootstrapStandardError<XLearner<T>>((model, xB, tB, oB) =>
        {
            var treated = model.GroupIndices(tB, 1);
            return treated.Length == 0
                ? throw new ArgumentException("The resample has no treated rows.")
                : Engine.Mean(model.EstimateTreatmentEffect(model.SelectRows(xB, treated)));
        }, x, treatment, outcome);
        return (att, se);
    }

    /// <inheritdoc />
    public override Vector<T> EstimateCATEPerIndividual(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        return EstimateTreatmentEffect(x);
    }

    /// <inheritdoc />
    public override Vector<T> PredictTreatmentEffect(Matrix<T> x)
    {
        return EstimateTreatmentEffect(x);
    }

    /// <inheritdoc />
    protected override Vector<T> EstimatePropensityScoresCore(Matrix<T> x)
    {
        x = NormalizeFeatureInput(x, nameof(x));
        if (_fittedPropensityModel.Count > 0) return PredictProbability(_fittedPropensityModel[0], x);
        return Engine.Sigmoid(PredictLinear(x, WeightRow(PropensityModel), BiasPropensity));
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = (XLearner<T>)DeepCopy();
        copy.SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        // The seed makes the standard errors reproducible; the state serializer skips nullable values, so it is
        // written here, as an empty string when unset.
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        // The bootstrap refits fit with Lambda, so a restored learner must refit with the one it was saved with.
        data["Lambda"] = Lambda;
        data["BiasControl"] = NumOps.ToDouble(BiasControl);
        data["BiasTreated"] = NumOps.ToDouble(BiasTreated);
        data["BiasTau0"] = NumOps.ToDouble(BiasTau0);
        data["BiasTau1"] = NumOps.ToDouble(BiasTau1);
        data["BiasPropensity"] = NumOps.ToDouble(BiasPropensity);
        data["WeightsControl"] = WeightArray(ControlModel);
        data["WeightsTreated"] = WeightArray(TreatedModel);
        data["WeightsTau0"] = WeightArray(Tau0Model);
        data["WeightsTau1"] = WeightArray(Tau1Model);
        data["WeightsPropensity"] = WeightArray(PropensityModel);
        return data;
    }

    /// <inheritdoc />
    protected override void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        base.LoadAdditionalModelData(modelDataObj);
        var seedToken = modelDataObj["RandomSeed"];
        if (seedToken is not null)
        {
            RestoreRandomSeed(seedToken.Type == Newtonsoft.Json.Linq.JTokenType.Integer ? seedToken.ToObject<int>() : null);
        }
        // A legacy payload without it keeps this instance's Lambda.
        if (modelDataObj["Lambda"] is { } lambdaToken)
            Lambda = lambdaToken.ToObject<double>();
        if (modelDataObj["BiasControl"] is not null)
            BiasControl = NumOps.FromDouble((modelDataObj["BiasControl"] ?? throw new InvalidOperationException("modelDataObj[\"BiasControl\"] is null where it is required.")).ToObject<double>());
        if (modelDataObj["BiasTreated"] is not null)
            BiasTreated = NumOps.FromDouble((modelDataObj["BiasTreated"] ?? throw new InvalidOperationException("modelDataObj[\"BiasTreated\"] is null where it is required.")).ToObject<double>());
        if (modelDataObj["BiasTau0"] is not null)
            BiasTau0 = NumOps.FromDouble((modelDataObj["BiasTau0"] ?? throw new InvalidOperationException("modelDataObj[\"BiasTau0\"] is null where it is required.")).ToObject<double>());
        if (modelDataObj["BiasTau1"] is not null)
            BiasTau1 = NumOps.FromDouble((modelDataObj["BiasTau1"] ?? throw new InvalidOperationException("modelDataObj[\"BiasTau1\"] is null where it is required.")).ToObject<double>());
        if (modelDataObj["BiasPropensity"] is not null)
            BiasPropensity = NumOps.FromDouble((modelDataObj["BiasPropensity"] ?? throw new InvalidOperationException("modelDataObj[\"BiasPropensity\"] is null where it is required.")).ToObject<double>());
        var rows = new[]
        {
            FromJsonArray(modelDataObj["WeightsControl"]),
            FromJsonArray(modelDataObj["WeightsTreated"]),
            FromJsonArray(modelDataObj["WeightsTau0"]),
            FromJsonArray(modelDataObj["WeightsTau1"]),
            FromJsonArray(modelDataObj["WeightsPropensity"]),
        };
        int width = rows[0].Length;
        if (rows.Any(row => row.Length != width))
            throw new JsonSerializationException("X-Learner weight rows must all have the same width.");
        _weights = Engine.TensorStack(rows.Select(row => new Tensor<T>(row, new[] { width })).ToArray(), 0);
    }

    private T[] WeightArray(int model)
        => _weights.Shape.Length == 2 ? WeightRow(model).ToArray() : Array.Empty<T>();

    private static T[] FromJsonArray(Newtonsoft.Json.Linq.JToken? token)
    {
        if (token is not Newtonsoft.Json.Linq.JArray array)
            return Array.Empty<T>();

        return array.ToObject<T[]>() ?? Array.Empty<T>();
    }
}
