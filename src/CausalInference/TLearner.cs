using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.CausalInference;

/// <summary>
/// Implements the T-Learner (Two-model learner) for treatment effect estimation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> T-Learner trains two separate models: one for the treated group
/// and one for the control group. Treatment effects are estimated by subtracting the control
/// model prediction from the treatment model prediction.</para>
///
/// <para><b>How it works:</b>
/// <list type="number">
/// <item>Train μ₁(X) on treated samples: {(Xᵢ, Yᵢ) : Tᵢ = 1}</item>
/// <item>Train μ₀(X) on control samples: {(Xᵢ, Yᵢ) : Tᵢ = 0}</item>
/// <item>Estimate CATE: τ(X) = μ₁(X) - μ₀(X)</item>
/// </list>
/// </para>
///
/// <para><b>Pros and Cons:</b>
/// <list type="bullet">
/// <item><b>Pro:</b> Can capture complex heterogeneous treatment effects</item>
/// <item><b>Pro:</b> Each model is trained only on relevant data</item>
/// <item><b>Con:</b> Requires sufficient data in both groups</item>
/// <item><b>Con:</b> May have high variance when groups have different covariate distributions</item>
/// </list>
/// </para>
///
/// <para><b>When to use:</b>
/// <list type="bullet">
/// <item>When you have enough data in both treatment groups</item>
/// <item>When treatment effects are expected to be heterogeneous</item>
/// <item>When covariate distributions are similar across groups</item>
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
///     .ConfigureModel(new TLearner&lt;double&gt;())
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
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Metalearners for Estimating Heterogeneous Treatment Effects Using Machine Learning", "https://doi.org/10.1073/pnas.1804597116")]
public partial class TLearner<T> : CausalModelBase<T>
{
    /// <summary>
    /// Weights for the treatment model.
    /// </summary>
    private Vector<T> _weightsTreated = new Vector<T>(0);

    /// <summary>
    /// Weights for the control model.
    /// </summary>
    private Vector<T> _weightsControl = new Vector<T>(0);

    /// <summary>
    /// Bias for the treatment model.
    /// </summary>
    private T _biasTreated;

    /// <summary>
    /// Bias for the control model.
    /// </summary>
    private T _biasControl;

    /// <summary>The supplied outcome model, which every fit copies; null uses the linear models.</summary>
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _outcomeModel;

    /// <summary>The copies of the supplied outcome model trained on the untreated and on the treated rows; empty with the linear models.</summary>
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedOutcomeModels = new();

    /// <summary>
    /// Gets the L2 regularization strength.
    /// </summary>
    public double Lambda { get; private set; }

    /// <summary>
    /// Creates a new T-Learner.
    /// </summary>
    /// <param name="outcomeModel">
    /// Predicts the outcome from the covariates. Every fit trains one copy on the treated rows and one on the others. Null uses
    /// linear regression.
    /// </param>
    /// <param name="lambda">L2 penalty of the linear regressions. The default, 0, is none.</param>
    /// <param name="randomSeed">Seed of the bootstrap that resamples the rows for the standard errors of EstimateATE and EstimateATT; null draws a fresh one each call. The same seed gives the same standard error, bit for bit.</param>
    /// <remarks>
    /// EconML has no default for these models; the ones here are the linear regression and the logistic regression of its
    /// examples. Supply a more flexible model, such as a random forest, when effects or outcomes are not linear.
    /// </remarks>
    public TLearner(IFullModel<T, Matrix<T>, Vector<T>>? outcomeModel = null, double lambda = 0, int? randomSeed = null)
        : base(randomSeed)
    {
        Lambda = CheckedLambda(lambda, outcomeModel);
        _outcomeModel = outcomeModel;
        _biasTreated = NumOps.Zero;
        _biasControl = NumOps.Zero;
    }

    /// <summary>
    /// Fits the T-Learner model.
    /// </summary>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
    {
        NumFeatures = features.Columns;

        var treatmentInt = BinarizeTreatment(treatment);
        ValidateCausalData(features, treatmentInt, outcome);

        // Split data by treatment status
        var treatedIndices = GroupIndices(treatmentInt, 1);
        var controlIndices = GroupIndices(treatmentInt, 0);

        if (_outcomeModel is not null)
        {
            _fittedOutcomeModels = new List<IFullModel<T, Matrix<T>, Vector<T>>>
            {
                TrainCopy(_outcomeModel, SelectRows(features, controlIndices), SelectElements(outcome, controlIndices)),
                TrainCopy(_outcomeModel, SelectRows(features, treatedIndices), SelectElements(outcome, treatedIndices)),
            };
            _weightsTreated = new Vector<T>(NumFeatures);
            _weightsControl = new Vector<T>(NumFeatures);
            _biasTreated = NumOps.Zero;
            _biasControl = NumOps.Zero;
            IsFitted = true;
            return;
        }

        _fittedOutcomeModels.Clear();

        // Train treatment model
        (_weightsTreated, _biasTreated) = FitRidgeRegression(
            SelectRows(features, treatedIndices), SelectElements(outcome, treatedIndices), Lambda);

        // Train control model
        (_weightsControl, _biasControl) = FitRidgeRegression(
            SelectRows(features, controlIndices), SelectElements(outcome, controlIndices), Lambda);

        IsFitted = true;
    }

    /// <summary>
    /// Estimates the Conditional Average Treatment Effect (CATE).
    /// </summary>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features)
    {
        EnsureFitted();
        return Engine.Subtract(PredictTreated(features), PredictControl(features));
    }

    /// <summary>
    /// Predicts outcome under treatment.
    /// </summary>
    public override Vector<T> PredictTreated(Matrix<T> features)
    {
        EnsureFitted();
        return _fittedOutcomeModels.Count > 0 ? _fittedOutcomeModels[1].Predict(features) : PredictLinear(features, _weightsTreated, _biasTreated);
    }

    /// <summary>
    /// Predicts outcome under control.
    /// </summary>
    public override Vector<T> PredictControl(Matrix<T> features)
    {
        EnsureFitted();
        return _fittedOutcomeModels.Count > 0 ? _fittedOutcomeModels[0].Predict(features) : PredictLinear(features, _weightsControl, _biasControl);
    }

    /// <summary>
    /// Standard prediction - returns treatment effects.
    /// </summary>
    /// <remarks>
    /// Accepts covariates alone, or the [treatment | covariates] layout <see cref="CausalModelBase{T}.Train"/>
    /// consumes, in which case the treatment column is dropped.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input.Columns == NumFeatures + 1)
        {
            return EstimateTreatmentEffect(DropLeadingColumn(input));
        }
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"Input must have {NumFeatures} covariate columns, or {NumFeatures + 1} " +
                $"columns where the first is the treatment indicator. Got {input.Columns}.",
                nameof(input));
        }
        return EstimateTreatmentEffect(input);
    }

    /// <inheritdoc />
    public override (T estimate, T standardError) EstimateATE(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        // The standard error is the bootstrap over refitted learners, not sd(CATE)/sqrt(n), the spread of the
        // predicted effects across people (issue #2842). The refits take x as covariates, so a [treatment |
        // covariates] matrix is reduced to its covariates first; refitting on it would count the treatment twice.
        x = ExtractCovariates(x);
        T ate = Engine.Mean(EstimateTreatmentEffect(x));
        T se = RefitBootstrapStandardError<TLearner<T>>(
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
        T se = RefitBootstrapStandardError<TLearner<T>>((model, xB, tB, oB) =>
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
        throw new NotSupportedException(
            "The T-learner has no propensity model. Use XLearner, InverseProbabilityWeighting, PropensityScoreMatching or DoublyRobustEstimator for propensity scores.");
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(
            "linear-models",
            new AiDotNet.Models.Parameters.VariableLengthParameterSource<T>(
                () => 2L + _weightsTreated.Length + _weightsControl.Length,
                GetLinearModelParameters,
                RestoreLinearModelParameters));
    }

    private Vector<T> GetLinearModelParameters()
    {
        if (_weightsTreated is null || _weightsControl is null)
            return new Vector<T>(2) { [0] = _biasTreated, [1] = _biasControl };

        // [biasTreated, biasControl, weightsTreated..., weightsControl...]
        return Engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateDefault(new[] { 1 }, _biasTreated),
            Tensor<T>.CreateDefault(new[] { 1 }, _biasControl),
            _weightsTreated.AsTensor(),
            _weightsControl.AsTensor(),
        }, 0).ToVector();
    }

    private void RestoreLinearModelParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length < 2 || (parameters.Length - 2) % 2 != 0)
        {
            throw new ArgumentException(
                "T-Learner parameters must contain two biases followed by equally sized " +
                "treated and control weight vectors.", nameof(parameters));
        }

        _biasTreated = parameters[0];
        _biasControl = parameters[1];

        int p = (parameters.Length - 2) / 2;
        _weightsTreated = parameters.GetSubVector(2, p);
        _weightsControl = parameters.GetSubVector(2 + p, p);
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = (TLearner<T>)DeepCopy();
        copy.SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />
    protected override System.Collections.Generic.Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        // The seed makes the standard errors reproducible; the state serializer skips nullable values, so it is
        // written here, as an empty string when unset.
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        // The bootstrap refits fit with Lambda, so a restored learner must refit with the one it was saved with.
        data["Lambda"] = Lambda;
        data["BiasTreated"] = NumOps.ToDouble(_biasTreated);
        data["BiasControl"] = NumOps.ToDouble(_biasControl);
        data["WeightsTreated"] = _weightsTreated.ToArray();
        data["WeightsControl"] = _weightsControl.ToArray();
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

        var biasTreated = modelDataObj["BiasTreated"];
        if (biasTreated is not null)
            _biasTreated = NumOps.FromDouble(biasTreated.ToObject<double>());

        var biasControl = modelDataObj["BiasControl"];
        if (biasControl is not null)
            _biasControl = NumOps.FromDouble(biasControl.ToObject<double>());

        if (modelDataObj["WeightsTreated"] is Newtonsoft.Json.Linq.JArray weightsTreatedArr)
        {
            _weightsTreated = new Vector<T>(weightsTreatedArr.ToObject<T[]>() ?? Array.Empty<T>());
        }
        if (modelDataObj["WeightsControl"] is Newtonsoft.Json.Linq.JArray weightsControlArr)
        {
            _weightsControl = new Vector<T>(weightsControlArr.ToObject<T[]>() ?? Array.Empty<T>());
        }

        // base.LoadAdditionalModelData restored IsFitted. Persisted state that claims to be fitted
        // but omits or truncates either weight array leaves that vector at length zero, and
        // PredictTreated / PredictControl / EstimateTreatmentEffect then index it once per feature
        // and throw from deep inside prediction. Reject it here, where the message can say what is
        // actually wrong with the file.
        if (IsFitted)
        {
            if (_weightsTreated.Length != NumFeatures || _weightsControl.Length != NumFeatures)
            {
                throw new InvalidOperationException(
                    $"Serialized {nameof(TLearner<T>)} is marked fitted but its weight vectors do not "
                    + $"match its {NumFeatures} features: WeightsTreated has {_weightsTreated.Length} "
                    + $"and WeightsControl has {_weightsControl.Length}. The model data is incomplete "
                    + $"or was written by an incompatible version.");
            }
        }
    }
}
