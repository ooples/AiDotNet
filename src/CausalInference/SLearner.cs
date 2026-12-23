using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.CausalInference;

/// <summary>
/// Implements the S-Learner (Single-model learner) for treatment effect estimation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> S-Learner is the simplest meta-learner. It trains a single model
/// that predicts outcomes using both covariates AND the treatment indicator as features.
/// Treatment effects are estimated by comparing predictions with treatment=1 vs treatment=0.</para>
///
/// <para><b>How it works:</b>
/// <list type="number">
/// <item>Train a single model: Y = f(X, T) where T is the treatment indicator</item>
/// <item>For each subject, predict Y₁ = f(X, T=1) and Y₀ = f(X, T=0)</item>
/// <item>Treatment effect τ(X) = Y₁ - Y₀</item>
/// </list>
/// </para>
///
/// <para><b>Pros and Cons:</b>
/// <list type="bullet">
/// <item><b>Pro:</b> Simple, uses all data efficiently</item>
/// <item><b>Pro:</b> Works with any supervised learning method</item>
/// <item><b>Con:</b> May underestimate heterogeneous treatment effects if treatment has small signal</item>
/// <item><b>Con:</b> Regularization may shrink treatment effect toward zero</item>
/// </list>
/// </para>
///
/// <para><b>When to use:</b>
/// <list type="bullet">
/// <item>When you have limited data and can't afford separate models</item>
/// <item>When treatment effects are expected to be relatively homogeneous</item>
/// <item>As a baseline to compare against more complex learners</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Künzel et al., "Metalearners for Estimating Heterogeneous Treatment Effects" (2019)</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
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
///     .ConfigureModel(new SLearner&lt;double&gt;())
///     .Build(covariates, treatment, outcome);
///
/// // One effect per person, over the covariates alone.
/// Vector&lt;double&gt; cate = result.EstimateTreatmentEffect(covariates);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Metalearners for Estimating Heterogeneous Treatment Effects using Machine Learning", "https://doi.org/10.1073/pnas.1804597116", Year = 2019, Authors = "Sören R. Künzel, Jasjeet S. Sekhon, Peter J. Bickel, Bin Yu")]
public partial class SLearner<T> : CausalModelBase<T>
{
    /// <summary>
    /// The model weights (including treatment as a feature).
    /// </summary>
    [TrainableParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Fit)]
    private Tensor<T> _weights = new([0]);

    /// <summary>
    /// The bias term.
    /// </summary>
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private T _bias;

    /// <summary>The supplied outcome model, which every fit copies; null uses the linear model.</summary>
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _outcomeModel;

    /// <summary>The trained copy of the supplied outcome model; empty with the linear model.</summary>
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedOutcomeModel = new();

    /// <summary>
    /// Gets the L2 regularization strength.
    /// </summary>
    public double Lambda { get; private set; }

    /// <summary>
    /// Creates a new S-Learner.
    /// </summary>
    /// <param name="outcomeModel">
    /// Predicts the outcome from the covariates followed by the 0/1 treatment. Every fit trains a copy of it. Null uses linear
    /// regression, which gives everyone the same effect; a model that can combine columns, such as a random forest, gives an
    /// effect per person. EconML adds a second column that marks the untreated, which counts the treatment twice in models that
    /// use distances, such as nearest neighbours.
    /// </param>
    /// <param name="lambda">L2 penalty of the linear regression. The default, 0, is none: a penalty also shrinks the effect.</param>
    /// <param name="randomSeed">Seed of the bootstrap that resamples the rows for the standard errors of EstimateATE and EstimateATT; null draws a fresh one each call. The same seed gives the same standard error, bit for bit.</param>
    public SLearner(IFullModel<T, Matrix<T>, Vector<T>>? outcomeModel = null, double lambda = 0, int? randomSeed = null)
        : base(randomSeed)
    {
        Lambda = CheckedLambda(lambda, outcomeModel);
        _outcomeModel = outcomeModel;
        _bias = NumOps.Zero;
    }

    /// <summary>
    /// Fits the S-Learner model.
    /// </summary>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
    {
        int n = features.Rows;
        int p = features.Columns;
        NumFeatures = p;

        // Fit the same 0/1 indicator that validation accepts and prediction evaluates at; fitting the raw magnitudes
        // (e.g. 0.2 and 0.8) would scale the treatment coefficient away from the 0-to-1 contrast.
        var indicator = BinarizeTreatment(treatment);
        ValidateCausalData(features, indicator, outcome);

        // The treatment is the last column.
        var augmentedFeatures = WithTreatment(features, Engine.Reshape(indicator.AsTensor().Cast<T>(), new[] { n, 1 }));
        if (_outcomeModel is not null)
        {
            _fittedOutcomeModel = new List<IFullModel<T, Matrix<T>, Vector<T>>> { TrainCopy(_outcomeModel, augmentedFeatures, outcome) };
            _weights = new Tensor<T>(new[] { p + 1 });
            _bias = NumOps.Zero;
            IsFitted = true;
            return;
        }

        _fittedOutcomeModel.Clear();
        var (weights, bias) = FitRidgeRegression(augmentedFeatures, outcome, Lambda);
        _weights = Tensor<T>.FromVector(weights);
        _bias = bias;

        IsFitted = true;
    }

    /// <summary>
    /// Estimates the Conditional Average Treatment Effect (CATE).
    /// </summary>
    /// <remarks>
    /// The effect is f(x, 1) − f(x, 0). The built-in model is linear in the treatment, so there it is the treatment weight for
    /// every subject.
    /// </remarks>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features)
    {
        EnsureFitted();
        features = ExtractCovariates(features);
        if (_fittedOutcomeModel.Count > 0) return Engine.Subtract(PredictTreated(features), PredictControl(features));
        return Tensor<T>.CreateDefault(new[] { features.Rows }, TreatmentWeight).ToVector();
    }

    /// <summary>
    /// Predicts outcome under treatment.
    /// </summary>
    public override Vector<T> PredictTreated(Matrix<T> features)
    {
        EnsureFitted();
        return PredictOutcome(ExtractCovariates(features), NumOps.One);
    }

    /// <summary>
    /// Predicts outcome under control.
    /// </summary>
    public override Vector<T> PredictControl(Matrix<T> features)
    {
        EnsureFitted();
        return PredictOutcome(ExtractCovariates(features), NumOps.Zero);
    }

    /// <summary>The outcome of every row with the same treatment.</summary>
    private Vector<T> PredictOutcome(Matrix<T> covariates, T treatment)
        => PredictOutcome(covariates, Tensor<T>.CreateDefault(new[] { covariates.Rows, 1 }, treatment));

    /// <summary>The outcome of every row with its own treatment, a column of its own.</summary>
    private Vector<T> PredictOutcome(Matrix<T> covariates, Tensor<T> treatment)
    {
        if (_fittedOutcomeModel.Count > 0) return _fittedOutcomeModel[0].Predict(WithTreatment(covariates, treatment));

        var outcome = PredictLinear(covariates, CovariateWeights, _bias).AsTensor();
        return Engine.TensorAdd(outcome, Engine.TensorMultiplyScalar(
            Engine.Reshape(treatment, new[] { covariates.Rows }), TreatmentWeight)).ToVector();
    }

    private Matrix<T> WithTreatment(Matrix<T> covariates, Tensor<T> treatment)
        => Engine.TensorConcatenate(new[] { Tensor<T>.FromMatrix(covariates), treatment }, 1).ToMatrix();

    /// <summary>
    /// Standard prediction — returns the predicted outcome for each input row.
    /// </summary>
    /// <remarks>
    /// <see cref="CausalModelBase{T}.Train(Matrix{T}, Vector{T})"/> splits the
    /// input matrix into <c>features</c> (columns 1..end) and <c>treatment</c>
    /// (column 0) before fitting on the joint <c>[features ∥ treatment] → outcome</c>
    /// regression. The standard <see cref="IFullModel{T, TInput, TOutput}.Predict"/>
    /// contract returns predicted outcomes (so <c>R²</c> / residual / coefficient-sign
    /// invariants from <c>RegressionModelTestBase</c> are well-defined): read each row's
    /// treatment from column 0, evaluate <c>bias + Σ_j w_j · feature_j +
    /// w_treatment · treatment</c>, and return the row's predicted outcome.
    /// Treatment-effect (CATE) consumers should call
    /// <see cref="EstimateTreatmentEffect"/> directly.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        EnsureFitted();

        // Accept both [N, p+1] (treatment in col 0, covariates 1..) — the
        // augmented form Train uses — and [N, p] (pure covariates with no
        // treatment column). The augmented form is what the regression test
        // bases pass; the pure-features form is what <see cref="EstimateTreatmentEffect"/>
        // documents and tests like InterceptRecovery_ConstantTarget_ShouldPredictConstant
        // exercise via the regression base too.
        bool hasTreatmentCol = input.Columns == NumFeatures + 1;
        if (!hasTreatmentCol && input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"Predict input has {input.Columns} columns but model was trained on " +
                $"{NumFeatures} covariate(s). Pass either [N, {NumFeatures}] (pure covariates, " +
                $"treatment defaulted to 0) or [N, {NumFeatures + 1}] (treatment in col 0, " +
                $"covariates 1..{NumFeatures}).",
                nameof(input));
        }

        if (!hasTreatmentCol)
        {
            // Pure covariates with no treatment column — assume control (T=0)
            // so the user gets the no-treatment outcome prediction.
            return PredictOutcome(input, NumOps.Zero);
        }

        // Layout: [treatment, covariate_0, covariate_1, ...].
        return PredictOutcome(DropLeadingColumn(input), Engine.TensorNarrow(Tensor<T>.FromMatrix(input), 1, 0, 1));
    }

    /// <inheritdoc />
    public override (T estimate, T standardError) EstimateATE(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        // The standard error is the bootstrap over refitted learners, not sd(CATE)/sqrt(n), the spread of the
        // predicted effects across people (issue #2842). The refits take x as covariates, so a [treatment |
        // covariates] matrix is reduced to its covariates first; refitting on it would count the treatment twice.
        x = ExtractCovariates(x);
        T ate = Engine.Mean(EstimateTreatmentEffect(x));
        T se = RefitBootstrapStandardError<SLearner<T>>(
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
        T se = RefitBootstrapStandardError<SLearner<T>>((model, xB, tB, oB) =>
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
            "The S-learner has no propensity model. Use XLearner, InverseProbabilityWeighting, PropensityScoreMatching or DoublyRobustEstimator for propensity scores.");
    }

    /// <summary>The fitted covariate slopes, <c>_weights[0..p-1]</c>.</summary>
    private Vector<T> CovariateWeights => Engine.TensorNarrow(_weights, 0, 0, NumFeatures).ToVector();

    /// <summary>The fitted slope of the treatment indicator, <c>_weights[p]</c>.</summary>
    private T TreatmentWeight => _weights[NumFeatures];

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = (SLearner<T>)DeepCopy();
        copy.SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />
    /// <remarks>
    /// SLearner's trainable state is the bias scalar and the weight vector
    /// (covariate weights + treatment weight). Without this hook the
    /// CausalModelBase serializer only persists NumFeatures + IsFitted, so
    /// Clone() / SaveModel() / LoadModel() round-trips would create a clone
    /// with reset weights and Predict would either return the bias-only
    /// constant or hit an out-of-range when treating NumFeatures as a weight
    /// index against a length-0 vector.
    /// </remarks>
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        // The seed makes the standard errors reproducible; the state serializer skips nullable values, so it is
        // written here, as an empty string when unset.
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        // The bootstrap refits fit with Lambda, so a restored learner must refit with the one it was saved with.
        data["Lambda"] = Lambda;
        data["Bias"] = NumOps.ToDouble(_bias);
        data["Weights"] = _weights.ToArray();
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
        if (modelDataObj["Bias"] is not null)
            _bias = NumOps.FromDouble((modelDataObj["Bias"] ?? throw new InvalidOperationException("modelDataObj[\"Bias\"] is null where it is required.")).ToObject<double>());
        if (modelDataObj["Weights"] is Newtonsoft.Json.Linq.JArray weightArr)
        {
            var weights = weightArr.ToObject<T[]>() ?? Array.Empty<T>();
            _weights = new Tensor<T>(weights, new[] { weights.Length });
        }
    }
}
