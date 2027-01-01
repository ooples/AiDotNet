using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;
using AiDotNet.Models.Options;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Implements the Cox Proportional Hazards model for survival analysis with covariates.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Cox model is a semi-parametric survival model that estimates the effect of covariates
/// on the hazard (risk) without assuming a specific form for the baseline hazard function.
/// </para>
/// <para>
/// <b>For Beginners:</b> Cox Proportional Hazards is the most widely used survival model
/// because it can tell you HOW features affect survival risk without making assumptions
/// about the shape of survival over time.
///
/// The key equation is:
/// h(t|X) = h₀(t) × exp(β₁X₁ + β₂X₂ + ...)
///
/// Where:
/// - h(t|X) = hazard (instantaneous risk) at time t for a subject with features X
/// - h₀(t) = baseline hazard (unknown, estimated non-parametrically)
/// - β = coefficients that tell you how each feature affects risk
/// - X = feature values
///
/// Interpreting coefficients:
/// - β &gt; 0: Higher feature value → Higher risk (shorter survival)
/// - β &lt; 0: Higher feature value → Lower risk (longer survival)
/// - exp(β) = Hazard Ratio: How much risk changes per unit increase in feature
///
/// Example: If β_age = 0.05, then exp(0.05) ≈ 1.05, meaning each year of age
/// increases the hazard (risk) by about 5%.
///
/// The "proportional hazards" assumption means that hazard ratios are constant over time.
/// If this assumption is violated, consider stratified Cox or time-varying coefficients.
///
/// References:
/// - Cox (1972). "Regression Models and Life-Tables"
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // age and treatment arm per patient
/// var features = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }
/// });
/// // months each patient was observed
/// var times = new Vector&lt;double&gt;(new double[] { 5.0, 12.0, 3.0, 18.0, 9.0, 21.0 });
/// // 1 = the event happened; 0 = censored, still fine when the study ended or lost to follow-up
/// var events = new Vector&lt;int&gt;(new int[] { 1, 0, 1, 0, 1, 1 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CoxProportionalHazards&lt;double&gt;(new CoxProportionalHazardsOptions { MaxIterations = 100 }))
///     .Build(features, times, events);
///
/// var risk = result.Predict(features);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.SurvivalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Regression Models and Life-Tables", "https://doi.org/10.1111/j.2517-6161.1972.tb00899.x", Year = 1972, Authors = "David R. Cox")]
public partial class CoxProportionalHazards<T> : SurvivalModelBase<T>
{

    /// <inheritdoc />
    /// <remarks>The log-hazard-ratio coefficients, one per covariate. Cox has no intercept -- it is absorbed into the baseline hazard -- which is why NumFeatures is the full length here and length minus one in the propensity models.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VectorFieldParameterSource<T>(
            () => _coefficients,
            value =>
            {
                _coefficients = value;
                NumFeatures = value.Length;
            }));
    }
    /// <summary>
    /// The estimated coefficients (log hazard ratios).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _coefficients = new Vector<T>(0);

    private readonly CoxProportionalHazardsOptions _options;
    // Keep the logarithm: exp(-H0) may round to one even when a subject's H0 * exp(eta) is material.
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private double[]? _logBaselineCumulativeHazard;


    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Initializes a new instance of the CoxProportionalHazards class.
    /// </summary>
    /// <param name="options">The model's settings. The model keeps this object; null means the defaults.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Cox model is fitted by Newton-Raphson
    /// to maximize the partial likelihood, as lifelines and statsmodels do. See
    /// <see cref="CoxProportionalHazardsOptions"/> for the settings.
    ///
    /// Usage:
    /// <code>
    /// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
    /// var times = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
    /// var cox = new CoxProportionalHazards&lt;double&gt;(new CoxProportionalHazardsOptions { L2Penalty = 0.1 });
    /// cox.FitSurvival(features, times, events);
    /// var hazardRatios = cox.PredictHazardRatio(newPatients);
    /// </code>
    /// </para>
    /// </remarks>
    public CoxProportionalHazards(CoxProportionalHazardsOptions? options = null)
        : base(options ?? new CoxProportionalHazardsOptions())
    {
        _options = (CoxProportionalHazardsOptions)SurvivalOptions;
    }

    /// <summary>
    /// Fits the Cox model using partial likelihood maximization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Cox model is fitted by maximizing the "partial likelihood"
    /// which considers the order of events without needing to specify the baseline hazard.
    ///
    /// At each event time, we ask: "Given who was at risk, what's the probability that
    /// THIS subject had the event?" Subjects with higher risk scores (exp(β·X)) should
    /// have higher probability.
    ///
    /// The partial likelihood is:
    /// L(β) = ∏ [exp(β·Xᵢ) / Σⱼ∈Rᵢ exp(β·Xⱼ)]
    ///
    /// Where:
    /// - Product is over all event times
    /// - Rᵢ is the "risk set" (subjects still at risk at time i)
    /// - Xᵢ is the features of the subject who had the event
    /// </para>
    /// </remarks>
    protected override void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        int p = x.Columns;
        var engine = AiDotNetEngine.Current;
        _coefficients = new Vector<T>(p);
        TrainedEventTimes = GetUniqueEventTimes(times, events);

        // Sort once, descending in time (stable on ties). All tied subjects select the complete group's prefix.
        int n = times.Length;
        var timeValues = times.ToArray();
        var flags = events.ToArray();
        var order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        var comparer = Comparer<T>.Default;
        Array.Sort(order, (a, b) =>
        {
            int cmp = comparer.Compare(timeValues[b], timeValues[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        });

        var sortedEvents = new int[n];
        var eventEnds = new List<int>();
        var eventCounts = new List<double>();
        var groupEnds = new List<int>();
        int pos = 0;
        while (pos < n)
        {
            T groupTime = timeValues[order[pos]];
            int groupStart = pos;
            int count = 0;
            while (pos < n && comparer.Compare(timeValues[order[pos]], groupTime) == 0)
            {
                int isEvent = flags[order[pos]] == 1 ? 1 : 0;
                sortedEvents[pos] = isEvent;
                count += isEvent;
                pos++;
            }

            groupEnds.Add(pos);
            if (count > 0)
            {
                eventEnds.Add(pos - 1);
                eventCounts.Add(count);
            }
        }

        var indices = new Tensor<int>(new[] { order.Length }, new Vector<int>(order));
        var design = engine.TensorIndexSelect(Tensor<T>.FromMatrix(x).Cast<double>(), indices, 0);

        // Newton-Raphson on the partial likelihood with Efron or Breslow ties (lifelines, statsmodels PHReg): the partial likelihood
        // is concave, so a few Newton steps reach the MLE whatever the covariate scale. The fixed-step gradient
        // ascent this replaces summed the gradient over subjects, so its step grew with n and the covariate scale
        // and the default fit diverged (issue #2967).

        if (eventEnds.Count == 0)
        {
            // No events: the partial likelihood is constant, the coefficients stay zero and there is no baseline
            // hazard, so skip the solve.
            _logBaselineCumulativeHazard = Array.Empty<double>();
            BaselineSurvivalFunction = new Vector<T>(0);
            return;
        }

        var partialLikelihood = new CoxPartialLogLikelihood(
            design.ToArray(), sortedEvents, groupEnds.ToArray(), x.Rows, p, _options.L2Penalty, _options.Ties);
        var beta = SurvivalMaximumLikelihood.Maximize(partialLikelihood.Evaluate, new double[p], _options.MaxIterations, _options.Tolerance);
        var wideCoefficients = new Tensor<double>(new[] { p }, new Vector<double>(beta));
        _coefficients = wideCoefficients.Cast<T>().ToVector();

        // Use the stored coefficients for baseline estimation and all subsequent predictions.
        var (finalLogRisk, _) = CoxRiskSetMath.PrefixMoments(
            WideLinearPredictor(design, _coefficients.AsTensor().Cast<double>()), design);
        eventEnds.Reverse();
        eventCounts.Reverse();
        var selected = engine.TensorIndexSelect(finalLogRisk,
            new Tensor<int>(new[] { eventEnds.Count }, new Vector<int>(eventEnds)), 0);
        var counts = new Tensor<double>(new[] { eventCounts.Count }, new Vector<double>(eventCounts));
        var logHazard = CoxRiskSetMath.CumulativeLogSum(engine.TensorSubtract(engine.TensorLog(counts), selected));
        _logBaselineCumulativeHazard = logHazard.ToArray();
        BaselineSurvivalFunction = engine.TensorExp(engine.TensorNegate(engine.TensorExp(logHazard))).Cast<T>().ToVector();
    }

    private static Tensor<double> WideLinearPredictor(Tensor<double> design, Tensor<double> coefficients)
    {
        return AiDotNetEngine.Current.TensorMatMul(design,
            coefficients.Reshape(new[] { coefficients.Length, 1 })).Reshape(new[] { design.Shape[0] });
    }

    private Tensor<double> WideLinearPredictor(Matrix<T> x)
    {
        return WideLinearPredictor(Tensor<T>.FromMatrix(ExtractCovariates(x)).Cast<double>(),
            _coefficients.AsTensor().Cast<double>());
    }


    /// <inheritdoc/>
    private protected override Vector<T>? TimeFromFormula(Matrix<T> features, double share)
    {
        // The base handles a curve with no events, including the input layout check.
        if (TrainedEventTimes is not { Length: > 0 } times) return null;

        // S(t|x) <= share iff log H0(t) >= log(-log(share)) - x beta. Search the sorted baseline
        // once per subject instead of expanding the entire subjects-by-event-times matrix.
        var engine = AiDotNetEngine.Current;
        var eta = WideLinearPredictor(features);
        var thresholds = engine.TensorAddScalar(engine.TensorNegate(eta), Math.Log(-Math.Log(share)));
        var logHazards = _logBaselineCumulativeHazard is { } stored
            ? new Vector<double>(stored).AsTensor()
            : engine.TensorLog(engine.TensorNegate(engine.TensorLog(GetBaselineSurvival(times).AsTensor().Cast<double>())));
        var indices = engine.TensorSearchSorted(logHazards, thresholds, right: false);
        var beyond = engine.TensorGreaterThan(indices.Cast<double>(), times.Length - 1.0);
        var steps = times.AsTensor();
        if (engine.TensorSum(beyond) > 0)
        {
            steps = engine.TensorConcatenate(new[]
            {
                steps, Tensor<T>.CreateDefault(new[] { 1 }, NeverReached(share))
            }, 0);
        }
        return engine.TensorGather(steps, indices, 0).ToVector();
    }

    /// <summary>
    /// Predicts survival probabilities at specified time points.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Individual survival is computed as:
    /// S(t|X) = S₀(t)^exp(β·X)
    ///
    /// Where:
    /// - S₀(t) is the baseline survival
    /// - exp(β·X) is the hazard ratio for this subject
    ///
    /// Higher risk (larger exp(β·X)) means lower survival probability.
    /// </para>
    /// </remarks>
    public override Matrix<T> PredictSurvivalProbability(Matrix<T> x, Vector<T> times)
    {
        EnsureFitted();

        var engine = AiDotNetEngine.Current;
        if (_logBaselineCumulativeHazard is null)
        {
            // Legacy checkpoints only contain baseline survival.
            var baseline = GetBaselineSurvival(times).AsTensor().Cast<double>();
            var risk = engine.TensorExp(engine.TensorClampMax(WideLinearPredictor(x), 700.0));
            var shape = new[] { x.Rows, times.Length };
            return engine.TensorPower(
                engine.TensorBroadcastTo(baseline.Reshape(new[] { 1, times.Length }), shape),
                engine.TensorBroadcastTo(risk.Reshape(new[] { x.Rows, 1 }), shape)).Cast<T>().ToMatrix();
        }
        var stepTimes = TrainedEventTimes ?? new Vector<T>(0);
        var positions = engine.TensorSearchSorted(stepTimes.AsTensor(), times.AsTensor(), right: true);
        var padded = engine.TensorConcatenate(new[]
        {
            Tensor<double>.CreateDefault(new[] { 1 }, double.NegativeInfinity),
            new Tensor<double>(new[] { _logBaselineCumulativeHazard.Length }, new Vector<double>(_logBaselineCumulativeHazard))
        }, 0);
        var logBaseline = engine.TensorGather(padded, positions, 0);
        var grid = new[] { x.Rows, times.Length };
        var logHazard = engine.TensorAdd(
            engine.TensorBroadcastTo(logBaseline.Reshape(new[] { 1, times.Length }), grid),
            engine.TensorBroadcastTo(WideLinearPredictor(x).Reshape(new[] { x.Rows, 1 }), grid));
        return engine.TensorExp(engine.TensorNegate(engine.TensorExp(logHazard))).Cast<T>().ToMatrix();
    }

    /// <summary>
    /// Predicts hazard ratios for each subject.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The hazard ratio is exp(β·X) - how much higher (or lower)
    /// a subject's risk is compared to baseline.
    ///
    /// - HR = 1.0: Same risk as baseline
    /// - HR = 2.0: Twice the risk
    /// - HR = 0.5: Half the risk
    /// </para>
    /// </remarks>
    public override Vector<T> PredictHazardRatio(Matrix<T> x)
    {
        EnsureFitted();

        // Accepts either the covariates alone or the [event | covariates] design matrix Train takes.
        var engine = AiDotNetEngine.Current;
        var risk = engine.TensorExp(engine.TensorClampMax(WideLinearPredictor(x), 700.0));
        return engine.TensorClampMax(risk, NumOps.ToDouble(NumOps.MaxValue)).Cast<T>().ToVector();
    }

    /// <summary>
    /// Gets the baseline survival function at specified time points.
    /// </summary>
    public override Vector<T> GetBaselineSurvival(Vector<T> times)
    {
        EnsureFitted();

        if (TrainedEventTimes is null || BaselineSurvivalFunction is null)
        {
            return Vector<T>.CreateDefault(times.Length, NumOps.One);
        }

        // Find survival at this time (step function)
        return EvaluateStepFunction(times, TrainedEventTimes, BaselineSurvivalFunction, NumOps.One).ToVector();
    }

    /// <summary>
    /// Predicts what <see cref="SurvivalModelOptions.PredictionType"/> asks for: the median survival time by default.
    /// </summary>
    /// <remarks>
    /// <para>For the hazard ratios, use <see cref="PredictHazardRatio"/> or set the prediction type to
    /// <see cref="SurvivalPredictionType.Risk"/>.</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> x) => PredictAsConfigured(x);

    /// <summary>
    /// Gets the estimated coefficients (log hazard ratios).
    /// </summary>
    /// <returns>Vector of coefficients.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each coefficient tells you how a one-unit increase in that
    /// feature affects the log hazard. To get the hazard ratio, compute exp(coefficient).
    /// </para>
    /// </remarks>
    public Vector<T>? GetCoefficients() => _coefficients;

    /// <summary>
    /// Gets the hazard ratios for each feature.
    /// </summary>
    /// <returns>Vector of hazard ratios (exp of coefficients).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These are easier to interpret than raw coefficients:
    /// - HR = 1.5 means 50% higher risk per unit increase
    /// - HR = 0.8 means 20% lower risk per unit increase
    /// </para>
    /// </remarks>
    public Vector<T>? GetFeatureHazardRatios()
    {
        if (_coefficients is null) return null;

        return AiDotNetEngine.Current.Exp(_coefficients);
    }

    #region IFullModel Implementation

    /// <summary>
    /// Creates a new instance of the model with specified parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates a copy of the Cox model with the given
    /// coefficients. Useful for model cloning and ensemble methods.
    /// </para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = new CoxProportionalHazards<T>(new CoxProportionalHazardsOptions(_options));
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <inheritdoc/>
    private protected override Vector<T> HazardRatioAtTime(Matrix<T> differences, Vector<T>? reference, double time)
        => PredictHazardRatio(differences);

    /// <inheritdoc/>
    private protected override Vector<T>? LinearCoefficients => _coefficients;

    /// <summary>
    /// Gets the importance of each covariate: the size of its coefficient times the spread of its column.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A coefficient is per unit of its column, so the coefficient of an age in years can't be compared
    /// with that of a yes or no column. Multiplied by the standard deviation of the column in the training data, they can be
    /// compared. The coefficients themselves come from <see cref="GetCoefficients"/>.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance() => base.GetFeatureImportance();

    #endregion
}
