using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;
using AiDotNet.Models.Options;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Implements the Kaplan-Meier estimator for non-parametric survival analysis.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Kaplan-Meier estimator is a non-parametric method for estimating the survival function
/// from lifetime data. It doesn't use covariates - it estimates a single survival curve for
/// all subjects in the dataset.
/// </para>
/// <para>
/// <b>For Beginners:</b> Kaplan-Meier is the simplest and most widely used survival method.
/// It creates a "staircase" survival curve that shows the probability of survival over time.
///
/// How it works:
/// 1. Sort all observation times
/// 2. At each time point where an event occurs:
///    - Count how many subjects are "at risk" (still in the study)
///    - Count how many had the event
///    - Survival probability = (at risk - events) / at risk
/// 3. Cumulative survival = product of all these probabilities up to time t
///
/// Example:
/// - Time 0: 100 patients, all alive → S(0) = 1.0
/// - Time 1: 100 at risk, 10 die → S(1) = 1.0 × (90/100) = 0.90
/// - Time 2: 90 at risk (some left the study), 5 die → S(2) = 0.90 × (85/90) = 0.85
///
/// Key features:
/// - No assumptions about the shape of survival (non-parametric)
/// - Handles censoring naturally
/// - Does NOT use patient features - same curve for everyone
///
/// For comparing groups or using features, use Cox Proportional Hazards instead.
///
/// References:
/// - Kaplan &amp; Meier (1958). "Nonparametric Estimation from Incomplete Observations"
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
///     .ConfigureModel(new KaplanMeierEstimator&lt;double&gt;())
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
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Nonparametric Estimation from Incomplete Observations", "https://doi.org/10.2307/2281868", Year = 1958, Authors = "Edward L. Kaplan, Paul Meier")]
public partial class KaplanMeierEstimator<T> : SurvivalModelBase<T>
{
    private readonly KaplanMeierEstimatorOptions _options;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Each fit can have a different number of unique event times. Read the new curve
        // against the restored time axis, even when this instance already holds another fit.
        state.DeclareAfterRestore("KaplanMeierEstimator.CurveLayout", () =>
        {
            _survivalProbabilities = TrainedEventTimes is { } times ? new Vector<T>(times.Length) : null;
            BaselineSurvivalFunction = _survivalProbabilities;
        });
    }


    /// <inheritdoc />
    /// <remarks>The estimated survival curve. Kaplan-Meier is non-parametric, so the curve IS the fitted state; the hand-written restore also refreshed BaselineSurvivalFunction from it, which is kept.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VectorFieldParameterSource<T>(
            () => _survivalProbabilities,
            value =>
            {
                _survivalProbabilities = value;
                BaselineSurvivalFunction = value;
            }));
    }
    /// <summary>
    /// Stores the survival probability at each event time.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _survivalProbabilities;

    /// <summary>
    /// Stores the number at risk at each event time.
    /// </summary>
    private Vector<int>? _numberAtRisk;

    /// <summary>
    /// Stores the number of events at each event time.
    /// </summary>
    private Vector<int>? _numberEvents;

    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Initializes a new instance of the KaplanMeierEstimator class.
    /// </summary>
    /// <param name="options">The model's settings. The model keeps this object; null means the defaults.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Kaplan-Meier has no parameters to tune - it's a non-parametric
    /// method that estimates the survival curve directly from the data.
    ///
    /// Usage:
    /// <code>
    /// var times = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
    /// var km = new KaplanMeierEstimator&lt;double&gt;();
    /// km.FitSurvival(features, times, events);
    /// var survivalProbs = km.GetBaselineSurvival(timePoints);
    /// </code>
    /// </para>
    /// </remarks>
    public KaplanMeierEstimator(KaplanMeierEstimatorOptions? options = null)
        : base(options ?? new KaplanMeierEstimatorOptions())
    {
        _options = (KaplanMeierEstimatorOptions)SurvivalOptions;
    }

    /// <summary>
    /// Fits the Kaplan-Meier estimator to the survival data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes the Kaplan-Meier survival curve using the
    /// product-limit estimator. The formula at each event time is:
    ///
    /// S(t) = S(t_previous) × (n_at_risk - n_events) / n_at_risk
    ///
    /// Note: Kaplan-Meier ignores the feature matrix X - it estimates a single curve
    /// for all subjects. If you want to use features, use CoxProportionalHazards.
    /// </para>
    /// </remarks>
    protected override void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        // Get unique event times
        TrainedEventTimes = GetUniqueEventTimes(times, events);

        if (TrainedEventTimes.Length == 0)
        {
            // No events: the curve has no steps and stays at 1.
            _survivalProbabilities = new Vector<T>(0);
            BaselineSurvivalFunction = _survivalProbabilities;
            _numberAtRisk = new Vector<int>(0);
            _numberEvents = new Vector<int>(0);
            return;
        }

        int numTimes = TrainedEventTimes.Length;
        var engine = AiDotNetEngine.Current;
        var (atRisk, deaths) = CountAtRiskAndEvents(times, events, TrainedEventTimes);
        _numberAtRisk = atRisk.Cast<int>().ToVector();
        _numberEvents = deaths.Cast<int>().ToVector();

        // Kaplan-Meier product-limit estimator; a time with nobody at risk leaves the curve unchanged.
        var survivalFraction = engine.TensorWhere(
            engine.TensorGreaterThan(atRisk, 0.0),
            engine.TensorDivide(engine.TensorSubtract(atRisk, deaths), atRisk),
            Tensor<double>.CreateDefault(new[] { numTimes }, 1.0));
        // Without censoring the fractions telescope. Compute the exact remaining proportion directly
        // so a median tie stays at one half even when multiplying the individual steps would round up.
        _survivalProbabilities = (events.ToArray().All(indicator => indicator == 1)
            ? engine.TensorDivideScalar(engine.TensorSubtract(atRisk, deaths), (double)times.Length)
            : engine.TensorCumProd(survivalFraction, 0)).Cast<T>().ToVector();

        BaselineSurvivalFunction = _survivalProbabilities;
    }

    /// <summary>
    /// Predicts survival probabilities at specified time points.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Kaplan-Meier returns the same survival curve for all subjects
    /// (it ignores the features). The prediction interpolates between the observed event times.
    /// </para>
    /// </remarks>
    public override Matrix<T> PredictSurvivalProbability(Matrix<T> x, Vector<T> times)
    {
        EnsureFitted();

        var baseline = GetBaselineSurvival(times);

        // Kaplan-Meier gives same survival for all subjects
        return AiDotNetEngine.Current.TensorBroadcastTo(
            baseline.AsTensor().Reshape(new[] { 1, times.Length }),
            new[] { x.Rows, times.Length }).ToMatrix();
    }

    /// <inheritdoc/>
    private protected override bool UsesCovariates => false;

    /// <summary>
    /// Predicts hazard ratios (all 1.0 for Kaplan-Meier since it doesn't use covariates).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Kaplan-Meier doesn't estimate covariate effects, so all subjects
    /// have a hazard ratio of 1.0 (same as baseline). For hazard ratios based on features,
    /// use CoxProportionalHazards.
    /// </para>
    /// </remarks>
    public override Vector<T> PredictHazardRatio(Matrix<T> x)
    {
        EnsureFitted();

        // Kaplan-Meier doesn't estimate covariate effects
        return Vector<T>.CreateDefault(x.Rows, NumOps.One);
    }

    /// <summary>
    /// Gets the baseline survival function at specified time points.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns the Kaplan-Meier survival curve evaluated at the
    /// requested time points. The curve is a step function - survival probability only changes
    /// at actual event times.
    /// </para>
    /// </remarks>
    public override Vector<T> GetBaselineSurvival(Vector<T> times)
    {
        EnsureFitted();

        if (TrainedEventTimes is null || GetSurvivalProbabilities() is not Vector<T> probabilities)
        {
            throw new InvalidOperationException("Model has no survival function stored.");
        }

        // Find survival at this time (step function - use last event time <= t)
        return EvaluateStepFunction(times, TrainedEventTimes, probabilities, NumOps.One).ToVector();
    }

    /// <summary>
    /// Predicts what <see cref="SurvivalModelOptions.PredictionType"/> asks for: the median survival time by default.
    /// </summary>
    /// <remarks>
    /// <para>There is one curve for all subjects, so every row gets the same value.</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> x) => PredictAsConfigured(x);

    /// <summary>
    /// Gets the number at risk at each event time.
    /// </summary>
    /// <returns>Vector of counts at risk.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> "At risk" means the subject is still being observed and hasn't
    /// had the event yet. This is useful for understanding the reliability of survival estimates -
    /// estimates based on more subjects are more reliable.
    /// </para>
    /// </remarks>
    public Vector<int>? GetNumberAtRisk() => _numberAtRisk;

    /// <summary>
    /// Gets the number of events at each event time.
    /// </summary>
    /// <returns>Vector of event counts.</returns>
    public Vector<int>? GetNumberEvents() => _numberEvents;

    /// <summary>
    /// Gets the event times used in the survival curve.
    /// </summary>
    /// <returns>Vector of unique event times.</returns>
    public Vector<T>? GetEventTimes() => TrainedEventTimes;

    /// <summary>
    /// Gets the survival probability at each event time.
    /// </summary>
    /// <returns>Vector of survival probabilities.</returns>
    public Vector<T>? GetSurvivalProbabilities()
        => _survivalProbabilities ?? (TrainedEventTimes is { Length: 0 } ? new Vector<T>(0) : null); // no events, no steps

    #region IFullModel Implementation

    /// <summary>
    /// Creates a new instance of the model with specified parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates a copy of the Kaplan-Meier estimator
    /// with the given survival probabilities. Useful for model cloning.
    /// </para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = new KaplanMeierEstimator<T>(new KaplanMeierEstimatorOptions(_options));
        newModel.SetParameters(parameters);
        return newModel;
    }

    #endregion
}
