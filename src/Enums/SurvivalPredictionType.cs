namespace AiDotNet.Enums;

/// <summary>
/// What <c>Predict</c> of a survival model returns.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A survival model predicts a whole curve per subject: how likely it is that the event has not
/// happened yet, at every time. This chooses the one number that <c>Predict</c> gives for it. Scores such as the
/// concordance index don't depend on this choice.
/// </para>
/// </remarks>
public enum SurvivalPredictionType
{
    /// <summary>
    /// A survival time: the median, when half of such subjects have had the event, or the time for another share, set with
    /// <c>PredictionSurvivalShare</c>. Infinity if the curve never gets there. A longer time means a lower risk.
    /// </summary>
    SurvivalTime,

    /// <summary>
    /// The risk that <c>PredictRisk</c> returns; higher means an earlier event. It is the hazard ratio for Cox and Weibull
    /// models, the acceleration factor for log-normal models, the summed cumulative hazard for the forest, and the same for
    /// every subject in models that ignore the covariates.
    /// </summary>
    Risk,

    /// <summary>
    /// The probability that the event has not happened by the time in <c>PredictionTime</c>. A higher probability means a
    /// lower risk.
    /// </summary>
    SurvivalProbability
}
