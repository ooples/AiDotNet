namespace AiDotNet.Enums;

/// <summary>
/// What a link of a classifier chain hands to the links after it.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Every link of the chain answers one yes-or-no question, and the next links see its answer as an extra
/// column. That column can hold the plain answer or how sure the link is.
/// </para>
/// <para>
/// Without cross-validation the links are trained on the true labels, 0 and 1. The other methods suit a chain that is trained with
/// cross-validation, because its links then see the same kind of value in training as later.
/// </para>
/// </remarks>
public enum ClassifierChainMethod
{
    /// <summary>The predicted label, 0 or 1. scikit-learn: "predict".</summary>
    Predict = 0,

    /// <summary>The probability that the label is present. scikit-learn: "predict_proba".</summary>
    PredictProbability = 1,

    /// <summary>The logarithm of that probability, with probabilities below 1e-15 raised to it. scikit-learn: "predict_log_proba".</summary>
    PredictLogProbability = 2,

    /// <summary>The decision value, such as the distance to a support vector machine's boundary. scikit-learn: "decision_function".</summary>
    DecisionFunction = 3,
}
