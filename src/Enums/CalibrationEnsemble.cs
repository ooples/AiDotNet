namespace AiDotNet.Enums;

/// <summary>Whether a calibrated classifier keeps one calibrated model per cross-validation fold.</summary>
public enum CalibrationEnsemble
{
    /// <summary>
    /// On for isotonic regression, off for the other methods. Also off when there is only one fold, and, with a
    /// warning in the trace output, when a class has fewer rows than there are folds.
    /// </summary>
    Automatic = 0,

    /// <summary>Every fold keeps its model and its calibrators; the prediction is the mean of their probabilities.</summary>
    On = 1,

    /// <summary>
    /// One set of calibrators is fitted to the predictions for all held-out rows, and the base classifier is trained once more
    /// on every row.
    /// </summary>
    Off = 2,
}
