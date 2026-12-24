namespace AiDotNet.Enums;

/// <summary>How the learning rate of <c>SGDClassifier</c> changes during training.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> The learning rate says how far each training row moves the weights. Large steps learn fast but
/// jump around the best answer; small steps settle but take longer. A schedule starts large and gets smaller.</para>
/// </remarks>
public enum SGDLearningRateSchedule
{
    /// <summary>The same learning rate in every step.</summary>
    Constant = 0,

    /// <summary>1 / (Alpha (t0 + t)) in step t, with t0 from Bottou's heuristic. It has no learning rate to set.</summary>
    Optimal = 1,

    /// <summary>LearningRate / t^PowerT in step t.</summary>
    InverseScaling = 2,

    /// <summary>LearningRate as long as training improves, then a fifth of it, and so on until it is very small.</summary>
    Adaptive = 3,
}
