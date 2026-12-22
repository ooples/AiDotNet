namespace AiDotNet.Interfaces;

/// <summary>
/// Implemented by models that train in rounds, to report how training went.
/// </summary>
/// <typeparam name="T">The numeric type used by the model.</typeparam>
/// <remarks>
/// <para>
/// A round is whatever the model repeats: a solver iteration, a pass over the data, an expectation-maximization step or
/// a boosting stage. Every member is null before training, and null afterwards when the model does not know the answer.
/// A model never guesses: it reports convergence only when it has checked it.
/// </para>
/// <para>
/// The report is part of the trained model. An implementation must save it, so that a model that was saved and loaded,
/// or cloned, reports the same as the original. Training again replaces it.
/// </para>
/// <para>
/// A model that can also be watched and stopped while it trains implements <see cref="ITrainingEpochReporter{T}"/> too.
/// </para>
/// <para><b>For Beginners:</b> Many models improve their answer step by step. This report tells you how many steps were
/// taken, whether the model finished or ran out of steps, and how its error went down along the way.
/// </para>
/// </remarks>
public interface IFitReport<T>
{
    /// <summary>Gets how many rounds training took, or null when unknown.</summary>
    int? IterationCount { get; }

    /// <summary>Gets whether training met its stopping rule, or null when that was not checked.</summary>
    bool? Converged { get; }

    /// <summary>Gets why training stopped, or null when unknown.</summary>
    SolverStopReason? StopReason { get; }

    /// <summary>Gets an explanation of why training stopped, or null.</summary>
    string? StopMessage { get; }

    /// <summary>
    /// Gets the quantity training improves, in the order it was measured, or null when it is not recorded. The model's
    /// documentation says what it is and whether the value before the first round is included.
    /// </summary>
    Vector<T>? ObjectiveHistory { get; }
}
