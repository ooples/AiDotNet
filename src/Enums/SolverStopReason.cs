namespace AiDotNet.Enums;

/// <summary>Why an iterative solver stopped.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> A solver improves its answer step by step. This tells you whether it finished the job or
/// gave up early.
/// </para>
/// </remarks>
public enum SolverStopReason
{
    /// <summary>The solver does not know why it stopped.</summary>
    Unknown = 0,

    /// <summary>It reached the requested tolerance.</summary>
    Converged = 1,

    /// <summary>It used all the iterations it was allowed. Allow more, or scale the features.</summary>
    IterationLimit = 2,

    /// <summary>No step lowered the objective any further, usually because rounding hides the difference.</summary>
    NoProgress = 3,

    /// <summary>It stopped for a reason of its own, which its message may explain.</summary>
    SolverSpecific = 4,

    /// <summary>A progress callback asked it to stop.</summary>
    StoppedByCallback = 5,
}
