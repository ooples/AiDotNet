namespace AiDotNet.Models.Results;

/// <summary>
/// What an <see cref="IConstrainedFunctionOptimizer{T}"/> returns: the parameters it found and, as far as it knows, how
/// the search went.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Only the parameters are required. Leave out what your solver does not track; a model then
/// reports it as null instead of guessing.
/// </para>
/// </remarks>
public sealed class FunctionMinimizationResult<T>
{
    /// <summary>Creates a result.</summary>
    /// <param name="parameters">The parameters found.</param>
    /// <param name="iterations">How many iterations the solver took, or null when it does not count them.</param>
    /// <param name="converged">Whether the solver met its own stopping rule, or null when it does not know.</param>
    /// <param name="stopReason">Why the solver stopped, or null when it does not report it.</param>
    /// <param name="stopMessage">An explanation in the solver's own words, or null.</param>
    /// <param name="objectiveHistory">
    /// The full objective, penalties included, at the start and after every iteration, or null when it is not recorded.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="parameters"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="iterations"/> is negative.</exception>
    public FunctionMinimizationResult(
        Vector<T> parameters,
        int? iterations = null,
        bool? converged = null,
        SolverStopReason? stopReason = null,
        string? stopMessage = null,
        Vector<T>? objectiveHistory = null)
    {
        Parameters = parameters ?? throw new ArgumentNullException(nameof(parameters));
        if (iterations < 0) throw new ArgumentOutOfRangeException(nameof(iterations), iterations, "The count cannot be negative.");
        Iterations = iterations;
        Converged = converged;
        StopReason = stopReason;
        StopMessage = stopMessage;
        ObjectiveHistory = objectiveHistory;
    }

    /// <summary>Gets the parameters found.</summary>
    public Vector<T> Parameters { get; }

    /// <summary>Gets how many iterations the solver took, or null when it does not count them.</summary>
    public int? Iterations { get; }

    /// <summary>Gets whether the solver met its own stopping rule, or null when it does not know.</summary>
    public bool? Converged { get; }

    /// <summary>Gets why the solver stopped, or null when it does not report it.</summary>
    public SolverStopReason? StopReason { get; }

    /// <summary>Gets the solver's own explanation of why it stopped, or null.</summary>
    public string? StopMessage { get; }

    /// <summary>Gets the objective at the start and after every iteration, or null when it is not recorded.</summary>
    public Vector<T>? ObjectiveHistory { get; }
}
