namespace AiDotNet.Models.Options;

/// <summary>Options of <c>NStepSARSAAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class NStepSARSAOptions<T> : TabularControlOptions<T>
{
    /// <summary>The number of rewards (n) counted before the value of the state after them is used. Default 3.</summary>
    public int NSteps { get; init; } = 3;
}
