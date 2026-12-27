namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the Financial A2C (Advantage Actor-Critic) trading agent.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A2C is a fast actor-critic RL algorithm that trains
/// synchronously. These options extend the base trading agent options with
/// A2C-specific parameters.
/// </para>
/// </remarks>
public class FinancialA2CAgentOptions<T> : TradingAgentOptions<T>
{
    /// <summary>Creates options with the default values.</summary>
    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public FinancialA2CAgentOptions()
    {
        // Mnih et al. 2016 sample the rate per run and name no value; Stable-Baselines3 a2c/a2c.py uses 7e-4. The
        // discount 0.99, entropy weight 0.01 and five steps per update are the paper's (section 8).
        LearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.0007);
    }

    /// <summary>
    /// Copy constructor. A2C had none, so it was the one financial options type that could not be copied
    /// at all while its siblings could.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
    public FinancialA2CAgentOptions(FinancialA2CAgentOptions<T> other) : base(other)
    {
        NumEnvironments = other.NumEnvironments;
        NSteps = other.NSteps;
    }

    /// <summary>
    /// Number of parallel environments for training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A2C benefits from running multiple simulations at once.
    /// More environments = faster training but more memory usage.
    /// </para>
    /// <para>
    /// With more than one environment the caller must store transitions round-robin (environment 0, 1, ...,
    /// then 0 again), and each update consumes <c>NSteps * NumEnvironments</c> transitions. The default is 1: the
    /// library's own drivers (<c>TradingEnvironment</c>, <c>PortfolioAgentTraining</c>) feed one sequential
    /// stream, and the former default of 4 split that single stream into four fake interleaved ones, chaining
    /// step 0's n-step return through steps 4, 8, ... (#3004).
    /// </para>
    /// </remarks>
    public int NumEnvironments { get; set; } = 1;

    /// <summary>
    /// Number of steps between updates.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many actions the agent takes before updating
    /// its policy. Shorter intervals mean more frequent learning.
    /// </para>
    /// </remarks>
    public int NSteps { get; set; } = 5;

    /// <summary>
    /// Validates the A2C options.
    /// </summary>
    public override void Validate()
    {
        base.Validate();
        if (NSteps < 1)
            throw new ArgumentException("NSteps must be at least 1.", nameof(NSteps));
        if (NumEnvironments < 1)
            throw new ArgumentException("NumEnvironments must be at least 1.", nameof(NumEnvironments));
    }
}
