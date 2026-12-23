using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>Options of <see cref="ReinforcementLearning.Agents.A3C.A3CAgent{T}"/>.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> A3C is A2C with several copies of the agent, each playing in its own environment at the
/// same time. They all improve one shared pair of networks.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[PaperDefault(nameof(StepsPerUpdate), 5, Source = "Mnih et al. 2016, Sec. 8: updates every 5 actions (t_max)")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Mnih et al. 2016, Sec. 8")]
[PaperDefault(nameof(EntropyCoefficient), 0.01, Source = "Mnih et al. 2016, Sec. 8: entropy regularization with beta = 0.01")]
[PaperDefault(nameof(NumWorkers), 16, Source = "Mnih et al. 2016, Sec. 8: 16 actor-learner threads")]
public class A3COptions<T> : OnPolicyAgentOptions<T>
{
    /// <summary>
    /// Initializes the options with the paper's values. The paper draws its learning rate at random; 0.0007 is the one
    /// the later A2C implementations use..
    /// </summary>
    public A3COptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        PolicyLearningRate = numOps.FromDouble(0.0007);
        EntropyCoefficient = numOps.FromDouble(0.01);
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public A3COptions(A3COptions<T> other) : base(other)
    {
        NumWorkers = other.NumWorkers;
    }

    /// <summary>
    /// The number of workers that play and learn at the same time, each in its own environment and on its own thread.
    /// With one worker and a seed a run is repeatable. With more, the order in which their updates arrive depends on the
    /// scheduling of the threads, so two runs with the same seed differ; only the starting weights and each worker's own
    /// random draws are the same.
    /// </summary>
    public int NumWorkers { get; set; } = 16;
}
