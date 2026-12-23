using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>Options of <see cref="ReinforcementLearning.Agents.A2C.A2CAgent{T}"/>, the synchronous form of A3C.</summary>
/// <remarks>
/// <para>
/// The defaults are those of Stable-Baselines3: RMSProp with a decay of 0.99 and an epsilon of 1e-5, a learning rate of
/// 0.0007, updates every five steps, and gradients clipped to a norm of 0.5. Mnih et al. (2016) add an entropy bonus of
/// 0.01 for Atari.
/// </para>
/// <para><b>For Beginners:</b> A2C trains two networks: one chooses actions, the other judges how good a state is. After
/// a few steps it makes the actions more likely that turned out better than the judge expected.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[PaperDefault(nameof(StepsPerUpdate), 5, Source = "Mnih et al. 2016, Sec. 8: updates every 5 actions (t_max)")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Mnih et al. 2016, Sec. 8")]
public class A2COptions<T> : OnPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with their published defaults.</summary>
    public A2COptions()
    {
        PolicyLearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.0007);
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public A2COptions(A2COptions<T> other) : base(other)
    {
    }
}
