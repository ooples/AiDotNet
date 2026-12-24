namespace AiDotNet.Models.Options;

/// <summary>Options of <see cref="ReinforcementLearning.Agents.REINFORCE.REINFORCEAgent{T}"/>.</summary>
/// <remarks>
/// <para>
/// Williams (1992) gives the update but no settings for deep networks. The learning rate of 0.01 with Adam and the one
/// hidden layer of 128 units are those of PyTorch's REINFORCE example.
/// </para>
/// <para><b>For Beginners:</b> REINFORCE plays a whole episode and then makes every action it took more or less likely,
/// by how much reward followed. It is the simplest policy gradient method, and a noisy one.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class REINFORCEOptions<T> : OnPolicyAgentOptions<T>
{
    /// <summary>Initializes the options: whole episodes, no baseline, no entropy bonus and no gradient bound.</summary>
    public REINFORCEOptions()
    {
        PolicyLearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.01);
        PolicyHiddenLayers = new List<int> { 128 };
        ValueHiddenLayers = new List<int> { 128 };
        HiddenActivation = new ActivationFunctions.ReLUActivation<T>();
        OrthogonalInitialization = false;
        MaxGradNorm = 0.0;
        StepsPerUpdate = 1;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public REINFORCEOptions(REINFORCEOptions<T> other) : base(other)
    {
        UseBaseline = other.UseBaseline;
        SumOverSteps = other.SumOverSteps;
    }

    /// <summary>
    /// Whether a value network's estimate is subtracted from the return, which leaves the expected update the same and
    /// lowers its noise (Sutton and Barto, 2018, section 13.4).
    /// </summary>
    public bool UseBaseline { get; set; }

    /// <summary>
    /// Whether the loss is summed over the steps of an episode, as Williams' episodic update is, and averaged over the
    /// episodes of an update. Otherwise it is averaged over all steps.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(true, Source = "Williams 1992, episodic REINFORCE: the update sums the eligibilities over the time steps")]
    public bool SumOverSteps { get; set; } = true;
}
