using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures Deep Deterministic Policy Gradient (DDPG) for continuous actions.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> An actor chooses the action and a critic predicts its return. Correlated noise changes
/// the actions during training so the agent can explore smoothly over time.</para>
/// <para><b>Architecture:</b> Both networks use hidden layers of 400 and 300 units. The critic combines the action
/// with the output of its first state layer.</para>
/// <para><b>Reference:</b> Lillicrap et al. (2016), Continuous control with deep reinforcement learning, section
/// 7.</para>
/// </remarks>
[PaperDefault(nameof(ActorLearningRate), 0.0001, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(CriticLearningRate), 0.001, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(CriticWeightDecay), 0.01, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(TargetUpdateTau), 0.001, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(BatchSize), 64, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(ReplayBufferSize), 1000000, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(ExplorationNoise), 0.2, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(ExplorationNoiseTheta), 0.15, Source = "Lillicrap et al. 2016, Sec. 7")]
[PaperDefault(nameof(OutputWeightRange), 0.003, Source = "Lillicrap et al. 2016, Sec. 7")]
public class DDPGOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the paper's values.</summary>
    public DDPGOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        ActorLearningRate = numOps.FromDouble(0.0001);
        CriticLearningRate = numOps.FromDouble(0.001);
        TargetUpdateTau = numOps.FromDouble(0.001);
        BatchSize = 64;
        WarmupSteps = 64;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public DDPGOptions(DDPGOptions<T> other) : base(other)
    {
        ActorLearningRate = other.ActorLearningRate;
        CriticLearningRate = other.CriticLearningRate;
        CriticLossFunction = other.CriticLossFunction;
        CriticWeightDecay = other.CriticWeightDecay;
        ExplorationNoise = other.ExplorationNoise;
        ExplorationNoiseTheta = other.ExplorationNoiseTheta;
        ExplorationNoiseTimeStep = other.ExplorationNoiseTimeStep;
        OutputWeightRange = other.OutputWeightRange;
        ActorHiddenLayers = new List<int>(other.ActorHiddenLayers);
        CriticHiddenLayers = new List<int>(other.CriticHiddenLayers);
    }

    /// <summary>The learning rate of the actor.</summary>
    /// <value>Defaults to 0.0001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The actor uses this step size when it adjusts actions to improve the return
    /// predicted by the critic.</para>
    /// </remarks>
    public T ActorLearningRate { get; set; }

    /// <summary>The learning rate of the critic.</summary>
    /// <value>Defaults to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets the size of each correction to the estimated return. The default lets the
    /// critic adjust more quickly than the actor.</para>
    /// </remarks>
    public T CriticLearningRate { get; set; }

    /// <summary>The loss between the critic's value and its target.</summary>
    /// <value>Defaults to mean squared error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The loss measures how far the critic's prediction is from the training target.
    /// Squaring the error gives larger misses more weight.</para>
    /// </remarks>
    public ILossFunction<T> CriticLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The L2 penalty added to the critic's gradient.</summary>
    /// <value>Defaults to 0.01.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This penalty discourages large critic weights. Set it to zero to remove the
    /// penalty.</para>
    /// </remarks>
    public double CriticWeightDecay { get; set; } = 0.01;

    /// <summary>The scale sigma of the Ornstein-Uhlenbeck exploration noise.</summary>
    /// <value>Defaults to 0.2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets the strength of random changes added to training actions. A larger value
    /// encourages a wider range of actions.</para>
    /// </remarks>
    public double ExplorationNoise { get; set; } = 0.2;

    /// <summary>The rate theta at which the exploration noise returns to zero.</summary>
    /// <value>Defaults to 0.15.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A stronger pull toward zero shortens the time that a random change in action
    /// persists.</para>
    /// </remarks>
    public double ExplorationNoiseTheta { get; set; } = 0.15;

    /// <summary>The time step of the exploration noise. The paper gives none; smaller steps make the noise change more slowly.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller time interval makes the random exploration signal change more slowly from
    /// one action to the next.</para>
    /// </remarks>
    public double ExplorationNoiseTimeStep { get; set; } = 1.0;

    /// <summary>The output layers start uniformly within plus or minus this value.</summary>
    /// <value>Defaults to 0.003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The output weights start close to zero. The default draws them between -0.003 and
    /// 0.003.</para>
    /// </remarks>
    public double OutputWeightRange { get; set; } = 0.003;

    /// <summary>The widths of the actor's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[400, 300]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The first layer learns 400 features from the observation. The second combines them
    /// into 300 features for choosing an action.</para>
    /// </remarks>
    public List<int> ActorHiddenLayers { get; set; } = new List<int> { 400, 300 };

    /// <summary>The widths of the critic's ReLU hidden layers. The action enters after the first.</summary>
    /// <value>Defaults to <c>[400, 300]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The critic first processes the observation and then adds the action as input to the
    /// second layer to predict the return.</para>
    /// </remarks>
    public List<int> CriticHiddenLayers { get; set; } = new List<int> { 400, 300 };
}
