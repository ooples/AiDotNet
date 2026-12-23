using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for DDPG agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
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
    public T ActorLearningRate { get; set; }

    /// <summary>The learning rate of the critic.</summary>
    public T CriticLearningRate { get; set; }

    /// <summary>The loss between the critic's value and its target.</summary>
    public ILossFunction<T> CriticLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The L2 penalty added to the critic's gradient.</summary>
    public double CriticWeightDecay { get; set; } = 0.01;

    /// <summary>The scale sigma of the Ornstein-Uhlenbeck exploration noise.</summary>
    public double ExplorationNoise { get; set; } = 0.2;

    /// <summary>The rate theta at which the exploration noise returns to zero.</summary>
    public double ExplorationNoiseTheta { get; set; } = 0.15;

    /// <summary>The time step of the exploration noise. The paper gives none; smaller steps make the noise change more slowly.</summary>
    public double ExplorationNoiseTimeStep { get; set; } = 1.0;

    /// <summary>The output layers start uniformly within plus or minus this value.</summary>
    public double OutputWeightRange { get; set; } = 0.003;

    /// <summary>The widths of the actor's ReLU hidden layers.</summary>
    public List<int> ActorHiddenLayers { get; set; } = new List<int> { 400, 300 };

    /// <summary>The widths of the critic's ReLU hidden layers. The action enters after the first.</summary>
    public List<int> CriticHiddenLayers { get; set; } = new List<int> { 400, 300 };
}
