using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TD3 agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[PaperDefault(nameof(PolicyUpdateFrequency), 2, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(ExplorationNoise), 0.1, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(TargetPolicyNoise), 0.2, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(TargetNoiseClip), 0.5, Source = "Fujimoto et al. 2018, Sec. 6.1")]
[PaperDefault(nameof(TargetUpdateTau), 0.005, Source = "Fujimoto et al. 2018, Sec. 6.1")]
public class TD3Options<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the values of the authors' current code, which are newer than the paper's
    /// (learning rates of 0.001, batches of 100, 10,000 random steps, layers of 400 and 300).</summary>
    public TD3Options()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        ActorLearningRate = numOps.FromDouble(0.0003);
        CriticLearningRate = numOps.FromDouble(0.0003);
        TargetUpdateTau = numOps.FromDouble(0.005);
        BatchSize = 256;
        WarmupSteps = 25_000;
        RandomWarmupActions = true;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public TD3Options(TD3Options<T> other) : base(other)
    {
        ActorLearningRate = other.ActorLearningRate;
        CriticLearningRate = other.CriticLearningRate;
        CriticLossFunction = other.CriticLossFunction;
        PolicyUpdateFrequency = other.PolicyUpdateFrequency;
        ExplorationNoise = other.ExplorationNoise;
        TargetPolicyNoise = other.TargetPolicyNoise;
        TargetNoiseClip = other.TargetNoiseClip;
        ActorHiddenLayers = new List<int>(other.ActorHiddenLayers);
        CriticHiddenLayers = new List<int>(other.CriticHiddenLayers);
    }

    /// <summary>The learning rate of the actor.</summary>
    public T ActorLearningRate { get; set; }

    /// <summary>The learning rate of both critics.</summary>
    public T CriticLearningRate { get; set; }

    /// <summary>The loss between a critic's value and its target.</summary>
    public ILossFunction<T> CriticLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>Critic updates per update of the actor and the target networks.</summary>
    public int PolicyUpdateFrequency { get; set; } = 2;

    /// <summary>The standard deviation of the noise added to actions during training.</summary>
    public double ExplorationNoise { get; set; } = 0.1;

    /// <summary>The standard deviation of the noise added to the target actor's actions.</summary>
    public double TargetPolicyNoise { get; set; } = 0.2;

    /// <summary>The largest size of the noise on the target actor's actions.</summary>
    public double TargetNoiseClip { get; set; } = 0.5;

    /// <summary>The widths of the actor's ReLU hidden layers.</summary>
    public List<int> ActorHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    public List<int> CriticHiddenLayers { get; set; } = new List<int> { 256, 256 };
}
