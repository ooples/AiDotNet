using AiDotNet.Attributes;
namespace AiDotNet.Models.Options;

/// <summary>Configures the hidden layers of a Double DQN agent.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The online network chooses the next action. The target network estimates its return to
/// reduce overestimation.</para>
/// <para><b>Architecture:</b> The online and target networks each have two 128-unit hidden layers by default and one
/// output per action.</para>
/// <para><b>Reference:</b> Van Hasselt et al. (2016), Deep Reinforcement Learning with Double Q-Learning,
/// hyper-parameters appendix.</para>
/// </remarks>
[PaperDefault(nameof(BatchSize), 32, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(ReplayBufferSize), 1000000, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(LearningRate), 0.00025, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(TrainFrequency), 4, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(EpsilonEnd), 0.1, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(EpsilonDecaySteps), 1000000, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(WarmupSteps), 50000, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(TargetUpdateFrequency), 10000, Source = "van Hasselt et al. 2016, hyper-parameters appendix: the settings of Mnih et al. 2015, Extended Data Table 1")]
public class DoubleDQNOptions<T> : DeepQOptions<T>
{
    /// <summary>Initializes the options with the paper's values.</summary>
    public DoubleDQNOptions()
    {
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public DoubleDQNOptions(DoubleDQNOptions<T> other) : base(other)
    {
        HiddenLayers = new List<int>(other.HiddenLayers);
    }

    /// <summary>The widths of the ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[128, 128]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each entry adds a hidden layer of that width. For example, <c>[64]</c> builds a
    /// smaller network with one layer of 64 units before the action scores.</para>
    /// </remarks>
    public List<int> HiddenLayers { get; set; } = new List<int> { 128, 128 };
}
