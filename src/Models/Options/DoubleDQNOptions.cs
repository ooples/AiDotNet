using AiDotNet.Attributes;
namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Double DQN agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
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
    public List<int> HiddenLayers { get; set; } = new List<int> { 128, 128 };
}
