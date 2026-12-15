using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.FederatedLearning.Aggregators;

/// <summary>
/// FedProx aggregation for <see cref="IFullModel{T,TInput,TOutput}"/>.
/// </summary>
/// <remarks>
/// The server-side aggregation step for FedProx is identical to FedAvg. The proximal term
/// affects local training, not aggregation: the in-memory federated trainer reads <see cref="GetMu"/> and
/// applies the proximal pull toward the round's global weights during each client's local training.
/// <para><b>For Beginners:</b> FedProxFullModelAggregationStrategy provides AI safety functionality. Default values follow the original paper settings.</para>
/// </remarks>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public sealed class FedProxFullModelAggregationStrategy<T, TInput, TOutput> :
    AggregationStrategyBase<IFullModel<T, TInput, TOutput>, T>
{
    private readonly double _mu;
    private readonly FedAvgFullModelAggregationStrategy<T, TInput, TOutput> _fedAvg = new();

    public FedProxFullModelAggregationStrategy(double mu = 0.01)
    {
        if (mu < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(mu), "Mu must be non-negative.");
        }

        _mu = mu;
    }

    /// <inheritdoc />
    public override IFullModel<T, TInput, TOutput> Aggregate(
        Dictionary<int, IFullModel<T, TInput, TOutput>> clientModels,
        Dictionary<int, double> clientWeights)
    {
        return _fedAvg.Aggregate(clientModels, clientWeights);
    }

    /// <inheritdoc />
    public override string GetStrategyName() => "FedProx";

    public double GetMu() => _mu;
}
