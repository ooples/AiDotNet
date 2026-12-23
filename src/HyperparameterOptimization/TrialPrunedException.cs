namespace AiDotNet.HyperparameterOptimization;

/// <summary>Leaves the training of a trial that the pruner stopped, so that the search counts it as pruned.</summary>
internal sealed class TrialPrunedException : Exception
{
    public TrialPrunedException(int epoch) : base($"The pruner stopped the trial after epoch {epoch}.")
        => Epoch = epoch;

    public int Epoch { get; }
}
