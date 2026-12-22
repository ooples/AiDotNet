namespace AiDotNet.Training;

/// <summary>
/// Lets a training loop evaluate a model that is still in a preparatory phase: one that trains a part its forecasts depend
/// on (a tokenizer) before the part that makes them.
/// </summary>
/// <remarks>
/// Outside this scope such a model refuses to forecast, because its forecaster still holds random weights. A training loop
/// evaluates after every epoch, so it needs those numbers to run, but it never selects a model or stops on them: see
/// <c>NeuralNetworkBase{T}.IsInPreparatoryTrainingPhase</c>.
/// </remarks>
internal static class PreparatoryTrainingPhase
{
    private static readonly AsyncLocal<bool> Allowed = new();

    /// <summary>Whether the current flow is a training loop evaluating its own model.</summary>
    public static bool ForecastsAllowed => Allowed.Value;

    /// <summary>Allows forecasts until the returned scope is disposed.</summary>
    public static IDisposable AllowForecasts()
    {
        bool previous = Allowed.Value;
        Allowed.Value = true;
        return new Scope(previous);
    }

    private sealed class Scope : IDisposable
    {
        private readonly bool _previous;

        public Scope(bool previous) => _previous = previous;

        public void Dispose() => Allowed.Value = _previous;
    }
}
