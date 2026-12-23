using AiDotNet.Configuration;

namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>How the probability of a random action falls over a training run.</summary>
internal static class ExplorationSchedule
{
    /// <summary>Epsilon after <paramref name="progress"/> (0 to 1) of the decay.</summary>
    internal static double Epsilon(ExplorationDecayType type, double start, double end, double progress) => type switch
    {
        ExplorationDecayType.Exponential => start * Math.Pow(end / start, progress),
        ExplorationDecayType.Cosine => end + 0.5 * (start - end) * (1.0 + Math.Cos(Math.PI * progress)),
        _ => start + (end - start) * progress,
    };

    /// <summary>Throws for a schedule that cannot be followed.</summary>
    internal static void Validate(ExplorationDecayType type, double start, double end, int decaySteps)
    {
        if (!(start >= 0.0 && start <= 1.0) || !(end >= 0.0 && end <= start))
            throw new ArgumentOutOfRangeException(nameof(start), $"Epsilon must fall within [0, 1]; got {start} to {end}.");
        if (decaySteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(decaySteps), decaySteps, "decaySteps must be positive.");
        if (type == ExplorationDecayType.Exponential && end <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(end), end, "Exponential decay needs a final epsilon above 0.");
    }
}
