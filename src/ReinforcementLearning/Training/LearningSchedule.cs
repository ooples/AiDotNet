namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>What the training loop collects before it asks an agent to learn.</summary>
internal enum LearningUnit
{
    /// <summary>One transition. The agent itself skips the calls its warm-up or update frequency rule out.</summary>
    Step,

    /// <summary>A fixed number of transitions.</summary>
    Rollout,

    /// <summary>Whole episodes: one, or as many as give a set number of transitions.</summary>
    Episode,
}

/// <summary>When an agent learns: after every step, after a rollout of n steps, or after an episode.</summary>
/// <param name="Unit">What is collected.</param>
/// <param name="Steps">The rollout length, or the fewest transitions of whole episodes; unused for single steps.</param>
/// <param name="EndsWithEpisode">Whether the end of an episode also ends a rollout.</param>
internal readonly record struct LearningSchedule(LearningUnit Unit, int Steps = 1, bool EndsWithEpisode = false)
{
    /// <summary>Learn after every step.</summary>
    internal static LearningSchedule EveryStep => new(LearningUnit.Step);

    /// <summary>Learn when an episode has ended.</summary>
    internal static LearningSchedule EveryEpisode => new(LearningUnit.Episode);

    /// <summary>Whether to learn now, <paramref name="collected"/> transitions after the last time.</summary>
    internal bool IsDue(int collected, bool episodeEnded) => Unit switch
    {
        LearningUnit.Step => true,
        LearningUnit.Rollout => collected >= Steps || (EndsWithEpisode && episodeEnded && collected > 0),
        _ => episodeEnded && collected >= Steps,
    };
}
