using System;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Policies.Exploration
{
    /// <summary>
    /// Interface for exploration strategies used by policies.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    [AiDotNet.Configuration.YamlConfigurable("ExplorationStrategy")]
    public interface IExplorationStrategy<T>
    {
        /// <summary>
        /// Modifies or replaces the policy's action for exploration.
        /// </summary>
        /// <param name="state">The current state.</param>
        /// <param name="policyAction">The action suggested by the policy.</param>
        /// <param name="actionSpaceSize">The number of possible actions.</param>
        /// <param name="random">Random number generator for stochastic exploration.</param>
        /// <returns>The action to take after applying exploration.</returns>
        Vector<T> GetExplorationAction(Vector<T> state, Vector<T> policyAction, int actionSpaceSize, Random random);

        /// <summary>
        /// Updates internal parameters (e.g., epsilon decay, noise reduction).
        /// Called after each training step.
        /// </summary>
        void Update();

        /// <summary>Restores all exploration state at the start of a training run.</summary>
        void Reset();
    }

    /// <summary>Optional notification for strategies with state that belongs to a single episode.</summary>
    /// <remarks>Exploration schedules and action reward estimates continue across episodes.</remarks>
    public interface IEpisodeAwareExploration
    {
        /// <summary>Starts a new episode, clearing only episode-specific state such as correlated noise.</summary>
        void StartEpisode();
    }

    /// <summary>Optional feedback for strategies that learn from individual rewards.</summary>
    /// <typeparam name="T">The numeric type of the action and reward.</typeparam>
    public interface IRewardAwareExploration<T>
    {
        /// <summary>Records the outcome of an action taken by the strategy.</summary>
        /// <param name="action">The action sent to the environment.</param>
        /// <param name="reward">The reward returned by the environment before shaping.</param>
        void ObserveReward(Vector<T> action, T reward);
    }

    /// <summary>Specifies when exploration needs a score for each available action.</summary>
    public interface IActionValueExploration
    {
        /// <summary>Gets whether the strategy needs all action values as its policy input.</summary>
        /// <value>True when the agent must provide one score per action.</value>
        /// <remarks>For example, discrete Boltzmann exploration samples from the scores of all actions.</remarks>
        bool UsesActionValues { get; }
    }
}
