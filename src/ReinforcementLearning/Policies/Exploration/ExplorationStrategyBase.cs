using System;
using AiDotNet.Extensions;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Policies.Exploration
{
    /// <summary>
    /// Abstract base class for exploration strategy implementations.
    /// Provides common functionality for noise generation and action clamping.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    public abstract class ExplorationStrategyBase<T> : IExplorationStrategy<T>, AiDotNet.Interfaces.ICloneable<IExplorationStrategy<T>>
    {
        /// <summary>
        /// Numeric operations helper for type-agnostic calculations.
        /// </summary>
        protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

        /// <summary>
        /// Modifies or replaces the policy's action for exploration.
        /// </summary>
        /// <param name="state">The current state.</param>
        /// <param name="policyAction">The action suggested by the policy.</param>
        /// <param name="actionSpaceSize">The number of possible actions.</param>
        /// <param name="random">Random number generator for stochastic exploration.</param>
        /// <returns>The action to take after applying exploration.</returns>
        public abstract Vector<T> GetExplorationAction(
            Vector<T> state,
            Vector<T> policyAction,
            int actionSpaceSize,
            Random random);

        /// <summary>
        /// Updates internal parameters (e.g., epsilon decay, noise reduction).
        /// Called after each training step.
        /// </summary>
        public abstract void Update();

        /// <summary>
        /// Resets internal state (e.g., for new episodes or training sessions).
        /// </summary>
        public virtual void Reset()
        {
            // Base implementation - derived classes can override
        }

        /// <inheritdoc/>
        public virtual void StartEpisode()
        {
        }

        /// <inheritdoc/>
        public virtual void ObserveReward(Vector<T> action, T reward)
        {
        }

        /// <inheritdoc/>
        public virtual bool UsesActionValues => false;

        /// <summary>
        /// A copy with the same settings and progress that then changes on its own: exploring with one does not decay the
        /// other's rate, move its noise or add to its counts.
        /// </summary>
        /// <remarks>A strategy that holds a collection or a vector overrides this to copy that too.</remarks>
        public virtual IExplorationStrategy<T> DeepCopy() => (IExplorationStrategy<T>)MemberwiseClone();

        /// <inheritdoc cref="DeepCopy"/>
        public IExplorationStrategy<T> Clone() => DeepCopy();

        /// <summary>
        /// Generates a standard normal random sample using the Box-Muller transform.
        /// </summary>
        /// <param name="random">Random number generator.</param>
        /// <returns>A sample from the standard normal distribution N(0, 1).</returns>
        protected T BoxMullerSample(Random random)
        {
            return NumOps.FromDouble(random.NextGaussian());
        }

        /// <summary>
        /// Clamps all elements of an action vector to a specified range.
        /// Compatible with net462 (does not use Math.Clamp).
        /// </summary>
        /// <param name="action">The action vector to clamp.</param>
        /// <param name="min">The minimum value (default: -1.0).</param>
        /// <param name="max">The maximum value (default: 1.0).</param>
        /// <returns>A new vector with clamped values.</returns>
        protected Vector<T> ClampAction(Vector<T> action, double min = -1.0, double max = 1.0)
        {
            // max(min, min(max, x)) element-wise, into a new vector
            return AiDotNetEngine.Current.Clamp(action, NumOps.FromDouble(min), NumOps.FromDouble(max));
        }

        /// <summary>
        /// Validates that an action vector has the expected size.
        /// </summary>
        /// <param name="expected">The expected action size.</param>
        /// <param name="actual">The actual action size.</param>
        /// <param name="paramName">The parameter name for error reporting.</param>
        /// <exception cref="ArgumentException">Thrown when action size doesn't match expected size.</exception>
        protected void ValidateActionSize(int expected, int actual, string paramName)
        {
            if (actual != expected)
            {
                throw new ArgumentException(
                    string.Format("Action size mismatch. Expected {0}, got {1}.", expected, actual),
                    paramName);
            }
        }
    }
}
