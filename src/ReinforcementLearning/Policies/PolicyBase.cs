using System;
using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.ReinforcementLearning.Policies
{
    /// <summary>
    /// Abstract base class for policy implementations.
    /// Provides common functionality for numeric operations, random number generation, and resource management.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    public abstract partial class PolicyBase<T> : ModelBase<T, Vector<T>, Vector<T>>, IPolicy<T>
    {

        // NumOps inherited from ModelBase

        /// <summary>
        /// Random number generator for stochastic policies.
        /// </summary>
        protected readonly Random _random;

        /// <summary>
        /// The loss <see cref="Train"/> puts on the policy's expected action; null for the distribution's negative
        /// log-likelihood.
        /// </summary>
        private protected readonly ILossFunction<T>? _lossFunction;

        /// <summary>
        /// Tracks whether the object has been disposed.
        /// </summary>
        protected bool _disposed;

        /// <summary>
        /// Initializes a new instance of the PolicyBase class.
        /// </summary>
        /// <param name="random">Optional random number generator. If null, a new instance will be created.</param>
        protected PolicyBase(Random? random = null)
            : this(random, lossFunction: null)
        {
        }

        private protected PolicyBase(Random? random, ILossFunction<T>? lossFunction)
        {
            _random = random ?? RandomHelper.CreateSecureRandom();
            _lossFunction = lossFunction;
            _disposed = false;
        }

        /// <summary>
        /// The random number generator an options-configured policy uses: seeded from
        /// <see cref="AiDotNet.Models.Options.ModelOptions.Seed"/> when it is set, otherwise null so the
        /// base constructor falls back to a secure random source.
        /// </summary>
        /// <param name="seed">The options' seed.</param>
        protected static Random? RandomFromSeed(int? seed) =>
            seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : null;

        /// <summary>
        /// Selects an action given the current state.
        /// </summary>
        /// <param name="state">The current state observation.</param>
        /// <param name="training">Whether the agent is training (enables exploration).</param>
        /// <returns>The selected action vector.</returns>
        public abstract Vector<T> SelectAction(Vector<T> state, bool training = true);

        /// <summary>
        /// Computes the log probability of a given action in a given state.
        /// Used by policy gradient methods (PPO, A2C, etc.).
        /// </summary>
        /// <param name="state">The state observation.</param>
        /// <param name="action">The action taken.</param>
        /// <returns>The log probability of the action.</returns>
        public abstract T ComputeLogProb(Vector<T> state, Vector<T> action);

        /// <summary>
        /// Gets the neural networks used by this policy.
        /// </summary>
        /// <returns>A read-only list of neural networks.</returns>
        public abstract IReadOnlyList<INeuralNetwork<T>> GetNetworks();

        /// <summary>
        /// Resets any internal state (e.g., for recurrent policies, exploration noise).
        /// </summary>
        public virtual void Reset()
        {
            // Base implementation - derived classes can override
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

        /// <summary>
        /// Validates that a state vector is not null and has positive size.
        /// </summary>
        /// <param name="state">The state vector to validate.</param>
        /// <param name="paramName">The parameter name for error reporting.</param>
        /// <exception cref="ArgumentNullException">Thrown when state is null.</exception>
        /// <exception cref="ArgumentException">Thrown when state has invalid size.</exception>
        protected void ValidateState(Vector<T> state, string paramName)
        {
            if (state is null)
            {
                throw new ArgumentNullException(paramName);
            }
            if (state.Length <= 0)
            {
                throw new ArgumentException("State must have positive size.", paramName);
            }
        }

        #region ModelBase Overrides

        /// <summary>
        /// Predicts an action for the given state (inference mode).
        /// </summary>
        public override Vector<T> Predict(Vector<T> input) => SelectAction(input, training: false);

        /// <summary>
        /// Takes one optimizer step that makes <paramref name="expectedOutput"/> a more likely action in the state
        /// <paramref name="input"/> (behaviour cloning). The library's policies minimise the negative log-likelihood of
        /// the action, or the loss function given to the policy.
        /// </summary>
        /// <param name="input">The state.</param>
        /// <param name="expectedOutput">The action to imitate, in the form <see cref="SelectAction"/> returns.</param>
        /// <exception cref="NotSupportedException">The policy defines no training step of its own.</exception>
        public override void Train(Vector<T> input, Vector<T> expectedOutput)
            => throw new NotSupportedException(
                $"{GetType().Name} defines no training step. Override Train, or train its networks with an agent.");

        /// <summary>
        /// One step of <paramref name="network"/>, by its own optimizer, on a loss of its output for one state.
        /// </summary>
        /// <param name="network">The network to train.</param>
        /// <param name="state">The state.</param>
        /// <param name="action">The action the loss compares with.</param>
        /// <param name="loss">The scalar loss from the network's output [1, outputs] and the action [1, size].</param>
        private protected void Fit(
            INeuralNetwork<T> network, Vector<T> state, Vector<T> action, Func<Tensor<T>, Tensor<T>, Tensor<T>> loss)
        {
            if (network is not NeuralNetworkBase<T> trainable)
                throw new NotSupportedException(
                    $"{GetType().Name} trains networks derived from NeuralNetworkBase; {network.GetType().Name} is not one.");

            trainable.TrainCustomTapeStep(Row(state), Row(action), trainable.ForwardForTraining, loss);
        }

        /// <summary>The vector as a batch of one row.</summary>
        private protected static Tensor<T> Row(Vector<T> values)
            => AiDotNetEngine.Current.Reshape(values.AsTensor(), [1, values.Length]);

        /// <summary><paramref name="width"/> columns of a one-row batch, from <paramref name="start"/>.</summary>
        private protected static Tensor<T> Columns(Tensor<T> row, int start, int width)
            => AiDotNetEngine.Current.TensorSlice(row, [0, start], [1, width]);

        /// <summary>Checks the arguments of <see cref="Train"/>.</summary>
        private protected void ValidateExample(Vector<T> state, Vector<T> action, int actionSize)
        {
            ValidateState(state, nameof(state));
            if (action is null) throw new ArgumentNullException(nameof(action));
            ValidateActionSize(actionSize, action.Length, nameof(action));
        }

        /// <inheritdoc />
        public override ILossFunction<T> DefaultLossFunction => _lossFunction ?? new MeanSquaredErrorLoss<T>();

        /// <inheritdoc />
        public override IFullModel<T, Vector<T>, Vector<T>> WithParameters(Vector<T> parameters)
        {
            var copy = DeepCopy();
            ((IParameterizable<T, Vector<T>, Vector<T>>)copy).SetParameters(parameters);
            return copy;
        }

        #endregion

        /// <summary>
        /// Releases the unmanaged resources used by the policy and optionally releases the managed resources.
        /// Override of <see cref="ModelBase{T, TInput, TOutput}.Dispose(bool)"/> — derived policies should
        /// override this and call <c>base.Dispose(disposing)</c> at the end.
        /// </summary>
        /// <param name="disposing">True to release both managed and unmanaged resources; false to release only unmanaged resources.</param>
        protected override void Dispose(bool disposing)
        {
            if (!_disposed)
            {
                if (disposing)
                {
                    // Dispose managed resources
                    // Derived classes can override to dispose their own resources
                }
                _disposed = true;
            }
            base.Dispose(disposing);
        }
    }
}
