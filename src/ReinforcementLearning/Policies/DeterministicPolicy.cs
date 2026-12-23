using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.ReinforcementLearning.Policies
{
    /// <summary>
    /// Deterministic policy for continuous action spaces.
    /// Directly outputs actions without sampling from a distribution.
    /// Commonly used in DDPG, TD3, and other deterministic policy gradient methods.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <example>
    /// <code>
    /// // Create a deterministic policy for DDPG/TD3 continuous control
    /// var network = new NeuralNetwork&lt;double&gt;();
    /// var policy = new DeterministicPolicy&lt;double&gt;(network, actionSize: 2, new GaussianNoiseExploration&lt;double&gt;());
    ///
    /// // Get a deterministic action with exploration noise
    /// var state = new Vector&lt;double&gt;(new double[] { 0.5, -0.3, 1.0, 0.2 });
    /// var action = policy.SelectAction(state, training: true);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.ReinforcementLearningAgent)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelTask(ModelTask.Regression)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Deterministic Policy Gradient Algorithms",
        "https://proceedings.mlr.press/v32/silver14.pdf",
        Year = 2014,
        Authors = "Silver, D., Lever, G., Heess, N., Degris, T., Wierstra, D., & Riedmiller, M.")]
    public partial class DeterministicPolicy<T> : PolicyBase<T>
    {
        private readonly INeuralNetwork<T> _policyNetwork;
        private readonly IExplorationStrategy<T> _explorationStrategy;
        private readonly int _actionSize;
        private readonly bool _useTanhSquashing;

        /// <summary>
        /// Initializes a new instance for 4 state values and 2 actions, with the defaults of its options.
        /// </summary>
        public DeterministicPolicy()
            : this(new DeterministicPolicyOptions<T> { StateSize = 4, ActionSize = 2 })
        {
        }

        /// <summary>
        /// Builds the policy from <paramref name="options"/>: a dense ReLU network of the options' hidden widths from
        /// StateSize inputs to ActionSize outputs, explored with the options' strategy or, when it is null,
        /// Ornstein-Uhlenbeck noise (θ = 0.15, σ = 0.2) sized to ActionSize.
        /// </summary>
        /// <param name="options">The policy's configuration.</param>
        public DeterministicPolicy(DeterministicPolicyOptions<T> options)
            : this(
                PolicyNetworks.Build((options ?? throw new ArgumentNullException(nameof(options))).StateSize,
                    options.HiddenLayers, options.ActionSize, options.LossFunction, nameof(DeterministicPolicyOptions<T>), options.Seed),
                options.ActionSize,
                options.ExplorationStrategy ?? new OrnsteinUhlenbeckNoise<T>(Math.Max(1, options.ActionSize)),
                options.UseTanhSquashing,
                PolicyNetworks.RandomFor(options.Seed), options.LossFunction)
        {
        }

        /// <summary>
        /// Initializes a new instance of the DeterministicPolicy class.
        /// </summary>
        /// <param name="policyNetwork">The neural network that outputs actions.</param>
        /// <param name="actionSize">The size of the action space.</param>
        /// <param name="explorationStrategy">The exploration strategy for training.</param>
        /// <param name="useTanhSquashing">Whether to apply tanh squashing to bound actions to [-1, 1].</param>
        /// <param name="random">Optional random number generator.</param>
        /// <param name="lossFunction">The loss <see cref="Train"/> puts between the policy's action and the one to
        /// imitate; mean squared error when null.</param>
        public DeterministicPolicy(
            INeuralNetwork<T> policyNetwork,
            int actionSize,
            IExplorationStrategy<T> explorationStrategy,
            bool useTanhSquashing = true,
            Random? random = null,
            ILossFunction<T>? lossFunction = null)
            : base(random, lossFunction)
        {
            Guard.NotNull(policyNetwork);
            _policyNetwork = policyNetwork;
            Guard.NotNull(explorationStrategy);
            _explorationStrategy = explorationStrategy;
            _actionSize = actionSize;
            _useTanhSquashing = useTanhSquashing;
        }

        /// <summary>
        /// Initializes a new instance of the DeterministicPolicy class from its options: action size, exploration
        /// strategy, tanh squashing and <see cref="AiDotNet.Models.Options.ModelOptions.Seed"/>.
        /// </summary>
        /// <param name="policyNetwork">Network mapping a state to its action.</param>
        /// <param name="options">The policy options.</param>
        public DeterministicPolicy(INeuralNetwork<T> policyNetwork, DeterministicPolicyOptions<T> options)
            : this(
                policyNetwork,
                (options ?? throw new ArgumentNullException(nameof(options))).ActionSize,
                options.ExplorationStrategy ?? new OrnsteinUhlenbeckNoise<T>(Math.Max(1, options.ActionSize)),
                options.UseTanhSquashing,
                RandomFromSeed(options.Seed),
                options.LossFunction)
        {
        }

        /// <summary>
        /// Selects a deterministic action from the policy network.
        /// </summary>
        public override Vector<T> SelectAction(Vector<T> state, bool training = true)
        {
            ValidateState(state, nameof(state));

            // Get deterministic action from network
            var stateTensor = Tensor<T>.FromVector(state);
            var actionTensor = _policyNetwork.Predict(stateTensor);
            var action = actionTensor.ToVector();

            ValidateActionSize(_actionSize, action.Length, nameof(action));

            // Apply tanh squashing if enabled
            if (_useTanhSquashing)
            {
                action = AiDotNetEngine.Current.Tanh(action);
            }

            if (training)
            {
                // Apply exploration noise during training
                return _explorationStrategy.GetExplorationAction(state, action, _actionSize, _random);
            }

            return action;
        }

        /// <summary>
        /// Not available: a deterministic policy puts all probability on one action, so an action has no density.
        /// </summary>
        /// <exception cref="NotSupportedException">Always.</exception>
        public override T ComputeLogProb(Vector<T> state, Vector<T> action)
            => throw new NotSupportedException(
                "A deterministic policy has no log-probability: all probability is on one action. " +
                "Use ContinuousPolicy, BetaPolicy or MultiModalPolicy for algorithms that need one.");

        /// <summary>
        /// One step on the loss (mean squared error unless another was given) between the policy's action and
        /// <paramref name="expectedOutput"/>.
        /// </summary>
        /// <param name="input">The state.</param>
        /// <param name="expectedOutput">The action to imitate.</param>
        public override void Train(Vector<T> input, Vector<T> expectedOutput)
        {
            ValidateExample(input, expectedOutput, _actionSize);
            var loss = DefaultLossFunction;
            Fit(_policyNetwork, input, expectedOutput, (output, action) =>
                loss.ComputeTapeLoss(_useTanhSquashing ? AiDotNetEngine.Current.TensorTanh(output) : output, action));
        }

        /// <summary>
        /// Gets the neural networks used by this policy.
        /// </summary>
        public override IReadOnlyList<INeuralNetwork<T>> GetNetworks()
        {
            return new List<INeuralNetwork<T>> { _policyNetwork };
        }

        /// <summary>
        /// Resets the exploration strategy.
        /// </summary>
        public override void Reset()
        {
            _explorationStrategy.Reset();
        }
    }
}
