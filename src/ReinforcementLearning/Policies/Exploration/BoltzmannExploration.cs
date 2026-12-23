using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Policies.Exploration
{
    /// <summary>
    /// Boltzmann (softmax) exploration with temperature-based action selection.
    /// Uses temperature parameter to control exploration: higher temperature = more random.
    /// Action probability: P(a) = exp(Q(a)/τ) / Σ exp(Q(a')/τ)
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <example>
    /// <code>
    /// var random = new Random(42);
    /// var state = new Vector&lt;double&gt;(new double[] { 0.1, -0.4, 0.7, 0.2 });
    /// // Create Boltzmann exploration with temperature decay
    /// var exploration = new BoltzmannExploration&lt;double&gt;(temperatureStart: 1.0, temperatureEnd: 0.01, temperatureDecay: 0.995);
    ///
    /// // Get an exploration action weighted by Q-value estimates
    /// var policyAction = new Vector&lt;double&gt;(new double[] { 1.5, 0.8, 2.3 });
    /// var action = exploration.GetExplorationAction(state, policyAction, actionSpaceSize: 3, random);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.ReinforcementLearningAgent)]
    [ModelTask(ModelTask.Classification)]
    [ModelComplexity(ModelComplexity.Low)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Reinforcement Learning: An Introduction",
        "https://incompleteideas.net/book/the-book-2nd.html",
        Year = 2018,
        Authors = "Sutton, R. S. & Barto, A. G.")]
    public class BoltzmannExploration<T> : ExplorationStrategyBase<T>
    {
        private double _temperature;
        private readonly bool _continuousActions;
        private readonly double _temperatureStart;
        private readonly double _temperatureEnd;
        private readonly double _temperatureDecay;

        /// <summary>
        /// Initializes a new instance of the Boltzmann exploration strategy.
        /// </summary>
        /// <param name="temperatureStart">Initial temperature (default: 1.0).</param>
        /// <param name="temperatureEnd">Minimum temperature (default: 0.01).</param>
        /// <param name="temperatureDecay">Temperature decay rate per update (default: 0.995).</param>
        /// <param name="continuousActions">
        /// False, the default, draws a discrete action from the softmax of the action values; true adds Gaussian noise of
        /// the temperature's size to a continuous action.
        /// </param>
        public BoltzmannExploration(
            double temperatureStart = 1.0,
            double temperatureEnd = 0.01,
            double temperatureDecay = 0.995,
            bool continuousActions = false)
        {
            _continuousActions = continuousActions;
            _temperatureStart = temperatureStart;
            _temperatureEnd = temperatureEnd;
            _temperatureDecay = temperatureDecay;
            _temperature = temperatureStart;
        }

        /// <summary>
        /// Applies Boltzmann (softmax) exploration to select an action.
        /// </summary>
        public override Vector<T> GetExplorationAction(
            Vector<T> state,
            Vector<T> policyAction,
            int actionSpaceSize,
            Random random)
        {
            // Discrete: softmax over the action values. Continuous: the action is a mean that gets temperature-scaled noise.
            if (!_continuousActions)
            {
                // Apply softmax with temperature
                var probabilities = SoftmaxWithTemperature(policyAction);
                return SampleCategorical(probabilities, random);
            }
            else
            {
                // For continuous: add temperature-scaled Gaussian noise
                var engine = AiDotNetEngine.Current;
                var noise = engine.Multiply(RLTensorOps.StandardNormal<T>(random, actionSpaceSize), NumOps.FromDouble(_temperature));
                var noisyAction = engine.Add(RLTensorOps.Head(policyAction, actionSpaceSize), noise);
                return ClampAction(noisyAction);
            }
        }

        /// <summary>
        /// Updates the temperature using exponential decay.
        /// </summary>
        public override void Update()
        {
            _temperature = Math.Max(_temperatureEnd, _temperature * _temperatureDecay);
        }

        /// <summary>
        /// Resets the temperature to its initial value.
        /// </summary>
        public override void Reset()
        {
            _temperature = _temperatureStart;
        }

        /// <summary>
        /// Whether the strategy ranks actions by their values: always for discrete actions.
        /// </summary>
        public override bool UsesActionValues => !_continuousActions;

        /// <summary>The current temperature.</summary>
        public double CurrentTemperature => _temperature;

        // Helper methods

        private Vector<T> SoftmaxWithTemperature(Vector<T> logits)
        {
            // Find max for numerical stability
            T maxLogit = RLTensorOps.Max(logits);

            // exp((logit - max) / temperature), normalized
            var engine = AiDotNetEngine.Current;
            var expValues = engine.TensorExp(engine.TensorDivideScalar(
                engine.TensorSubtractScalar(logits.AsTensor(), maxLogit), NumOps.FromDouble(_temperature)));
            return engine.TensorDivideScalar(expValues, engine.TensorSum(expValues)).ToVector();
        }

        private Vector<T> SampleCategorical(Vector<T> probabilities, Random random)
        {
            // First index whose running probability reaches the draw; the last action when rounding falls short.
            double randomValue = random.NextDouble();
            int index = RLTensorOps.SampleFromCdf(probabilities, randomValue, probabilities.Length - 1);
            return RLTensorOps.OneHot<T>(probabilities.Length, index);
        }
    }
}
