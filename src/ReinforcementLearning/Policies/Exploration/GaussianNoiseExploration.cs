using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Policies.Exploration
{
    /// <summary>
    /// Gaussian noise exploration for continuous action spaces.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <example>
    /// <code>
    /// var random = new Random(42);
    /// var state = new Vector&lt;double&gt;(new double[] { 0.1, -0.4, 0.7, 0.2 });
    /// // Create Gaussian noise exploration for continuous action spaces
    /// var exploration = new GaussianNoiseExploration&lt;double&gt;(initialStdDev: 0.1, noiseDecay: 0.995);
    ///
    /// // Add Gaussian noise to the policy action for exploration
    /// var policyAction = new Vector&lt;double&gt;(new double[] { 0.5, -0.3 });
    /// var noisyAction = exploration.GetExplorationAction(state, policyAction, actionSpaceSize: 2, random);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.ReinforcementLearningAgent)]
    [ModelTask(ModelTask.Regression)]
    [ModelComplexity(ModelComplexity.Low)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Reinforcement Learning: An Introduction",
        "https://incompleteideas.net/book/the-book-2nd.html",
        Year = 2018,
        Authors = "Sutton, R. S. & Barto, A. G.")]
    public class GaussianNoiseExploration<T> : ExplorationStrategyBase<T>
    {
        private double _noiseStdDev;
        private readonly double _initialStdDev;
        private readonly double _noiseDecay;
        private readonly double _minNoise;

        public GaussianNoiseExploration(double initialStdDev = 0.1, double noiseDecay = 0.995, double minNoise = 0.01)
        {
            _noiseStdDev = initialStdDev;
            _initialStdDev = initialStdDev;
            _noiseDecay = noiseDecay;
            _minNoise = minNoise;
        }

        /// <inheritdoc />
        public override Vector<T> GetExplorationAction(Vector<T> state, Vector<T> policyAction, int actionSpaceSize, Random random)
        {
            // a + sigma * N(0, 1), one standard-normal draw per dimension in index order
            var engine = AiDotNetEngine.Current;
            var noise = engine.Multiply(RLTensorOps.StandardNormal<T>(random, actionSpaceSize), NumOps.FromDouble(_noiseStdDev));
            var noisyAction = engine.Add(RLTensorOps.Head(policyAction, actionSpaceSize), noise);

            // Use ClampAction from base class (net462-compatible)
            return ClampAction(noisyAction);
        }

        /// <inheritdoc />
        public override void Update()
        {
            _noiseStdDev = Math.Max(_minNoise, _noiseStdDev * _noiseDecay);
        }

        /// <inheritdoc />
        public override void Reset()
        {
            _noiseStdDev = _initialStdDev;
        }

        public double CurrentNoiseStdDev => _noiseStdDev;
    }
}
