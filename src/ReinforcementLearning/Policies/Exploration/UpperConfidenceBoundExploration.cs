using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Policies.Exploration
{
    /// <summary>
    /// Upper Confidence Bound (UCB) exploration for discrete action spaces.
    /// Balances exploration and exploitation using confidence intervals: UCB(a) = Q(a) + c * √(ln(t) / N(a))
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <example>
    /// <code>
    /// var random = new Random(42);
    /// var state = new Vector&lt;double&gt;(new double[] { 0.1, -0.4, 0.7, 0.2 });
    /// // Create UCB exploration that favors under-explored actions
    /// var exploration = new UpperConfidenceBoundExploration&lt;double&gt;(explorationConstant: 2.0);
    ///
    /// // Select action using upper confidence bound: Q(a) + c * sqrt(ln(t) / N(a))
    /// var policyAction = new Vector&lt;double&gt;(new double[] { 1.5, 0.8, 2.3 });
    /// var action = exploration.GetExplorationAction(state, policyAction, actionSpaceSize: 3, random);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.ReinforcementLearningAgent)]
    [ModelTask(ModelTask.Classification)]
    [ModelComplexity(ModelComplexity.Low)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Finite-time Analysis of the Multiarmed Bandit Problem",
        "https://link.springer.com/article/10.1023/A:1013689704352",
        Year = 2002,
        Authors = "Auer, P., Cesa-Bianchi, N., & Fischer, P.")]
    public class UpperConfidenceBoundExploration<T> : ExplorationStrategyBase<T>
    {
        private Dictionary<int, int> _actionCounts;
        private int _totalSteps;
        private readonly double _explorationConstant;

        /// <summary>
        /// Initializes a new instance of the Upper Confidence Bound exploration strategy.
        /// </summary>
        /// <param name="explorationConstant">Exploration constant 'c' that controls exploration level (default: 2.0).</param>
        public UpperConfidenceBoundExploration(double explorationConstant = 2.0)
        {
            _actionCounts = new Dictionary<int, int>();
            _totalSteps = 0;
            _explorationConstant = explorationConstant;
        }

        /// <summary>
        /// Selects action using UCB: action with highest Q(a) + c * √(ln(t) / N(a))
        /// </summary>
        public override Vector<T> GetExplorationAction(
            Vector<T> state,
            Vector<T> policyAction,
            int actionSpaceSize,
            Random random)
        {
            _totalSteps++;

            // Interpret policyAction as Q-values for each action; UCB = Q + c * sqrt(ln(t) / N(a)), and an action
            // never taken gets +infinity (maximum priority). The first strictly greatest value wins, as the scan did
            // from -infinity (so a NaN never wins and an all-NaN row picks action 0).
            var engine = AiDotNetEngine.Current;
            var qValues = RLTensorOps.Head(policyAction, actionSpaceSize);
            var counts = RLTensorOps.CountsAs<T>(new Vector<int>(
                Enumerable.Range(0, actionSpaceSize).Select(a => _actionCounts.TryGetValue(a, out int count) ? count : 0)));
            var countTensor = counts.AsTensor();
            var unvisited = engine.TensorEquals(countTensor, NumOps.Zero);
            var safeCounts = engine.TensorWhere(unvisited, engine.TensorOnesLike(countTensor), countTensor).ToVector();
            var bonus = engine.Multiply(
                engine.Sqrt(engine.Divide(Vector<T>.CreateDefault(actionSpaceSize, NumOps.FromDouble(Math.Log(_totalSteps))), safeCounts)),
                NumOps.FromDouble(_explorationConstant));
            var infinite = engine.TensorFullLike(countTensor, NumOps.FromDouble(double.PositiveInfinity));
            var ucbBonus = engine.TensorWhere(unvisited, infinite, bonus.AsTensor()).ToVector();
            int bestAction = RLTensorOps.ArgMaxAbove(engine.Add(qValues, ucbBonus), NumOps.FromDouble(double.NegativeInfinity), out _);

            // Update action count
            if (_actionCounts.ContainsKey(bestAction))
            {
                _actionCounts[bestAction]++;
            }
            else
            {
                _actionCounts[bestAction] = 1;
            }

            // Return one-hot encoded action
            return RLTensorOps.OneHot<T>(actionSpaceSize, bestAction);
        }

        /// <summary>
        /// Updates internal parameters (UCB is count-based, no explicit decay).
        /// </summary>
        public override void Update()
        {
            // UCB is self-regulating through action counts
        }

        /// <summary>
        /// Resets action counts and total steps.
        /// </summary>
        public override void Reset()
        {
            _actionCounts.Clear();
            _totalSteps = 0;
        }

        /// <inheritdoc/>
        public override IExplorationStrategy<T> DeepCopy()
        {
            var copy = (UpperConfidenceBoundExploration<T>)MemberwiseClone();
            copy._actionCounts = new Dictionary<int, int>(_actionCounts);
            return copy;
        }

        /// <summary>
        /// The bonus is added to the value of every action, so the values are needed.
        /// </summary>
        public override bool UsesActionValues => true;

        /// <summary>The weight of the bonus for rarely taken actions.</summary>
        public double ExplorationConstant => _explorationConstant;

        /// <summary>
        /// Gets the total number of steps taken.
        /// </summary>
        public int TotalSteps => _totalSteps;
    }
}
