using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.DoubleDQN;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// Issue #3072: the DQN family takes one minibatch step per Train() on the loss of Q(s, a) for the action taken
/// (Mnih et al. 2015; van Hasselt et al. 2016; Wang et al. 2016). Reference: torch 2 float64 replicas with the same
/// weights (q w_k = 0.5 sin(0.4 + G k), target 0.5 sin(4.0 + G k)) and the same six transitions,
/// loss = ((Q(s)[a] - y) ** 2).mean() over the batch, one SGD step theta -= lr * grad for the dueling agent.
/// </summary>
public class DqnFamilyMinibatchUpdateTests
{
    private const double G = 0.7548776662466927;
    private const int StateSize = 3, ActionSize = 2, BatchSize = 6;

    private static Vector<double> Weights(int count, double phase) =>
        new(Enumerable.Range(0, count).Select(k => 0.5 * Math.Sin(phase + G * k)).ToArray());

    private static Vector<double> State(double phase, int i) =>
        new(Enumerable.Range(0, StateSize).Select(j => Math.Sin(phase + G * (StateSize * i + j))).ToArray());

    private static void StoreTransitions(Action<Vector<double>, Vector<double>, double, Vector<double>, bool> store)
    {
        for (int i = 0; i < BatchSize; i++)
        {
            var action = new Vector<double>(ActionSize);
            action[i % 2] = 1.0;
            store(State(0.3, i), action, 0.1 * (i - 2), State(1.7, i), i == BatchSize - 1);
        }
    }

    private static object Field(object agent, string name) =>
        typeof(AiDotNet.ReinforcementLearning.Agents.DeepQAgentBase<double>)
            .GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(agent)
        ?? throw new InvalidOperationException($"{agent.GetType().Name} has no field {name}.");

    private static void LoadQNetworks(object agent)
    {
        foreach (var (name, phase) in new[] { ("_onlineNetwork", 0.4), ("_targetNetwork", 4.0) })
        {
            var network = (INeuralNetwork<double>)Field(agent, name);
            network.Predict(new Tensor<double>(new[] { 1, StateSize })); // materialize the lazy layers
            network.SetParameters(Weights(checked((int)network.ParameterCount), phase));
        }
    }

    [Fact]
    public void Dqn_ReportsTheMeanSquaredTdError_NotDividedByActionCount()
    {
        var agent = new DQNAgent<double>(new DQNOptions<double>
        {
            StateSize = StateSize, ActionSize = ActionSize, LearningRate = 0.01, DiscountFactor = 0.9, BatchSize = BatchSize,
            ReplayBufferSize = BatchSize, WarmupSteps = 0, TrainFrequency = 1, SampleWithReplacement = false,
            LossFunction = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>(), SumLossOverBatch = false, TargetUpdateFrequency = 1000, HiddenLayers = new List<int> { 4 },
        });
        LoadQNetworks(agent);
        StoreTransitions(agent.StoreExperience);

        // torch: ((Q(s)[a] - (r + 0.9 max_a' Q_target(s', a'))) ** 2).mean() = 0.06719 (0.03360 before, / ActionSize).
        Assert.Equal(0.06719302069735333, agent.Train(), 10);
    }

    [Fact]
    public void DoubleDqn_ReportsTheMeanSquaredTdError_NotDividedByActionCount()
    {
        var agent = new DoubleDQNAgent<double>(new DoubleDQNOptions<double>
        {
            StateSize = StateSize, ActionSize = ActionSize, LearningRate = 0.01, DiscountFactor = 0.9, BatchSize = BatchSize,
            ReplayBufferSize = BatchSize, WarmupSteps = 0, TrainFrequency = 1, SampleWithReplacement = false,
            LossFunction = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>(), SumLossOverBatch = false, TargetUpdateFrequency = 1000, HiddenLayers = new List<int> { 4 },
        });
        LoadQNetworks(agent);
        StoreTransitions(agent.StoreExperience);

        // torch: the online argmax evaluated by the target network; 0.12140 (0.06070 before).
        Assert.Equal(0.1214031023639383, agent.Train(), 10);
    }

    /// <summary>
    /// The taken-action step keeps the Q-network's gradient clipping (MaxGradNorm 1). Zero weights, zero states and a
    /// terminal reward of 10 give dL/db = -20 on the taken action's bias; one SGD step at 0.01 moves it by 0.01 once
    /// the gradient is clipped to norm 1, not 0.2.
    /// </summary>
    [Fact]
    public void Dqn_TakenActionStep_KeepsTheNetworksGradientClipping()
    {
        var agent = new DQNAgent<double>(new DQNOptions<double>
        {
            StateSize = StateSize, ActionSize = ActionSize, LearningRate = 0.01, DiscountFactor = 0.9, BatchSize = 1,
            ReplayBufferSize = 1, WarmupSteps = 0, TrainFrequency = 1, SampleWithReplacement = false,
            LossFunction = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>(), SumLossOverBatch = false, TargetUpdateFrequency = 1000, HiddenLayers = new List<int>(),
            OptimizerFactory = () => new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 }),
        });
        foreach (var name in new[] { "_onlineNetwork", "_targetNetwork" })
        {
            var network = (INeuralNetwork<double>)Field(agent, name);
            network.Predict(new Tensor<double>(new[] { 1, StateSize }));
            network.SetParameters(new Vector<double>(checked((int)network.ParameterCount)));
        }
        var action = new Vector<double>(ActionSize);
        action[0] = 1.0;
        agent.StoreExperience(new Vector<double>(StateSize), action, 10.0, new Vector<double>(StateSize), true);

        Assert.Equal(100.0, agent.Train(), 10);

        var q = (INeuralNetwork<double>)Field(agent, "_onlineNetwork");
        double bias = q.GetParameters()[StateSize * ActionSize];
        Assert.True(Math.Abs(bias - 0.01) < 1e-6, $"taken-action bias moved to {bias}; the clipped step is 0.01, unclipped 0.2");
    }

    /// <summary>
    /// Every step trains the action THAT step's batch took. A compiled step freezes every tensor its loss reads except
    /// its input and target, and the taken-action mask used to be captured by the loss closure: from the second step on
    /// the network kept regressing the first batch's action, so which action an agent took stopped mattering (its
    /// exploration options changed nothing) and DQN could not learn a two-armed bandit. With zero weights, zero states,
    /// a one-transition buffer and a terminal reward, each step moves only the taken action's output bias.
    /// </summary>
    [Fact]
    public void Dqn_EachStepTrainsTheActionItsOwnBatchTook()
    {
        var agent = new DQNAgent<double>(new DQNOptions<double>
        {
            StateSize = StateSize, ActionSize = ActionSize, LearningRate = 0.01, DiscountFactor = 0.9, BatchSize = 1,
            ReplayBufferSize = 1, WarmupSteps = 0, TrainFrequency = 1, SampleWithReplacement = false,
            LossFunction = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>(), SumLossOverBatch = false, TargetUpdateFrequency = 1000, HiddenLayers = new List<int>(),
            OptimizerFactory = () => new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 }),
        });
        foreach (var name in new[] { "_onlineNetwork", "_targetNetwork" })
        {
            var network = (INeuralNetwork<double>)Field(agent, name);
            network.Predict(new Tensor<double>(new[] { 1, StateSize }));
            network.SetParameters(new Vector<double>(checked((int)network.ParameterCount)));
        }

        var q = (INeuralNetwork<double>)Field(agent, "_onlineNetwork");
        double Bias(int action) => q.GetParameters()[StateSize * ActionSize + action];
        for (int step = 0; step < 4; step++)
        {
            int taken = step % 2;
            var action = new Vector<double>(ActionSize);
            action[taken] = 1.0;
            double[] before = { Bias(0), Bias(1) };
            agent.StoreExperience(new Vector<double>(StateSize), action, 10.0, new Vector<double>(StateSize), true);
            agent.Train();

            Assert.True(Bias(taken) > before[taken] + 1e-9, $"step {step}: the taken action {taken}'s bias did not move");
            Assert.Equal(before[1 - taken], Bias(1 - taken), 12);
        }
    }
}
