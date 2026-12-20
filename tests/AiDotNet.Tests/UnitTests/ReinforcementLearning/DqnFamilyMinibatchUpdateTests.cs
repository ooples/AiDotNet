using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.DoubleDQN;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Agents.DuelingDQN;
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

    // The dueling Q-network's weights after one minibatch SGD step (shared, value, advantage layers; each [W in x out, b]).
    private static readonly double[] DuelingAfterOneStep =
    {
        0.19460858962933217, 0.4573727698569625, 0.47155065640558547, 0.2295401373561242,
        -0.13720226922204035, -0.42936745230343343, -0.48828710831701905, -0.2819256242143623,
        0.07766689958879203, 0.3949707811001281, 0.4977551574300142, 0.3301145042789992,
        -0.01707693420822761, -0.3546947682518132, -0.49981386700162517, -0.37338946147768787,
        -0.04393101575849165, 0.30913894276408826, 0.4944325920892422, 0.41110632598770064,
        0.10443040963036938, -0.25898142634817695, -0.48169143571620104, -0.44270366303248165,
        -0.16319974633734763, 0.2049688392331839, 0.461780056497403, 0.46771113012481746,
        0.22744843806429466, -0.14790518634295294, -0.43499484547403977, -0.48931489433674846,
        -0.272611835190378, 0.08863988927247073, 0.3854533797377121, 0.49657109350479833,
        0.32162593255678207, -0.028055142213923297, -0.3624941596256192, -0.4999939945092156,
        -0.3658524637793585, -0.03294721995406476, 0.3178578945092232, 0.4959742297397625,
        0.40463309437041045, 0.09345914593884203, -0.2684901524183064, -0.4845716354464681,
        -0.43739055485238515, -0.1525798848406251, 0.2151257973880985, 0.4659559450645589,
        0.46363723370865223, 0.20942939428934768, -0.15855918507704037, -0.44040426264564925,
        -0.483519024158935, -0.26262485189527907,
    };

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
        agent.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(agent)
        ?? throw new InvalidOperationException($"{agent.GetType().Name} has no field {name}.");

    private static void LoadQNetworks(object agent)
    {
        foreach (var (name, phase) in new[] { ("_qNetwork", 0.4), ("_targetNetwork", 4.0) })
        {
            var network = (INeuralNetwork<double>)Field(agent, name);
            network.Predict(new Tensor<double>(new[] { 1, StateSize })); // materialize the lazy layers
            network.SetParameters(Weights(checked((int)network.ParameterCount), phase));
        }
    }

    [Fact]
    public void DuelingDqn_TakesOneMinibatchStep_OnTheTakenActionLoss()
    {
        var agent = new DuelingDQNAgent<double>(new DuelingDQNOptions<double>
        {
            StateSize = StateSize, ActionSize = ActionSize, LearningRate = 0.01, DiscountFactor = 0.9,
            BatchSize = BatchSize, ReplayBufferSize = BatchSize, WarmupSteps = 0, TargetUpdateFrequency = 1000,
            SharedLayers = new List<int> { 4 }, ValueStreamLayers = new List<int> { 3 }, AdvantageStreamLayers = new List<int> { 3 },
        });
        var q = (DuelingNetwork<double>)Field(agent, "_qNetwork");
        var target = (DuelingNetwork<double>)Field(agent, "_targetNetwork");
        q.EnsureInitialized();
        target.EnsureInitialized();
        q.SetParameters(Weights(checked((int)q.ParameterCount), 0.4));
        target.SetParameters(Weights(checked((int)target.ParameterCount), 4.0));
        StoreTransitions(agent.StoreExperience);

        double loss = agent.Train();

        // torch: mean squared TD error over the batch, not divided by ActionSize.
        Assert.Equal(0.7895496363241202, loss, 10);
        var after = q.GetParameters();
        Assert.Equal(DuelingAfterOneStep.Length, after.Length);
        for (int k = 0; k < after.Length; k++)
            Assert.True(Math.Abs(after[k] - DuelingAfterOneStep[k]) < 1e-12, $"weight {k}: {after[k]} vs torch {DuelingAfterOneStep[k]}");
    }

    [Fact]
    public void Dqn_ReportsTheMeanSquaredTdError_NotDividedByActionCount()
    {
        var agent = new DQNAgent<double>(new DQNOptions<double>
        {
            StateSize = StateSize, ActionSize = ActionSize, LearningRate = 0.01, DiscountFactor = 0.9, BatchSize = BatchSize,
            ReplayBufferSize = BatchSize, WarmupSteps = 0, TargetUpdateFrequency = 1000, HiddenLayers = new List<int> { 4 },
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
            ReplayBufferSize = BatchSize, WarmupSteps = 0, TargetUpdateFrequency = 1000, HiddenLayers = new List<int> { 4 },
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
            ReplayBufferSize = 1, WarmupSteps = 0, TargetUpdateFrequency = 1000, HiddenLayers = new List<int>(),
            OptimizerFactory = () => new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 }),
        });
        foreach (var name in new[] { "_qNetwork", "_targetNetwork" })
        {
            var network = (INeuralNetwork<double>)Field(agent, name);
            network.Predict(new Tensor<double>(new[] { 1, StateSize }));
            network.SetParameters(new Vector<double>(checked((int)network.ParameterCount)));
        }
        var action = new Vector<double>(ActionSize);
        action[0] = 1.0;
        agent.StoreExperience(new Vector<double>(StateSize), action, 10.0, new Vector<double>(StateSize), true);

        Assert.Equal(100.0, agent.Train(), 10);

        var q = (INeuralNetwork<double>)Field(agent, "_qNetwork");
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
            ReplayBufferSize = 1, WarmupSteps = 0, TargetUpdateFrequency = 1000, HiddenLayers = new List<int>(),
            OptimizerFactory = () => new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 }),
        });
        foreach (var name in new[] { "_qNetwork", "_targetNetwork" })
        {
            var network = (INeuralNetwork<double>)Field(agent, name);
            network.Predict(new Tensor<double>(new[] { 1, StateSize }));
            network.SetParameters(new Vector<double>(checked((int)network.ParameterCount)));
        }

        var q = (INeuralNetwork<double>)Field(agent, "_qNetwork");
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
