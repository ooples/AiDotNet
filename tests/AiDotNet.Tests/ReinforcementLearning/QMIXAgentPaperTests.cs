using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.QMIX;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// What QMIX promises besides its update, which <see cref="QmixReferenceTests"/> compares with pymarl: missing actions,
/// joint observations, the ε schedule, monotonic mixing, saving in the middle of an episode, and training by the builder.
/// </summary>
public class QMIXAgentPaperTests
{
    private const int Observation = 3, Actions = 4;

    private static QMIXOptions<double> Options(int agents = 2) => new()
    {
        NumAgents = agents, StateSize = Observation, ActionSize = Actions, RnnHiddenDim = 6, MixingEmbedDim = 4,
        BatchSize = 2, ReplayBufferSize = 4, EpsilonStart = 0.5, EpsilonEnd = 0.5, LearningRate = 0.01, Seed = 11,
    };

    private static Vector<double> Values(int count, double phase) => new(Enumerable.Range(0, count).Select(i => Math.Sin(i + phase)).ToArray());

    private static void Step(QMIXAgent<double> agent, double phase, bool done)
    {
        var state = Values(2 * Observation, phase);
        agent.StoreExperience(state, agent.SelectAction(state), Math.Cos(phase), Values(2 * Observation, phase + 1), done);
    }

    [Fact]
    public void GlobalState_IsTheJointObservation_UnlessItIsSet()
    {
        Assert.Equal(6, Options().GlobalStateSize);
        Assert.Equal(5, new QMIXOptions<double> { NumAgents = 2, StateSize = 3, GlobalStateSize = 5 }.GlobalStateSize);
    }

    /// <summary>Neither the best nor a random action is one that the agent does not have.</summary>
    [Fact]
    public void MissingActions_AreNeverTaken()
    {
        using var agent = new QMIXAgent<double>(Options());
        for (int i = 0; i < 60; i++)
        {
            var available = Enumerable.Range(0, Actions).Select(a => a == i % Actions || a == (i / 4) % Actions).ToArray();
            var action = agent.SelectActionForAgent(i % 2, Values(Observation, i), training: i % 3 != 0, available).ToArray();
            Assert.True(available[Array.IndexOf(action, 1.0)], $"draw {i}");
        }

        Assert.Throws<ArgumentException>(() => agent.SelectActionForAgent(0, Values(Observation, 0), true, new bool[Actions]));
        var states = new List<Vector<double>> { Values(Observation, 0), Values(Observation, 1) };
        var taken = new List<Vector<double>> { new([1.0, 0, 0, 0]), new([0, 1.0, 0, 0]) };
        bool[] all = [true, true, true, true], notFirst = [false, true, true, true];
        Assert.Throws<ArgumentException>(() => agent.StoreMultiAgentExperience(
            states, taken, 1.0, states, Values(6, 0), Values(6, 1), true, availableActions: [notFirst, all]));
    }

    /// <summary>Section 5: ε falls evenly over the given steps and changes between episodes only.</summary>
    [Fact]
    public void Epsilon_FallsEvenly_AndIsFixedWithinAnEpisode()
    {
        var options = new QMIXOptions<double>
        {
            NumAgents = 2, StateSize = Observation, ActionSize = Actions, BatchSize = 2, ReplayBufferSize = 4,
            EpsilonStart = 1.0, EpsilonEnd = 0.2, EpsilonAnnealSteps = 8,
        };
        using var agent = new QMIXAgent<double>(options);
        Step(agent, 0, done: false);
        Assert.Equal(1.0, agent.Epsilon);
        Step(agent, 1, done: true);
        Assert.Equal(0.8, agent.Epsilon, 12);
        for (int i = 0; i < 10; i++) Step(agent, i, done: i == 9);
        Assert.Equal(0.2, agent.Epsilon, 12);
    }

    /// <summary>Equation 5: the team's value never falls when an agent's value rises.</summary>
    [Fact]
    public void TheMix_RisesWithEveryAgentsValue()
    {
        using var agent = new QMIXAgent<double>(Options());
        var mixer = agent.GetNetworks()[2];
        for (int i = 0; i < 20; i++)
        {
            var input = Values(2 + 6, 3 * i).ToArray();
            double Mix(double first, double second)
                => mixer.Predict(new Tensor<double>([1, 8], new Vector<double>([first, second, .. input.Skip(2)]))).ToVector()[0];
            Assert.True(Mix(input[0] + 1, input[1]) >= Mix(input[0], input[1]));
            Assert.True(Mix(input[0], input[1] + 1) >= Mix(input[0], input[1]));
        }
    }

    /// <summary>
    /// A copy made in the middle of an episode has the recurrent states, last actions, masks and episodes: it acts and learns
    /// exactly like the original.
    /// </summary>
    [Fact]
    public void CloneAndLoad_InTheMiddleOfAnEpisode_ContinueLikeTheOriginal()
    {
        using var agent = new QMIXAgent<double>(Options());
        for (int i = 0; i < 9; i++)
        {
            Step(agent, i, done: i % 3 == 2);
            agent.Train();
        }

        var states = new List<Vector<double>> { Values(Observation, 5), Values(Observation, 6) };
        bool[] some = [true, false, true, true], other = [false, true, true, false];
        agent.StoreMultiAgentExperience(
            states, [new([1.0, 0, 0, 0]), new([0, 0, 1.0, 0])], 0.3, states, Values(6, 1), Values(6, 2), done: false, availableActions: [some, other]);
        Step(agent, 20, done: false);

        var clone = Assert.IsType<QMIXAgent<double>>(agent.Clone());
        var loaded = new QMIXAgent<double>(Options());
        loaded.Deserialize(agent.Serialize());
        for (int i = 0; i < 6; i++)
        {
            var state = Values(2 * Observation, 0.3 * i);
            var action = agent.SelectAction(state).ToArray();
            agent.StoreExperience(state, new Vector<double>(action), Math.Cos(i), Values(6, i), done: i % 2 == 1);
            double loss = agent.Train();
            foreach (var copy in new[] { clone, loaded })
            {
                Assert.Equal(action, copy.SelectAction(state).ToArray());
                copy.StoreExperience(state, new Vector<double>(action), Math.Cos(i), Values(6, i), done: i % 2 == 1);
                Assert.Equal(loss, copy.Train(), 12);
            }
        }

        foreach (var copy in new[] { clone, loaded })
        {
            var (expectedAgent, expectedMixer) = agent.LiveNetworkParameters();
            var (actualAgent, actualMixer) = copy.LiveNetworkParameters();
            for (int i = 0; i < expectedAgent.Length; i++) Assert.Equal(expectedAgent[i], actualAgent[i], 12);
            for (int i = 0; i < expectedMixer.Length; i++) Assert.Equal(expectedMixer[i], actualMixer[i], 12);
        }
    }

    /// <summary>
    /// The paper's two-step game (section 6.1): the first agent's first action picks the matrix game of the second step.
    /// Playing safe pays 7, and the best plan pays 8 but needs both agents to agree. QMIX finds 8; adding the agents' values
    /// up, as VDN does, finds 7.
    /// </summary>
    [Fact]
    public async Task Builder_SolvesThePapersTwoStepGame()
    {
        var agent = new QMIXAgent<double>(new QMIXOptions<double>
        {
            NumAgents = 2, StateSize = 3, ActionSize = 2, RnnHiddenDim = 32, MixingEmbedDim = 8, EpsilonStart = 1.0, EpsilonEnd = 1.0,
            BatchSize = 32, ReplayBufferSize = 500, TargetUpdateFrequency = 50, LearningRate = 2e-3, MeanLoss = true, Seed = 1,
        });
        await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = new TwoStepGame(), Episodes = 3000, MaxStepsPerEpisode = 2, LogFrequency = 0,
            })
            .ConfigureModel(agent)
            .BuildAsync();

        var game = new TwoStepGame();
        var state = game.Reset();
        agent.ResetEpisode();
        double total = 0.0;
        for (bool done = false; !done;)
        {
            (state, double reward, done, _) = game.Step(agent.SelectAction(state, training: false));
            total += reward;
        }

        Assert.Equal(8.0, total);
    }

    /// <summary>Both agents see which of the three states the game is in, one-hot.</summary>
    private sealed class TwoStepGame : IEnvironment<double>
    {
        private int _state;

        public int ObservationSpaceDimension => 6;

        public int ActionSpaceSize => 4;

        public bool IsContinuousActionSpace => false;

        private Vector<double> Observe() => new(Enumerable.Range(0, 6).Select(i => i % 3 == _state ? 1.0 : 0.0).ToArray());

        public Vector<double> Reset()
        {
            _state = 0;
            return Observe();
        }

        public (Vector<double> NextState, double Reward, bool Done, Dictionary<string, object> Info) Step(Vector<double> action)
        {
            int first = action[1] > 0.5 ? 1 : 0, second = action[3] > 0.5 ? 1 : 0;
            if (_state == 0)
            {
                _state = 1 + first;
                return (Observe(), 0.0, false, new Dictionary<string, object>());
            }

            double reward = _state == 1 ? 7.0 : first + second == 0 ? 0.0 : first + second == 1 ? 1.0 : 8.0;
            return (Observe(), reward, true, new Dictionary<string, object>());
        }

        public void Seed(int seed)
        {
        }

        public void Close()
        {
        }
    }
}
