using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.CQL;
using AiDotNet.ReinforcementLearning.Agents.IQL;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// A configured seed must fix everything an offline agent draws: network initialization, replay sampling and any
/// training noise. Two agents built and trained with the same seed and the same data must therefore hold identical
/// parameters and choose identical actions. Before the fix, some layer initialization fell back to the
/// process-shared <c>RandomHelper.ThreadSafeRandom</c>, so same-seed agents diverged from construction on.
/// </summary>
public class OfflineAgentSeedDeterminismTests
{
    private const int StateDim = 4;
    private const int ActionDim = 3;
    private const int Seed = 17;

    public static TheoryData<string> OfflineAgents => new() { "CQL", "IQL" };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(OfflineAgents))]
    public async Task Same_seed_agents_start_identical(string agentName)
    {
        await Task.Yield();
        var first = Create(agentName);
        var second = Create(agentName);

        AssertIdentical(first.GetParameters(), second.GetParameters(), "after construction");
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(OfflineAgents))]
    public async Task Same_seed_agents_train_to_the_identical_policy(string agentName)
    {
        await Task.Yield();
        var first = TrainedAgent(agentName);
        var second = TrainedAgent(agentName);

        AssertIdentical(first.GetParameters(), second.GetParameters(), "after training");
        foreach (var state in ProbeStates())
        {
            AssertIdentical(first.SelectAction(state, training: false), second.SelectAction(state, training: false), "greedy action");
        }
    }

    private static ReinforcementLearningAgentBase<double> TrainedAgent(string agentName)
    {
        var agent = Create(agentName);
        switch (agent)
        {
            case CQLAgent<double> cql:
                cql.LoadOfflineData(BuildDataset(256));
                break;
            case IQLAgent<double> iql:
                iql.LoadOfflineData(BuildDataset(256));
                break;
        }

        for (int step = 0; step < 25; step++)
        {
            agent.Train();
        }

        return agent;
    }

    private static ReinforcementLearningAgentBase<double> Create(string agentName) => agentName switch
    {
        "CQL" => new CQLAgent<double>(new CQLOptions<double>
        {
            StateSize = StateDim,
            ActionSize = ActionDim,
            BatchSize = 16,
            ReplayBufferSize = 5_000,
            PolicyHiddenLayers = [64, 64],
            QHiddenLayers = [64, 64],
            Seed = Seed,
        }),
        "IQL" => new IQLAgent<double>(new IQLOptions<double>
        {
            StateSize = StateDim,
            ActionSize = ActionDim,
            BatchSize = 16,
            ReplayBufferSize = 5_000,
            PolicyHiddenLayers = [64, 64],
            QHiddenLayers = [64, 64],
            ValueHiddenLayers = [64, 64],
            Seed = Seed,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(agentName), agentName, "Not an offline agent."),
    };

    private static List<(Vector<double> state, Vector<double> action, double reward, Vector<double> nextState, bool done)>
        BuildDataset(int count)
    {
        var rng = RandomHelper.CreateSeededRandom(7);
        var data = new List<(Vector<double>, Vector<double>, double, Vector<double>, bool)>(count);
        for (int i = 0; i < count; i++)
        {
            var s = new Vector<double>(StateDim);
            var ns = new Vector<double>(StateDim);
            for (int j = 0; j < StateDim; j++)
            {
                s[j] = rng.NextDouble() * 2.0 - 1.0;
                ns[j] = rng.NextDouble() * 2.0 - 1.0;
            }

            var a = new Vector<double>(ActionDim);
            for (int k = 0; k < ActionDim; k++) a[k] = rng.NextDouble() * 2.0 - 1.0;
            data.Add((s, a, a[0] > 0.0 ? 1.0 : -1.0, ns, i % 50 == 49));
        }

        return data;
    }

    private static IEnumerable<Vector<double>> ProbeStates()
    {
        var rng = RandomHelper.CreateSeededRandom(99);
        for (int i = 0; i < 8; i++)
        {
            var s = new Vector<double>(StateDim);
            for (int j = 0; j < StateDim; j++) s[j] = rng.NextDouble() * 2.0 - 1.0;
            yield return s;
        }
    }

    private static void AssertIdentical(Vector<double> expected, Vector<double> actual, string stage)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(expected[i].Equals(actual[i]), $"{stage}: element {i} differs ({expected[i]:R} vs {actual[i]:R}).");
        }
    }
}
