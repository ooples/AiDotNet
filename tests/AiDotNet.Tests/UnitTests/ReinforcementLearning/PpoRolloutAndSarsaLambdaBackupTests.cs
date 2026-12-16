using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;
using AiDotNet.ReinforcementLearning.Agents.PPO;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// Regression tests for issue #2914: PPOAgent ignored StepsPerUpdate (per-step Train() ran one-step updates whose
/// normalized advantage is identically zero), and SARSALambdaAgent credited each reward to the previous pair,
/// never backed up the terminal transition and kept a phantom all-zero state.
/// </summary>
public class PpoRolloutAndSarsaLambdaBackupTests
{
    private static Vector<double> OneHot(int size, int index)
    {
        var v = new Vector<double>(size);
        v[index] = 1.0;
        return v;
    }

    private static int ArgMax(Vector<double> v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++)
        {
            if (v[i] > v[best]) best = i;
        }

        return best;
    }

    [Fact]
    public void PPO_TrainBeforeTheRolloutIsFull_DoesNotUpdate()
    {
        var agent = new PPOAgent<double>(new PPOOptions<double>
        {
            StateSize = 6, ActionSize = 2, StepsPerUpdate = 4, MiniBatchSize = 4, Seed = 7,
        });
        var before = agent.GetParameters().ToArray();
        for (int step = 0; step < 3; step++)
        {
            var s = OneHot(6, step);
            agent.StoreExperience(s, agent.SelectAction(s, true), 0.0, OneHot(6, step + 1), false);
            Assert.Equal(0.0, agent.Train());
        }

        Assert.Equal(before, agent.GetParameters().ToArray());

        var last = OneHot(6, 3);
        agent.StoreExperience(last, agent.SelectAction(last, true), 1.0, OneHot(6, 4), true);
        agent.Train();
        Assert.NotEqual(before, agent.GetParameters().ToArray());
    }

    [Fact]
    public void PPO_CorridorLearnsWithPerStepTrain()
    {
        // The issue's 6-state corridor driven like AiModelBuilder: Train() after every StoreExperience.
        var agent = new PPOAgent<double>(new PPOOptions<double>
        {
            StateSize = 6, ActionSize = 2, DiscountFactor = 0.9, StepsPerUpdate = 64, MiniBatchSize = 16, Seed = 7,
        });

        for (int ep = 0; ep < 400; ep++)
        {
            int s = 0;
            for (int step = 0; step < 40; step++)
            {
                var sv = OneHot(6, s);
                var a = agent.SelectAction(sv, true);
                int s2 = ArgMax(a) == 1 ? s + 1 : Math.Max(0, s - 1);
                bool done = s2 == 5;
                // The 40-step cap is a time limit: mark it truncated, as the AiModelBuilder loop does.
                bool truncated = !done && step == 39;
                agent.StoreExperience(sv, a, done ? 1.0 : 0.0, OneHot(6, s2), terminated: done, truncated: truncated);
                agent.Train();
                s = s2;
                if (done) break;
            }
        }

        for (int s = 0; s < 5; s++)
        {
            Assert.True(ArgMax(agent.SelectAction(OneHot(6, s), false)) == 1, $"Greedy action in state {s} should be 'right'.");
        }
    }

    [Fact]
    public void SarsaLambda_WithLambdaZero_MatchesSarsaOnATwoStepChain()
    {
        var agent = new SARSALambdaAgent<double>(new SARSALambdaOptions<double>
        {
            StateSize = 3, ActionSize = 2, Lambda = 0.0, LearningRate = 0.5, DiscountFactor = 0.9,
            EpsilonStart = 0, EpsilonEnd = 0, Seed = 1,
        });
        var right = OneHot(2, 1);
        for (int ep = 0; ep < 50; ep++)
        {
            agent.StoreExperience(OneHot(3, 0), right, 0.0, OneHot(3, 1), false);
            agent.StoreExperience(OneHot(3, 1), right, 1.0, OneHot(3, 2), true);
        }

        var qTable = (Dictionary<string, Dictionary<int, double>>)(typeof(SARSALambdaAgent<double>)
            .GetField("_qTable", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(agent)
            ?? throw new InvalidOperationException("_qTable not found."));
        var keyOf = typeof(SARSALambdaAgent<double>).GetMethod("GetStateKey", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("GetStateKey not found.");
        string Key(Vector<double> s) => (string)(keyOf.Invoke(agent, new object[] { s }) ?? string.Empty);

        // Sutton & Barto 6.4: Q(s1, right) -> 1, Q(s0, right) -> gamma * 1 = 0.9.
        Assert.Equal(1.0, qTable[Key(OneHot(3, 1))][1], 1e-6);
        Assert.Equal(0.9, qTable[Key(OneHot(3, 0))][1], 1e-6);
        Assert.False(qTable.ContainsKey(Key(new Vector<double>(3))), "The all-zero vector is not a real state.");
    }

    [Fact]
    public void PPO_SupervisedTrain_StillUpdatesImmediately()
    {
        // Train(state, target) is an explicit one-shot update and must not wait for a full rollout.
        var agent = new PPOAgent<double>(new PPOOptions<double> { StateSize = 6, ActionSize = 2, Seed = 7 });
        var before = agent.GetParameters().ToArray();
        agent.Train(OneHot(6, 0), OneHot(2, 1));
        Assert.NotEqual(before, agent.GetParameters().ToArray());
    }
}
