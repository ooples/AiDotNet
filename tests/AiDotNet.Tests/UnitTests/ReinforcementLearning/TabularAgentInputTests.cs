using System;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.AdvancedRL;
using AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;
using AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;
using AiDotNet.ReinforcementLearning.Agents.NStepSARSA;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// Input handling of the agents that defer or keep experience: an invalid action is rejected before it is kept,
/// deferred updates use the features as they were passed, and LSTD solves a large sparse action space.
/// </summary>
public class TabularAgentInputTests
{
    private static Vector<double> V(params double[] values) => new(values);

    [Fact]
    [Trait("category", "unit")]
    public void LinearSARSA_deferred_update_uses_the_features_passed_in()
    {
        var agent = new LinearSARSAAgent<double>(new LinearSARSAOptions<double>
        {
            FeatureSize = 2, ActionSize = 1, LearningRate = 1.0, DiscountFactor = 0.9
        });
        var state = V(1, 0);
        agent.StoreExperience(state, V(1), 1.0, V(0, 1), false);
        state[0] = 0; // the caller reuses its buffer before the deferred update runs
        agent.StoreExperience(V(0, 1), V(1), 0.0, V(0, 0), true);

        // Pending (s=[1,0], r=1, Q(s')=0) gives w=[1,0]; the terminal (s=[0,1], r=0) leaves w[1] at 0.
        Assert.Equal(1.0, agent.Weights[0, 0], 12);
        Assert.Equal(0.0, agent.Weights[0, 1], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LinearSARSA_rejects_a_wrong_length_action_before_keeping_it()
    {
        var agent = new LinearSARSAAgent<double>(new LinearSARSAOptions<double> { FeatureSize = 2, ActionSize = 2 });
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(V(1, 0), V(0, 0, 1), 1.0, V(0, 1), false));
        agent.StoreExperience(V(1, 0), V(1, 0), 1.0, V(0, 1), false);
        agent.StoreExperience(V(0, 1), V(0, 1), 0.0, V(0, 0), true);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NStepSARSA_rejects_an_out_of_range_action_and_stays_usable()
    {
        var agent = new NStepSARSAAgent<double>(new NStepSARSAOptions<double> { NSteps = 1, StateSize = 1, ActionSize = 2 });
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(V(0), V(0, 0, 1), 1.0, V(1), false));
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(V(0), V(0, 0), 1.0, V(1), false));

        agent.StoreExperience(V(0), V(1, 0), 1.0, V(1), false);
        agent.StoreExperience(V(1), V(0, 1), 0.0, V(2), false);
        agent.ResetEpisode();
    }

    [Fact]
    [Trait("category", "unit")]
    public void LSTD_rejects_an_out_of_range_action_and_still_trains()
    {
        var agent = new LSTDAgent<double>(new LSTDOptions<double> { FeatureSize = 2, ActionSize = 2, DiscountFactor = 0.9 });
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(V(1, 0), V(0, 0, 1), 1.0, V(0, 1), true));

        agent.StoreExperience(V(1, 0), V(1, 0), 1.0, V(0, 1), true);
        agent.Train();
        Assert.True(agent.Weights[0, 0] > 0);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LSTD_solves_only_the_sampled_action_blocks_of_a_large_action_space()
    {
        // 512 x 96 joint features would need a 49,152-square matrix; one terminal sample touches one block.
        const int actions = 512, features = 96;
        var agent = new LSTDAgent<double>(new LSTDOptions<double>
        {
            FeatureSize = features, ActionSize = actions, DiscountFactor = 0.9, RegularizationParam = 0.5
        });
        var state = new Vector<double>(features);
        state[0] = 1.0;
        var action = new Vector<double>(actions);
        action[7] = 1.0;
        agent.StoreExperience(state, action, 2.0, new Vector<double>(features), true);

        agent.Train();

        // (phi phi^T + lambda I) w = phi r on block 7: w_0 = 2 / (1 + 0.5); every other weight is zero.
        Assert.Equal(2.0 / 1.5, agent.Weights[7, 0], 10);
        for (int a = 0; a < actions; a++)
            for (int f = 0; f < features; f++)
                if (a != 7 || f != 0)
                    Assert.Equal(0.0, agent.Weights[a, f], 12);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(false, 10.0)]
    [InlineData(true, 1.0)]
    public void QLambda_truncated_transition_still_bootstraps(bool terminated, double expected)
    {
        var agent = new QLambdaAgent<double>(new QLambdaOptions<double>
        {
            StateSize = 1, ActionSize = 1, LearningRate = 1.0, DiscountFactor = 0.9, Lambda = 0.0
        });
        // Q(s=2, a=0) = 10 from a terminal transition.
        agent.StoreExperience(V(2), V(1), 10.0, V(3), terminated: true, truncated: false);
        Assert.Equal(10.0, agent.QValue(V(2), 0), 12);

        // A time limit (truncated, not terminated) keeps gamma * max Q(s') in the target: 1 + 0.9 * 10.
        agent.StoreExperience(V(1), V(1), 1.0, V(2), terminated, truncated: !terminated);
        Assert.Equal(expected, agent.QValue(V(1), 0), 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ValueIteration_restored_agent_keeps_its_empirical_model()
    {
        static ValueIterationAgent<double> Create() => new(new ValueIterationOptions<double>
        {
            StateSize = 1, ActionSize = 2, DiscountFactor = 0.9
        });
        var agent = Create();
        agent.StoreExperience(V(0), V(1, 0), 1.0, V(1), false);
        agent.StoreExperience(V(0), V(1, 0), 3.0, V(2), true);
        agent.StoreExperience(V(1), V(0, 1), 2.0, V(2), true);
        agent.Train();

        var restored = Create();
        restored.Deserialize(agent.Serialize());
        Assert.Equal(2.0, restored.GetMetrics()["model_transitions"]);

        // One more observation of (0, a0): the restored tallies must still hold the first two.
        restored.StoreExperience(V(0), V(1, 0), 5.0, V(2), true);
        restored.Train();

        // V(1) = 2; V(0) = (1 + 3 + 5 + 0.9 * V(1)) / 3.
        Assert.Equal(2.0, restored.StateValue(V(1)), 10);
        Assert.Equal((9.0 + 0.9 * 2.0) / 3.0, restored.StateValue(V(0)), 10);
    }

    /// <summary>
    /// SARSA(lambda) and Watkins's Q(lambda) key their Q-tables by the state's values, so a state of another width than
    /// StateSize used to open a separate table entry silently; like Q(lambda), they reject it.
    /// </summary>
    [Fact]
    public void EligibilityTraceAgents_RejectAStateOfAnotherWidthThanStateSize()
    {
        var sarsa = new SARSALambdaAgent<double>(new SARSALambdaOptions<double> { StateSize = 3, ActionSize = 2, Seed = 1 });
        var watkins = new WatkinsQLambdaAgent<double>(new WatkinsQLambdaOptions<double> { StateSize = 3, ActionSize = 2, Seed = 1 });
        var narrow = new Vector<double>(2);
        var action = new Vector<double>(new[] { 1.0, 0.0 });

        Assert.Throws<ArgumentException>(() => sarsa.SelectAction(narrow));
        Assert.Throws<ArgumentException>(() => sarsa.StoreExperience(narrow, action, 1.0, narrow, true));
        Assert.Throws<ArgumentException>(() => watkins.SelectAction(narrow));
        Assert.Throws<ArgumentException>(() => watkins.StoreExperience(narrow, action, 1.0, narrow, true));
        Assert.Equal(2, sarsa.SelectAction(new Vector<double>(3)).Length);
        Assert.Equal(2, watkins.SelectAction(new Vector<double>(3)).Length);
    }

    /// <summary>The least-squares agents start with zero weights, so without random moves they would only ever play action 0.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    [Trait("category", "unit")]
    public void Least_squares_agents_explore_in_training_only(bool lspi)
    {
        ReinforcementLearningAgentBase<double> Create(double epsilon) => lspi
            ? new LSPIAgent<double>(new LSPIOptions<double> { FeatureSize = 2, ActionSize = 3, EpsilonStart = epsilon, EpsilonEnd = 0, EpsilonDecay = 0, Seed = 1 })
            : new LSTDAgent<double>(new LSTDOptions<double> { FeatureSize = 2, ActionSize = 3, EpsilonStart = epsilon, EpsilonEnd = 0, EpsilonDecay = 0, Seed = 1 });
        static int Played(ReinforcementLearningAgentBase<double> agent, bool training)
        {
            var seen = new System.Collections.Generic.HashSet<int>();
            for (int i = 0; i < 200; i++) seen.Add(Array.IndexOf(agent.SelectAction(V(1, 0), training).ToArray(), 1.0));
            return seen.Count;
        }

        var agent = Create(epsilon: 1);
        Assert.Equal(3, Played(agent, training: true));
        Assert.Equal(1, Played(agent, training: false));
        Assert.Equal(1, Played(Create(epsilon: 0), training: true));

        // The share of random moves falls when an episode ends, also at a time limit.
        agent.StoreExperience(V(1, 0), V(0, 1, 0), 1.0, V(0, 1), terminated: false, truncated: false);
        Assert.Equal(3, Played(agent, training: true));
        agent.StoreExperience(V(0, 1), V(0, 1, 0), 1.0, V(0, 1), terminated: false, truncated: true);
        Assert.Equal(1, Played(agent, training: true));
    }

    /// <summary>A table saved on a machine that writes 0.5000 must be found again on one that writes 0,5000.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void Every_table_names_its_states_alike_in_every_culture()
    {
        var comma = (System.Globalization.CultureInfo)System.Globalization.CultureInfo.InvariantCulture.Clone();
        comma.NumberFormat.NumberDecimalSeparator = ",";
        var before = System.Globalization.CultureInfo.CurrentCulture;
        int checkedAgents = 0;
        try
        {
            foreach (var definition in typeof(LSTDAgent<double>).Assembly.GetTypes())
            {
                if (!definition.IsGenericTypeDefinition || definition.IsAbstract || definition.GetGenericArguments().Length != 1
                    || definition.Namespace is not { } space || !space.StartsWith("AiDotNet.ReinforcementLearning.Agents", StringComparison.Ordinal))
                    continue;
                const System.Reflection.BindingFlags own = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
                var type = definition.MakeGenericType(typeof(double));
                var name = type.GetMethod("GetStateKey", own) ?? type.GetMethod("VectorToStateKey", own);
                if (name is null) continue;

                var agent = Activator.CreateInstance(type);
                var state = new object[] { Vector<double>.CreateDefault(4, 0.5) };
                System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
                var point = name.Invoke(agent, state);
                System.Globalization.CultureInfo.CurrentCulture = comma;
                Assert.True(Equals(point, name.Invoke(agent, state)), type.Name);
                checkedAgents++;
            }
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = before;
        }

        Assert.True(checkedAgents >= 21, $"{checkedAgents} agents with a table");
    }
}
