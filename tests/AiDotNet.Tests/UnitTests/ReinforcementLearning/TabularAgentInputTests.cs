using System;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.AdvancedRL;
using AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;
using AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;
using AiDotNet.ReinforcementLearning.Agents.NStepSARSA;
using AiDotNet.ReinforcementLearning.Agents.TabularQLearning;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// Input handling of the agents that defer or keep experience: an invalid action is rejected before it is kept,
/// deferred updates use the features as they were passed, and LSPI solves a large sparse action space.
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
    public void LSPI_rejects_an_out_of_range_action_and_still_trains()
    {
        var agent = new LSPIAgent<double>(new LSPIOptions<double> { FeatureSize = 2, ActionSize = 2, DiscountFactor = 0.9 });
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(V(1, 0), V(0, 0, 1), 1.0, V(0, 1), true));

        agent.StoreExperience(V(1, 0), V(1, 0), 1.0, V(0, 1), true);
        agent.Train();
        Assert.True(agent.Weights[0, 0] > 0);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LSPI_solves_only_the_sampled_action_blocks_of_a_large_action_space()
    {
        // 512 x 96 joint features would need a 49,152-square matrix; one terminal sample touches one block.
        const int actions = 512, features = 96;
        var agent = new LSPIAgent<double>(new LSPIOptions<double>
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
    public void NaiveQLambda_truncated_transition_still_bootstraps(bool terminated, double expected)
    {
        var agent = new WatkinsQLambdaAgent<double>(new WatkinsQLambdaOptions<double>
        {
            CutTracesOnExploration = false,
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
    /// StateSize used to open a separate table entry silently; they reject it.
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

    /// <summary>A state is told by its numbers: 0 and -0 are one state, and so are values equal after rounding.</summary>
    [Fact]
    public void Table_keys_do_not_depend_on_the_sign_of_zero_or_on_the_culture()
    {
        var culture = System.Globalization.CultureInfo.CurrentCulture;
        try
        {
            var agent = new TabularQLearningAgent<double>(new TabularQLearningOptions<double>
            {
                StateSize = 2, ActionSize = 1, LearningRate = 1.0, StateDecimals = 2,
            });
            agent.StoreExperience(V(0.0, 1.25), V(1), 3.0, V(0, 0), true);
            System.Globalization.CultureInfo.CurrentCulture = new System.Globalization.CultureInfo("de-DE");
            Assert.Equal(3.0, agent.QValue(V(-0.0, 1.2501), 0));
            Assert.Equal(0.0, agent.QValue(V(0.0, 1.27), 0));
            Assert.Equal(1.0, agent.GetMetrics()["states_visited"]);
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = culture;
        }
    }

    [Fact]
    public void StateDecimals_null_tells_every_value_apart()
    {
        var agent = new TabularQLearningAgent<double>(new TabularQLearningOptions<double>
        {
            StateSize = 1, ActionSize = 1, LearningRate = 1.0, StateDecimals = null,
        });
        agent.StoreExperience(V(1.0), V(1), 3.0, V(0), true);
        Assert.Equal(0.0, agent.QValue(V(1.0 + 1e-12), 0));
    }

    /// <summary>Values are kept as T holds them, so a single-precision agent is the same after it is saved and loaded.</summary>
    [Fact]
    public void Single_precision_table_is_the_same_after_loading()
    {
        static TabularQLearningAgent<float> Create() => new(new TabularQLearningOptions<float> { StateSize = 1, ActionSize = 2 });
        static Vector<float> F(params float[] values) => new(values);
        TabularQLearningAgent<float> agent = Create(), loaded = Create();
        void Feed(TabularQLearningAgent<float> to, int from, int until)
        {
            for (int i = from; i < until; i++) to.StoreExperience(F(i % 5), F(i % 2, 1 - i % 2), 0.1f * i, F((i + 1) % 5), i % 7 == 6);
        }

        Feed(agent, 0, 40);
        loaded.Deserialize(agent.Serialize());
        Feed(agent, 40, 80);
        Feed(loaded, 40, 80);
        Assert.Equal(agent.GetParameters().ToArray(), loaded.GetParameters().ToArray());
    }

    [Fact]
    public void A_discount_factor_of_zero_is_used()
    {
        var agent = new TabularQLearningAgent<double>(new TabularQLearningOptions<double>
        {
            StateSize = 1, ActionSize = 1, LearningRate = 1.0, DiscountFactor = 0.0,
        });
        agent.StoreExperience(V(1), V(1), 5.0, V(2), true);
        agent.StoreExperience(V(0), V(1), 1.0, V(1), false);
        Assert.Equal(1.0, agent.QValue(V(0), 0));
    }

    /// <summary>A file of an agent class that was removed names the class to train instead.</summary>
    [Fact]
    public void A_saved_agent_of_a_removed_class_is_refused_with_its_replacement()
    {
        var agent = new TabularActorCriticAgent<double>();
        byte[] file = ModelFileHeader.WrapWithHeader(agent.Serialize(), agent, new[] { 4 }, new[] { 2 }, SerializationFormat.Binary);
        // The two names are equally long, so the file stays valid.
        var latin = System.Text.Encoding.GetEncoding("ISO-8859-1");
        byte[] old = latin.GetBytes(latin.GetString(file).Replace("TabularActorCriticAgent", "OnPolicyMonteCarloAgent"));

        var error = Assert.Throws<InvalidOperationException>(() => ModelLoader.LoadFromBytes<double>(old));

        Assert.Contains("OnPolicyMonteCarloAgent", error.Message);
        Assert.Contains("Train FirstVisitMonteCarloAgent instead", error.Message);
        Assert.Contains(nameof(WatkinsQLambdaOptions<double>.CutTracesOnExploration), ModelTypeRegistry.ReplacementFor("QLambdaAgent`1"));
        Assert.Contains(nameof(PolicyIterationOptions<double>.MaxEvaluationIterations), ModelTypeRegistry.ReplacementFor("ModifiedPolicyIterationAgent`1"));
    }
}
