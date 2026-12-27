using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.AdvancedRL;
using AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;
using AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;
using AiDotNet.ReinforcementLearning.Agents.NStepSARSA;
using AiDotNet.ReinforcementLearning.Agents.Planning;
using AiDotNet.ReinforcementLearning.Training;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Tabular and linear agents replayed on a seeded 5-state stochastic chain transcript and compared with textbook
/// implementations (tools/reference-data/tabular_rl_reference.py): value iteration on the count-based empirical model
/// (Sutton &amp; Barto 2018, Sec. 4.4), n-step SARSA (Sec. 7.2), Watkins's Q(lambda) (S&amp;B 1998, Fig. 7.14), LSTD-Q
/// (Lagoudakis &amp; Parr 2003) and semi-gradient SARSA (Sec. 10.1). Plus the terminal-transition checks of issue #2981.
/// </summary>
public class TabularRlReferenceTests
{
    private const double Gamma = 0.9;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "tabular_rl_reference.json";
        string relative = Path.Combine("ReinforcementLearning", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[][] Rows(JsonElement e) => e.EnumerateArray().Select(Values).ToArray();

    private static List<(int s, int a, double r, int s2, bool done)> Transitions() =>
        Data.Value.GetProperty("transitions").EnumerateArray()
            .Select(t => (t[0].GetInt32(), t[1].GetInt32(), t[2].GetDouble(), t[3].GetInt32(), t[4].GetInt32() == 1))
            .ToList();

    private static Vector<double> OneHot(int index, int size)
    {
        var v = new Vector<double>(size);
        v[index] = 1.0;
        return v;
    }

    /// <summary>Dense features of the chain states; the terminal state 5 maps to zeros (it never bootstraps).</summary>
    private static Vector<double> Phi(int s)
    {
        var phi = Rows(Data.Value.GetProperty("phi"));
        return s < phi.Length ? new Vector<double>(phi[s]) : new Vector<double>(phi[0].Length);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ValueIteration_on_stochastic_chain_matches_empirical_model_value_iteration()
    {
        var vi = new ValueIterationAgent<double>(new ValueIterationOptions<double>
        {
            StateSize = 6, ActionSize = 2, DiscountFactor = Gamma, Theta = 1e-13, MaxIterations = 100000
        });
        foreach (var t in Transitions()) vi.StoreExperience(OneHot(t.s, 6), OneHot(t.a, 2), t.r, OneHot(t.s2, 6), t.done);
        for (int s = 0; s < 5; s++) vi.SelectAction(OneHot(s, 6), false);
        vi.Train();

        var expected = Values(Data.Value.GetProperty("valueIteration").GetProperty("values"));
        var policy = Data.Value.GetProperty("valueIteration").GetProperty("policy").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        for (int s = 0; s < 5; s++)
        {
            Assert.Equal(expected[s], vi.StateValue(OneHot(s, 6)), 9);
            Assert.Equal(policy[s], Array.IndexOf(vi.SelectAction(OneHot(s, 6), false).ToArray(), 1.0));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void PolicyIteration_uses_every_observed_transition()
    {
        var pi = new PolicyIterationAgent<double>(new PolicyIterationOptions<double>
        {
            StateSize = 6, ActionSize = 2, DiscountFactor = Gamma, Theta = 1e-13, MaxEvaluationIterations = 100000
        });
        foreach (var t in Transitions()) pi.StoreExperience(OneHot(t.s, 6), OneHot(t.a, 2), t.r, OneHot(t.s2, 6), t.done);
        for (int s = 0; s < 5; s++) pi.SelectAction(OneHot(s, 6), false);
        pi.Train();

        var expected = Values(Data.Value.GetProperty("valueIteration").GetProperty("values"));
        var policy = Data.Value.GetProperty("valueIteration").GetProperty("policy").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        for (int s = 0; s < 5; s++)
        {
            Assert.Equal(expected[s], pi.StateValue(OneHot(s, 6)), 8);
            Assert.Equal(policy[s], Array.IndexOf(pi.SelectAction(OneHot(s, 6), false).ToArray(), 1.0));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void NStepSarsa_bootstraps_from_the_action_actually_taken()
    {
        var agent = new NStepSARSAAgent<double>(new NStepSARSAOptions<double>
        {
            StateSize = 6, ActionSize = 2, NSteps = 3, LearningRate = 0.3, DiscountFactor = Gamma
        });
        foreach (var t in Transitions()) agent.StoreExperience(OneHot(t.s, 6), OneHot(t.a, 2), t.r, OneHot(t.s2, 6), t.done);

        var expected = Rows(Data.Value.GetProperty("nStepSarsa"));
        for (int s = 0; s < 5; s++)
            for (int a = 0; a < 2; a++)
                Assert.Equal(expected[s][a], agent.QValue(OneHot(s, 6), a), 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void WatkinsQLambda_cuts_traces_before_an_exploratory_action_is_backed_up()
    {
        var agent = new WatkinsQLambdaAgent<double>(new WatkinsQLambdaOptions<double>
        {
            StateSize = 6, ActionSize = 2, Lambda = 0.7, LearningRate = 0.3, DiscountFactor = Gamma
        });
        foreach (var t in Transitions()) agent.StoreExperience(OneHot(t.s, 6), OneHot(t.a, 2), t.r, OneHot(t.s2, 6), t.done);

        var expected = Rows(Data.Value.GetProperty("watkins"));
        for (int s = 0; s < 5; s++)
            for (int a = 0; a < 2; a++)
                Assert.Equal(expected[s][a], agent.QValue(OneHot(s, 6), a), 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void WatkinsQLambda_judges_the_next_action_greedy_against_Q_before_the_update()
    {
        // Sutton & Barto (1998), Fig. 7.14, worked by hand: a* = argmax_b Q(s', b) is taken BEFORE the update, and
        // a' wins ties. alpha 0.5, gamma 0.9, lambda 0.7, Q starts at 0, one state s0:
        //   1) (s0, a=0, r=1, s0); the next action is a'=1. Q(s0, .) = (0, 0), so a'=1 ties for the max and is
        //      greedy: the trace e(s0, 0) = 0.63 survives, although Q(s0, 0) = 0.5 > Q(s0, 1) after the update.
        //   2) (s0, a=1, r=1, terminal): delta = 1, so Q(s0, 0) = 0.5 + 0.5 * 0.63 = 0.815 and Q(s0, 1) = 0.5.
        var agent = new WatkinsQLambdaAgent<double>(new WatkinsQLambdaOptions<double>
        {
            StateSize = 2, ActionSize = 2, Lambda = 0.7, LearningRate = 0.5, DiscountFactor = Gamma, Seed = 1
        });
        var s0 = OneHot(0, 2);
        agent.ResetEpisode();
        agent.StoreExperience(s0, OneHot(0, 2), 1.0, s0, false);
        agent.StoreExperience(s0, OneHot(1, 2), 1.0, OneHot(1, 2), true);

        Assert.Equal(0.815, agent.QValue(s0, 0), 12);
        Assert.Equal(0.5, agent.QValue(s0, 1), 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Least_squares_agents_solve_all_samples_once_per_episode()
    {
        Assert.Equal(LearningSchedule.EveryEpisode, new LSTDAgent<double>().Learning);
        Assert.Equal(LearningSchedule.EveryEpisode, new LSPIAgent<double>().Learning);
    }

    [Fact]
    [Trait("category", "unit")]
    public void PrioritizedSweeping_backs_up_the_mean_over_the_outcomes_seen()
    {
        // Moore & Atkeson (1993): the model holds the share of every outcome. With learning rate 1 a backup is the model's
        // expected value. From s0, action 0 ends the episode in s1 with reward 3 or in s2 with reward 0; action 1 always
        // brings 0.5.
        var options = new PrioritizedSweepingOptions<double>
        {
            StateSize = 3, ActionSize = 2, PlanningSteps = 5, PriorityThreshold = 1e-9, LearningRate = 1.0, DiscountFactor = Gamma, Seed = 1
        };
        var agent = new PrioritizedSweepingAgent<double>(options);
        var s0 = OneHot(0, 3);
        agent.StoreExperience(s0, OneHot(0, 2), 3.0, OneHot(1, 3), true);
        Assert.Equal(3.0, agent.QValue(s0, 0), 12);
        agent.StoreExperience(s0, OneHot(0, 2), 0.0, OneHot(2, 3), true);
        Assert.Equal(1.5, agent.QValue(s0, 0), 12);

        // The counts belong to the saved agent
        var loaded = new PrioritizedSweepingAgent<double>(options);
        loaded.Deserialize(agent.Serialize());
        foreach (var each in new[] { agent, loaded })
        {
            each.StoreExperience(s0, OneHot(0, 2), 0.0, OneHot(2, 3), true);
            Assert.Equal(1.0, each.QValue(s0, 0), 12);
            each.StoreExperience(s0, OneHot(1, 2), 0.5, OneHot(1, 3), true);
            each.StoreExperience(s0, OneHot(1, 2), 0.5, OneHot(1, 3), true);
            Assert.Equal(0.5, each.QValue(s0, 1));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Lstd_solves_the_joint_LSTDQ_system_and_improves_on_each_Train()
    {
        var agent = new LSTDAgent<double>(new LSTDOptions<double>
        {
            FeatureSize = 3, ActionSize = 2, RegularizationParam = 0.01, DiscountFactor = Gamma
        });
        foreach (var t in Transitions()) agent.StoreExperience(Phi(t.s), OneHot(t.a, 2), t.r, Phi(t.s2), t.done);

        var iterations = Data.Value.GetProperty("lstdq").EnumerateArray().Select(Rows).ToArray();
        foreach (var expected in iterations)
        {
            agent.Train();
            for (int a = 0; a < 2; a++)
                for (int k = 0; k < 3; k++)
                    Assert.Equal(expected[a][k], agent.Weights[a, k], 9);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void LinearSarsa_replay_updates_the_transitions_passed_in()
    {
        var agent = new LinearSARSAAgent<double>(new LinearSARSAOptions<double>
        {
            FeatureSize = 3, ActionSize = 2, LearningRate = 0.1, DiscountFactor = Gamma, EpsilonStart = 0, EpsilonEnd = 0
        });
        foreach (var t in Transitions()) agent.StoreExperience(Phi(t.s), OneHot(t.a, 2), t.r, Phi(t.s2), t.done);

        var expected = Rows(Data.Value.GetProperty("linearSarsa"));
        for (int a = 0; a < 2; a++)
            for (int k = 0; k < 3; k++)
                Assert.Equal(expected[a][k], agent.Weights[a, k], 12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LinearSarsa_inference_between_acting_and_storing_does_not_change_the_update()
    {
        var agent = new LinearSARSAAgent<double>(new LinearSARSAOptions<double>
        {
            FeatureSize = 3, ActionSize = 2, LearningRate = 0.1, DiscountFactor = Gamma, EpsilonStart = 0, EpsilonEnd = 0
        });
        var action = agent.SelectAction(Phi(0), true);
        int taken = Array.IndexOf(action.ToArray(), 1.0);
        agent.Predict(Phi(4));
        agent.StoreExperience(Phi(0), action, 1.0, Phi(1), true);

        var phi0 = Phi(0);
        for (int a = 0; a < 2; a++)
            for (int k = 0; k < 3; k++)
                Assert.Equal(a == taken ? 0.1 * phi0[k] : 0.0, agent.Weights[a, k], 15);
    }

    // One state, two actions, every step terminal, action a pays a: the true Q is [0, 1] and V = 1.
    private static readonly Vector<double> SingleState = new(new[] { 1.0 });

    private static void FeedTerminalBandit(Action<Vector<double>, Vector<double>, double, Vector<double>, bool> store)
    {
        for (int i = 0; i < 200; i++)
        {
            int a = i % 2;
            store(SingleState, OneHot(a, 2), a, SingleState, true);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void QLambda_terminal_transitions_do_not_bootstrap()
    {
        var agent = new QLambdaAgent<double>(new QLambdaOptions<double>
        {
            StateSize = 1, ActionSize = 2, Lambda = 0.5, LearningRate = 0.5, DiscountFactor = Gamma, Seed = 1
        });
        FeedTerminalBandit(agent.StoreExperience);
        Assert.Equal(0.0, agent.QValue(SingleState, 0), 9);
        Assert.Equal(1.0, agent.QValue(SingleState, 1), 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void WatkinsQLambda_terminal_transitions_do_not_bootstrap()
    {
        var agent = new WatkinsQLambdaAgent<double>(new WatkinsQLambdaOptions<double>
        {
            StateSize = 1, ActionSize = 2, Lambda = 0.5, LearningRate = 0.5, DiscountFactor = Gamma, Seed = 1
        });
        FeedTerminalBandit(agent.StoreExperience);
        Assert.Equal(0.0, agent.QValue(SingleState, 0), 9);
        Assert.Equal(1.0, agent.QValue(SingleState, 1), 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void DynaQ_planning_backups_honor_done()
    {
        var agent = new DynaQAgent<double>(new DynaQOptions<double>
        {
            StateSize = 1, ActionSize = 2, PlanningSteps = 5, LearningRate = 0.5, DiscountFactor = Gamma, Seed = 1
        });
        FeedTerminalBandit(agent.StoreExperience);
        Assert.Equal(0.0, agent.QValue(SingleState, 0), 5);
        Assert.Equal(1.0, agent.QValue(SingleState, 1), 5);
    }

    [Fact]
    [Trait("category", "unit")]
    public void DynaQPlus_planning_backups_honor_done()
    {
        var agent = new DynaQPlusAgent<double>(new DynaQPlusOptions<double>
        {
            StateSize = 1, ActionSize = 2, PlanningSteps = 5, Kappa = 0, LearningRate = 0.5, DiscountFactor = Gamma, Seed = 1
        });
        FeedTerminalBandit(agent.StoreExperience);
        Assert.Equal(0.0, agent.QValue(SingleState, 0), 5);
        Assert.Equal(1.0, agent.QValue(SingleState, 1), 5);
    }

    [Fact]
    [Trait("category", "unit")]
    public void PrioritizedSweeping_planning_backups_honor_done()
    {
        var agent = new PrioritizedSweepingAgent<double>(new PrioritizedSweepingOptions<double>
        {
            StateSize = 1, ActionSize = 2, PlanningSteps = 5, LearningRate = 0.5, DiscountFactor = Gamma, Seed = 1
        });
        FeedTerminalBandit(agent.StoreExperience);
        // Updates stop once |delta| <= PriorityThreshold (0.01), so the values are within that of the truth.
        Assert.InRange(agent.QValue(SingleState, 0), -0.02, 0.02);
        Assert.InRange(agent.QValue(SingleState, 1), 0.98, 1.02);
    }

    [Fact]
    [Trait("category", "unit")]
    public void DynamicProgramming_terminal_transitions_do_not_bootstrap()
    {
        var vi = new ValueIterationAgent<double>(new ValueIterationOptions<double>
        {
            StateSize = 1, ActionSize = 2, DiscountFactor = Gamma, Theta = 1e-12, MaxIterations = 100000
        });
        FeedTerminalBandit(vi.StoreExperience);
        vi.SelectAction(SingleState, false);
        vi.Train();
        Assert.Equal(1.0, vi.StateValue(SingleState), 9);

        var mpi = new ModifiedPolicyIterationAgent<double>(new ModifiedPolicyIterationOptions<double>
        {
            StateSize = 1, ActionSize = 2, DiscountFactor = Gamma, Theta = 1e-12
        });
        FeedTerminalBandit(mpi.StoreExperience);
        mpi.SelectAction(SingleState, false);
        mpi.Train();
        Assert.Equal(1.0, mpi.StateValue(SingleState), 9);
    }
}
