using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.AdvancedRL;
using AiDotNet.ReinforcementLearning.Agents.Bandits;
using AiDotNet.ReinforcementLearning.Agents.DoubleQLearning;
using AiDotNet.ReinforcementLearning.Agents.DynamicProgramming;
using AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;
using AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA;
using AiDotNet.ReinforcementLearning.Agents.MonteCarlo;
using AiDotNet.ReinforcementLearning.Agents.NStepQLearning;
using AiDotNet.ReinforcementLearning.Agents.NStepSARSA;
using AiDotNet.ReinforcementLearning.Agents.Planning;
using AiDotNet.ReinforcementLearning.Agents.SARSA;
using AiDotNet.ReinforcementLearning.Agents.TabularQLearning;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// The agents without neural networks against independent implementations of their algorithms
/// (tools/reference-data/classical_agents_reference.py) on the same steps, with the same random draws. Some of the episodes
/// are cut off by a time limit.
/// </summary>
public abstract class ClassicalAgentPaperTestBase
{
    protected const double Gamma = 0.9, Alpha = 0.3, Lambda = 0.7, Epsilon = 0.2;
    protected const int States = 5;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine(
            "tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "classical_agents_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    protected sealed record Step(int State, int Action, double Reward, int Next, bool Terminated, bool Truncated);

    protected static IReadOnlyList<Step> Steps { get; } = Rows("steps")
        .Select(s => new Step((int)s[0], (int)s[1], s[2], (int)s[3], s[4] == 1.0, s[5] == 1.0)).ToArray();

    /// <summary>A new agent with the settings of the reference.</summary>
    protected abstract ReinforcementLearningAgentBase<double> Create();

    /// <summary>Whether the agent takes features rather than the number of the state.</summary>
    protected virtual bool UsesFeatures => false;

    /// <summary>Whether learning draws random numbers. A copy starts its draws anew, so it cannot go on as the original does.</summary>
    protected virtual bool DrawsWhileLearning => false;

    protected static double[] Row(string name) => Data.Value.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    protected static double[][] Rows(string name)
        => Data.Value.GetProperty(name).EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();

    protected static Vector<double> One(double value) => new(new[] { value });

    protected static Vector<double> OneHot(int action) => new(Enumerable.Range(0, 3).Select(a => a == action ? 1.0 : 0.0).ToArray());

    protected static int Chosen(Vector<double> action) => Array.IndexOf(action.ToArray(), 1.0);

    protected static void Close(double expected, double actual) => Assert.Equal(expected, actual, 1e-10);

    private Vector<double> State(int state) => UsesFeatures ? new Vector<double>(Rows("phi")[state]) : One(state);

    protected void Feed(ReinforcementLearningAgentBase<double> agent, int from = 0, int? to = null)
    {
        foreach (var step in Steps.Skip(from).Take((to ?? Steps.Count) - from))
            agent.StoreExperience(
                State(step.State), OneHot(step.Action), Reward(step.Reward), State(step.Next), step.Terminated, step.Truncated);
    }

    // Thompson sampling takes rewards from 0 to 1.
    private double Reward(double reward) => this is ThompsonSamplingAgentPaperTests ? Math.Min(1.0, Math.Max(0.0, reward)) : reward;

    protected static void AssertTable(string name, int columns, Func<Vector<double>, int, double> actual)
    {
        var expected = Rows(name);
        for (int s = 0; s < States; s++)
            for (int column = 0; column < columns; column++)
                Close(expected[s][column], actual(One(s), column));
    }

    protected static void AssertWeights(string name, ReinforcementLearningAgentBase<double> agent)
    {
        var data = Data.Value.GetProperty(name);
        var expected = data[0].ValueKind == JsonValueKind.Array ? Rows(name).SelectMany(row => row).ToArray() : Row(name);
        var actual = agent.GetParameters().ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-9);
    }

    [Fact]
    public void Copies_go_on_in_the_middle_of_an_episode_as_the_original_does()
    {
        int middle = Enumerable.Range(Steps.Count / 2, Steps.Count / 2)
            .First(i => !Steps[i].Terminated && !Steps[i].Truncated && !Steps[i - 1].Terminated && !Steps[i - 1].Truncated) + 1;
        var agent = Create();
        Feed(agent, 0, middle);
        var clone = Assert.IsAssignableFrom<ReinforcementLearningAgentBase<double>>(agent.Clone());
        var loaded = Create();
        loaded.Deserialize(agent.Serialize());
        Assert.Equal(agent.GetParameters().ToArray(), clone.GetParameters().ToArray());
        Assert.Equal(agent.GetParameters().ToArray(), loaded.GetParameters().ToArray());

        var all = new[] { agent, clone, loaded };
        foreach (var each in all)
        {
            Feed(each, middle);
            each.Train();
        }

        Assert.Equal(clone.GetParameters().ToArray(), loaded.GetParameters().ToArray());
        if (!DrawsWhileLearning) Assert.Equal(agent.GetParameters().ToArray(), clone.GetParameters().ToArray());
        for (int s = 0; s < States; s++) Assert.Equal(clone.Predict(State(s)).ToArray(), loaded.Predict(State(s)).ToArray());
    }

    [Fact]
    public async Task Trains_through_the_builder_and_loads_with_the_same_predictions()
    {
        var environment = new DeterministicBanditEnvironment<double>(3, UsesFeatures ? 3 : 1, maxSteps: 4);
        long steps = 0;
        var agent = Create();
        var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = environment, Episodes = 30, MaxStepsPerEpisode = 4, LogFrequency = 0,
                OnTrainingComplete = summary => steps = summary.TotalSteps,
            })
            .ConfigureModel(agent)
            .BuildAsync();

        Assert.Equal(30 * 4, steps);
        var loaded = Create();
        loaded.Deserialize(agent.Serialize());
        for (int s = 0; s < States; s++) Assert.Equal(result.Predict(State(s)).ToArray(), loaded.Predict(State(s)).ToArray());
    }

    [Fact]
    public void A_prediction_changes_nothing()
    {
        var agent = Create();
        Feed(agent);
        agent.Train();
        var before = agent.Serialize();
        agent.Predict(UsesFeatures ? new Vector<double>(new[] { 9.0, 9.0, 9.0 }) : One(99));
        Assert.Equal(before, agent.Serialize());
    }
}

/// <summary>Q-learning (Watkins 1989).</summary>
public class TabularQLearningAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static TabularQLearningAgent<double> Agent() => new(new TabularQLearningOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("qLearning", 3, agent.QValue);
    }
}

/// <summary>Double Q-learning (van Hasselt 2010).</summary>
public class DoubleQLearningAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool DrawsWhileLearning => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static DoubleQLearningAgent<double> Agent() => new(new DoubleQLearningOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 5, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        var expected = Rows("doubleQ");
        for (int s = 0; s < States; s++)
            for (int a = 0; a < 3; a++)
                Close(0.5 * (expected[s][a] + expected[s][3 + a]), agent.QValue(One(s), a));
    }
}

/// <summary>SARSA (Rummery and Niranjan 1994).</summary>
public class SARSAAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static SARSAAgent<double> Agent() => new(new SARSAOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("sarsa", 3, agent.QValue);
    }
}

/// <summary>Expected SARSA (van Seijen et al. 2009), with an epsilon that falls after every episode.</summary>
public class ExpectedSARSAAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static ExpectedSARSAAgent<double> Agent() => new(new ExpectedSARSAOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = 0.5, EpsilonEnd = 0.05, EpsilonDecay = 0.9,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("expectedSarsa", 3, agent.QValue);
    }
}

/// <summary>n-step SARSA (Sutton and Barto 2018, Section 7.2).</summary>
public class NStepSARSAAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static NStepSARSAAgent<double> Agent() => new(new NStepSARSAOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, NSteps = 3,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("nStepSarsa", 3, agent.QValue);
    }
}

/// <summary>n-step Q-learning (Watkins 1989; Peng and Williams 1996).</summary>
public class NStepQLearningAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static NStepQLearningAgent<double> Agent() => new(new NStepQLearningOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, NSteps = 3,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("nStepQ", 3, agent.QValue);
    }
}

/// <summary>SARSA(lambda) (Sutton and Barto 1998, Figure 7.11).</summary>
public class SARSALambdaAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static SARSALambdaAgent<double> Agent(EligibilityTraceType traces = EligibilityTraceType.Accumulating) => new(new SARSALambdaOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, Lambda = Lambda, TraceType = traces,
    });

    [Theory]
    [InlineData(EligibilityTraceType.Accumulating)]
    [InlineData(EligibilityTraceType.Replacing)]
    [InlineData(EligibilityTraceType.Dutch)]
    public void Matches_the_reference(EligibilityTraceType traces)
    {
        var agent = Agent(traces);
        Feed(agent);
        AssertTable("sarsaLambda" + traces, 3, agent.QValue);
    }
}

/// <summary>Watkins's Q(lambda) and naive Q(lambda) (Sutton and Barto 1998, Figure 7.14 and Section 7.6).</summary>
public class WatkinsQLambdaAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static WatkinsQLambdaAgent<double> Agent(EligibilityTraceType traces = EligibilityTraceType.Accumulating, bool cut = true) => new(new WatkinsQLambdaOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, Lambda = Lambda, TraceType = traces, CutTracesOnExploration = cut,
    });

    [Theory]
    [InlineData(EligibilityTraceType.Accumulating)]
    [InlineData(EligibilityTraceType.Replacing)]
    [InlineData(EligibilityTraceType.Dutch)]
    public void Matches_the_reference(EligibilityTraceType traces)
    {
        var agent = Agent(traces);
        Feed(agent);
        AssertTable("watkins" + traces, 3, agent.QValue);
    }

    [Fact]
    public void Without_cutting_matches_naive_Q_lambda()
    {
        var agent = Agent(cut: false);
        Feed(agent);
        AssertTable("naiveQLambda", 3, agent.QValue);
    }
}

/// <summary>Tabular Dyna-Q (Sutton and Barto 2018, Section 8.2).</summary>
public class DynaQAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool DrawsWhileLearning => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static DynaQAgent<double> Agent() => new(new DynaQOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 21, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, PlanningSteps = 5,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("dynaQ", 3, agent.QValue);
    }
}

/// <summary>Dyna-Q+ (Sutton and Barto 2018, Section 8.3).</summary>
public class DynaQPlusAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool DrawsWhileLearning => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static DynaQPlusAgent<double> Agent(int seed = 22, bool untried = true) => new(new DynaQPlusOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = seed, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, PlanningSteps = 5, Kappa = 0.05, PlanUntriedActions = untried,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("dynaQPlus", 3, agent.QValue);
    }

    [Fact]
    public void Planning_only_tried_actions_matches_the_reference()
    {
        var agent = Agent(23, untried: false);
        Feed(agent);
        AssertTable("dynaQPlusTriedOnly", 3, agent.QValue);
    }
}

/// <summary>Prioritized sweeping (Sutton and Barto 2018, Section 8.4).</summary>
public class PrioritizedSweepingAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static PrioritizedSweepingAgent<double> Agent() => new(new PrioritizedSweepingOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = Alpha, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, PlanningSteps = 4, PriorityThreshold = 0.01,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("prioritizedSweeping", 3, agent.QValue);
    }
}

/// <summary>First-visit Monte Carlo control (Sutton and Barto 2018, Section 5.4).</summary>
public class FirstVisitMonteCarloAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static FirstVisitMonteCarloAgent<double> Agent(TruncatedEpisodeHandling truncated = TruncatedEpisodeHandling.Bootstrap) => new(new MonteCarloOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, TruncatedEpisodes = truncated,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("firstVisit", 3, agent.QValue);
    }

    [Fact]
    public void Discarding_cut_off_episodes_leaves_them_out_of_the_averages()
    {
        var agent = Agent(TruncatedEpisodeHandling.Discard);
        Feed(agent);
        AssertTable("discardCut", 3, agent.QValue);
        Assert.Equal(Steps.Count(step => step.Truncated), agent.GetMetrics()["discarded_episodes"]);
    }
}

/// <summary>Every-visit Monte Carlo control (Sutton and Barto 2018, Section 5.4).</summary>
public class EveryVisitMonteCarloAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static EveryVisitMonteCarloAgent<double> Agent(TruncatedEpisodeHandling truncated = TruncatedEpisodeHandling.Bootstrap) => new(new MonteCarloOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, TruncatedEpisodes = truncated,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("everyVisit", 3, agent.QValue);
    }
}

/// <summary>Monte Carlo with exploring starts (Sutton and Barto 2018, Section 5.3).</summary>
public class MonteCarloExploringStartsAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static MonteCarloExploringStartsAgent<double> Agent() => new(new MonteCarloExploringStartsOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("exploringStarts", 3, agent.QValue);
    }
}

/// <summary>Off-policy Monte Carlo control with weighted importance sampling (Sutton and Barto 2018, Section 5.7).</summary>
public class OffPolicyMonteCarloAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static OffPolicyMonteCarloAgent<double> Agent() => new(new OffPolicyMonteCarloOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, BehaviorEpsilon = 0.3,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        AssertTable("offPolicy", 3, agent.QValue);
    }
}

/// <summary>Value iteration (Sutton and Barto 2018, Section 4.4) on the observed transitions.</summary>
public class ValueIterationAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static ValueIterationAgent<double> Agent(int limit = 10000) => new(new ValueIterationOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, Theta = 1e-12, MaxIterations = limit,
    });

    [Fact]
    public void Matches_the_optimal_values_of_the_observed_transitions()
    {
        var agent = Agent();
        Feed(agent);
        agent.Train();
        var values = Row("optimalValues");
        var policy = Row("optimalPolicy");
        for (int s = 0; s < States; s++)
        {
            Assert.Equal(values[s], agent.StateValue(One(s)), 1e-9);
            Assert.Equal((int)policy[s], Chosen(agent.Predict(One(s))));
        }

        Assert.Equal(1.0, agent.GetMetrics()["converged"]);
    }

    [Fact]
    public void Reports_a_search_that_the_limit_ended_and_goes_on_with_it()
    {
        var agent = Agent(limit: 1);
        Feed(agent);
        agent.Train();
        Assert.Equal(0.0, agent.GetMetrics()["converged"]);
        for (int i = 0; i < 1000; i++) agent.Train();
        Assert.Equal(1.0, agent.GetMetrics()["converged"]);
        Assert.Equal(Row("optimalValues")[0], agent.StateValue(One(0)), 1e-9);
    }
}

/// <summary>Policy iteration (Sutton and Barto 2018, Section 4.3) on the observed transitions.</summary>
public class PolicyIterationAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static PolicyIterationAgent<double> Agent(int sweeps = 10000) => new(new PolicyIterationOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, Theta = 1e-12, MaxEvaluationIterations = sweeps, MaxPolicyImprovements = 10000,
    });

    [Fact]
    public void Matches_the_optimal_values_of_the_observed_transitions()
    {
        var agent = Agent();
        Feed(agent);
        agent.Train();
        var values = Row("optimalValues");
        var policy = Row("optimalPolicy");
        for (int s = 0; s < States; s++)
        {
            Assert.Equal(values[s], agent.StateValue(One(s)), 1e-9);
            Assert.Equal((int)policy[s], Chosen(agent.Predict(One(s))));
        }

        Assert.Equal(1.0, agent.GetMetrics()["converged"]);
    }

    // Modified policy iteration (Puterman and Shin 1978) is policy iteration with a low limit of sweeps.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(10)]
    public void A_low_limit_of_sweeps_ends_at_the_same_policy_and_values(int sweeps)
    {
        ReinforcementLearningAgentBase<double> full = Agent(), modified = Agent(sweeps);
        Feed(full);
        Feed(modified);
        full.Train();
        modified.Train();
        for (int s = 0; s < States; s++)
        {
            Assert.Equal(((PolicyIterationAgent<double>)full).StateValue(One(s)), ((PolicyIterationAgent<double>)modified).StateValue(One(s)), 1e-9);
            Assert.Equal(full.Predict(One(s)).ToArray(), modified.Predict(One(s)).ToArray());
        }
    }

    // State 0 can end the episode for 1 or go to state 1, which repays 0.4 per step for ever: 0.9 * 0.4 / 0.1 = 3.6. After
    // one sweep state 1 is still worth 0.4, so the policy that ends the episode does not change although it is not the best.
    [Fact]
    public void A_policy_that_stays_the_same_before_its_values_settle_does_not_end_the_search()
    {
        var agent = Agent(sweeps: 1);
        agent.StoreExperience(One(0), OneHot(0), 1.0, One(0), true);
        agent.StoreExperience(One(0), OneHot(1), 0.0, One(1), false);
        agent.StoreExperience(One(1), OneHot(0), 0.4, One(1), false);
        agent.Train();
        Assert.Equal(1, Chosen(agent.Predict(One(0))));
        Assert.Equal(3.6, agent.StateValue(One(0)), 1e-9);
    }

    [Fact]
    public void Values_that_are_not_numbers_never_count_as_settled()
    {
        var agent = new PolicyIterationAgent<double>(new PolicyIterationOptions<double>
        {
            StateSize = 1, ActionSize = 1, DiscountFactor = 1.0, MaxEvaluationIterations = 5, MaxPolicyImprovements = 5,
        });
        // The values overflow with opposite signs, and their sum is not a number.
        agent.StoreExperience(One(0), new Vector<double>(new[] { 1.0 }), 1.7e308, One(0), false);
        agent.StoreExperience(One(1), new Vector<double>(new[] { 1.0 }), -1.7e308, One(1), false);
        agent.StoreExperience(One(2), new Vector<double>(new[] { 1.0 }), 0.0, One(0), false);
        agent.StoreExperience(One(2), new Vector<double>(new[] { 1.0 }), 0.0, One(1), false);
        agent.Train();
        Assert.True(double.IsNaN(agent.StateValue(One(2))));
        Assert.Equal(0.0, agent.GetMetrics()["converged"]);
    }
}

/// <summary>One-step actor-critic with a softmax policy (Sutton and Barto 2018, Section 13.5).</summary>
public class TabularActorCriticAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static TabularActorCriticAgent<double> Agent(bool discount = true) => new(new TabularActorCriticOptions<double>
    {
        StateSize = 1, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, ActorLearningRate = 0.1, CriticLearningRate = 0.2, DiscountActorUpdates = discount,
    });

    [Theory]
    [InlineData(true, "actorCritic")]
    [InlineData(false, "actorCriticUndiscounted")]
    public void Matches_the_reference(bool discount, string name)
    {
        var agent = Agent(discount);
        Feed(agent);
        AssertTable(name, 4, (state, column) => column < 3 ? agent.Preference(state, column) : agent.StateValue(state));
    }
}

/// <summary>Semi-gradient Q-learning with linear features.</summary>
public class LinearQLearningAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool UsesFeatures => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static LinearQLearningAgent<double> Agent(bool bias = false) => new(new LinearQLearningOptions<double>
    {
        FeatureSize = 3, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = 0.1, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, UseBias = bias,
    });

    [Theory]
    [InlineData(false, "linearQ")]
    [InlineData(true, "linearQBias")]
    public void Matches_the_reference(bool bias, string name)
    {
        var agent = Agent(bias);
        Feed(agent);
        AssertWeights(name, agent);
    }
}

/// <summary>Semi-gradient SARSA with linear features (Sutton and Barto 2018, Section 10.1).</summary>
public class LinearSARSAAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool UsesFeatures => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static LinearSARSAAgent<double> Agent(bool bias = false) => new(new LinearSARSAOptions<double>
    {
        FeatureSize = 3, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, LearningRate = 0.1, EpsilonStart = Epsilon, EpsilonEnd = Epsilon, UseBias = bias,
    });

    [Theory]
    [InlineData(false, "linearSarsa")]
    [InlineData(true, "linearSarsaBias")]
    public void Matches_the_reference(bool bias, string name)
    {
        var agent = Agent(bias);
        Feed(agent);
        AssertWeights(name, agent);
    }
}

/// <summary>Least-squares policy iteration (Lagoudakis and Parr 2003).</summary>
public class LSPIAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool UsesFeatures => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static LSPIAgent<double> Agent(int? samples = null) => new(new LSPIOptions<double>
    {
        FeatureSize = 3, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, MaxIterations = 4, ConvergenceThreshold = 1e-300, RegularizationParam = 0.01, MaxSamples = samples,
    });

    [Fact]
    public void Matches_the_reference()
    {
        var agent = Agent();
        Feed(agent);
        agent.Train();
        AssertWeights("lspi", agent);
    }

    [Fact]
    public void Keeps_the_newest_samples_when_their_number_is_limited()
    {
        LSPIAgent<double> limited = Agent(samples: 20), recent = Agent();
        Feed(limited);
        Feed(recent, Steps.Count - 20);
        limited.Train();
        recent.Train();
        Assert.Equal(recent.GetParameters().ToArray(), limited.GetParameters().ToArray());
    }
}

/// <summary>Least-squares temporal-difference learning of state values (Bradtke and Barto 1996).</summary>
public class LSTDAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool UsesFeatures => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static LSTDAgent<double> Agent(bool bias = false) => new(new LSTDOptions<double>
    {
        FeatureSize = 3, ActionSize = 3, DiscountFactor = Gamma, Seed = 1, RegularizationParam = 0.01, UseBias = bias,
    });

    [Theory]
    [InlineData(false, "lstd")]
    [InlineData(true, "lstdBias")]
    public void Matches_the_reference(bool bias, string name)
    {
        var agent = Agent(bias);
        Feed(agent);
        agent.Train();
        AssertWeights(name, agent);
    }

    [Fact]
    public void Predicts_the_value_of_a_state()
    {
        var agent = Agent();
        Feed(agent);
        agent.Train();
        var weights = Row("lstd");
        var phi = Rows("phi")[2];
        Close(weights.Zip(phi, (w, x) => w * x).Sum(), Assert.Single(agent.Predict(new Vector<double>(phi)).ToArray()));
    }
}

/// <summary>The epsilon-greedy bandit with sample averages (Sutton and Barto 2018, Section 2.4).</summary>
public class EpsilonGreedyBanditAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static EpsilonGreedyBanditAgent<double> Agent() => new(new EpsilonGreedyBanditOptions<double>
    {
        NumArms = 3, Epsilon = Epsilon, Seed = 1,
    });

    [Fact]
    public void Estimates_are_the_mean_rewards()
    {
        var agent = Agent();
        foreach (var pull in Rows("pulls")) agent.StoreExperience(One(0), OneHot((int)pull[0]), pull[1], One(0), true);
        for (int arm = 0; arm < 3; arm++)
            Close(Rows("pulls").Where(pull => (int)pull[0] == arm).Average(pull => pull[1]), agent.GetParameters()[arm]);
    }

    [Fact]
    public void Explores_with_probability_epsilon()
    {
        var agent = Agent();
        agent.StoreExperience(One(0), OneHot(1), 1.0, One(0), true);
        int other = Enumerable.Range(0, 30000).Count(_ => Chosen(agent.SelectAction(One(0))) != 1);
        // Two thirds of the random choices are other arms: 30000 * 0.2 * 2 / 3 = 4000, and five standard deviations are 294.
        Assert.InRange(other, 4000 - 294, 4000 + 294);
    }
}

/// <summary>The gradient bandit (Sutton and Barto 2018, Section 2.8).</summary>
public class GradientBanditAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static GradientBanditAgent<double> Agent(bool baseline = true) => new(new GradientBanditOptions<double>
    {
        NumArms = 3, Alpha = 0.1, UseBaseline = baseline, Seed = 1,
    });

    [Theory]
    [InlineData(true, "gradientBandit")]
    [InlineData(false, "gradientBanditNoBaseline")]
    public void Matches_the_reference(bool baseline, string name)
    {
        var agent = Agent(baseline);
        foreach (var pull in Rows("pulls")) agent.StoreExperience(One(0), OneHot((int)pull[0]), pull[1], One(0), true);
        AssertWeights(name, agent);
    }
}

/// <summary>The UCB bandit (Auer et al. 2002; Sutton and Barto 2018, Section 2.7).</summary>
public class UCBBanditAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static UCBBanditAgent<double> Agent() => new(new UCBBanditOptions<double>
    {
        NumArms = 3, ExplorationParameter = 2.0, Seed = 9,
    });

    [Fact]
    public void Pulls_the_arms_the_reference_pulls()
    {
        var agent = Agent();
        double[] pay = Row("pay"), arms = Row("ucbArms");
        foreach (double expected in arms)
        {
            var action = agent.SelectAction(One(0));
            int arm = Chosen(action);
            Assert.Equal((int)expected, arm);
            agent.StoreExperience(One(0), action, pay[arm], One(0), true);
        }
    }
}

/// <summary>Thompson sampling with Beta priors (Thompson 1933; Agrawal and Goyal 2012).</summary>
public class ThompsonSamplingAgentPaperTests : ClassicalAgentPaperTestBase
{
    protected override bool DrawsWhileLearning => true;

    protected override ReinforcementLearningAgentBase<double> Create() => Agent();

    private static ThompsonSamplingAgent<double> Agent() => new(new ThompsonSamplingOptions<double>
    {
        NumArms = 3, Seed = 13,
    });

    [Fact]
    public void Pulls_the_arms_the_reference_pulls()
    {
        var agent = Agent();
        double[] pay = Row("pay"), arms = Row("thompsonArms");
        foreach (double expected in arms)
        {
            var action = agent.SelectAction(One(0));
            int arm = Chosen(action);
            Assert.Equal((int)expected, arm);
            agent.StoreExperience(One(0), action, pay[arm], One(0), true);
        }

        Assert.Equal(Rows("thompsonCounts").SelectMany(row => row).ToArray(), agent.GetParameters().ToArray());
    }

    [Fact]
    public void Rejects_a_reward_outside_its_range()
        => Assert.Throws<ArgumentOutOfRangeException>(() => Agent().StoreExperience(One(0), OneHot(0), 1.5, One(0), true));
}
