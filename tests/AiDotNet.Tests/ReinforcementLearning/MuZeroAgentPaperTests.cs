using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.MuZero;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// MuZero against a float64 PyTorch implementation of the paper (tools/reference-data/muzero_reference.py): the same
/// starting weights, transitions and random draws give the same searches, losses, priorities and final weights.
/// </summary>
public class MuZeroAgentPaperTests
{
    private const int StateSize = 3, ActionSize = 2, Count = 14, Updates = 4, AgentSeed = 77, ReplaySeed = 5;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "muzero_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static MuZeroOptions<double> Options(int support) => new()
    {
        StateSize = StateSize, ActionSize = ActionSize, LatentStateSize = 4,
        RepresentationLayers = [6], DynamicsLayers = [6], PredictionLayers = [6], SupportSize = support,
        NumSimulations = 12, RootExplorationFraction = 0.0, DiscountFactor = 0.9, UnrollSteps = 3, TDSteps = 2, BatchSize = 4,
        ReplayBufferSize = 100, WarmupSteps = 0, LearningRate = 0.05, LearningRateDecay = 1.0, WeightDecay = 1e-3,
        Seed = ReplaySeed,
    };

    private static MuZeroAgent<double> FromFixture(JsonElement fixture)
    {
        var agent = new MuZeroAgent<double>(Options(fixture.GetProperty("support").GetInt32()));
        var weights = Values(fixture.GetProperty("initial"));
        agent.Model.MaterializeParameters();
        Assert.Equal(weights.Length, agent.Model.ParameterCount);
        agent.Model.UpdateParameters(new Vector<double>(weights));
        (typeof(ReinforcementLearningAgentBase<double>).GetField("Random", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The agent has no random source.")).SetValue(agent, RandomHelper.CreateSeededRandom(AgentSeed));
        return agent;
    }

    private static Vector<double> OneHot(int action) => new(Enumerable.Range(0, ActionSize).Select(a => a == action ? 1.0 : 0.0).ToArray());

    /// <summary>Searches every second state and stores the fixture's transitions.</summary>
    private static void Collect(MuZeroAgent<double> agent, JsonElement fixture)
    {
        var states = Values(fixture.GetProperty("states"));
        var rewards = Values(fixture.GetProperty("rewards"));
        var actions = Values(fixture.GetProperty("actions"));
        Vector<double> State(int i) => new(states.Skip(i * StateSize).Take(StateSize).ToArray());
        for (int i = 0; i < Count; i++)
        {
            if (i % 2 == 0) agent.SelectAction(State(i));
            agent.StoreExperience(State(i), OneHot((int)actions[i]), rewards[i], State(i + 1), terminated: i == 4, truncated: i == 8);
        }
    }

    [Theory]
    [InlineData("categorical")]
    [InlineData("scalar")]
    public void Search_FindsTheReferencesVisitsAndValue(string name)
    {
        var fixture = Data.Value.GetProperty(name);
        using var agent = FromFixture(fixture);
        var states = Values(fixture.GetProperty("states"));
        var visits = fixture.GetProperty("visits").EnumerateArray().Select(Values).ToList();
        var values = Values(fixture.GetProperty("values"));
        for (int i = 0; i < visits.Count; i++)
        {
            var result = agent.Search(new Vector<double>(states.Skip(2 * i * StateSize).Take(StateSize).ToArray()), explore: true);
            Assert.Equal(visits[i], result.Visits.Select(v => (double)v));
            Assert.Equal(values[i], result.Value, 9);
        }
    }

    [Theory]
    [InlineData("categorical", false)]
    [InlineData("categorical", true)]
    [InlineData("scalar", false)]
    [InlineData("scalar", true)]
    public void Updates_MatchTheReference(string name, bool compile)
    {
        var fixture = Data.Value.GetProperty(name);
        using var agent = FromFixture(fixture);
        Collect(agent, fixture);

        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            var losses = Values(fixture.GetProperty("losses"));
            Assert.Equal(Updates, losses.Length);
            for (int update = 0; update < Updates; update++)
            {
                double loss = agent.Train();
                Assert.True(Math.Abs(loss - losses[update]) < 1e-9, $"{name} update {update}: loss {loss} vs {losses[update]}");
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }

        var expected = Values(fixture.GetProperty("final"));
        var actual = agent.Model.GetParameters();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-9, $"{name} weight {i}: {actual[i]} vs {expected[i]}");
        var priorities = Values(fixture.GetProperty("priorities"));
        for (int i = 0; i < Count; i++) Assert.Equal(priorities[i], agent.StoredExperience[i].Priority, 9);
    }

    /// <summary>Every simulation adds one state, so the visits of the root's actions add up to the simulations.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(60)]
    public void Search_CountsEverySimulationOnce_AndIsNotCappedByTheUnroll(int simulations)
    {
        int deepest = 0;
        // Action 1 always pays 1; every state is worth nothing by itself.
        ModelStep<int> Model(int depth, int action)
        {
            deepest = Math.Max(deepest, depth + 1);
            return new ModelStep<int>(depth + 1, action, [0.5, 0.5], 0.0);
        }

        var result = new LatentTreeSearch<int>(Model, 0.9, 1.25, 19652.0).Run(new ModelStep<int>(0, 0.0, [0.5, 0.5], 0.0), simulations);

        Assert.Equal(simulations, result.Visits.Sum());
        if (simulations < 60) return;
        Assert.True(result.Visits[1] > 2 * result.Visits[0], $"visits {string.Join(", ", result.Visits)}");
        Assert.True(deepest > 5, $"the deepest state is at {deepest}");
    }

    /// <summary>Appendix F prints both functions; one undoes the other.</summary>
    [Theory]
    [InlineData(0.0, 0.0)]
    [InlineData(3.0, 1.003)]
    [InlineData(-3.0, -1.003)]
    [InlineData(99.0, 9.099)]
    public void ValueScaling_IsThePapers(double x, double scaled)
    {
        Assert.Equal(scaled, MuZeroAgent<double>.Squash(x), 12);
        Assert.Equal(x, MuZeroAgent<double>.Unsquash(scaled), 8);
    }

    /// <summary>Appendix D: temperature 1, 0.5 after 500,000 updates and 0.25 after 750,000; here after 2 and 3.</summary>
    [Fact]
    public void Temperature_FallsWithTheUpdates()
    {
        var options = Options(5);
        options.VisitTemperatureDecaySteps = [2, 3];
        using var agent = new MuZeroAgent<double>(options);
        for (int i = 0; i < 4; i++) agent.StoreExperience(new Vector<double>([i, 1.0, -1.0]), OneHot(i % 2), 1.0, new Vector<double>([i + 1.0, 1.0, -1.0]), i == 3);
        var seen = new List<double> { agent.Temperature };
        for (int i = 0; i < 4; i++)
        {
            agent.Train();
            seen.Add(agent.Temperature);
        }

        Assert.Equal([1.0, 1.0, 0.5, 0.25, 0.25], seen);
    }

    /// <summary>The learning rate falls by the option's factor over the option's updates.</summary>
    [Fact]
    public void LearningRate_FallsExponentially()
    {
        var options = Options(5);
        options.LearningRateDecay = 0.1;
        options.LearningRateDecaySteps = 4;
        using var agent = new MuZeroAgent<double>(options);
        for (int i = 0; i < 4; i++) agent.StoreExperience(new Vector<double>([i, 1.0, -1.0]), OneHot(i % 2), 1.0, new Vector<double>([i + 1.0, 1.0, -1.0]), i == 3);
        for (int i = 0; i < 4; i++) agent.Train();

        var optimizer = agent.Model.TrainingOptimizer ?? throw new InvalidOperationException("The model has no optimizer.");
        Assert.Equal(0.005, optimizer.GetCurrentLearningRate(), 9);
    }

    /// <summary>A clone and a loaded agent search, act and go on learning exactly like the original.</summary>
    [Fact]
    public void CloneAndLoad_ContinueLikeTheOriginal()
    {
        var fixture = Data.Value.GetProperty("categorical");
        using var agent = FromFixture(fixture);
        Collect(agent, fixture);
        agent.Train();
        var clone = Assert.IsType<MuZeroAgent<double>>(agent.Clone());
        var loaded = new MuZeroAgent<double>(Options(5));
        loaded.Deserialize(agent.Serialize());

        foreach (var copy in new[] { clone, loaded })
        {
            Assert.Equal(agent.GetParameters().ToArray(), copy.GetParameters().ToArray());
            Assert.Equal(agent.StoredExperience.Count, copy.StoredExperience.Count);
            for (int i = 0; i < Count; i++) Assert.Equal(agent.StoredExperience[i].Annotation, copy.StoredExperience[i].Annotation);
            Assert.Equal(agent.Search(new Vector<double>([0.3, -0.2, 0.5]), explore: false).Visits,
                copy.Search(new Vector<double>([0.3, -0.2, 0.5]), explore: false).Visits);
        }

        double loss = clone.Train();
        Assert.Equal(loss, loaded.Train());
        Assert.Equal(clone.GetParameters().ToArray(), loaded.GetParameters().ToArray());
    }

    /// <summary>An arm that always pays the most ends up as the action chosen without exploration.</summary>
    [Fact]
    public async Task Builder_TrainsItToTakeTheBestArm()
    {
        var options = Options(5);
        options.StateSize = 1;
        options.ActionSize = 3;
        options.RootExplorationFraction = 0.25;
        options.BatchSize = 32;
        options.WarmupSteps = 32;
        options.RandomWarmupActions = true;
        var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = new DeterministicBanditEnvironment<double>(3, 1, maxSteps: 4), Episodes = 60, MaxStepsPerEpisode = 4, LogFrequency = 0,
            })
            .ConfigureModel(new MuZeroAgent<double>(options))
            .BuildAsync();

        Assert.Equal([0.0, 0.0, 1.0], result.Predict(new Vector<double>(1)).ToArray());
    }

    public static IEnumerable<object[]> BadOptions() => new Action<MuZeroOptions<double>>[]
    {
        o => o.UnrollSteps = 0, o => o.TDSteps = 0, o => o.NumSimulations = 0, o => o.SupportSize = -1, o => o.Momentum = 1.0,
        o => o.LearningRateDecay = 0.0, o => o.VisitTemperature = double.NaN, o => o.RootDirichletAlpha = 0.0, o => o.TargetUpdateTau = 0.5,
    }.Select(change => new object[] { change });

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void OptionsItCannotUse_AreRejected(Action<MuZeroOptions<double>> change)
    {
        var options = Options(5);
        change(options);
        Assert.Throws<ArgumentOutOfRangeException>(() => new MuZeroAgent<double>(options));
    }
}
