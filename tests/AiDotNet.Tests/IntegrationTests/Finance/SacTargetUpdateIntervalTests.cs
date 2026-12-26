using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.FinancialAgentTestKit;

namespace AiDotNetTests.IntegrationTests.Finance;

/// <summary>
/// SAC's targets follow every update by default, and follow <c>TargetUpdateFrequency</c> once a caller sets it, also
/// in a plain <see cref="TradingAgentOptions{T}"/> and also when it is set to the value it has by default.
/// </summary>
public sealed class SacTargetUpdateIntervalTests
{
    private const int StateSize = 4;

    private static TradingAgentOptions<double> Configure(TradingAgentOptions<double> options, int? interval)
    {
        options.StateSize = StateSize;
        options.ActionSize = 1;
        options.ContinuousActions = true;
        options.Seed = 5;
        options.WarmupSteps = 0;
        options.BatchSize = 4;
        options.HiddenLayers = new[] { 8 };
        options.LearningRate = 0.01;
        if (interval is int updates) options.TargetUpdateFrequency = updates;
        return options;
    }

    private static TradingAgentOptions<double> Plain(int? interval) => Configure(new TradingAgentOptions<double>(), interval);

    private static FinancialSACAgent<double> Agent(TradingAgentOptions<double> options) =>
        new(Arch(StateSize, 2), Arch(StateSize + 1, 1), options);

    private static double[] Target(object agent, string field)
        => ((INeuralNetwork<double>)agent.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)!
            .GetValue(agent)!).GetParameters().ToArray();

    /// <summary>For each of the first six updates, whether it moved the target network.</summary>
    private static bool[] Moves(TradingAgentBase<double> agent, object? sac = null, string field = "_targetValue")
    {
        for (int i = 0; i < 8; i++)
            agent.StoreExperience(State(StateSize, i), new Vector<double>(new[] { i % 2 == 0 ? 0.5 : -0.5 }), 0.1 * i, State(StateSize, i + 1), false);
        var moved = new bool[6];
        double[] before = Target(sac ?? agent, field);
        for (int i = 0; i < moved.Length; i++)
        {
            agent.Train();
            double[] after = Target(sac ?? agent, field);
            moved[i] = !before.SequenceEqual(after);
            before = after;
        }

        return moved;
    }

    private static readonly bool[] Always = { true, true, true, true, true, true };
    private static readonly bool[] EveryThird = { false, false, true, false, false, true };
    private static readonly bool[] Never = new bool[6];

    [Fact]
    public void AnUnsetInterval_MovesTheTargetsOnEveryUpdate()
    {
        using var plain = Agent(Plain(null));
        using var own = Agent(Configure(new FinancialSACAgentOptions<double>(), null));
        Assert.Equal(Always, Moves(plain));
        Assert.Equal(Always, Moves(own));
    }

    [Fact]
    public void ASetInterval_IsApplied()
    {
        using var plain = Agent(Plain(3));
        using var own = Agent(Configure(new FinancialSACAgentOptions<double>(), 3));
        Assert.Equal(EveryThird, Moves(plain));
        Assert.Equal(EveryThird, Moves(own));
    }

    [Fact]
    public void ASetInterval_IsAppliedToTheTargetCritics()
    {
        var options = Configure(new FinancialSACAgentOptions<double> { Variant = SacVariant.AutomaticTemperature }, 3);
        using var agent = Agent(options);
        Assert.Equal(EveryThird, Moves(agent, field: "_targetCritic1"));
    }

    [Fact]
    public void TheDefaultValue_IsAppliedWhenTheCallerSetsIt()
    {
        using var agent = Agent(Plain(new TradingAgentOptions<double>().TargetUpdateFrequency));
        Assert.Equal(Never, Moves(agent));
    }

    [Fact]
    public void FinRL_PassesTheIntervalToSac()
    {
        using var agent = new FinRLAgent<double>(Arch(StateSize, 2), Plain(3), FinRLAlgorithm.SAC, Arch(StateSize + 1, 1));
        object sac = typeof(FinRLAgent<double>).GetField("_innerAgent", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(agent)!;
        Assert.Equal(EveryThird, Moves(agent, sac));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(1000)]
    [InlineData(3)]
    public void ACopy_KnowsWhetherTheIntervalWasSet(int? interval)
    {
        var plain = Plain(interval);
        Assert.Equal(interval.HasValue, plain.TargetUpdateFrequencyIsSet);
        Assert.Equal(interval.HasValue, ((TradingAgentOptions<double>)CloneEngine.CopyConfiguration(plain)).TargetUpdateFrequencyIsSet);

        var own = (FinancialSACAgentOptions<double>)Configure(new FinancialSACAgentOptions<double>(), interval);
        var copy = new FinancialSACAgentOptions<double>(own);
        // SAC's own options state their interval, 1, themselves.
        Assert.True(copy.TargetUpdateFrequencyIsSet);
        Assert.Equal(interval ?? 1, copy.TargetUpdateFrequency);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(1000)]
    [InlineData(3)]
    public void ASavedAgent_KnowsWhetherTheIntervalWasSet(int? interval)
    {
        using var agent = Agent(Plain(interval));
        using var loaded = (FinancialSACAgent<double>)AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<double>(
            typeof(FinancialSACAgent<>), new System.IO.MemoryStream(agent.Serialize()));
        var options = (TradingAgentOptions<double>)loaded.GetOptions();
        Assert.Equal(interval.HasValue, options.TargetUpdateFrequencyIsSet);
        Assert.Equal(interval ?? 1000, options.TargetUpdateFrequency);
    }

    /// <summary>Files from before the setting was saved hold agents that moved their targets on every update.</summary>
    [Theory]
    [InlineData(1000)]
    [InlineData(3)]
    public void AnAgentSavedBeforeTheIntervalCounted_StillMovesItsTargetsOnEveryUpdate(int interval)
    {
        using var agent = Agent(Plain(interval));
        byte[] saved = agent.Serialize();
        // Under another name of the same length the setting is unknown, and so absent, as in those files.
        byte[] name = System.Text.Encoding.UTF8.GetBytes("TargetUpdateFrequencyIsSet");
        int renamed = 0;
        for (int i = saved.AsSpan().IndexOf(name); i >= 0; i = saved.AsSpan().IndexOf(name), renamed++) saved[i] = (byte)'X';
        Assert.True(renamed > 0, "The file does not name the setting.");
        using var loaded = (FinancialSACAgent<double>)AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<double>(
            typeof(FinancialSACAgent<>), new System.IO.MemoryStream(saved));
        Assert.Equal(interval, ((TradingAgentOptions<double>)loaded.GetOptions()).TargetUpdateFrequency);
        Assert.Equal(Always, Moves(loaded));
    }

    /// <summary>The count of updates ends at the largest int; the schedule goes on.</summary>
    [Fact]
    public void AfterTheLargestCount_TheTargetsStillFollowTheInterval()
    {
        using var agent = Agent(Plain(3));
        typeof(FinancialSACAgent<double>).GetField("_updateCount", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(agent, int.MaxValue - 2);
        // int.MaxValue - 1 is a multiple of 3.
        Assert.Equal(new[] { true, false, false, true, false, false }, Moves(agent));
    }
}
