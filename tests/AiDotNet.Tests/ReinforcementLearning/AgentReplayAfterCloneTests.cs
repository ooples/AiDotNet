using System;
using System.IO;
using System.Linq;
using AiDotNet.Configuration;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.CQL;
using AiDotNet.ReinforcementLearning.Agents.IQL;
using AiDotNet.ReinforcementLearning.Agents.MADDPG;
using AiDotNet.ReinforcementLearning.Agents.QMIX;
using AiDotNet.ReinforcementLearning.Agents.Rainbow;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// A cloned or reloaded agent carries the experience it had stored, so its next training step is the original's.
/// </summary>
public class AgentReplayAfterCloneTests
{
    private const int Transitions = 8;

    [Fact]
    public void ReplayState_PreservesNativePrecisionAndHistoricalPriority()
    {
        var source = new PrioritizedReplayBuffer<float>(3, seed: 9, alpha: 0.789123456789);
        var state = new Vector<float>(new[] { 2.0f });
        var transition = new Experience<float>(state, state, 1f, state, false);
        Assert.Equal(1, transition.Steps);
        Assert.Throws<ArgumentOutOfRangeException>(() => transition with { Steps = 0 });
        Assert.Throws<ArgumentOutOfRangeException>(() => transition with { Steps = -1 });
        source.Add(transition with { Steps = 16_777_217 });
        source.Add(transition);
        const double maximum = 37.123456789123;
        source.UpdatePriorities([0], [maximum], 0.0);
        source.UpdatePriorities([0], [0.123456789123], 0.0);
        source.Sample(1); // Advance the replay generator too.

        IReplayBuffer<float, Vector<float>, Vector<float>> target =
            new UniformReplayBuffer<float, Vector<float>, Vector<float>>(10, seed: 9);
        var saved = new ModelStateRegistry<float>();
        var restored = new ModelStateRegistry<float>();
        ReplayBufferPersistence.Declare(saved, "replay", () => source);
        ReplayBufferPersistence.Declare(restored, "replay", () => target, buffer => target = buffer, seed: 9);
        CopyState(saved, restored);
        var replay = Assert.IsType<PrioritizedReplayBuffer<float>>(target);
        Assert.Equal(source.Capacity, replay.Capacity);
        Assert.Equal(source.Alpha, replay.Alpha);
        var entries = ((IReplayBufferState<float, Vector<float>, Vector<float>>)replay).Entries;
        Assert.Equal(16_777_217, entries[0].Steps);
        Assert.Equal(0.123456789123, entries[0].Priority);
        source.Add(transition with { Reward = 3f });
        replay.Add(transition with { Reward = 3f });
        Assert.Equal(maximum, entries[2].Priority);
        var expected = source.Sample(32, source.Alpha, 0.5);
        var actual = replay.Sample(32, replay.Alpha, 0.5);
        Assert.Equal(expected.Indices, actual.Indices);
        Assert.Equal(expected.Weights, actual.Weights);

        var fixedReplay = new PrioritizedReplayBuffer<float>(3, seed: 9, alpha: 0.2);
        var inPlace = new ModelStateRegistry<float>();
        ReplayBufferPersistence.Declare(inPlace, "replay", () => fixedReplay);
        source.UpdatePriorities([2], [0.5], 0.0); // the maximum is historical again
        CopyState(saved, inPlace);
        Assert.Equal(source.Alpha, fixedReplay.Alpha);
        Assert.Equal(maximum, fixedReplay.MaximumPriority);
    }

    [Fact]
    public void ScalarAdam_RestoresBothMomentsAndBiasCorrection()
    {
        var original = new ScalarAdam(0.01);
        var resumed = new ScalarAdam(0.01);
        double value = original.Step(original.Step(1.0, 0.5), -0.125);
        var saved = new ModelStateRegistry<float>();
        var restored = new ModelStateRegistry<float>();
        original.RegisterState(saved, "alpha");
        resumed.RegisterState(restored, "alpha");
        CopyState(saved, restored);
        Assert.Equal(original.Step(value, 1.1), resumed.Step(value, 1.1));
    }

    private static void CopyState<T>(ModelStateRegistry<T> saved, ModelStateRegistry<T> restored)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true)) saved.WriteAll(writer);
        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        restored.ReadAll(reader);
    }

    private sealed class EpisodeTarget : QMIXAgent<double>
    {
        internal EpisodeTarget() : base(new QMIXOptions<double>
        {
            NumAgents = 2, StateSize = 3, ActionSize = 2, GlobalStateSize = 4, RnnHiddenDim = 8,
            MixingEmbedDim = 4, BatchSize = 2, ReplayBufferSize = 4, Seed = 5,
        }) { }

        internal ModelStateRegistry<double> EpisodeState => DeclaredState;
    }

    [Fact]
    public void Qmix_RejectsInvalidActionsAndUnconsumedRows()
    {
        using var agent = new EpisodeTarget();
        void Restore(int[]? layout, int rowCount)
        {
            Tensor<double>? rows = new Tensor<double>(new[] { rowCount, 2 * 3 + 4 + 1 });
            var payload = new ModelStateRegistry<double>();
            payload.Declare("QMIXAgent.episodeLayout", () => layout, saved => layout = saved);
            payload.Declare("QMIXAgent.episodeRows", () => rows, saved => rows = saved);
            CopyState(payload, agent.EpisodeState);
        }

        // A one-step episode needs two observation rows. A terminal observation alone is not an episode.
        Restore([1, 1, 0, 1], 2);
        Assert.Throws<InvalidDataException>(() => Restore([0, 1], 1));
        Assert.Throws<InvalidDataException>(() => Restore([1, 1, 0, -1], 2));
        Assert.Throws<InvalidDataException>(() => Restore([1, 1, 0, 2], 2));
        Assert.Throws<InvalidDataException>(() => Restore([1, 1, 0, 1], 3));
    }

    private static RainbowDQNOptions<double> Rainbow(int nSteps) => new()
    {
        StateSize = 3, ActionSize = 2, UseDistributional = false, NSteps = nSteps, BatchSize = 1,
        WarmupSteps = 0, TrainFrequency = 1, ReplayBufferSize = 16, Seed = 3, UseNoisyNetworks = false,
        SharedLayers = [8], ValueStreamLayers = [4], AdvantageStreamLayers = [4],
    };

    [Fact]
    public void MalformedTransitions_DoNotAdvanceTheAgent_AndGenericTargetsCanTrain()
    {
        using var agent = new RainbowDQNAgent<double>(Rainbow(1));
        var state = Values(3, 1);
        var action = Values(2, 2);
        Assert.Throws<ArgumentNullException>(() => agent.StoreExperience(null!, action, 1, state, false));
        Assert.Throws<ArgumentNullException>(() => agent.StoreExperience(state, null!, 1, state, false, true));
        Assert.Throws<ArgumentNullException>(() => agent.StoreExperience(state, action, 1, null!, false));
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(action, action, 1, state, false));
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(state, state, 1, state, false, true));
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(state, action, 1, action, false));
        Assert.Throws<ArgumentException>(() => agent.Train(state, new Vector<double>(new[] { 0.1, 0.2, 1.0 })));
        Assert.Equal(0.0, agent.GetMetrics()["Steps"]);
        Assert.Equal(0.0, agent.GetMetrics()["ReplayBufferSize"]);
        agent.Train(state, new Vector<double>(new[] { 0.1, 1.0, 0.2 }));
        Assert.Equal(1.0, agent.GetMetrics()["Steps"]);
        Assert.Equal(1.0, agent.GetMetrics()["ReplayBufferSize"]);
        Assert.Equal(1.0, agent.GetMetrics()["Updates"]);
    }

    [Fact]
    public void PendingReturns_AreIndependentOfCallerMutations()
    {
        var replay = new UniformReplayBuffer<double, Vector<double>, Vector<double>>(10, seed: 2);
        using var agent = new RainbowDQNAgent<double>(Rainbow(2));
        agent.ApplyTrainingOptions(new RLTrainingOptions<double> { ReplayBuffer = replay });
        var state = Values(3, 1);
        var action = Values(2, 2);
        var next = Values(3, 3);
        agent.StoreExperience(state, action, 0, next, false);
        state[0] = action[0] = 999.0;
        agent.StoreExperience(Values(3, 3), Values(2, 4), 1, next, false);
        next[0] = 999.0;
        var entry = Assert.Single(replay.Sample(1));
        Assert.Equal(Values(3, 1)[0], entry.State[0]);
        Assert.Equal(Values(2, 2)[0], entry.Action[0]);
        Assert.Equal(Values(3, 3)[0], entry.NextState[0]);
    }

    [Fact]
    public void PrioritizedTrainingOptions_PreserveExperienceAndContinuationAcrossClone()
    {
        var options = Rainbow(1);
        options.UsePrioritizedReplay = false;
        using var agent = new RainbowDQNAgent<double>(options);
        Fill(agent, 3, 2);
        var training = new RLTrainingOptions<double> { UsePrioritizedReplay = true };
        agent.ApplyTrainingOptions(training);
        agent.Train();
        agent.ApplyTrainingOptions(training);
        Assert.Equal((double)Transitions, agent.GetMetrics()["ReplayBufferSize"]);
        using var clone = (RainbowDQNAgent<double>)agent.Clone();
        for (int i = 0; i < 3; i++) Assert.Equal(agent.Train(), clone.Train(), 12);
    }

    private static Vector<double> Values(int length, int salt)
        => new(Enumerable.Range(0, length).Select(i => Math.Sin(1.7 * salt + 0.9 * i)).ToArray());

    private static void Fill(ReinforcementLearningAgentBase<double> agent, int stateSize, int actionSize)
    {
        for (int i = 0; i < Transitions; i++)
            agent.StoreExperience(Values(stateSize, i), Values(actionSize, i + 50), Math.Cos(i), Values(stateSize, i + 1), i == 5);
    }

    private static ReinforcementLearningAgentBase<double> CreateFilled(string kind)
    {
        switch (kind)
        {
            case "CQL":
                var cql = new CQLAgent<double>(new CQLOptions<double>
                {
                    StateSize = 3, ActionSize = 1, BatchSize = Transitions, ReplayBufferSize = 32, Seed = 5,
                    PolicyHiddenLayers = [8], QHiddenLayers = [8]
                });
                Fill(cql, 3, 1);
                return cql;
            case "IQL":
                var iql = new IQLAgent<double>(new IQLOptions<double>
                {
                    StateSize = 3, ActionSize = 1, BatchSize = Transitions, ReplayBufferSize = 32, Seed = 5,
                    PolicyHiddenLayers = [8], QHiddenLayers = [8], ValueHiddenLayers = [8]
                });
                Fill(iql, 3, 1);
                return iql;
            case "MADDPG":
                var maddpg = new MADDPGAgent<double>(new MADDPGOptions<double>
                {
                    NumAgents = 2, StateSize = 3, ActionSize = 1, BatchSize = Transitions, ReplayBufferSize = 32,
                    WarmupSteps = 0, TrainFrequency = 1, Seed = 5, ActorHiddenLayers = [8], CriticHiddenLayers = [8]
                });
                for (int i = 0; i < Transitions; i++)
                    maddpg.StoreMultiAgentExperience([Values(3, i), Values(3, i + 20)], [Values(1, i), Values(1, i + 20)],
                        [Math.Cos(i), Math.Sin(i)], [Values(3, i + 1), Values(3, i + 21)], i == 5);
                return maddpg;
            case "QMIX":
                var qmix = new QMIXAgent<double>(new QMIXOptions<double>
                {
                    NumAgents = 2, StateSize = 3, ActionSize = 2, GlobalStateSize = 4, RnnHiddenDim = 8, MixingEmbedDim = 4,
                    BatchSize = 2, ReplayBufferSize = 4, Seed = 5
                });
                for (int episode = 0; episode < 2; episode++)
                    for (int t = 0; t < 3; t++)
                        qmix.StoreMultiAgentExperience([Values(3, t), Values(3, t + 20)],
                            [new Vector<double>([1.0, 0.0]), new Vector<double>([0.0, 1.0])],
                            Math.Cos(t), [Values(3, t + 1), Values(3, t + 21)], Values(4, t), Values(4, t + 1), t == 2);
                return qmix;
            default:
                throw new ArgumentOutOfRangeException(nameof(kind));
        }
    }

    [Theory]
    [InlineData("CQL")]
    [InlineData("IQL")]
    [InlineData("MADDPG")]
    [InlineData("QMIX")]
    public void ClonedAgentTrainsOnTheStoredExperience(string kind)
    {
        using var original = CreateFilled(kind);
        using var clone = (ReinforcementLearningAgentBase<double>)original.Clone();

        double expected = original.Train();
        double actual = clone.Train();

        Assert.NotEqual(0.0, expected);
        Assert.Equal(expected, actual, 12);
        var expectedWeights = original.GetParameters();
        var actualWeights = clone.GetParameters();
        Assert.Equal(expectedWeights.Length, actualWeights.Length);
        for (int i = 0; i < expectedWeights.Length; i++) Assert.Equal(expectedWeights[i], actualWeights[i], 12);
    }

    /// <summary>The networks of the off-policy agents changed, so a file from an earlier version is refused by name.</summary>
    [Fact]
    public void FileFromAnEarlierVersion_SaysToTrainAgain()
    {
        using var file = new System.IO.MemoryStream();
        using (var writer = new System.IO.BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(unchecked((int)0xA1D0A63F)); // the marker earlier versions wrote
            writer.Write(typeof(CQLAgent<double>).FullName ?? string.Empty);
            writer.Write(0);
        }

        var error = Assert.Throws<System.IO.InvalidDataException>(() => CreateFilled("CQL").Deserialize(file.ToArray()));
        Assert.Contains("Train the agent again", error.Message);
    }
}
