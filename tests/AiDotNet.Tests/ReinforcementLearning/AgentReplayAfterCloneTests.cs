using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.CQL;
using AiDotNet.ReinforcementLearning.Agents.IQL;
using AiDotNet.ReinforcementLearning.Agents.MADDPG;
using AiDotNet.ReinforcementLearning.Agents.QMIX;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// A cloned or reloaded agent carries the experience it had stored, so its next training step is the original's.
/// </summary>
public class AgentReplayAfterCloneTests
{
    private const int Transitions = 8;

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
