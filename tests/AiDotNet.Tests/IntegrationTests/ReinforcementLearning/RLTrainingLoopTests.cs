using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CheckpointManagement;
using AiDotNet.Configuration;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ReinforcementLearning;

/// <summary>What the builder's reinforcement learning run does with every option of <see cref="RLTrainingOptions{T}"/>.</summary>
public class RLTrainingLoopTests
{
    /// <summary>Walks through fixed observations, earning the step number unless a reward sequence is supplied.</summary>
    private sealed class ScriptedEnvironment(int length, bool truncates = false, double[]? rewards = null) : IEnvironment<double>
    {
        private int _rewardIndex;
        private int _step;

        public int ObservationSpaceDimension => 2;
        public int ActionSpaceSize => 2;
        public bool IsContinuousActionSpace => false;
        public List<int> Seeds { get; } = new();

        public Vector<double> Reset()
        {
            _step = 0;
            return Observation();
        }

        public (Vector<double> NextState, double Reward, bool Done, Dictionary<string, object> Info) Step(Vector<double> action)
        {
            _step++;
            bool done = _step >= length;
            var info = new Dictionary<string, object>();
            if (done && truncates) info[EnvironmentInfoKeys.Truncated] = true;
            return (Observation(), rewards is null ? _step : rewards[_rewardIndex++], done, info);
        }

        public void Seed(int seed) => Seeds.Add(seed);

        public void Close()
        {
        }

        private Vector<double> Observation() => new(new[] { 100.0 + 10.0 * _step, Math.Sin(_step) });
    }

    /// <summary>A DQN agent that notes what it is given.</summary>
    private sealed class RecordingAgent(DQNOptions<double> options) : DQNAgent<double>(options)
    {
        public List<(double Reward, bool Terminated, bool Truncated, Vector<double> State)> Stored { get; } = new();

        public override void StoreExperience(
            Vector<double> state, Vector<double> action, double reward, Vector<double> nextState, bool terminated, bool truncated)
        {
            Stored.Add((reward, terminated, truncated, state));
            base.StoreExperience(state, action, reward, nextState, terminated, truncated);
        }
    }

    private static DQNOptions<double> SmallDqn() => new()
    {
        StateSize = 2, ActionSize = 2, HiddenLayers = new List<int> { 8 }, LearningRate = 0.01, BatchSize = 4,
        ReplayBufferSize = 64, WarmupSteps = 4, TrainFrequency = 1, TargetUpdateFrequency = 5, EpsilonDecaySteps = 40, Seed = 7,
    };

    private static Task<AiModelResult<double, Vector<double>, Vector<double>>> Build(
        IFullModel<double, Vector<double>, Vector<double>> agent, RLTrainingOptions<double> options)
        => new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(options).ConfigureModel(agent).BuildAsync();

    [Theory]
    [InlineData(false, 10, false)] // The environment ends the episode.
    [InlineData(true, 10, true)]   // The environment's own time limit.
    [InlineData(false, 2, true)]   // The step cap of the training options.
    public async Task TimeLimits_AreToldApartFromRealEndings(bool environmentTruncates, int maxSteps, bool expectTruncated)
    {
        var agent = new RecordingAgent(SmallDqn());
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3, environmentTruncates), Episodes = 1, MaxStepsPerEpisode = maxSteps, LogFrequency = 0,
        });

        Assert.Equal(Math.Min(3, maxSteps), agent.Stored.Count);
        Assert.All(agent.Stored.Take(agent.Stored.Count - 1), s => Assert.False(s.Terminated || s.Truncated));
        var last = agent.Stored[agent.Stored.Count - 1];
        Assert.Equal(expectTruncated, last.Truncated);
        Assert.Equal(!expectTruncated, last.Terminated);
    }

    [Fact]
    public async Task RewardClipping_ChangesWhatTheAgentLearnsFrom_NotWhatIsReported()
    {
        var agent = new RecordingAgent(SmallDqn());
        double reported = 0.0;
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 1, LogFrequency = 0,
            RewardClipping = new RewardClippingConfig<double> { UseClipping = true, MinReward = -1.5, MaxReward = 1.5 },
            OnEpisodeComplete = m => reported = m.TotalReward,
        });

        Assert.Equal(new[] { 1.0, 1.5, 1.5 }, agent.Stored.Select(s => s.Reward));
        Assert.Equal(6.0, reported);
    }

    [Fact]
    public async Task RewardNormalization_DividesByTheDeviationOfTheDiscountedReturn()
    {
        var agent = new RecordingAgent(SmallDqn());
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 1, LogFrequency = 0, NormalizeRewards = true,
        });

        // Discounted returns with the agent's discount 0.99: 1, 2.99, 5.9601.
        double[] returns = { 1.0, 0.99 + 2.0, 0.99 * 2.99 + 3.0 };
        for (int i = 0; i < 3; i++)
        {
            var seen = returns.Take(i + 1).ToArray();
            double mean = seen.Average();
            double deviation = i == 0 ? 1.0 : Math.Sqrt(seen.Average(r => (r - mean) * (r - mean)) + 1e-8);
            Assert.Equal(Math.Min(10.0, (i + 1) / deviation), agent.Stored[i].Reward, 10);
        }
    }

    [Fact]
    public async Task ObservationNormalization_IsPartOfTheTrainedModel()
    {
        var agent = new RecordingAgent(SmallDqn());
        var result = await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(4), Episodes = 5, LogFrequency = 0, NormalizeObservations = true,
        });

        Assert.All(agent.Stored, s => Assert.All(s.State, value => Assert.InRange(value, -10.0, 10.0)));

        // Every episode shows the same five observations.
        var raw = Enumerable.Range(0, 5).Select(i => new[] { 100.0 + 10.0 * i, Math.Sin(i) }).ToArray();
        var scaled = new Vector<double>(2);
        for (int j = 0; j < 2; j++)
        {
            double mean = raw.Average(o => o[j]);
            scaled[j] = (raw[1][j] - mean) / Math.Sqrt(raw.Average(o => (o[j] - mean) * (o[j] - mean)) + 1e-8);
        }

        var expected = agent.Predict(scaled);
        var actual = result.Predict(new Vector<double>(raw[1]));
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 8);
    }

    [Fact]
    public async Task FacadeSaveLoad_RestoresFittedObservationNormalization()
    {
        using var agent = new DQNAgent<double>(SmallDqn());
        var trained = await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(4), Episodes = 3, LogFrequency = 0, NormalizeObservations = true,
        });
        var builder = new AiModelBuilder<double, Vector<double>, Vector<double>>();
        builder.ConfigureLicenseKey(new AiDotNet.Models.AiDotNetLicenseKey(
            AiDotNet.Tests.Helpers.LicenseTestSupport.ValidOfflineKey("rl-observations")));
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aimf");
        try
        {
#if NET471
            Assert.Throws<PlatformNotSupportedException>(() => builder.SaveModel(trained, path));
            Assert.False(File.Exists(path));
#else
            builder.SaveModel(trained, path);
            var loaded = builder.LoadModel(path);
            var raw = new Vector<double>(new[] { 110.0, Math.Sin(1) });
            Assert.NotNull(loaded.PreprocessingInfo);
            Assert.True(loaded.PreprocessingInfo.IsFitted);
            Assert.Equal(trained.PreprocessingInfo!.TransformFeatures(raw).ToArray(),
                loaded.PreprocessingInfo.TransformFeatures(raw).ToArray());
            Assert.Equal(trained.Predict(raw).ToArray(), loaded.Predict(raw).ToArray());
#endif
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public async Task Seed_ReachesTheEnvironment()
    {
        var environment = new ScriptedEnvironment(2);
        await Build(new DQNAgent<double>(SmallDqn()),
            new RLTrainingOptions<double> { Environment = environment, Episodes = 1, LogFrequency = 0, Seed = 31 });
        Assert.Equal(new[] { 31 }, environment.Seeds);
    }

    [Fact]
    public async Task Evaluation_RunsWhenDue_WithoutStoringExperience()
    {
        var agent = new RecordingAgent(SmallDqn());
        var evaluations = new List<double?>();
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 4, LogFrequency = 0,
            EvaluationConfig = new RLEvaluationConfig { EvaluateEveryEpisodes = 2, EvaluationEpisodes = 3 },
            OnEpisodeComplete = m => evaluations.Add(m.EvaluationReward),
        });

        Assert.Equal(new double?[] { null, 6.0, null, 6.0 }, evaluations);
        Assert.Equal(12, agent.Stored.Count);
    }

    [Theory]
    [InlineData(6.0, 100, 1)]  // The reward threshold is met at once.
    [InlineData(null, 3, 4)]   // Best in episode 1, then three episodes without improvement.
    public async Task EarlyStopping_EndsTheRun(double? threshold, int patience, int expectedEpisodes)
    {
        RLTrainingSummary<double>? summary = null;
        await Build(new DQNAgent<double>(SmallDqn()), new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 20, LogFrequency = 0,
            EarlyStoppingConfig = new RLEarlyStoppingConfig<double> { RewardThreshold = threshold, PatienceEpisodes = patience },
            OnTrainingComplete = s => summary = s,
        });

        Assert.NotNull(summary);
        Assert.True(summary.EarlyStopTriggered);
        Assert.Equal(expectedEpisodes, summary.TotalEpisodes);
    }

    [Theory]
    [InlineData(0.0, 4)]
    [InlineData(null, 6)]
    public async Task EvaluationStopping_WaitsForTheFirstBaseline(double? threshold, int expected)
    {
        RLTrainingSummary<double>? summary = null;
        await Build(new DQNAgent<double>(SmallDqn()), new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 12, LogFrequency = 0,
            EvaluationConfig = new RLEvaluationConfig { EvaluateEveryEpisodes = 4, EvaluationEpisodes = 1 },
            EarlyStoppingConfig = new RLEarlyStoppingConfig<double> { RewardThreshold = threshold, PatienceEpisodes = 2 },
            OnTrainingComplete = s => summary = s,
        });
        Assert.NotNull(summary);
        Assert.True(summary.EarlyStopTriggered);
        Assert.Equal(expected, summary.TotalEpisodes);
    }

    [Fact]
    public async Task ExplorationStrategyAndSchedule_AreRejectedTogether()
        => await Assert.ThrowsAsync<InvalidOperationException>(() => Build(new DQNAgent<double>(SmallDqn()), new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(2), Episodes = 1, LogFrequency = 0,
            ExplorationStrategy = new EpsilonGreedyExploration<double>(),
            ExplorationSchedule = new ExplorationScheduleConfig<double>(),
        }));

    [Fact]
    public async Task ResumedRun_EndsLikeAnUninterruptedOne()
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-rl-" + Guid.NewGuid().ToString("N"));
        try
        {
            RLTrainingOptions<double> Options(int episodes, bool checkpoints, List<double>? recent = null) => new()
            {
                Environment = new ScriptedEnvironment(5), Episodes = episodes, LogFrequency = 0, NormalizeObservations = true,
                NormalizeRewards = true,
                CheckpointConfig = checkpoints
                    ? new RLCheckpointConfig { CheckpointDirectory = directory, SaveEveryEpisodes = 2, KeepBestN = 1, SaveOnBestReward = false, ResumeFromLatest = true }
                    : null,
                OnEpisodeComplete = m => recent?.Add(m.AverageLoss),
            };

            var losses = new List<double>();
            var whole = await Build(new DQNAgent<double>(SmallDqn()), Options(8, checkpoints: false, losses));
            await Build(new DQNAgent<double>(SmallDqn()), Options(4, checkpoints: true));
            Assert.Empty(Directory.GetFiles(directory, "*.tmp*"));

            var resumedLosses = new List<double>();
            var resumed = await Build(new DQNAgent<double>(SmallDqn()), Options(8, checkpoints: true, resumedLosses));

            Assert.Equal(losses.Skip(4), resumedLosses);
            var state = new Vector<double>(new[] { 120.0, 0.5 });
            Assert.Equal(whole.Predict(state).ToArray(), resumed.Predict(state).ToArray());
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task Checkpoints_KeepTheBestAndTheNewest()
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-rl-" + Guid.NewGuid().ToString("N"));
        try
        {
            await Build(new DQNAgent<double>(SmallDqn()), new RLTrainingOptions<double>
            {
                Environment = new ScriptedEnvironment(3), Episodes = 6, LogFrequency = 0,
                CheckpointConfig = new RLCheckpointConfig { CheckpointDirectory = directory, SaveEveryEpisodes = 1, KeepBestN = 2 },
            });

            // Every episode earns the same, so the first two are the best and the sixth is the newest.
            var kept = new AiDotNet.CheckpointManagement.CheckpointManager<double, Vector<double>, Vector<double>>(directory).ListCheckpoints();
            Assert.Equal(new[] { 1, 2, 6 }, kept.Select(c => c.Epoch).OrderBy(e => e));
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 2)]
    [InlineData(2, 2)]
    public async Task CheckpointRetention_UsesTheImprovementMetric(int evaluateEvery, int bestEpisode)
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-rl-" + Guid.NewGuid().ToString("N"));
        try
        {
            // Training averages fall from 100 to 50.5 to 50.33. Evaluation peaks at episode two.
            double[] rewards = evaluateEvery switch
            {
                1 => [100, 1, 1, 100, 50, 0],
                2 => [100, 1, 100, 50],
                _ => [100, 1, 50],
            };
            await Build(new DQNAgent<double>(SmallDqn()), new RLTrainingOptions<double>
            {
                Environment = new ScriptedEnvironment(1, rewards: rewards), Episodes = 3, LogFrequency = 0,
                EvaluationConfig = evaluateEvery == 0 ? null : new RLEvaluationConfig
                {
                    EvaluateEveryEpisodes = evaluateEvery, EvaluationEpisodes = 1,
                },
                CheckpointConfig = new RLCheckpointConfig { CheckpointDirectory = directory, SaveEveryEpisodes = 1, KeepBestN = 1 },
            });

            var kept = new CheckpointManager<double, Vector<double>, Vector<double>>(directory).ListCheckpoints();
            Assert.Equal(new[] { bestEpisode, 3 }, kept.Select(c => c.Epoch).OrderBy(e => e));
            var best = kept.Single(c => c.Epoch == bestEpisode);
            Assert.Equal(evaluateEvery == 0 ? 100.0 : 50.5, best.Metrics["AverageReward"]);
            if (evaluateEvery != 0) Assert.Equal(100.0, best.Metrics["EvaluationReward"]);
            if (evaluateEvery != 1) Assert.DoesNotContain("EvaluationReward", kept.Single(c => c.Epoch == 3).Metrics.Keys);
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RepeatedResumes_KeepTheBestAndNewestIncludingLegacySaves(bool legacy)
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-rl-" + Guid.NewGuid().ToString("N"));
        try
        {
            for (int episode = 1; episode <= 5; episode++)
            {
                await Build(new DQNAgent<double>(SmallDqn()), new RLTrainingOptions<double>
                {
                    Environment = new ScriptedEnvironment(1), Episodes = episode, LogFrequency = 0,
                    CheckpointConfig = new RLCheckpointConfig
                    {
                        CheckpointDirectory = directory, SaveEveryEpisodes = 1, KeepBestN = 1, ResumeFromLatest = true,
                    },
                });
                var kept = new CheckpointManager<double, Vector<double>, Vector<double>>(directory).ListCheckpoints();
                Assert.Equal(new[] { 1, episode }.Distinct(), kept.Select(c => c.Epoch).OrderBy(e => e));
                if (legacy && episode == 1)
                {
                    // Version one had the same training payload without a run ID or a list of prior saves.
                    string path = kept.Single().FilePath + ".train";
                    byte[] bytes = File.ReadAllBytes(path);
                    Assert.Equal(2, BitConverter.ToInt32(bytes, 0));
                    Assert.Equal(0, BitConverter.ToInt32(bytes, bytes.Length - sizeof(int)));
                    File.WriteAllBytes(path, BitConverter.GetBytes(1).Concat(bytes.Skip(20).Take(bytes.Length - 24)).ToArray());
                }
            }
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task Resume_DoesNotClaimAListedCheckpointFromAnotherRun()
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet-rl-" + Guid.NewGuid().ToString("N"));
        try
        {
            RLTrainingOptions<double> Options(int episodes, bool resume, params double[] rewards) => new()
            {
                Environment = new ScriptedEnvironment(1, rewards: rewards), Episodes = episodes, LogFrequency = 0,
                CheckpointConfig = new RLCheckpointConfig
                {
                    CheckpointDirectory = directory, SaveEveryEpisodes = 1, KeepBestN = 1, ResumeFromLatest = resume,
                },
            };

            await Build(new DQNAgent<double>(SmallDqn()), Options(1, false, 1));
            var foreign = new CheckpointManager<double, Vector<double>, Vector<double>>(directory).ListCheckpoints().Single();
            await Build(new DQNAgent<double>(SmallDqn()), Options(2, false, 5, 5));
            var latest = new CheckpointManager<double, Vector<double>, Vector<double>>(directory).ListCheckpoints().Single(c => c.Epoch == 2);

            // Corrupt the sole prior ID in the latest sidecar. The referenced run must independently confirm ownership.
            string path = latest.FilePath + ".train";
            byte[] bytes = File.ReadAllBytes(path);
            Assert.Equal(1, BitConverter.ToInt32(bytes, bytes.Length - 20));
            Guid.Parse(foreign.CheckpointId).ToByteArray().CopyTo(bytes, bytes.Length - 16);
            File.WriteAllBytes(path, bytes);
            await Build(new DQNAgent<double>(SmallDqn()), Options(3, true, 100));

            var kept = new CheckpointManager<double, Vector<double>, Vector<double>>(directory).ListCheckpoints();
            Assert.Contains(kept, c => c.CheckpointId == foreign.CheckpointId);
            Assert.DoesNotContain(kept, c => c.CheckpointId == latest.CheckpointId);
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task WithoutACheckpointOption_NothingIsWritten()
    {
        string before = Directory.GetCurrentDirectory();
        var existing = Directory.GetFileSystemEntries(before).Length;
        var checkpoints = Path.Combine(before, "checkpoints");
        var snapshot = Snapshot();
        await Build(new DQNAgent<double>(SmallDqn()),
            new RLTrainingOptions<double> { Environment = new ScriptedEnvironment(3), Episodes = 3, LogFrequency = 0 });
        Assert.Equal(existing, Directory.GetFileSystemEntries(before).Length);
        var after = Snapshot();
        Assert.Equal(snapshot.Keys.OrderBy(path => path), after.Keys.OrderBy(path => path));
        foreach (var file in snapshot) Assert.Equal(file.Value, after[file.Key]);

        Dictionary<string, byte[]> Snapshot() => Directory.Exists(checkpoints)
            ? Directory.EnumerateFileSystemEntries(checkpoints, "*", SearchOption.AllDirectories)
                .ToDictionary(path => path, path => Directory.Exists(path) ? Array.Empty<byte>() : File.ReadAllBytes(path))
            : new Dictionary<string, byte[]>();
    }
}
