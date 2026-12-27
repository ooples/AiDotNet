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
using AiDotNet.ReinforcementLearning.Agents.A3C;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Agents.REINFORCE;
using AiDotNet.ReinforcementLearning.Agents.TRPO;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.ReinforcementLearning.Training;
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

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)] // The only episode has ended, and an evaluation without end follows
    public async Task ACancelledBuild_EndsTheTrainingAtTheNextStep(bool whileEvaluating)
    {
        using var source = new System.Threading.CancellationTokenSource();
        int steps = 0;
        bool completed = false;
        var options = new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(whileEvaluating ? 5 : int.MaxValue),
            Episodes = int.MaxValue, MaxStepsPerEpisode = int.MaxValue, LogFrequency = 0,
            EvaluationConfig = whileEvaluating
                ? new RLEvaluationConfig { EvaluateEveryEpisodes = 1, EvaluationEpisodes = int.MaxValue }
                : null,
            OnStepComplete = _ =>
            {
                if (++steps != 5) return;
                if (whileEvaluating) source.CancelAfter(100);
                else source.Cancel();
            },
            OnTrainingComplete = _ => completed = true,
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Task.Run(() =>
            new AiModelBuilder<double, Vector<double>, Vector<double>>()
                .ConfigureReinforcementLearning(options).ConfigureModel(new RecordingAgent(SmallDqn())).BuildAsync(source.Token)));

        Assert.Equal(5, steps);
        Assert.False(completed);
    }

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

    /// <summary>A REINFORCE agent that notes after how many steps it was asked to learn.</summary>
    private sealed class RecordingReinforce(REINFORCEOptions<double> options) : REINFORCEAgent<double>(options)
    {
        public int Steps { get; set; }
        public List<int> LearnedAfter { get; } = new();

        public override double Train()
        {
            LearnedAfter.Add(Steps + 1);
            return base.Train();
        }
    }

    /// <summary>An A3C agent that notes after how many steps it was asked to learn.</summary>
    private sealed class RecordingA3C(A3COptions<double> options) : A3CAgent<double>(options)
    {
        public int Steps { get; set; }
        public List<int> LearnedAfter { get; } = new();

        public override double Train()
        {
            LearnedAfter.Add(Steps + 1);
            return base.Train();
        }
    }

    /// <summary>Plays a few short episodes of cart and pole and returns, for every step, the episode it belongs to.</summary>
    private static async Task<List<int>> Play(IFullModel<double, Vector<double>, Vector<double>> agent, Action afterStep)
    {
        var episodes = new List<int>();
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new CartPoleEnvironment<double>(500, 3), Episodes = 6, MaxStepsPerEpisode = 12, LogFrequency = 0,
            OnStepComplete = step =>
            {
                episodes.Add(step.Episode);
                afterStep();
            },
        });
        return episodes;
    }

    private static bool EndsEpisode(List<int> episodes, int step) => step == episodes.Count - 1 || episodes[step + 1] != episodes[step];

    /// <summary>REINFORCE learns from the return of a whole episode (Sutton and Barto 2018, Sec. 13.3), so only when one has ended.</summary>
    [Fact]
    public async Task Reinforce_LearnsOnceForEachEpisode()
    {
        using var agent = new RecordingReinforce(new REINFORCEOptions<double> { StateSize = 4, ActionSize = 2, HiddenLayers = new List<int> { 8 }, Seed = 7 });
        var episodes = await Play(agent, () => agent.Steps++);

        Assert.Equal(6, agent.LearnedAfter.Count);
        Assert.Equal(Enumerable.Range(0, episodes.Count).Where(step => EndsEpisode(episodes, step)).Select(step => step + 1), agent.LearnedAfter);
    }

    /// <summary>A3C learns after t_max steps or at the end of the episode (Mnih et al. 2016, Algorithm S3).</summary>
    [Fact]
    public async Task A3C_LearnsAfterTMaxStepsOrAtTheEndOfTheEpisode()
    {
        using var agent = new RecordingA3C(new A3COptions<double>
        {
            StateSize = 4, ActionSize = 2, TMax = 5, PolicyHiddenLayers = new List<int> { 8 }, ValueHiddenLayers = new List<int> { 8 }, Seed = 7,
        });
        var episodes = await Play(agent, () => agent.Steps++);

        var expected = new List<int>();
        for (int step = 0, collected = 0; step < episodes.Count; step++)
        {
            if (++collected < 5 && !EndsEpisode(episodes, step)) continue;
            expected.Add(step + 1);
            collected = 0;
        }
        Assert.Equal(expected, agent.LearnedAfter);
    }

    /// <summary>TRPO learns from a full batch played by one policy (Schulman et al. 2015, Algorithm 1), and from each batch once.</summary>
    [Fact]
    public async Task Trpo_LearnsOnceForEachFullRollout()
    {
        using var agent = new TRPOAgent<double>(new TRPOOptions<double>
        {
            StateSize = 4, ActionSize = 2, StepsPerUpdate = 16, PolicyHiddenLayers = new List<int> { 8 }, ValueHiddenLayers = new List<int> { 8 }, Seed = 7,
        });
        var episodes = await Play(agent, () => { });

        Assert.True(episodes.Count >= 32, $"only {episodes.Count} steps");
        Assert.Equal((double)(episodes.Count / 16), agent.GetMetrics()["updates"]);
        Assert.Equal((double)(episodes.Count % 16), agent.GetMetrics()["buffer_size"]);
    }

    /// <summary>The result of a rollout that was learned from as it became full is reported once, and its steps are not used again.</summary>
    [Fact]
    public void Trpo_ReportsAFullRolloutOnce()
    {
        using var agent = new TRPOAgent<double>(new TRPOOptions<double>
        {
            StateSize = 2, ActionSize = 2, StepsPerUpdate = 8, PolicyHiddenLayers = new List<int> { 8 }, ValueHiddenLayers = new List<int> { 8 }, Seed = 7,
        });
        for (int i = 0; i < 8; i++)
        {
            var state = new Vector<double>(new[] { Math.Sin(i), Math.Cos(i) });
            agent.StoreExperience(state, agent.SelectAction(state), i % 3, state, done: true);
        }

        Assert.Equal(agent.GetMetrics()["surrogate_improvement"], agent.Train());
        Assert.Equal(0.0, agent.Train());
        Assert.Equal(1.0, agent.GetMetrics()["updates"]);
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
    public async Task ObservationLimits_DivideWhatTheAgentSees_AndBelongToTheTrainedModel()
    {
        var agent = new RecordingAgent(SmallDqn());
        var result = await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(4), Episodes = 3, LogFrequency = 0, ObservationLimits = new[] { 200.0, 0.5 },
        });

        Assert.Equal(12, agent.Stored.Count);
        for (int i = 0; i < agent.Stored.Count; i++)
        {
            Assert.Equal((100.0 + 10.0 * (i % 4)) / 200.0, agent.Stored[i].State[0], 12);
            Assert.Equal(Math.Sin(i % 4) / 0.5, agent.Stored[i].State[1], 12);
        }

        var expected = agent.Predict(new Vector<double>(new[] { 0.6, 1.4 }));
        Assert.Equal(expected.ToArray(), result.Predict(new Vector<double>(new[] { 120.0, 0.7 })).ToArray());
    }

    [Fact]
    public async Task RewardScale_ChangesWhatTheAgentLearnsFrom_NotWhatIsReported()
    {
        var agent = new RecordingAgent(SmallDqn());
        var reported = new List<double>();
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 1, LogFrequency = 0, RewardScale = 0.1,
            OnEpisodeComplete = m => reported.Add(m.TotalReward),
        });

        Assert.Equal(6.0, Assert.Single(reported));
        for (int i = 0; i < 3; i++) Assert.Equal(0.1 * (i + 1), agent.Stored[i].Reward, 12);
    }

    [Fact]
    public async Task OptionsThatCannotWork_AreRejected()
    {
        var errors = new List<string>();
        async Task Rejects(Action<RLTrainingOptions<double>> set)
        {
            var options = new RLTrainingOptions<double> { Environment = new ScriptedEnvironment(3), Episodes = 1, LogFrequency = 0 };
            set(options);
            errors.Add((await Assert.ThrowsAnyAsync<ArgumentException>(() => Build(new DQNAgent<double>(SmallDqn()), options))).Message);
        }

        await Rejects(o => o.ObservationLimits = new[] { 1.0, 1.0, 1.0 });
        Assert.Contains("3 values", errors[0]);
        Assert.Contains("observes 2", errors[0]);
        foreach (double bad in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
        {
            await Rejects(o => o.ObservationLimits = new[] { 1.0, bad });
            await Rejects(o => o.RewardScale = bad);
        }

        await Rejects(o => { o.ObservationLimits = new[] { 1.0, 1.0 }; o.NormalizeObservations = true; });
        await Rejects(o => { o.RewardScale = 0.1; o.NormalizeRewards = true; });
        await Rejects(o => o.KeepBestPolicy = true);
    }

    /// <summary>The scaling is saved with the model: a loaded one takes raw observations too.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ObservationScaling_SurvivesSavingAndLoading(bool fixedLimits)
    {
        var agent = new DQNAgent<double>(SmallDqn());
        var trained = await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(4), Episodes = 5, LogFrequency = 0,
            ObservationLimits = fixedLimits ? new[] { 200.0, 0.5 } : null, NormalizeObservations = !fixedLimits,
        });
        var loaded = new AiModelBuilder<double, Vector<double>, Vector<double>>().DeserializeModel(trained.Serialize());

        var random = new Random(3);
        for (int i = 0; i < 200; i++)
        {
            var raw = new Vector<double>(new[] { 90.0 + 60.0 * random.NextDouble(), 2.0 * random.NextDouble() - 1.0 });
            Assert.Equal(trained.Predict(raw).ToArray(), loaded.Predict(raw).ToArray());
        }
    }

    /// <summary>Pays less in every episode, whatever the agent does.</summary>
    private sealed class DecliningEnvironment : IEnvironment<double>
    {
        private int _episodes;
        private int _step;

        public int ObservationSpaceDimension => 2;
        public int ActionSpaceSize => 2;
        public bool IsContinuousActionSpace => false;

        public Vector<double> Reset()
        {
            _episodes++;
            _step = 0;
            return new Vector<double>(new[] { 1.0, 0.0 });
        }

        public (Vector<double> NextState, double Reward, bool Done, Dictionary<string, object> Info) Step(Vector<double> action)
        {
            _step++;
            return (new Vector<double>(new[] { 1.0, _step }), 100.0 - _episodes, _step >= 5, new Dictionary<string, object>());
        }

        public void Seed(int seed)
        {
        }

        public void Close()
        {
        }
    }

    [Theory]
    [InlineData(true, 2)]
    [InlineData(false, 6)]
    public async Task KeepBestPolicy_ReturnsTheAgentOfTheBestEvaluation_WithItsStatistics(bool keep, int expectedEpisode)
    {
        var agent = new DQNAgent<double>(SmallDqn());
        var probe = new Vector<double>(new[] { 1.5, -0.5 });
        var predictions = new Dictionary<int, double[]>();
        var counts = new Dictionary<int, long>();
        var trained = await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new DecliningEnvironment(), Episodes = 6, LogFrequency = 0, KeepBestPolicy = keep, NormalizeObservations = true,
            EvaluationConfig = new RLEvaluationConfig { EvaluateEveryEpisodes = 2, EvaluationEpisodes = 1 },
            OnEpisodeComplete = m =>
            {
                var statistics = agent.Scaling?.Observations ?? throw new InvalidOperationException("The agent holds no statistics.");
                counts[m.Episode] = statistics.Count;
                var normalizer = new ObservationNormalizer<double>();
                normalizer.Follow(statistics);
                predictions[m.Episode] = agent.Predict(normalizer.Transform(probe)).ToArray();
            },
        });

        Assert.True(counts[2] < counts[6]);
        Assert.Equal(counts[expectedEpisode], agent.Scaling?.Observations.Count);
        Assert.Equal(predictions[expectedEpisode], trained.Predict(probe).ToArray());
    }

    /// <summary>
    /// Training that goes on after saving and loading uses the scaling and the statistics of the earlier training, though
    /// its options name none, and ends like training that goes on without the detour.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ContinuedTraining_GoesOnWithTheScalingOfTheAgent(bool fixedLimits)
    {
        RLTrainingOptions<double> Options(bool scaled) => new()
        {
            Environment = new ScriptedEnvironment(5), Episodes = 4, LogFrequency = 0,
            NormalizeObservations = scaled && !fixedLimits, NormalizeRewards = scaled && !fixedLimits,
            ObservationLimits = scaled && fixedLimits ? new[] { 200.0, 0.5 } : null, RewardScale = scaled && fixedLimits ? 0.1 : 1.0,
        };
        var agent = new DQNAgent<double>(SmallDqn());
        await Build(agent, Options(scaled: true));
        var loaded = new DQNAgent<double>(SmallDqn());
        loaded.Deserialize(agent.Serialize());

        var whole = await Build(agent, Options(scaled: false));
        var continued = await Build(loaded, Options(scaled: false));

        var scaling = loaded.Scaling ?? throw new InvalidOperationException("The loaded agent holds no scaling.");
        Assert.Equal(fixedLimits ? 0.1 : 1.0, scaling.RewardScale);
        Assert.Equal(!fixedLimits, scaling.NormalizesRewards);
        // Every episode shows its first observation and the five that follow.
        Assert.Equal(fixedLimits ? 0L : 48L, scaling.Observations.Count);
        var raw = new Vector<double>(new[] { 120.0, 0.5 });
        Assert.Equal(whole.Predict(raw).ToArray(), continued.Predict(raw).ToArray());
        // The agent alone sees the raw values unscaled, which changes its choice in some states.
        var random = new Random(3);
        Assert.Contains(Enumerable.Range(0, 200).Select(_ => new Vector<double>(new[] { 90.0 + 60.0 * random.NextDouble(), 2.0 * random.NextDouble() - 1.0 })),
            state => !continued.Predict(state).ToArray().SequenceEqual(loaded.Predict(state).ToArray()));
    }

    /// <summary>An agent saved without its stored experience trains on from an empty buffer, and the result says so.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ContinuedTraining_ReportsAReplayBufferThatWasNotSaved(bool saved)
    {
        RLTrainingOptions<double> Options() => new() { Environment = new ScriptedEnvironment(5), Episodes = 3, LogFrequency = 0 };
        var options = SmallDqn();
        options.SaveReplayBuffer = saved;
        var agent = new DQNAgent<double>(options);
        var first = await Build(agent, Options());
        Assert.DoesNotContain(first.TrainingNotices, notice => notice.Contains("SaveReplayBuffer"));

        // The reader has experience of its own, which must not be mixed with the loaded agent.
        var loaded = new DQNAgent<double>(SmallDqn());
        await Build(loaded, Options());
        loaded.Deserialize(agent.Serialize());
        Assert.Equal(saved ? 15.0 : 0.0, loaded.GetMetrics()["ReplayBufferSize"]);

        var result = await Build(loaded, Options());

        Assert.Equal(saved ? 0 : 1, result.TrainingNotices.Count(notice => notice.Contains("SaveReplayBuffer")));
        Assert.Equal(saved ? 30.0 : 15.0, loaded.GetMetrics()["ReplayBufferSize"]);
    }

    [Fact]
    public async Task AnotherObservationScaling_IsRefusedForATrainedAgent()
    {
        var agent = new DQNAgent<double>(SmallDqn());
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 1, LogFrequency = 0, NormalizeObservations = true,
        });

        await Assert.ThrowsAsync<InvalidOperationException>(() => Build(agent, new RLTrainingOptions<double>
        {
            Environment = new ScriptedEnvironment(3), Episodes = 1, LogFrequency = 0, ObservationLimits = new[] { 200.0, 0.5 },
        }));
    }

    [Theory]
    [InlineData(true, 2)]
    [InlineData(false, 6)]
    public async Task KeepBestPolicy_ReturnsTheAgentOfTheBestEvaluation(bool keep, int expectedEpisode)
    {
        var agent = new DQNAgent<double>(SmallDqn());
        var weights = new Dictionary<int, double[]>();
        await Build(agent, new RLTrainingOptions<double>
        {
            Environment = new DecliningEnvironment(), Episodes = 6, LogFrequency = 0, KeepBestPolicy = keep,
            EvaluationConfig = new RLEvaluationConfig { EvaluateEveryEpisodes = 2, EvaluationEpisodes = 1 },
            OnEpisodeComplete = m => weights[m.Episode] = agent.GetParameters().ToArray(),
        });

        Assert.NotEqual(weights[2], weights[6]);
        Assert.Equal(weights[expectedEpisode], agent.GetParameters().ToArray());
    }

    /// <summary>
    /// DQN with rl-baselines3-zoo's schedule for CartPole (256 steps, then 128 updates) must hold the pole for at least 475
    /// steps on average, Gymnasium's threshold for CartPole-v1, over 100 episodes it has not seen.
    /// </summary>
    [Fact]
    public async Task Dqn_SolvesCartPole()
    {
        var options = new DQNOptions<double>
        {
            StateSize = 4, ActionSize = 2, HiddenLayers = new List<int> { 32, 32 }, BatchSize = 64, ReplayBufferSize = 50000,
            WarmupSteps = 1024, TrainFrequency = 256, GradientSteps = 128, TargetUpdateFrequency = 256, SumLossOverBatch = false,
            EpsilonStart = 1.0, EpsilonEnd = 0.05, EpsilonDecay = 0.9996, DiscountFactor = 0.99, Seed = 23,
            OptimizerFactory = () => new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.0023, UseAdaptiveLearningRate = false }),
        };
        var result = await Build(new DQNAgent<double>(options), new RLTrainingOptions<double>
        {
            Environment = new CartPoleEnvironment<double>(500), Episodes = 600, MaxStepsPerEpisode = 500, Seed = 23, LogFrequency = 0,
            ObservationLimits = new[] { 2.4, 3.0, Math.PI / 15.0, 3.0 }, RewardScale = 0.1, KeepBestPolicy = true,
            EvaluationConfig = new RLEvaluationConfig { EvaluateEveryEpisodes = 5, EvaluationEpisodes = 20 },
            EarlyStoppingConfig = new RLEarlyStoppingConfig<double> { RewardThreshold = 495.0, PatienceEpisodes = 600 },
        });

        // The loaded model plays one episode on raw observations exactly like the trained one, using both actions.
        // A file cannot hold the function that makes the optimizer, so the agent for the load comes from code.
        AiModelResult<double, Vector<double>, Vector<double>> loaded;
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".model");
        try
        {
            File.WriteAllBytes(path, result.Serialize());
            loaded = AiModelResult<double, Vector<double>, Vector<double>>.LoadModel(path, _ => new DQNAgent<double>(options));
        }
        finally
        {
            File.Delete(path);
        }

        var actions = new HashSet<double>();
        var world = new CartPoleEnvironment<double>(500, 4_000_000);
        var seen = world.Reset();
        for (bool done = false; !done;)
        {
            var action = result.Predict(seen);
            Assert.Equal(action.ToArray(), loaded.Predict(seen).ToArray());
            actions.Add(action[0]);
            (seen, _, done, _) = world.Step(action);
        }

        Assert.Equal(2, actions.Count);

        int steps = 0;
        for (int episode = 0; episode < 100; episode++)
        {
            var environment = new CartPoleEnvironment<double>(500, 5_000_000 + episode);
            var state = environment.Reset();
            for (bool done = false; !done; steps++) (state, _, done, _) = environment.Step(result.Predict(state));
        }

        Assert.True(steps / 100.0 >= 475.0, $"mean of {steps / 100.0} steps");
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
        string key = AiDotNet.Tests.Helpers.LicenseTestSupport.ValidOfflineKey("rl-observations");
        builder.ConfigureLicenseKey(new AiDotNet.Models.AiDotNetLicenseKey(key));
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

            // The agent alone would act on raw observations.
            foreach (Action load in new Action[]
            {
                () => AiDotNet.Helpers.ModelLoader.Load<double>(path, key),
                () => AiDotNet.Helpers.ModelLoader.LoadFromBytes<double>(File.ReadAllBytes(path), key),
            })
                Assert.Contains("AiModelBuilder.LoadModel", Assert.Throws<InvalidOperationException>(load).Message);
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
