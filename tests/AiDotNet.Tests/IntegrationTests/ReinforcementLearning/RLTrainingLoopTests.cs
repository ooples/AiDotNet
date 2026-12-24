using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Agents.SAC;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.ReinforcementLearning.Training;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Serialization;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ReinforcementLearning;

/// <summary>What the builder's reinforcement learning run does with every option of <see cref="RLTrainingOptions{T}"/>.</summary>
public class RLTrainingLoopTests
{
    /// <summary>Walks through fixed observations; every action earns <c>step</c> as its reward.</summary>
    private sealed class ScriptedEnvironment(int length, bool truncates = false) : IEnvironment<double>
    {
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
            return (Observation(), _step, done, info);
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

#if NET10_0_OR_GREATER
    public enum SavedAgent { Dqn, Sac }

    // Sizes and settings other than the defaults: loading creates the agent before it reads its state.
    private static IFullModel<double, Vector<double>, Vector<double>> NewSavedAgent(SavedAgent kind) => kind == SavedAgent.Dqn
        ? new DQNAgent<double>(new DQNOptions<double>
        {
            StateSize = 3, ActionSize = 5, HiddenLayers = new List<int> { 8, 6 }, LearningRate = 0.02, DiscountFactor = 0.9,
            BatchSize = 4, ReplayBufferSize = 16, WarmupSteps = 4, TrainFrequency = 1, TargetUpdateFrequency = 5, Seed = 7,
            LossFunction = new AiDotNet.LossFunctions.HuberLoss<double>(0.05),
        })
        : new SACAgent<double>(new SACOptions<double>
        {
            StateSize = 3, ActionSize = 2, PolicyHiddenLayers = new List<int> { 8, 6 }, QHiddenLayers = new List<int> { 7 },
            DiscountFactor = 0.9, BatchSize = 4, ReplayBufferSize = 16, WarmupSteps = 4, Seed = 7,
            QLossFunction = new AiDotNet.LossFunctions.HuberLoss<double>(0.05),
        });

    private static RLTrainingOptions<double> SavedAgentTraining(SavedAgent kind, bool scaled) => new()
    {
        Environment = new ThreeValueEnvironment(kind == SavedAgent.Dqn ? 5 : 2, kind == SavedAgent.Sac), Episodes = 6, LogFrequency = 0,
        NormalizeObservations = scaled, RewardScale = scaled ? 0.1 : 1.0,
    };

    /// <summary>
    /// A trained agent gives the same actions for raw observations after loading in a new process, whichever way it was saved
    /// and is opened, and training that goes on from the file ends like training that goes on without it.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData(SavedAgent.Dqn, true)]
    [InlineData(SavedAgent.Dqn, false)]
    [InlineData(SavedAgent.Sac, true)]
    [InlineData(SavedAgent.Sac, false)]
    public async Task SavedAgent_ActsTheSameInANewProcess_AndTrainsOn(SavedAgent kind, bool savedByBuilder)
    {
        var agent = NewSavedAgent(kind);
        var trained = await Build(agent, SavedAgentTraining(kind, scaled: true));
        var random = new Random(3);
        var rows = Enumerable.Range(0, 20)
            .Select(_ => new[] { 500.0 + 40.0 * random.NextDouble(), random.NextDouble() - 0.5, 0.01 * random.NextDouble() }).ToArray();
        double[] Actions(IFullModel<double, Vector<double>, Vector<double>> model)
            => rows.SelectMany(row => model.Predict(new Vector<double>(row)).ToArray()).ToArray();
        double[] Weights(IFullModel<double, Vector<double>, Vector<double>> model)
            => ((DeepReinforcementLearningAgentBase<double>)model).GetParameters().ToArray();
        var expected = Actions(trained);
        // A discrete agent answers with the chosen action, which can be the right one without the scaling, too.
        if (kind == SavedAgent.Sac) Assert.NotEqual(expected, Actions(agent));

        string path = Path.Combine(Path.GetTempPath(), $"aidnrl-{Guid.NewGuid():N}.model");
        try
        {
            if (savedByBuilder) new AiModelBuilder<double, Vector<double>, Vector<double>>().SaveModel(trained, path);
            else trained.SaveModel(path);

            foreach (bool throughBuilder in new[] { true, false })
                Assert.Equal(expected, await SavedModelProcess.PredictAsync(path, throughBuilder, SavedModelProcess.InputKind.Vector, rows));

            var loaded = new AiModelBuilder<double, Vector<double>, Vector<double>>().LoadModel(path);
            var continuedAgent = loaded.Model ?? throw new InvalidOperationException("The file held no agent.");
            var whole = await Build(agent, SavedAgentTraining(kind, scaled: false));
            var continued = await Build(continuedAgent, SavedAgentTraining(kind, scaled: false));
            Assert.Equal(Actions(whole), Actions(continued));
            Assert.Equal(Weights(agent), Weights(continuedAgent));
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Three observed values of very different size, moving at random.</summary>
    private sealed class ThreeValueEnvironment(int actions, bool continuous) : IEnvironment<double>
    {
        private readonly Random _random = new(11);
        private int _step;

        public int ObservationSpaceDimension => 3;
        public int ActionSpaceSize => actions;
        public bool IsContinuousActionSpace => continuous;

        public Vector<double> Reset()
        {
            _step = 0;
            return Observation();
        }

        public (Vector<double> NextState, double Reward, bool Done, Dictionary<string, object> Info) Step(Vector<double> action)
        {
            _step++;
            return (Observation(), 10.0 * action[0] - _step, _step >= 6, new Dictionary<string, object>());
        }

        public void Seed(int seed)
        {
        }

        public void Close()
        {
        }

        private Vector<double> Observation()
            => new(new[] { 500.0 + 40.0 * _random.NextDouble(), _random.NextDouble() - 0.5, 0.01 * _random.NextDouble() });
    }
#endif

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
        Assert.NotEqual(continued.Predict(raw).ToArray(), loaded.Predict(raw).ToArray());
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
        var loaded = new AiModelBuilder<double, Vector<double>, Vector<double>>().DeserializeModel(result.Serialize());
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

    [Fact]
    public async Task WithoutACheckpointOption_NothingIsWritten()
    {
        string before = Directory.GetCurrentDirectory();
        var existing = Directory.GetFileSystemEntries(before).Length;
        await Build(new DQNAgent<double>(SmallDqn()),
            new RLTrainingOptions<double> { Environment = new ScriptedEnvironment(3), Episodes = 3, LogFrequency = 0 });
        Assert.Equal(existing, Directory.GetFileSystemEntries(before).Length);
    }
}
