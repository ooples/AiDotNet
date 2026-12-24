using AiDotNet.CheckpointManagement;
using AiDotNet.Configuration;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.ReinforcementLearning.IntrinsicMotivation;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.ReinforcementLearning.RewardShaping;

namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>What a training run hands back besides the trained agent.</summary>
/// <param name="Summary">The run's totals.</param>
/// <param name="Normalizer">The observation scaling the agent was trained with, or null.</param>
/// <param name="MeanIntrinsicReward">The mean curiosity bonus, or null without curiosity.</param>
internal sealed record RLTrainingResult<T>(RLTrainingSummary<T> Summary, ObservationNormalizer<T>? Normalizer, double? MeanIntrinsicReward);

/// <summary>
/// Trains an agent in an environment: it plays episodes, stores every transition, and asks the agent to learn when the
/// agent's <see cref="LearningSchedule"/> says so.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class RLTrainingLoop<T>
{
    private const string RewardMetric = "AverageReward";
    private const int RecentWindow = 100;
    private const string EvaluationMetric = "EvaluationReward";
    private const int TrainingStateVersion = 3;
    private const int GuidBytes = 16;
    private const double RewardLimit = 10.0;
    private const double RewardEpsilon = 1e-8;

    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly RLTrainingOptions<T> _options;
    private readonly IEnvironment<T> _environment;
    private readonly IRLAgent<T> _agent;
    private readonly ReinforcementLearningAgentBase<T>? _ownAgent;
    private readonly IActionValueProvider<T>? _actionValues;
    private readonly IExplorationStrategy<T>? _exploration;
    private readonly Random? _explorationRandom;
    private readonly IIntrinsicRewardModule<T>? _curiosity;
    private readonly double _curiosityWeight;
    private readonly PotentialBasedRewardShaper<T>? _shaper;
    private readonly CheckpointManager<T, Vector<T>, Vector<T>>? _checkpoints;
    private readonly Action<string>? _log;

    private readonly RunningMoments _observations = new();
    private readonly RunningMoments _returns = new();
    private readonly ObservationNormalizer<T>? _normalizer;
    private readonly bool _normalizesObservations;
    private readonly double[]? _observationLimits;
    private readonly bool _normalizesRewards;
    private readonly double _rewardScale;
    private readonly RunningMoments _bestObservations = new();
    private readonly LearningSchedule _schedule;
    private readonly object _gate = new();
    private readonly IParallelAgent<T>? _parallel;
    private double _curiositySum;
    private long _curiosityCount;
    private bool _stopped;

    private readonly List<double> _rewards = new();
    private readonly List<double> _recentLosses = new();
    private double _lossSum;
    private long _lossCount;
    private readonly List<string> _savedHere = new();
    private Guid _runId = Guid.NewGuid();
    private int _episode;
    private int _steps;
    private double _best = double.NegativeInfinity;
    private int _bestEpisode;
    private double _bestPolicyScore = double.NegativeInfinity;
    private byte[]? _bestPolicy;
    private Player? _player;

    internal RLTrainingLoop(
        RLTrainingOptions<T> options, IRLAgent<T> agent, IExplorationStrategy<T>? exploration = null,
        IIntrinsicRewardModule<T>? curiosity = null, double curiosityWeight = 0.0, PotentialBasedRewardShaper<T>? shaper = null,
        CheckpointManager<T, Vector<T>, Vector<T>>? checkpoints = null, Action<string>? log = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _environment = options.Environment ?? throw new InvalidOperationException("RLTrainingOptions.Environment is not set.");
        _agent = agent ?? throw new ArgumentNullException(nameof(agent));
        _ownAgent = agent as ReinforcementLearningAgentBase<T>;
        _exploration = exploration;
        _curiosity = curiosity;
        _curiosityWeight = curiosityWeight;
        _shaper = shaper;
        _checkpoints = checkpoints;
        _log = log;

        RequirePositive(options.MaxStepsPerEpisode, nameof(options.MaxStepsPerEpisode));
        if (options.EvaluationConfig is { } evaluation)
        {
            RequirePositive(evaluation.EvaluateEveryEpisodes, nameof(evaluation.EvaluateEveryEpisodes));
            RequirePositive(evaluation.EvaluationEpisodes, nameof(evaluation.EvaluationEpisodes));
        }

        if (options.EarlyStoppingConfig is { } stopping)
            RequirePositive(stopping.PatienceEpisodes, nameof(stopping.PatienceEpisodes));
        if (options.CheckpointConfig is { } checkpointing)
        {
            RequirePositive(checkpointing.SaveEveryEpisodes, nameof(checkpointing.SaveEveryEpisodes));
            RequirePositive(checkpointing.KeepBestN, nameof(checkpointing.KeepBestN));
        }

        if (options.RewardClipping is { UseClipping: true } clipping
            && _numOps.ToDouble(clipping.MinReward) > _numOps.ToDouble(clipping.MaxReward))
            throw new ArgumentException("RewardClipping.MinReward is above MaxReward.", nameof(options));
        if (exploration is not null && options.ExplorationSchedule is not null)
            throw new InvalidOperationException(
                "An exploration strategy replaces the agent's own exploration, so RLTrainingOptions.ExplorationSchedule would have no effect. Set one of them.");

        if (exploration is not null && _ownAgent is { NeedsItsOwnExploration: true })
            throw new NotSupportedException(
                $"{agent.GetType().Name} learns from actions it has chosen itself, so an exploration strategy cannot choose them. Leave it unset.");

        if (exploration is IActionValueExploration { UsesActionValues: true })
            _actionValues = agent as IActionValueProvider<T> ?? throw new NotSupportedException(
                $"{exploration.GetType().Name} needs the value of every action, which {agent.GetType().Name} does not provide.");
        _explorationRandom = exploration is null
            ? null
            : options.Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        options.Validate();
        var earlier = _ownAgent?.Scaling;
        bool setsObservations = options.NormalizeObservations || options.ObservationLimits is not null;
        if (earlier is { ScalesObservations: true } && setsObservations
            && (earlier.NormalizesObservations != options.NormalizeObservations
                || !(earlier.ObservationLimits ?? []).SequenceEqual(options.ObservationLimits ?? [])))
            throw new InvalidOperationException(
                "The agent was trained on observations that were scaled in another way. Leave NormalizeObservations and " +
                "ObservationLimits unset to go on with that scaling, or train a new agent.");
        _normalizesObservations = setsObservations ? options.NormalizeObservations : earlier?.NormalizesObservations ?? false;
        bool setsRewards = options.NormalizeRewards || options.RewardScale != 1.0;
        _normalizesRewards = setsRewards ? options.NormalizeRewards : earlier?.NormalizesRewards ?? false;
        _rewardScale = setsRewards ? options.RewardScale : earlier?.RewardScale ?? 1.0;
        if (earlier is not null)
        {
            if (_normalizesObservations) _observations.CopyFrom(earlier.Observations);
            if (_normalizesRewards) _returns.CopyFrom(earlier.Returns);
            if ((earlier.ScalesObservations && !setsObservations) || (earlier.ScalesRewards && !setsRewards))
                _log?.Invoke("Going on with the scaling of observations and rewards the agent was trained with.");
        }

        _observationLimits = setsObservations ? options.ObservationLimits : earlier?.ObservationLimits;
        if (_observationLimits is { } limits)
        {
            int observed = _environment.ObservationSpaceDimension;
            if (limits.Length != observed)
                throw new ArgumentException($"ObservationLimits has {limits.Length} values, but the environment observes {observed}.", nameof(options));
            _normalizer = ObservationNormalizer<T>.DividingBy(limits);
        }
        else if (_normalizesObservations)
        {
            _normalizer = new ObservationNormalizer<T>();
            if (_observations.Count > 0) _normalizer.Follow(_observations);
        }

        if (options.EnvironmentFactory is not null)
        {
            _parallel = agent as IParallelAgent<T> ?? throw new NotSupportedException(
                $"{agent.GetType().Name} trains in one environment, so RLTrainingOptions.EnvironmentFactory would have no effect. Leave it unset.");
            if (exploration is not null || curiosity is not null || shaper is not null)
                throw new NotSupportedException(
                    "An exploration strategy, a curiosity module and reward shaping keep state of their own, which parallel workers " +
                    "cannot share. Leave them unset, or leave RLTrainingOptions.EnvironmentFactory unset to train with one worker.");
        }

        if (_ownAgent is not null) _ownAgent.ApplyTrainingOptions(options);
        else ReinforcementLearningAgentBase<T>.RejectAgentTrainingOptions(options, agent.GetType().Name);
        _schedule = _ownAgent?.Learning ?? LearningSchedule.EveryStep;
    }

    /// <summary>Trains for <paramref name="episodes"/> episodes, or until early stopping ends the run.</summary>
    internal RLTrainingResult<T> Run(int episodes)
    {
        if (episodes < 0) throw new ArgumentOutOfRangeException(nameof(episodes), episodes, "The number of episodes cannot be negative.");
        var clock = System.Diagnostics.Stopwatch.StartNew();
        if (_options.Seed is int seed) _environment.Seed(seed);
        _exploration?.Reset();
        if (_parallel is null) _player = new Player(_agent, _environment) { Collected = _ownAgent?.CollectedSteps ?? 0 };
        if (_options.CheckpointConfig is { ResumeFromLatest: true }) Resume();
        if (_ownAgent is not null)
        {
            // The agent holds the live statistics, so whatever saves it during the run saves them as they are then.
            var scaling = new TrainingScaling(
                _observations, _returns, _normalizesObservations, _observationLimits, _normalizesRewards, _rewardScale);
            _ownAgent.Scaling = scaling is { ScalesObservations: false, ScalesRewards: false } ? null : scaling;
        }

        _options.OnTrainingStart?.Invoke();
        _log?.Invoke($"Training {_agent.GetType().Name} in {_environment.GetType().Name} for {episodes} episodes.");

        if (_player is { } player)
        {
            while (_episode < episodes && !_stopped) FinishEpisode(PlayEpisode(player), episodes, clock);
        }
        else if (_parallel is not null)
        {
            RunWorkers(_parallel, episodes, clock);
        }

        if (_bestPolicy is not null)
        {
            using var best = new MemoryStream(_bestPolicy, writable: false);
            _agent.LoadState(best);
            // The best policy belongs with the statistics it was evaluated with, not with those of the last episode.
            if (_normalizesObservations) _normalizer?.Follow(_bestObservations);
            _log?.Invoke(FormattableString.Invariant($"Returning the policy with the best evaluation, {_bestPolicyScore:F2}."));
        }
        else if (_ownAgent is { CollectedSteps: > 0 } agent)
        {
            LearnFromRemaining(agent);
        }

        clock.Stop();
        var summary = new RLTrainingSummary<T>
        {
            TotalEpisodes = _episode,
            TotalSteps = _steps,
            AverageReward = _numOps.FromDouble(_rewards.Count > 0 ? _rewards.Average() : 0.0),
            BestReward = _numOps.FromDouble(_rewards.Count > 0 ? _rewards.Max() : 0.0),
            FinalAverageReward = _numOps.FromDouble(RecentMean(_rewards)),
            AverageLoss = _numOps.FromDouble(_lossCount > 0 ? _lossSum / _lossCount : 0.0),
            TotalTime = clock.Elapsed,
            EarlyStopTriggered = _stopped,
        };
        _log?.Invoke(FormattableString.Invariant(
            $"Training finished after {_episode} episodes; average reward of the last {Math.Min(RecentWindow, _rewards.Count)}: {RecentMean(_rewards):F2}."));
        _options.OnTrainingComplete?.Invoke(summary);
        return new RLTrainingResult<T>(summary, _normalizer, _curiosityCount > 0 ? _curiositySum / _curiosityCount : null);
    }

    /// <summary>Uses the steps of an unfinished batch if the agent can, and says so if they have to wait.</summary>
    private void LearnFromRemaining(ReinforcementLearningAgentBase<T> agent)
    {
        int remaining = agent.CollectedSteps;
        T loss = agent.LearnFromRemaining();
        if (agent.CollectedSteps == 0)
        {
            RecordLoss(_numOps.ToDouble(loss));
            _log?.Invoke($"Made a last update from the remaining {remaining} steps.");
        }
        else
        {
            _log?.Invoke($"{remaining} collected steps do not fill an update. The agent keeps them for its next training.");
        }
    }

    /// <summary>Who plays: an agent with its environment and what it has collected since it last learned.</summary>
    private sealed class Player(IRLAgent<T> agent, IEnvironment<T> environment)
    {
        internal IRLAgent<T> Agent { get; } = agent;

        internal ReinforcementLearningAgentBase<T>? OwnAgent { get; } = agent as ReinforcementLearningAgentBase<T>;

        internal IEnvironment<T> Environment { get; } = environment;

        internal int Collected { get; set; }

        internal double DiscountedReturn { get; set; }
    }

    /// <summary>
    /// Runs one thread per worker, each with its own environment, until enough episodes are played. Bookkeeping is done
    /// by one worker at a time, and while the shared weights stand still, so evaluations and checkpoints are consistent.
    /// </summary>
    private void RunWorkers(IParallelAgent<T> agent, int episodes, System.Diagnostics.Stopwatch clock)
    {
        var factory = _options.EnvironmentFactory ?? throw new InvalidOperationException("RLTrainingOptions.EnvironmentFactory is not set.");
        var players = Enumerable.Range(0, agent.Workers).Select(index =>
        {
            var environment = factory(index)
                ?? throw new InvalidOperationException($"RLTrainingOptions.EnvironmentFactory returned null for worker {index}.");
            if (_options.Seed is int seed) environment.Seed(unchecked(seed + index + 1));
            return new Player(agent.CreateWorker(index), environment);
        }).ToList();
        if (players.Select(player => player.Environment).Distinct().Count() != players.Count)
            throw new InvalidOperationException("RLTrainingOptions.EnvironmentFactory must create a new environment for every worker.");

        int claimed = _episode;
        System.Runtime.ExceptionServices.ExceptionDispatchInfo? failure = null;
        void Work(Player player)
        {
            try
            {
                while (true)
                {
                    lock (_gate)
                    {
                        if (_stopped || failure is not null || claimed >= episodes) return;
                        claimed++;
                    }

                    var played = PlayEpisode(player);
                    lock (_gate)
                    {
                        if (_stopped) return;
                        lock (agent.SharedLock) FinishEpisode(played, episodes, clock);
                    }
                }
            }
            catch (Exception ex)
            {
                lock (_gate) failure ??= System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex);
            }
        }

        var workers = players.Select(player => new Thread(() => Work(player)) { IsBackground = true, Name = "RL worker" }).ToList();
        foreach (var worker in workers) worker.Start();
        foreach (var worker in workers) worker.Join();
        foreach (var player in players) (player.Agent as IDisposable)?.Dispose();
        failure?.Throw();
    }

    /// <summary>An episode while it is played.</summary>
    private sealed class Episode
    {
        internal Episode(Vector<T> state) => State = state;

        internal Vector<T> State { get; set; }

        internal double Reward { get; set; }

        internal int Steps { get; set; }

        internal bool Done { get; set; }
    }

    /// <summary>Plays one episode and lets the agent learn whenever it is due.</summary>
    private Episode PlayEpisode(Player player)
    {
        var raw = player.Environment.Reset();
        player.Agent.ResetEpisode();
        if (_exploration is IEpisodeAwareExploration episodic) episodic.StartEpisode();
        _curiosity?.Reset();
        player.DiscountedReturn = 0.0;
        var played = new Episode(Observe(raw, learn: true));
        while (!played.Done && played.Steps < _options.MaxStepsPerEpisode) TakeStep(player, played);
        return played;
    }

    private void TakeStep(Player player, Episode played)
    {
        var action = ChooseAction(player, played.State);
        var (rawNext, reward, ended, info) = player.Environment.Step(action);
        played.Steps++;
        played.Done = ended;

        // An environment's time limit, or the step cap, cuts an episode off in a state that still has a value.
        bool truncated = EnvironmentInfoKeys.IsTruncated(info) || (!ended && played.Steps >= _options.MaxStepsPerEpisode);
        bool terminated = ended && !truncated;
        if (_exploration is IRewardAwareExploration<T> observer) observer.ObserveReward(action, reward);

        var next = Observe(rawNext, learn: true);
        double learned = LearnedReward(player, _numOps.ToDouble(reward));
        if (_curiosity is not null)
        {
            double bonus = _numOps.ToDouble(_curiosity.ComputeIntrinsicReward(next));
            _curiosity.Update(next);
            _curiositySum += bonus;
            _curiosityCount++;
            learned += _curiosityWeight * bonus;
        }

        T stored = _numOps.FromDouble(learned);
        if (_shaper is not null) stored = _shaper.ShapeTransition(stored, played.State, next, terminated);
        player.Agent.StoreExperience(played.State, action, stored, next, terminated, truncated);
        player.Collected++;

        T loss = _numOps.Zero;
        bool trained = false;
        if (_schedule.IsDue(player.Collected, terminated || truncated))
        {
            player.Collected = 0;
            (loss, trained) = Learn(player);
            if (trained) lock (_gate) RecordLoss(_numOps.ToDouble(loss));
        }

        _exploration?.Update();
        played.State = next;
        played.Reward += _numOps.ToDouble(reward);
        lock (_gate)
        {
            _steps++;
            _options.OnStepComplete?.Invoke(new RLStepMetrics<T>
            {
                Episode = _episode + 1,
                Step = played.Steps,
                TotalSteps = _steps,
                Reward = reward,
                Loss = trained ? loss : default,
                DidTrain = trained,
            });
        }
    }

    /// <summary>Everything that follows an episode: metrics, evaluation, early stopping and checkpoints.</summary>
    private void FinishEpisode(Episode played, int episodes, System.Diagnostics.Stopwatch clock)
    {
        _episode++;
        _rewards.Add(played.Reward);
        double recent = RecentMean(_rewards);
        double? evaluated = _options.EvaluationConfig is { } evaluation
            && (_episode % evaluation.EvaluateEveryEpisodes == 0 || (_options.KeepBestPolicy && _episode >= episodes))
            ? Evaluate(evaluation)
            : null;
        if (_options.KeepBestPolicy && evaluated is double judged && judged > _bestPolicyScore) KeepPolicy(judged);
        if (_options.LogFrequency > 0 && _episode % _options.LogFrequency == 0)
            _log?.Invoke(FormattableString.Invariant(
                $"Episode {_episode}/{episodes} | average reward {recent:F2} | average loss {RecentMean(_recentLosses):F6} | steps {played.Steps}")
                + (evaluated is double score ? FormattableString.Invariant($" | evaluation {score:F2}") : string.Empty));

        // Improvement is judged on the evaluation reward when there is one, else on the recent average.
        double? stoppingScore = _options.EvaluationConfig is null ? recent : evaluated;
        bool improved = Improves(stoppingScore);
        _stopped = ShouldStop(stoppingScore);
        SaveCheckpoints(recent, evaluated, improved, last: _stopped || _episode >= episodes);
        _options.OnEpisodeComplete?.Invoke(new RLEpisodeMetrics<T>
        {
            Episode = _episode,
            TotalReward = _numOps.FromDouble(played.Reward),
            Steps = played.Steps,
            AverageLoss = _numOps.FromDouble(RecentMean(_recentLosses)),
            TerminatedNaturally = played.Done,
            AverageRewardRecent = _numOps.FromDouble(recent),
            ElapsedTime = clock.Elapsed,
            EvaluationReward = evaluated,
        });
    }

    private void KeepPolicy(double score)
    {
        using var state = new MemoryStream();
        _agent.SaveState(state);
        _bestPolicy = state.ToArray();
        _bestPolicyScore = score;
        _bestObservations.CopyFrom(_observations);
    }

    private Vector<T> ChooseAction(Player player, Vector<T> state)
    {
        if (_exploration is null || _explorationRandom is null) return player.Agent.SelectAction(state, explore: true);
        var proposal = _actionValues is not null ? _actionValues.GetActionValues(state) : player.Agent.SelectAction(state, explore: false);
        return _exploration.GetExplorationAction(state, proposal, proposal.Length, _explorationRandom);
    }

    private Vector<T> Observe(Vector<T> raw, bool learn)
    {
        if (_normalizer is null) return raw;
        lock (_gate)
        {
            if (learn && _normalizesObservations)
            {
                _observations.Add(raw.AsTensor().Cast<double>().ToVector());
                _normalizer.Follow(_observations);
            }

            return _normalizer.Transform(raw);
        }
    }

    /// <summary>
    /// The reward as the agent sees it: divided by the running deviation of the discounted return when rewards are
    /// normalized, else multiplied by <see cref="RLTrainingOptions{T}.RewardScale"/>, then clipped.
    /// </summary>
    private double LearnedReward(Player player, double reward)
    {
        reward *= _rewardScale;
        if (_normalizesRewards)
        {
            double discount = _ownAgent is null ? 0.99 : _numOps.ToDouble(_ownAgent.TrainingDiscountFactor);
            player.DiscountedReturn = discount * player.DiscountedReturn + reward;
            double deviation;
            lock (_gate)
            {
                _returns.Add(new Vector<double>([player.DiscountedReturn]));
                deviation = _returns.Deviation(RewardEpsilon)[0];
            }

            reward = Math.Max(-RewardLimit, Math.Min(RewardLimit, reward / deviation));
        }

        if (_options.RewardClipping is { UseClipping: true } clipping)
            reward = Math.Max(_numOps.ToDouble(clipping.MinReward), Math.Min(_numOps.ToDouble(clipping.MaxReward), reward));
        return reward;
    }

    private (T Loss, bool Trained) Learn(Player player)
    {
        long? before = player.OwnAgent?.WeightUpdates;
        T loss = player.Agent.Train();
        // An agent that does not count its updates is taken to have learned when it reports a loss.
        return (loss, before is long count ? player.OwnAgent?.WeightUpdates > count : _numOps.ToDouble(loss) != 0.0);
    }

    /// <summary>Plays episodes without storing or learning anything; normalization statistics stay as they are.</summary>
    private double Evaluate(RLEvaluationConfig evaluation)
    {
        double total = 0.0;
        for (int episode = 0; episode < evaluation.EvaluationEpisodes; episode++)
        {
            var state = Observe(_environment.Reset(), learn: false);
            _agent.ResetEpisode();
            bool done = false;
            for (int step = 0; step < _options.MaxStepsPerEpisode && !done; step++)
            {
                var (next, reward, ended, _) = _environment.Step(_agent.SelectAction(state, explore: !evaluation.Deterministic));
                total += _numOps.ToDouble(reward);
                state = Observe(next, learn: false);
                done = ended;
            }
        }

        return total / evaluation.EvaluationEpisodes;
    }

    private bool Improves(double? score)
    {
        double needed = _options.EarlyStoppingConfig is { } stopping ? _numOps.ToDouble(stopping.MinImprovement) : 0.0;
        if (score is not double value || !(value > _best + (double.IsNegativeInfinity(_best) ? 0.0 : needed))) return false;
        _best = value;
        _bestEpisode = _episode;
        return true;
    }

    private bool ShouldStop(double? score)
        => _options.EarlyStoppingConfig is { } stopping
            && ((score is double value && stopping.RewardThreshold is double threshold && value >= threshold)
                || (_bestEpisode > 0 && _episode - _bestEpisode >= stopping.PatienceEpisodes));

    private void SaveCheckpoints(double recent, double? evaluated, bool improved, bool last)
    {
        if (_checkpoints is null) return;
        var config = _options.CheckpointConfig ?? new RLCheckpointConfig();
        if (!last && _episode % config.SaveEveryEpisodes != 0 && !(improved && config.SaveOnBestReward)) return;

        var metrics = new Dictionary<string, T> { [RewardMetric] = _numOps.FromDouble(recent) };
        if (evaluated is double score) metrics[EvaluationMetric] = _numOps.FromDouble(score);
        string newest = _checkpoints.SaveModelCheckpoint(_agent, _episode, _steps, metrics, WriteTrainingState);
        _savedHere.Add(newest);

        // A periodic save between evaluations can be the newest, but has no evaluation score to rank.
        string metric = RetentionMetric;
        var rewards = _checkpoints.ListCheckpoints()
            .Where(saved => saved.Metrics.ContainsKey(metric))
            .ToDictionary(saved => saved.CheckpointId, SavedReward);
        var keep = new HashSet<string>(_savedHere.Where(rewards.ContainsKey)
            .OrderByDescending(id => rewards[id]).Take(config.KeepBestN)) { newest };
        foreach (string id in _savedHere.Where(id => !keep.Contains(id)).ToList())
        {
            _checkpoints.DeleteCheckpoint(id);
            _savedHere.Remove(id);
        }
    }

    private string RetentionMetric => _options.EvaluationConfig is null ? RewardMetric : EvaluationMetric;

    private double SavedReward(CheckpointMetadata<T> saved) => _numOps.ToDouble(saved.Metrics[RetentionMetric]);

    private void WriteTrainingState(Stream stream)
    {
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        writer.Write(TrainingStateVersion);
        writer.Write(_runId.ToByteArray());
        writer.Write(_episode);
        writer.Write(_steps);
        writer.Write(_best);
        writer.Write(_bestEpisode);
        WriteValues(writer, _rewards);
        WriteValues(writer, _recentLosses);
        writer.Write(_lossSum);
        writer.Write(_lossCount);
        _observations.Write(writer);
        _returns.Write(writer);
        writer.Write(_player?.Collected ?? 0); // Since version 3.
        writer.Write(_bestPolicyScore);
        writer.Write(_bestPolicy?.Length ?? 0);
        if (_bestPolicy is not null) writer.Write(_bestPolicy);
        _bestObservations.Write(writer);

        // The caller receives the current ID after publication. Resume adds it separately.
        writer.Write(_savedHere.Count);
        foreach (string id in _savedHere) writer.Write(Guid.Parse(id).ToByteArray());
    }

    private static Guid ReadId(BinaryReader reader)
    {
        byte[] bytes = reader.ReadBytes(GuidBytes);
        if (bytes.Length != GuidBytes) throw new InvalidDataException("The checkpoint has a truncated identifier.");
        return new Guid(bytes);
    }

    private bool BelongsToRun(string id)
    {
        // A saved list can contain already-pruned IDs. Never claim a different run's files on its word alone.
        using var stream = _checkpoints!.OpenTrainingState(id);
        if (stream is null || stream.Length < sizeof(int)) return false;
        using var reader = new BinaryReader(stream);
        int version = reader.ReadInt32();
        // A v1 resume uses its own checkpoint ID as the new run ID. It has no evidence for any older files.
        if (version == 1) return id == _runId.ToString();
        return (version is 2 or TrainingStateVersion) && stream.Length >= sizeof(int) + GuidBytes && ReadId(reader) == _runId;
    }

    private void Resume()
    {
        if (_checkpoints is null) throw new InvalidOperationException("Resuming needs a checkpoint directory.");
        var latest = _checkpoints.ListCheckpoints().OrderByDescending(saved => saved.CreatedAt).FirstOrDefault();
        if (latest is null) return;
        using var stream = _checkpoints.OpenTrainingState(latest.CheckpointId)
            ?? throw new InvalidOperationException($"Checkpoint '{latest.CheckpointId}' was not saved by a reinforcement learning run.");
        using var reader = new BinaryReader(stream);
        int version = reader.ReadInt32();
        if (version is not (1 or 2 or TrainingStateVersion))
            throw new InvalidDataException($"Checkpoint '{latest.CheckpointId}' has unsupported training state version {version}.");
        _runId = version == 1 ? Guid.Parse(latest.CheckpointId) : ReadId(reader);
        _episode = reader.ReadInt32();
        _steps = reader.ReadInt32();
        _best = reader.ReadDouble();
        _bestEpisode = reader.ReadInt32();
        ReadValues(reader, _rewards, _episode);
        ReadValues(reader, _recentLosses, RecentWindow);
        _lossSum = reader.ReadDouble();
        _lossCount = reader.ReadInt64();
        _observations.Read(reader, _environment.ObservationSpaceDimension);
        _returns.Read(reader, 1);
        _bestPolicy = null;
        _bestPolicyScore = double.NegativeInfinity;
        _savedHere.Clear();
        if (version >= 2)
        {
            int collected = version >= 3 ? reader.ReadInt32() : 0;
            if (collected < 0 || collected > _steps) throw new InvalidDataException("The saved training state is damaged.");
            if (_player is not null) _player.Collected = collected;
            double bestScore = reader.ReadDouble();
            int length = reader.ReadInt32();
            if (length < 0 || length > stream.Length) throw new InvalidDataException("The saved training state is damaged.");
            byte[] best = reader.ReadBytes(length);
            if (best.Length != length) throw new InvalidDataException("The saved training state is damaged.");
            _bestObservations.Read(reader, _environment.ObservationSpaceDimension);
            if (_options.KeepBestPolicy && length > 0)
            {
                _bestPolicy = best;
                _bestPolicyScore = bestScore;
            }

            int count = reader.ReadInt32();
            if (count < 0 || count >= _episode)
                throw new InvalidDataException("The saved checkpoint count does not fit the episode history.");
            var seen = new HashSet<string> { latest.CheckpointId };
            for (int i = 0; i < count; i++)
            {
                string id = ReadId(reader).ToString();
                if (seen.Add(id) && BelongsToRun(id)) _savedHere.Add(id);
            }
        }
        _savedHere.Add(latest.CheckpointId);
        if (!_checkpoints.RestoreModelState(latest.CheckpointId, _agent))
            throw new InvalidOperationException($"Checkpoint '{latest.CheckpointId}' holds no agent state.");
        if (_normalizesObservations && _normalizer is not null && _observations.Count > 0) _normalizer.Follow(_observations);
        _log?.Invoke($"Resuming after episode {_episode}.");
    }

    private static void WriteValues(BinaryWriter writer, List<double> values)
    {
        writer.Write(values.Count);
        foreach (double value in values) writer.Write(value);
    }

    private static void ReadValues(BinaryReader reader, List<double> values, int maxCount)
    {
        int count = reader.ReadInt32();
        if (count < 0 || count > maxCount) throw new InvalidDataException("The saved training state is damaged.");
        values.Clear();
        for (int i = 0; i < count; i++) values.Add(reader.ReadDouble());
    }

    private void RecordLoss(double loss)
    {
        _lossSum += loss;
        _lossCount++;
        _recentLosses.Add(loss);
        if (_recentLosses.Count > RecentWindow) _recentLosses.RemoveAt(0);
    }

    private static double RecentMean(List<double> values)
        => values.Count == 0 ? 0.0 : values.Skip(Math.Max(0, values.Count - RecentWindow)).Average();

    private static void RequirePositive(int value, string name)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
    }
}

/// <summary>What the training loop collects before it asks an agent to learn.</summary>
internal enum LearningUnit
{
    /// <summary>One transition. The agent itself skips the calls its warm-up or update frequency rule out.</summary>
    Step,

    /// <summary>A fixed number of transitions.</summary>
    Rollout,

    /// <summary>Whole episodes: one, or as many as give a set number of transitions.</summary>
    Episode,
}

/// <summary>When an agent learns: after every step, after a rollout of n steps, or after an episode.</summary>
/// <param name="Unit">What is collected.</param>
/// <param name="Steps">The rollout length, or the fewest transitions of whole episodes; unused for single steps.</param>
/// <param name="EndsWithEpisode">Whether the end of an episode also ends a rollout.</param>
internal readonly record struct LearningSchedule(LearningUnit Unit, int Steps = 1, bool EndsWithEpisode = false)
{
    /// <summary>Learn after every step.</summary>
    internal static LearningSchedule EveryStep => new(LearningUnit.Step);

    /// <summary>Learn when an episode has ended.</summary>
    internal static LearningSchedule EveryEpisode => new(LearningUnit.Episode);

    /// <summary>Whether to learn now, <paramref name="collected"/> transitions after the last time.</summary>
    internal bool IsDue(int collected, bool episodeEnded) => Unit switch
    {
        LearningUnit.Step => true,
        LearningUnit.Rollout => collected >= Steps || (EndsWithEpisode && episodeEnded && collected > 0),
        _ => episodeEnded && collected >= Steps,
    };
}
