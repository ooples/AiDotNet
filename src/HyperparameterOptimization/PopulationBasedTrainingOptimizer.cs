using AiDotNet.Helpers;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.HyperparameterOptimization;

/// <summary>
/// Implements Population-based Training (PBT) for hyperparameter optimization.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> Population-based Training is an evolutionary approach that:
/// - Trains a population of models side by side, a part of the epochs at a time
/// - Periodically checks each model's performance
/// - Poor performers "exploit" better performers (copy their weights, optimizer state and hyperparameters)
/// - Copies are then "explored" (slightly mutated hyperparameters) and go on training
/// - This creates an online hyperparameter schedule adapted during training
///
/// Key concepts:
/// - Population: Multiple models training in parallel
/// - Exploit: Copy weights and hyperparameters from a better performer
/// - Explore: Perturb hyperparameters to discover better values
/// - Ready: A model is "ready" to exploit/explore after training for some steps
///
/// PBT can discover hyperparameter schedules that vary during training,
/// something that grid/random/Bayesian search cannot do.
/// <para>
/// Through <c>AiModelBuilder</c> the best member is the final model: it is not trained again, because its settings changed
/// while it was trained. Only optimizer settings that can change during training can be searched, not the model's own
/// options. The number of trials is the number of members times the number of parts each one is trained in.
/// </para>
/// <para>
/// The method is that of Jaderberg et al. (2017), "Population Based Training of Neural Networks", arXiv:1711.09846.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for models.</typeparam>
/// <typeparam name="TOutput">The output data type for models.</typeparam>
public class PopulationBasedTrainingOptimizer<T, TInput, TOutput> : HyperparameterOptimizerBase<T, TInput, TOutput>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _populationSize;
    private readonly int _readyInterval;
    private readonly double _exploitFraction;
    private readonly double _perturbFactor;
    private readonly ExploitStrategy _exploitStrategy;
    private readonly ExploreStrategy _exploreStrategy;

    // Population state
    private List<PopulationMember>? _population;

    internal const string StepName = "step";
    internal const string MemberName = "member_id";
    internal const string GenerationName = "generation";
    internal const string SourceName = "source_member_id";

    internal int PopulationSize => _populationSize;

    internal int ReadyInterval => _readyInterval;

    /// <summary>
    /// Called with every (source, copy) pair when members copy others, before any member trains again.
    /// </summary>
    internal Action<IReadOnlyList<(int Source, int Copy)>>? MembersCopied { get; set; }

    /// <summary>
    /// Initializes a new instance of the PopulationBasedTrainingOptimizer class.
    /// </summary>
    /// <param name="maximize">Whether to maximize the objective (true) or minimize it (false).</param>
    /// <param name="populationSize">Number of models in the population.</param>
    /// <param name="readyInterval">Training steps between exploit/explore cycles.</param>
    /// <param name="exploitFraction">
    /// The share of the population that copies, and with <see cref="ExploitStrategy.Truncation"/> also the share that is
    /// copied from (default 0.2).
    /// </param>
    /// <param name="perturbFactor">
    /// How far a number is perturbed: it is multiplied by 1 plus or minus this (default 0.2, so 1.2 or 0.8 as in the paper).
    /// </param>
    /// <param name="exploitStrategy">Strategy for selecting which member to copy from.</param>
    /// <param name="exploreStrategy">Strategy for perturbing hyperparameters.</param>
    /// <param name="seed">Random seed for reproducibility. If null, uses a random seed.</param>
    public PopulationBasedTrainingOptimizer(
        bool maximize = true,
        int populationSize = 10,
        int readyInterval = 10,
        double exploitFraction = 0.2,
        double perturbFactor = 0.2,
        ExploitStrategy exploitStrategy = ExploitStrategy.Truncation,
        ExploreStrategy exploreStrategy = ExploreStrategy.Perturb,
        int? seed = null) : base(maximize, seed)
    {
        if (populationSize < 2)
            throw new ArgumentException("populationSize must be at least 2.", nameof(populationSize));
        if (readyInterval < 1)
            throw new ArgumentException("readyInterval must be at least 1.", nameof(readyInterval));
        if (exploitFraction <= 0 || exploitFraction > 0.5)
            throw new ArgumentException("exploitFraction must be in (0, 0.5].", nameof(exploitFraction));
        if (perturbFactor <= 0 || perturbFactor > 1)
            throw new ArgumentException("perturbFactor must be in (0, 1].", nameof(perturbFactor));

        _numOps = MathHelper.GetNumericOperations<T>();
        _populationSize = populationSize;
        _readyInterval = readyInterval;
        _exploitFraction = exploitFraction;
        _perturbFactor = perturbFactor;
        _exploitStrategy = exploitStrategy;
        _exploreStrategy = exploreStrategy;
    }

    /// <summary>
    /// Runs Population-based Training optimization.
    /// </summary>
    /// <param name="objectiveFunction">
    /// Trains one member of the population for one more step and scores it. Besides the hyperparameters it gets "member_id",
    /// which member; "step", how many steps that member has trained with this one; and "generation", counted from 0. After a
    /// member has copied another, its next step also gets "source_member_id": first give the member the weights and the
    /// optimizer state that this other member had at the end of the previous generation.
    /// </param>
    /// <param name="searchSpace">The hyperparameter search space.</param>
    /// <param name="nTrials">Total number of training steps across all population members.</param>
    public override HyperparameterOptimizationResult<T> Optimize(
        Func<Dictionary<string, object>, T> objectiveFunction,
        HyperparameterSearchSpace searchSpace,
        int nTrials)
    {
        ValidateOptimizationInputs(objectiveFunction, searchSpace, nTrials);

        SearchSpace = searchSpace;
        Trials.Clear();
        var startTime = DateTime.UtcNow;

        lock (SyncLock)
        {
            // Initialize population
            InitializePopulation(searchSpace);

            int trialId = 0;
            int totalSteps = nTrials;
            int stepsPerGeneration = _populationSize;
            int generations = (int)Math.Ceiling((double)totalSteps / stepsPerGeneration);

            for (int gen = 0; gen < generations && trialId < totalSteps; gen++)
            {
                // Train each member for one step
                for (int i = 0; i < _populationSize && trialId < totalSteps; i++)
                {
                    var member = (_population ?? throw new InvalidOperationException("_population has not been initialized."))[i];
                    member.StepCount++;

                    var trial = new HyperparameterTrial<T>(trialId++);
                    var config = new Dictionary<string, object>(member.Configuration)
                    {
                        [StepName] = member.StepCount,
                        [MemberName] = member.MemberId,
                        [GenerationName] = gen
                    };
                    if (member.Source is { } source) config[SourceName] = source;
                    member.Source = null;

                    EvaluateTrialSafely(trial, objectiveFunction, config);
                    Trials.Add(trial);

                    member.Score = trial.Status == TrialStatus.Complete && trial.ObjectiveValue is { } value
                        && _numOps.ToDouble(value) is var score && !double.IsNaN(score)
                            ? score
                            : null;
                    if (trial.Status == TrialStatus.Complete) member.Trials.Add(trial);
                }

                // Exploit and explore at ready intervals
                if ((gen + 1) % _readyInterval == 0 && gen + 1 < generations)
                {
                    ExploitAndExplore(searchSpace);
                }
            }
        }

        var endTime = DateTime.UtcNow;
        return CreateOptimizationResult(searchSpace, startTime, endTime, Trials.Count);
    }

    /// <summary>
    /// Initializes the population with random configurations.
    /// </summary>
    private void InitializePopulation(HyperparameterSearchSpace searchSpace)
    {
        _population = new List<PopulationMember>();

        for (int i = 0; i < _populationSize; i++)
        {
            var config = SampleRandomConfiguration(searchSpace);
            _population.Add(new PopulationMember(i, config));
        }
    }

    /// <summary>
    /// Lets weak members copy strong ones and then changes the settings they copied. A member without a score, because its
    /// last step failed, is the weakest.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Ranks trial results by objective: one scalar per trial or population member, not buffer arithmetic.")]
    private void ExploitAndExplore(HyperparameterSearchSpace searchSpace)
    {
        if (_population == null) return;

        var ranked = Ranked();
        int scored = ranked.Count(member => member.Score is not null);
        if (scored == 0) return;

        int share = Math.Max(1, (int)(_populationSize * _exploitFraction));
        var copies = new List<(PopulationMember Source, PopulationMember Copy)>();
        if (_exploitStrategy == ExploitStrategy.Binary)
        {
            // Every member meets a random other one, and the weaker of the two copies.
            for (int i = 0; i < ranked.Count; i++)
            {
                int other = Draws.Next(ranked.Count - 1);
                if (other >= i) other++;
                if (other < i && ranked[other].Score is not null) copies.Add((ranked[other], ranked[i]));
            }
        }
        else
        {
            int survivors = Math.Min(scored, _populationSize - share);
            for (int i = ranked.Count - 1; i >= _populationSize - share; i--)
            {
                var source = _exploitStrategy switch
                {
                    ExploitStrategy.Truncation => ranked[Draws.Next(Math.Min(share, survivors))],
                    ExploitStrategy.Probabilistic => SelectProbabilistic(ranked, survivors),
                    _ => throw new NotSupportedException($"Unknown exploit strategy {_exploitStrategy}."),
                };
                copies.Add((source, ranked[i]));
            }
        }

        if (copies.Count == 0) return;

        // A source can itself be a copy, so all configurations are read before any is replaced.
        var configurations = copies.Select(pair => new Dictionary<string, object>(pair.Source.Configuration)).ToList();
        for (int i = 0; i < copies.Count; i++)
        {
            ExploreConfiguration(configurations[i], searchSpace);
            copies[i].Copy.Configuration = configurations[i];
            copies[i].Copy.Source = copies[i].Source.MemberId;
        }

        MembersCopied?.Invoke(copies.Select(pair => (pair.Source.MemberId, pair.Copy.MemberId)).ToList());
    }

    /// <summary>The population from the best member to the worst, with those that have no score at the end.</summary>
    private List<PopulationMember> Ranked()
        => (_population ?? new List<PopulationMember>())
            .OrderBy(member => member.Score is null)
            .ThenBy(member => member.Score is { } score ? (Maximize ? -score : score) : 0.0)
            .ToList();

    /// <summary>
    /// The best trial among those trained longest: the score of a member's earlier step belongs to a model that is gone.
    /// </summary>
    protected override HyperparameterTrial<T> FindBestTrial(List<HyperparameterTrial<T>> completedTrials)
    {
        if (completedTrials is null) throw new ArgumentNullException(nameof(completedTrials));
        static int StepOf(HyperparameterTrial<T> trial)
            => trial.Parameters.TryGetValue(StepName, out object? step) && step is int number ? number : 0;
        int last = completedTrials.Max(StepOf);
        return base.FindBestTrial(completedTrials.Where(trial => StepOf(trial) == last).ToList());
    }

    /// <summary>
    /// Selects a target using fitness-proportional selection.
    /// </summary>
    private PopulationMember SelectProbabilistic(List<PopulationMember> sorted, int numTop)
    {
        // Simple rank-based selection
        double[] weights = new double[numTop];
        double total = 0;
        for (int i = 0; i < numTop; i++)
        {
            weights[i] = numTop - i; // Higher rank = higher weight
            total += weights[i];
        }

        double r = Draws.NextDouble() * total;
        double cumulative = 0;
        for (int i = 0; i < numTop; i++)
        {
            cumulative += weights[i];
            if (r <= cumulative)
                return sorted[i];
        }

        return sorted[0];
    }

    /// <summary>
    /// Perturbs a configuration's hyperparameters.
    /// </summary>
    private void ExploreConfiguration(Dictionary<string, object> config, HyperparameterSearchSpace searchSpace)
    {
        foreach (var paramName in searchSpace.Parameters.Keys.ToList())
        {
            if (!config.ContainsKey(paramName)) continue;

            var distribution = searchSpace.Parameters[paramName];
            config[paramName] = _exploreStrategy switch
            {
                ExploreStrategy.Perturb => PerturbParameter(config[paramName], distribution),
                ExploreStrategy.Resample => distribution.Sample(Draws),
                ExploreStrategy.PerturbOrResample => Draws.NextDouble() < 0.8
                    ? PerturbParameter(config[paramName], distribution)
                    : distribution.Sample(Draws),
                _ => PerturbParameter(config[paramName], distribution)
            };
        }
    }

    /// <summary>
    /// Perturbs a single parameter value.
    /// </summary>
    private object PerturbParameter(object value, ParameterDistribution distribution)
    {
        return distribution switch
        {
            ContinuousDistribution cont => PerturbContinuous(Convert.ToDouble(value), cont),
            IntegerDistribution intDist => PerturbInteger(Convert.ToInt32(value), intDist),
            CategoricalDistribution cat => PerturbCategorical(value, cat),
            _ => value
        };
    }

    private double PerturbContinuous(double value, ContinuousDistribution dist)
        => Math.Max(dist.Min, Math.Min(dist.Max, value * PerturbingFactor()));

    private int PerturbInteger(int value, IntegerDistribution dist)
    {
        double factor = PerturbingFactor();
        int current = dist.SnapToGrid(value);
        int perturbed = dist.SnapToGrid(current * factor);

        // A small number would round back to itself.
        return perturbed != current ? perturbed : dist.SnapToGrid(current + (factor > 1.0 ? 1.0 : -1.0) * Math.Max(1, dist.Step));
    }

    private double PerturbingFactor() => Draws.NextDouble() < 0.5 ? 1.0 + _perturbFactor : 1.0 - _perturbFactor;

    private object PerturbCategorical(object value, CategoricalDistribution dist)
    {
        // With probability perturbFactor, pick a random category
        if (Draws.NextDouble() < _perturbFactor)
        {
            return dist.Choices[Draws.Next(dist.Choices.Count)];
        }
        return value;
    }

    /// <summary>
    /// Suggests the next hyperparameter configuration to try.
    /// </summary>
    public override Dictionary<string, object> SuggestNext(HyperparameterTrial<T> trial)
    {
        if (SearchSpace == null)
            throw new InvalidOperationException("Search space not initialized. Call Optimize() first.");

        lock (SyncLock)
        {
            return SampleRandomConfiguration(SearchSpace);
        }
    }

    /// <summary>
    /// Samples a random configuration from the search space.
    /// </summary>
    private Dictionary<string, object> SampleRandomConfiguration(HyperparameterSearchSpace searchSpace)
    {
        var config = new Dictionary<string, object>();
        foreach (var param in searchSpace.Parameters)
        {
            config[param.Key] = param.Value.Sample(Draws);
        }
        return config;
    }

    /// <summary>
    /// Gets the current population state.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Ranks trial results by objective: one scalar per trial or population member, not buffer arithmetic.")]
    public List<PopulationMemberInfo> GetPopulationState()
    {
        lock (SyncLock)
        {
            if (_population == null)
                return new List<PopulationMemberInfo>();

            return _population.Select(m => new PopulationMemberInfo(
                m.MemberId,
                new Dictionary<string, object>(m.Configuration),
                m.Score,
                m.StepCount,
                m.Trials.Count
            )).ToList();
        }
    }

    /// <summary>
    /// Gets the best member of the population.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Ranks trial results by objective: one scalar per trial or population member, not buffer arithmetic.")]
    public PopulationMemberInfo? GetBestMember()
    {
        lock (SyncLock)
        {
            if (_population == null) return null;

            var best = Ranked()[0];
            if (best.Score is not { } score) return null;

            return new PopulationMemberInfo(
                best.MemberId,
                new Dictionary<string, object>(best.Configuration),
                score,
                best.StepCount,
                best.Trials.Count
            );
        }
    }

    #region Helper Classes

    private class PopulationMember
    {
        public int MemberId { get; }
        public Dictionary<string, object> Configuration { get; set; }

        /// <summary>The score after the last step, or null when that step failed.</summary>
        public double? Score { get; set; }

        /// <summary>The member this one copied and has not trained since.</summary>
        public int? Source { get; set; }

        public int StepCount { get; set; }
        public List<HyperparameterTrial<T>> Trials { get; }

        public PopulationMember(int memberId, Dictionary<string, object> configuration)
        {
            MemberId = memberId;
            Configuration = configuration;
            Trials = new List<HyperparameterTrial<T>>();
        }
    }

    #endregion
}

/// <summary>
/// Strategy for exploiting better performers in PBT.
/// </summary>
public enum ExploitStrategy
{
    /// <summary>
    /// The weakest members each copy a random one of the strongest (truncation selection).
    /// </summary>
    Truncation,

    /// <summary>
    /// Every member is compared with a random other one and copies it if that one is better (binary tournament).
    /// </summary>
    Binary,

    /// <summary>
    /// The weakest members each copy one of the others, the better ones with a higher probability.
    /// </summary>
    Probabilistic
}

/// <summary>
/// Strategy for exploring hyperparameters in PBT.
/// </summary>
public enum ExploreStrategy
{
    /// <summary>
    /// Multiply each number by 1 plus or minus the perturbation factor.
    /// </summary>
    Perturb,

    /// <summary>
    /// Resample hyperparameters from the search space.
    /// </summary>
    Resample,

    /// <summary>
    /// Mix of perturbing and resampling.
    /// </summary>
    PerturbOrResample
}

/// <summary>
/// Information about a population member in PBT.
/// </summary>
public class PopulationMemberInfo
{
    /// <summary>
    /// Unique identifier for this member.
    /// </summary>
    public int MemberId { get; }

    /// <summary>
    /// Current hyperparameter configuration.
    /// </summary>
    public Dictionary<string, object> Configuration { get; }

    /// <summary>
    /// Most recent performance score, if evaluated.
    /// </summary>
    public double? LastScore { get; }

    /// <summary>
    /// Number of training steps completed.
    /// </summary>
    public int StepCount { get; }

    /// <summary>
    /// Total number of evaluations for this member.
    /// </summary>
    public int TrialCount { get; }

    /// <summary>
    /// Initializes a new PopulationMemberInfo.
    /// </summary>
    public PopulationMemberInfo(int memberId, Dictionary<string, object> configuration,
        double? lastScore, int stepCount, int trialCount)
    {
        MemberId = memberId;
        Configuration = configuration;
        LastScore = lastScore;
        StepCount = stepCount;
        TrialCount = trialCount;
    }

    /// <inheritdoc />
    public override string ToString()
    {
        string scoreStr = LastScore.HasValue ? $"{LastScore:F4}" : "N/A";
        return $"Member {MemberId}: score={scoreStr}, steps={StepCount}";
    }
}
