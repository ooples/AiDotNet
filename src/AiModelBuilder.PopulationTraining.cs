using AiDotNet.HyperparameterOptimization;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet;

// Population-based training (Jaderberg et al. 2017): the members of a population are trained side by side, weak ones copy the
// weights and the optimizer state of strong ones and go on with changed settings, and the best member is the final model.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    // The training of the best member, which the build takes over instead of training again.
    private OptimizationResult<T, TInput, TOutput>? _trainedInSearch;

    /// <summary>What a member of the population has been trained to. Nothing is set when its last step failed.</summary>
    private sealed class PopulationMemberTraining
    {
        /// <summary>The settings of the last step, or those of the member this one copied.</summary>
        public IReadOnlyDictionary<string, object>? Values { get; set; }

        public TrialCheckpoint? Trial { get; set; }

        /// <summary>A copy of another member's training.</summary>
        public byte[]? Copied { get; set; }

        /// <summary>The training is in the folder of the search.</summary>
        public SavedTrial? Saved { get; set; }

        /// <summary>Whether the next step first changes the settings that the training was copied with.</summary>
        public bool ChangesSettings { get; set; }
    }

    private sealed class PopulationTraining
    {
        public PopulationTraining(int members, int steps, HyperparameterAssignment assignment)
        {
            Members = Enumerable.Range(0, members).Select(_ => new PopulationMemberTraining()).ToArray();
            Steps = steps;
            Assignment = assignment;
        }

        public PopulationMemberTraining[] Members { get; }

        /// <summary>In how many parts every member is trained.</summary>
        public int Steps { get; }

        /// <summary>The trials that fill whole generations.</summary>
        public int Trials => Members.Length * Steps;

        public HyperparameterAssignment Assignment { get; }

        public PopulationMemberTraining MemberOf(IReadOnlyDictionary<string, object> values)
            => Members[NumberOf(values, PopulationBasedTrainingOptimizer<T, TInput, TOutput>.MemberName)];

        public static int StepOf(IReadOnlyDictionary<string, object> values)
            => NumberOf(values, PopulationBasedTrainingOptimizer<T, TInput, TOutput>.StepName);

        /// <summary>The epochs a member has been trained for after a step.</summary>
        public int EpochsAt(int step, int configured)
            => (int)Math.Round((double)configured * step / Steps, MidpointRounding.AwayFromZero);

        private static int NumberOf(IReadOnlyDictionary<string, object> values, string name)
            => values.TryGetValue(name, out object? value) && value is int number
                ? number
                : throw new InvalidOperationException($"Population-based training gave a trial no '{name}'.");
    }

    /// <summary>Checks that the population can be trained as configured, before any member is.</summary>
    private PopulationTraining PreparePopulation(
        PopulationBasedTrainingOptimizer<T, TInput, TOutput> search, HyperparameterSearchSpace searchSpace,
        HyperparameterSearchOptions<T, TInput, TOutput> options, HyperparameterAssignment? assignment,
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, SearchData data)
    {
        if (assignment is null)
        {
            throw new NotSupportedException(
                $"Population-based training cannot use a {nameof(options.ModelFactory)}: a member copies the weights of " +
                "another, so all models must have the same structure. Search optimizer settings, or use another search.");
        }

        if (assignment.ChangesModel)
        {
            throw new NotSupportedException(
                $"Population-based training changes settings in the middle of training, and {Named(assignment.ModelNames)} " +
                "can only be set when the model is built. Search optimizer settings, or use another search.");
        }

        if (options.CrossValidator is not null || _crossValidator is not null
            || _uncertaintyQuantificationOptions is { Enabled: true, Method: UncertaintyQuantificationMethod.DeepEnsemble })
        {
            throw new NotSupportedException(
                "Population-based training gives one trained model, whose settings changed while it was trained. " +
                "Cross-validation and deep ensembles need settings to train more models with. Remove them, or use another search.");
        }

        var own = new[]
        {
            PopulationBasedTrainingOptimizer<T, TInput, TOutput>.StepName,
            PopulationBasedTrainingOptimizer<T, TInput, TOutput>.MemberName,
            PopulationBasedTrainingOptimizer<T, TInput, TOutput>.GenerationName,
            PopulationBasedTrainingOptimizer<T, TInput, TOutput>.SourceName,
        }.Where(searchSpace.Parameters.ContainsKey).ToList();
        if (own.Count > 0)
        {
            throw new ArgumentException(
                $"Population-based training sets {Named(own)} itself. Give the search space another name.", nameof(searchSpace));
        }

        RequireEpochs(model, optimizer, data, "Population-based training trains its members in parts");
        if (assignment.NameOfOptimizerOption(nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.MaxIterations)) is { } length)
        {
            throw new NotSupportedException(
                $"'{length}' cannot be searched with population-based training, which trains every member for the same number " +
                "of epochs. Remove it from the search space.");
        }

        if (assignment.NameOfOptimizerOption("InitialLearningRate") is { } rate
            && optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> { LearningRateScheduler: not null })
        {
            throw new NotSupportedException(
                $"Population-based training finds a schedule for '{rate}' by itself, and the optimizer has a learning rate " +
                "schedule already. Remove one of the two.");
        }

        int steps = _hyperparameterTrials / search.PopulationSize;
        int epochs = optimizer.GetOptions().MaxIterations;
        if (steps <= search.ReadyInterval)
        {
            throw new InvalidOperationException(
                $"{_hyperparameterTrials} trials train each of the {search.PopulationSize} members in {steps} parts, and members " +
                $"are compared after every {search.ReadyInterval}, so none would ever copy another. Allow at least " +
                $"{search.PopulationSize * (search.ReadyInterval + 1)} trials, or use a smaller population or ready interval.");
        }

        if (epochs < steps)
        {
            throw new InvalidOperationException(
                $"{_hyperparameterTrials} trials train each of the {search.PopulationSize} members in {steps} parts, which needs " +
                $"at least {steps} epochs, and the optimizer is configured for {epochs}.");
        }

        return new PopulationTraining(search.PopulationSize, steps, assignment);

        static string Named(IEnumerable<string> names) => string.Join(", ", names.Select(name => $"'{name}'"));
    }

    /// <summary>Trains a member of the population for one more step and scores it.</summary>
    private double ScoreMember(
        PopulationTraining population, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        SearchData data, TrialScoring scoring, SearchJournal? journal, bool includeTrainingData)
    {
        int step = PopulationTraining.StepOf(values);
        var member = population.MemberOf(values);
        bool startsGeneration = ReferenceEquals(member, population.Members[0]);

        // What was trained in the generation before the last is not copied any more.
        if (journal is not null && startsGeneration && step > 2) DropGeneration(journal, population, step - 2);

        var before = (member.Trial, member.Copied, member.Saved, member.Values, member.ChangesSettings);
        (member.Trial, member.Copied, member.Saved, member.ChangesSettings) = (null, null, null, false);
        var trial = step == 1
            ? NewMember()
            : before.Trial is { } live && !before.ChangesSettings
                ? Installed(live)
                : LoadMember();

        trial = TrainUntil(trial, population.EpochsAt(step, trial.ConfiguredEpochs), data);
        double score = RequireRankable(ScoreOnValidationRows(trial.Model, trial.Result, data, scoring));
        if (startsGeneration && step == 1) RequireCopyable(trial);

        // The last step leaves the final model, which is the best solution of the run.
        var kept = step < population.Steps || trial.Result.BestSolution is not { } solution
            ? trial
            : new TrialCheckpoint(solution, trial.Optimizer, trial.Result, trial.Epochs, trial.ConfiguredEpochs, stopped: true,
                trial.Best);
        KeepTraining(journal, writer => SaveTrial(writer, kept, includeTrainingData));
        (member.Trial, member.Values) = (trial, values);
        return score;

        TrialCheckpoint NewMember()
        {
            var (model, optimizer) = install(values);
            var untrained = Untrained(model, optimizer);
            return CanPause(untrained, data)
                ? untrained
                : throw new PopulationTrainingException($"{NotPausable(optimizer)}, so it cannot be trained as a member of a population.");
        }

        TrialCheckpoint Installed(TrialCheckpoint going)
        {
            Reinstall(going);
            return going;
        }

        TrialCheckpoint LoadMember()
        {
            if (before.Values is not { } trainedWith || (before.Copied is null && before.Saved is null))
            {
                throw new InvalidOperationException(
                    "The last step of this member of the population failed, and it has not copied another one yet.");
            }

            var loaded = LoadTraining(trainedWith, before.Copied, before.Saved, install, journal, data, out string? lost);
            if (loaded is null)
            {
                ReportRestartedTrial(values, TrainingLost + lost);
                return NewMember();
            }

            if (before.ChangesSettings && loaded.Optimizer is OptimizerBase<T, TInput, TOutput> optimizer)
            {
                optimizer.ChangeOptions(options => population.Assignment.ApplyToOptimizer(options, values));
                ApplyOptimizerSettings(loaded.Model, optimizer);
            }

            return loaded;
        }
    }

    private TrialCheckpoint? LoadTraining(
        IReadOnlyDictionary<string, object> values, byte[]? copied, SavedTrial? saved,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        SearchJournal? journal, SearchData data, out string? lost)
    {
        TrialCheckpoint? loaded = null;
        var (model, optimizer) = install(values);
        ApplyOptimizerSettings(model, optimizer);
        if (copied is not null)
        {
            lost = null;
            using var reader = new BinaryReader(new MemoryStream(copied));
            return LoadTrial(reader, model, optimizer, data);
        }

        lost = saved?.NotKept
            ?? (saved is null || journal is null
                ? "its training is gone"
                : journal.LoadTraining(saved.Number, reader => loaded = LoadTrial(reader, model, optimizer, data)));
        return lost is null ? loaded : null;
    }

    /// <summary>Gives weak members the training of strong ones. No member has trained since these were scored.</summary>
    private static void CopyMembers(PopulationTraining population, IReadOnlyList<(int Source, int Copy)> pairs)
    {
        var copies = new Dictionary<int, byte[]?>();
        foreach (int source in pairs.Select(pair => pair.Source).Distinct())
        {
            copies[source] = population.Members[source].Trial is { } trial ? CopyTraining(trial) : null;
        }

        // A source may be a copy as well, so everything is read before anything is replaced.
        var replaced = pairs.Select(pair => (pair.Copy, Training: new PopulationMemberTraining
        {
            Values = population.Members[pair.Source].Values,
            Copied = copies[pair.Source],
            Saved = population.Members[pair.Source].Saved,
            ChangesSettings = true,
        })).ToList();
        foreach (var (copy, training) in replaced) population.Members[copy] = training;
    }

    private static byte[] CopyTraining(TrialCheckpoint trial)
    {
        using var content = new MemoryStream();
        using var writer = new BinaryWriter(content);
        SaveTrial(writer, trial, includeTrainingData: true);
        writer.Flush();
        return content.ToArray();
    }

    /// <summary>Finds out after the first step, not at the first comparison, that members cannot copy each other.</summary>
    private static void RequireCopyable(TrialCheckpoint trial)
    {
        try
        {
            CopyTraining(trial);
        }
        catch (NotSupportedException ex)
        {
            throw new PopulationTrainingException(
                $"Members of a population cannot copy a partly trained {trial.Model.GetType().Name}: {ex.Message}.", ex);
        }
    }

    private static void DropGeneration(SearchJournal journal, PopulationTraining population, int step)
    {
        for (int member = 0; member < population.Members.Length; member++)
        {
            journal.DropTraining((step - 1) * population.Members.Length + member);
        }
    }

    /// <summary>Puts the best member in place as the trained model of the build.</summary>
    private (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) TakeOverMember(
        PopulationTraining population, IReadOnlyDictionary<string, object> values,
        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install,
        SearchJournal? journal, SearchData data)
    {
        var member = population.MemberOf(values);
        var trial = member.Trial;
        if (trial is null)
        {
            trial = LoadTraining(values, copied: null, member.Saved, install, journal, data, out string? lost)
                ?? throw new InvalidOperationException(
                    $"The population was trained before the search was interrupted, and the best member is lost: {lost}. Choose " +
                    "an empty folder to train the population again.");
        }

        var model = trial.Result.BestSolution ?? trial.Model;
        Reinstall(new TrialCheckpoint(model, trial.Optimizer, trial.Result, trial.Epochs, trial.ConfiguredEpochs, trial.Stopped));
        _trainedInSearch = trial.Result;
        if (trial.Best.Epoch > 0) _returnedEpoch = trial.Best.Epoch;
        return (model, trial.Optimizer);
    }

    /// <summary>The population cannot be trained at all, so the search ends instead of counting a failed trial.</summary>
    private sealed class PopulationTrainingException : NotSupportedException
    {
        public PopulationTrainingException(string message, Exception? inner = null) : base(message, inner)
        {
        }
    }
}
