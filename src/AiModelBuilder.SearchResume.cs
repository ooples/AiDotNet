using AiDotNet.HyperparameterOptimization;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;

namespace AiDotNet;

// Hyperparameter searches that go on after an interruption, from the folder of HyperparameterSearchOptions.ResumeFolder.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>Opens the folder a search is kept in, or gives null when it is not kept.</summary>
    private SearchJournal? OpenJournal(
        IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchSpace searchSpace,
        HyperparameterSearchOptions<T, TInput, TOutput> options, IFullModel<T, TInput, TOutput> model,
        IOptimizer<T, TInput, TOutput> optimizer, SearchData data)
    {
        if (options.ResumeFolder is not { } folder)
        {
            return options.ResumeLabel is null
                ? null
                : throw new InvalidOperationException(
                    $"{nameof(options.ResumeLabel)} names a search that is kept in a folder. Set {nameof(options.ResumeFolder)} too.");
        }

        if (string.IsNullOrWhiteSpace(folder))
        {
            throw new ArgumentException($"{nameof(options.ResumeFolder)} is empty. Name a folder, or leave it null.", nameof(options));
        }

        RequireLabel(search, options, optimizer);
        var random = search as HyperparameterOptimizerBase<T, TInput, TOutput>;
        var journal = SearchJournal.Open(
            folder,
            seed =>
            {
                // Random weights that nobody chose come from the folder's seed. Others are compared with those of the folder.
                (model as NeuralNetworkBase<T>)?.TryAdoptRunSeed(FitSeed.Derive(seed, StartingWeightsSeed));
                return DescribeSearch(search, searchSpace, options, model, optimizer, data).Values;
            },
            random?.Seed ?? RandomHelper.CreateSecureRandom().Next(),
            options.CrossValidator is CrossValidators.CrossValidatorBase<T, TInput, TOutput> validator
                ? new ValidatorSplits(validator)
                : null);

        // Also without a folder of an earlier search: a search object that was used before has drawn already.
        random?.StartDrawing(journal.Seed);
        return journal;
    }

    private const string StartingWeightsSeed = "search/weights";

    /// <summary>
    /// Gives a trial the seed of the kept search wherever nobody chose one, so that a trial that has to be trained again
    /// ends as it did before.
    /// </summary>
    /// <param name="newWeights">Whether the model was built for the trial, rather than copied with its weights.</param>
    private static void SeedTrial(
        int seed, IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, bool newWeights)
    {
        if (model is NeuralNetworkBase<T> network)
        {
            if (newWeights) network.TryAdoptRunSeed(FitSeed.Derive(seed, StartingWeightsSeed));
            network.SeedUnchosenDraws(FitSeed.Derive(seed, "search/draws"));
        }

        if (optimizer is ITakesRunSeed run) run.RunSeed = FitSeed.Derive(seed, "search/optimizer");
    }

    /// <summary>A cross-validator keeps drawing from one stream, so trials that are not run again have to move it.</summary>
    private sealed class ValidatorSplits : SearchJournal.ISplitState
    {
        private readonly CrossValidators.CrossValidatorBase<T, TInput, TOutput> _validator;

        public ValidatorSplits(CrossValidators.CrossValidatorBase<T, TInput, TOutput> validator) => _validator = validator;

        public byte[] Save() => _validator.SaveSplitState();

        public void Restore(byte[] state) => _validator.RestoreSplitState(state);
    }

    // What code does cannot be compared, so the user has to say when it is the same.
    private static void RequireLabel(
        IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchOptions<T, TInput, TOutput> options,
        IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (!string.IsNullOrWhiteSpace(options.ResumeLabel)) return;
        var own = new List<string>();
        if (options.Scorer is not null) own.Add(nameof(options.Scorer));
        if (options.ModelFactory is not null) own.Add(nameof(options.ModelFactory));
        foreach (object? part in new object?[] { search, options.CrossValidator, options.Pruner, optimizer })
        {
            if (part is not null && part.GetType().Assembly != typeof(SearchJournal).Assembly) own.Add(part.GetType().Name);
        }

        if (own.Count == 0) return;
        throw new InvalidOperationException(
            $"The search is kept in a folder and uses code of your own ({string.Join(", ", own)}), and a later build cannot " +
            $"tell whether that code has changed. Set {nameof(options.ResumeLabel)} to a text that you change with the code.");
    }

    /// <summary>Everything that decides what the trials of a search do.</summary>
    private SettingsDescription<T> DescribeSearch(
        IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchSpace searchSpace,
        HyperparameterSearchOptions<T, TInput, TOutput> options, IFullModel<T, TInput, TOutput> model,
        IOptimizer<T, TInput, TOutput> optimizer, SearchData data)
    {
        var settings = new SettingsDescription<T>();
        var assembly = typeof(SearchJournal).Assembly;
        settings.Values["library version"] = assembly.GetName().Version?.ToString() ?? "unknown";
        settings.Add("number type", typeof(T));
        settings.Add("search", search);
        settings.Add("search seed", (search as HyperparameterOptimizerBase<T, TInput, TOutput>)?.Seed);
        settings.Add("search space", searchSpace.Parameters);
        settings.Add("number of trials", _hyperparameterTrials);
        settings.Add("metric", options.Metric);
        settings.Add("scorer is better when higher", options.Scorer is null ? null : options.ScorerGreaterIsBetter);
        settings.Add("RestartPromotedTrials", options.RestartPromotedTrials);
        settings.Add("cross-validator", options.CrossValidator);
        settings.Add("pruner", options.Pruner);
        settings.Add("ResumeLabel", options.ResumeLabel);

        if (_modelFactorySession is null) DescribeModel(settings, model);
        settings.Add("optimizer", optimizer.GetType());
        settings.Add("optimizer options", optimizer.GetOptions());
        settings.Add("loss", _configuredLossFunction);
        settings.Add("credit rule", _creditRule);
        settings.Add("regularization", _regularization);
        settings.Add("learning rate schedule", _configuredLearningRateScheduler);
        settings.Add("stopping criterion", _configuredStoppingCriterion);
        settings.Add("mixed precision", _mixedPrecisionConfig);
        settings.Add("LoRA", _loraConfiguration);
        settings.Add("training memory", _memoryConfig);
        settings.Add("training pipeline", _trainingPipelineConfiguration);
        settings.Add("allows nondeterminism", _allowNondeterminism);
        settings.Add("preprocessing", _preprocessingPipeline);
        settings.Add("target preprocessing", _targetPipeline);
        settings.Add("loader transform", UnfittedLoader?.UnfittedTransform);

        settings.Add("training features", data.Split.XTrain);
        settings.Add("training targets", data.Split.YTrain);
        settings.Add("validation features", data.Split.XValidation);
        settings.Add("validation targets", data.Split.YValidation);
        settings.Add("row data", data.RowData);
        if (options.CrossValidator is not null)
        {
            settings.Add("cross-validated features", data.FoldFeatures);
            settings.Add("cross-validated targets", data.FoldTargets);
            settings.Add("cross-validated row data", data.FoldRowData);
        }

        return settings;
    }

    private static void DescribeModel(SettingsDescription<T> settings, IFullModel<T, TInput, TOutput> model)
    {
        settings.Add("model", model.GetType());
        settings.Add("model options", (model as IConfigurableModel<T>)?.GetOptions());

        // Trials of a network start from its weights. A copy is read, because reading creates weights that do not exist yet.
        if (model is not NeuralNetworkBase<T> network || network.DeepCopy() is not NeuralNetworkBase<T> copy) return;
        settings.Add(SearchJournal.StartingWeights, copy.GetParameters());
        for (int i = 0; i < copy.Layers.Count; i++)
        {
            settings.Add($"model layer {i}", copy.Layers[i].GetType());
            settings.Add($"model layer {i} settings", (copy.Layers[i] as NeuralNetworks.Layers.LayerBase<T>)?.GetMetadata());
        }
    }

    private static void ReportReplayedTrials(SearchJournal journal, string folder)
    {
        if (journal.Replayed == 0) return;
        Console.WriteLine($"[AiDotNet] The hyperparameter search took {journal.Replayed} finished trials from {folder}.");
    }
}
