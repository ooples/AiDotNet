using System.Runtime.ExceptionServices;
using AiDotNet.AutoML;
using AiDotNet.DistributedTraining;
using AiDotNet.Evaluation;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Models.Inputs;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet;

// Hyperparameter search: every trial trains a fresh model with its own values, and the winning values are the ones
// the final training uses.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private HyperparameterSearchOptions<T, TInput, TOutput>? _hyperparameterSearchOptions;

    // The configured model and optimizer while a trial's own stand in for them.
    private (IFullModel<T, TInput, TOutput>? Model, IOptimizer<T, TInput, TOutput>? Optimizer)? _configuredBeforeSearch;

    /// <summary>The rows a search trains and scores its trials on, after the split and the preprocessing.</summary>
    private sealed class SearchData
    {
        public SearchData(
            OptimizationInputData<T, TInput, TOutput> split, TrainingRowData<T, TInput, TOutput>? rowData,
            Func<TInput> warmupSample, TInput foldFeatures, TOutput foldTargets,
            TrainingRowData<T, TInput, TOutput>? foldRowData)
        {
            Split = split;
            RowData = rowData;
            WarmupSample = warmupSample;
            FoldFeatures = foldFeatures;
            FoldTargets = foldTargets;
            FoldRowData = foldRowData;
        }

        public OptimizationInputData<T, TInput, TOutput> Split { get; }

        public TrainingRowData<T, TInput, TOutput>? RowData { get; }

        /// <summary>One raw input, from which a model learns its layer sizes before LoRA adapters are attached.</summary>
        public Func<TInput> WarmupSample { get; }

        /// <summary>The training rows before any transform; cross-validation fits the transforms on each fold.</summary>
        public TInput FoldFeatures { get; }

        public TOutput FoldTargets { get; }

        public TrainingRowData<T, TInput, TOutput>? FoldRowData { get; }
    }

    /// <summary>
    /// Runs the configured search and leaves the winning model and optimizer, untrained, in place of the configured
    /// ones until <see cref="RestoreConfigurationAfterSearch"/>. A search that changes no option of the model leaves the
    /// configured model in place.
    /// </summary>
    /// <returns>The search result, with every score in the units and direction of its metric.</returns>
    private (HyperparameterOptimizationResult<T> Result, IFullModel<T, TInput, TOutput> Model,
        IOptimizer<T, TInput, TOutput> Optimizer) SearchHyperparameters(
        IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchSpace searchSpace,
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, SearchData data,
        Action<IReadOnlyDictionary<string, object>> trialStarted, FailureSharingBackend<T>? processes,
        CancellationToken cancellationToken)
    {
        RefuseUnsearchableTraining();
        var options = _hyperparameterSearchOptions ?? new HyperparameterSearchOptions<T, TInput, TOutput>();
        if (processes is not null) RefuseUnsharedSearch(search, options);
        var scoring = new TrialScoring(options, model, data.Split.YTrain, _targetPipeline);
        if (options.CrossValidator is null && !HasRows(data.Split.XValidation))
        {
            throw new InvalidOperationException(
                "The hyperparameter search has no validation rows to score its trials on. Supply more rows, or set " +
                $"{nameof(HyperparameterSearchOptions<T, TInput, TOutput>)}.{nameof(options.CrossValidator)}.");
        }

        Func<IReadOnlyDictionary<string, object>, (IFullModel<T, TInput, TOutput>, IOptimizer<T, TInput, TOutput>)> install;
        HyperparameterAssignment? assignment = null;
        if (_modelFactorySession is { } session)
        {
            CheckFactoryNames(session, model, optimizer);
            install = values => InstallFactoryTrial(session, values, data);
        }
        else
        {
            var matched = assignment = new HyperparameterAssignment(
                searchSpace, (model as IConfigurableModel<T>)?.GetOptions(), OptimizerOptionsFor(model, optimizer));
            install = values => InstallTrial(model, optimizer, matched, values);
        }

        (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer)? installed = null;
        int? keptSeed = null;
        var installNew = install;
        install = values =>
        {
            var made = installNew(values);
            installed = made;
            if (keptSeed is int seed) SeedTrial(seed, made.Item1, made.Item2, newWeights: assignment is not { ChangesModel: false });
            ShareStartingWeights(processes, made.Item1);
            return made;
        };

        var configured = (Model: _model, Optimizer: _optimizer);
        var budget = TrialBudget.For(search, searchSpace);
        if (budget is not null) RequireEpochs(model, optimizer, data, SharesEpochs);
        else if (options.RestartPromotedTrials)
        {
            throw new InvalidOperationException(
                $"{nameof(options.RestartPromotedTrials)} is for searches that promote trials to more epochs (ASHA and " +
                $"Hyperband), and {search.GetType().Name} trains every trial once.");
        }

        var pruner = options.Pruner;
        if (pruner is not null)
        {
            RequirePrunableSearch(search, options, budget);
            RequireEpochs(model, optimizer, data, ComparesEpochs);
            pruner.Reset();
        }

        var populationSearch = search as PopulationBasedTrainingOptimizer<T, TInput, TOutput>;
        var population = populationSearch is null
            ? null
            : PreparePopulation(populationSearch, searchSpace, options, assignment, model, optimizer, data);
        bool goesOn = population is not null || (budget is not null && !options.RestartPromotedTrials);
        if (goesOn) RequireCopyableOptimizer(optimizer, model);

        using var journal = OpenJournal(search, searchSpace, options, model, optimizer, data);
        keptSeed = journal?.Seed;

        ExceptionDispatchInfo? firstFailure = null;
        bool stopped = false;
        bool pruned = false;

        T Objective(Dictionary<string, object> values)
        {
            if (stopped) throw new OperationCanceledException("The search was stopped.");
            bool toRecord = false;
            var epochScores = new List<double>();
            try
            {
                cancellationToken.ThrowIfCancellationRequested();
                trialStarted(values);

                // A failure that stops the search is tried again: its cause may be gone.
                if (journal?.Next(values) is { } finished && (finished.Error is null || !options.ThrowOnTrialFailure))
                {
                    if (budget?.KeepReplayed(values, new SavedTrial(journal.Current, finished.TrainingNotKept)) is int before)
                    {
                        journal.DropTraining(before);
                    }

                    if (population is not null)
                    {
                        var member = population.MemberOf(values);
                        (member.Trial, member.Copied, member.Values) = (null, null, values);
                        member.ChangesSettings = false;
                        member.Saved = finished.Error is null ? new SavedTrial(journal.Current, finished.TrainingNotKept) : null;
                    }

                    if (pruner is not null) ReplayEpochs(pruner, search, finished, scoring);
                    return ScoreFor(search.Maximize, finished.ScoreOrThrow(), scoring);
                }

                toRecord = journal is not null;
                double score = RequireRankable(budget is not null
                    ? ScoreBudgetedTrial(budget, values, install, options.CrossValidator, options.RestartPromotedTrials, data,
                        scoring, journal, options.IncludeTrainingData)
                    : population is not null
                        ? ScoreMember(population, values, install, data, scoring, journal, options.IncludeTrainingData)
                        : pruner is not null
                            ? ScorePrunableTrial(
                                pruner, search, install(values), data, scoring, epochScores, cancellationToken)
                            : ScoreTrial(install(values), options.CrossValidator, data, scoring));
                journal?.Record(values, score, error: null, epochScores);
                if (budget?.TookNumber is int continued) journal?.DropTraining(continued);
                return ScoreFor(search.Maximize, score, scoring);
            }
            catch (HyperparameterOptimization.TrialPrunedException ex)
            {
                pruned = true;
                if (toRecord) journal?.Record(values, double.NaN, ex, epochScores);
                throw;
            }
            catch (Exception ex)
            {
                firstFailure ??= ExceptionDispatchInfo.Capture(ex);
                if (ex is OperationCanceledException or ModelFactoryContractException or PopulationTrainingException
                    || options.ThrowOnTrialFailure)
                {
                    stopped = true;
                    firstFailure = ExceptionDispatchInfo.Capture(ex);
                }
                else
                {
                    if (toRecord && ex is not (OutOfMemoryException or IOException))
                    {
                        journal?.Record(values, double.NaN, ex, epochScores);
                    }

                    System.Diagnostics.Trace.TraceWarning($"[AiDotNet] A hyperparameter trial failed: {ex.Message}");
                }

                throw;
            }
            finally
            {
                (_model, _optimizer) = configured;
                if (!goesOn && installed is { } trained) ReleaseTrial(trained, model, optimizer);
                installed = null;
            }
        }

        // A trial that failed in another process only shows here.
        void StopEverywhere(Exception ex)
        {
            if (stopped || !options.ThrowOnTrialFailure) return;
            stopped = true;
            firstFailure = ExceptionDispatchInfo.Capture(ex);
        }

        HyperparameterOptimizationResult<T> result;
        try
        {
            if (populationSearch is not null && population is not null)
            {
                populationSearch.MembersCopied = pairs => CopyMembers(population, pairs);
            }

            result = RunSearch(
                search, searchSpace, processes, Objective, population?.Trials ?? _hyperparameterTrials, StopEverywhere);
        }
        catch (InvalidOperationException) when (firstFailure is not null && !stopped)
        {
            throw EveryTrialFailed(firstFailure.SourceException);
        }
        catch (InvalidOperationException ex) when (pruned && !stopped)
        {
            throw new InvalidOperationException(
                $"No hyperparameter trial finished, so there are no winning settings: {nameof(options.Pruner)} stopped them " +
                "all. Give it a less strict threshold or more warm-up steps.", ex);
        }
        catch (Exception) when (stopped && firstFailure is not null)
        {
            firstFailure.Throw();
            throw;
        }
        finally
        {
            if (populationSearch is not null) populationSearch.MembersCopied = null;
        }

        if (stopped) firstFailure?.Throw();
        if (journal is not null && options.ResumeFolder is { } folder)
        {
            journal.DropAllTraining(keep: population is null ? null : result.BestTrial?.TrialNumber);
            ReportReplayedTrials(journal, folder);
        }

        if (result.BestTrial is null) throw EveryTrialFailed(firstFailure?.SourceException);

        if (search.Maximize != scoring.HigherIsBetter) result = WithNegatedScores(result);
        // A factory's model is only in place for the length of the build, which removes it itself.
        if (_modelFactorySession is null) _configuredBeforeSearch = configured;
        if (population is not null)
        {
            var (member, memberOptimizer) = TakeOverMember(population, result.BestParameters, install, journal, data);
            return (result, member, memberOptimizer);
        }

        if (assignment is { ChangesModel: false } unchanged)
        {
            // Every trial trained a copy, so the configured model still has its starting weights.
            _model = model;
            var final = InstallTrialOptimizer(model, optimizer, unchanged, result.BestParameters);
            if (keptSeed is int seed) SeedTrial(seed, model, final, newWeights: false);
            return (result, model, final);
        }

        var (winner, winnerOptimizer) = install(result.BestParameters);
        return (result, winner, winnerOptimizer);
    }

    /// <summary>Frees what a finished trial holds. A lent optimizer goes back to the configured model.</summary>
    private static void ReleaseTrial(
        (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) trial,
        IFullModel<T, TInput, TOutput> configuredModel, IOptimizer<T, TInput, TOutput> configuredOptimizer)
    {
        try
        {
            if (ReferenceEquals(trial.Optimizer, configuredOptimizer))
            {
                configuredOptimizer.SetModel(configuredModel);
            }
            else
            {
                Disconnect(trial.Optimizer);
                if (trial.Optimizer is IDisposable disposable) disposable.Dispose();
                else if (trial.Optimizer is IGradientBasedOptimizer<T, TInput, TOutput> gradient) gradient.DisposeGpuState();
            }
        }
        finally
        {
            if (!ReferenceEquals(trial.Model, configuredModel)) (trial.Model as IDisposable)?.Dispose();
        }
    }

    private static void Disconnect(IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (optimizer is OptimizerBase<T, TInput, TOutput> own) own.DataParallel?.Disconnect(own);
    }

    /// <summary>Refuses what several processes cannot search together.</summary>
    private void RefuseUnsharedSearch(
        IHyperparameterOptimizer<T, TInput, TOutput> search, HyperparameterSearchOptions<T, TInput, TOutput> options)
    {
        var refused = new List<string>();
        if (search is PopulationBasedTrainingOptimizer<T, TInput, TOutput>)
            refused.Add($"{ModelName(search)}: its members copy each other's training. Use another search.");
        if (search is HyperparameterOptimizerBase<T, TInput, TOutput> { MaxResource: not null } && !options.RestartPromotedTrials)
            refused.Add($"{ModelName(search)}, which goes on with promoted trials. Set {nameof(options.RestartPromotedTrials)}.");
        if (options.Pruner is not null) refused.Add($"{nameof(options.Pruner)}.");
        if (options.ResumeFolder is not null) refused.Add($"{nameof(options.ResumeFolder)}.");
        if (options.ModelFactory is not null) refused.Add($"{nameof(options.ModelFactory)}.");
        ThrowIfRefused(refused, "A hyperparameter search on several processes does not support:");
    }

    private static void RequireCopyableOptimizer(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model)
    {
        try
        {
            CopyOptimizer(optimizer, model);
        }
        catch (InvalidOperationException ex)
        {
            throw new NotSupportedException(
                $"This search trains several trials side by side, and {ModelName(optimizer)} cannot be copied for them: " +
                $"{ex.Message}", ex);
        }
    }

    private static double RequireRankable(double score)
        => double.IsNaN(score) || double.IsInfinity(score)
            ? throw new InvalidOperationException($"The trial's score is {score}, so it cannot be ranked.")
            : score;

    /// <summary>A score as someone sees it who looks for the highest or for the lowest value.</summary>
    private static T ScoreFor(bool maximize, double score, TrialScoring scoring)
        => MathHelper.GetNumericOperations<T>().FromDouble(maximize == scoring.HigherIsBetter ? score : -score);

    /// <summary>The optimizer options a search may change, or <c>null</c> when no optimizer trains the model.</summary>
    private object? OptimizerOptionsFor(IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer)
        => !UseDirectTrainingPath(model)
            && !(model is IDirectFitModel { FitsInTrain: true }
                && _optimizer is null or IGradientBasedOptimizer<T, TInput, TOutput>)
            ? optimizer.GetOptions()
            : null;

    /// <summary>Puts the configured model and optimizer back once a build that searched has ended.</summary>
    private void RestoreConfigurationAfterSearch()
    {
        _trainedInSearch = null;
        if (_configuredBeforeSearch is not { } configured) return;
        _model = configured.Model;
        if (configured.Optimizer is ITakesRunSeed lent) lent.RunSeed = null;

        // The network's own optimizer is only held for the length of the build, which has ended.
        if (_optimizer is not null) _optimizer = configured.Optimizer;
        _configuredBeforeSearch = null;
    }

    private static InvalidOperationException EveryTrialFailed(Exception? first)
        => new("No hyperparameter trial finished, so there are no winning settings. " +
            (first is null ? "The search returned no best trial." : $"The first error was: {first.Message}"), first);

    private void RefuseUnsearchableTraining()
    {
        var refused = new List<string>();
        if (_federatedLearningOptions is not null) refused.Add(nameof(ConfigureFederatedLearning));
        if (_knowledgeDistillationOptions is not null || _configuredDistillationStrategy is not null)
            refused.Add(nameof(ConfigureKnowledgeDistillation));
        if (_continualLearningEnabled) refused.Add(nameof(ConfigureContinualLearning));
        if (_imageDataLoader is not null) refused.Add("an image data loader");
        if (_model is SurvivalAnalysis.SurvivalModelBase<T> { HasSuppliedEvents: true }) refused.Add("survival events");
        if (_model is CausalInference.CausalModelBase<T> { HasSuppliedTreatment: true }) refused.Add("a treatment indicator");
        if (refused.Count == 0) return;
        throw new NotSupportedException(
            $"A hyperparameter search cannot be combined with {string.Join(", ", refused)}: the trials would not be " +
            "trained the way the final model is. Remove one of the two.");
    }

    /// <summary>
    /// Builds an untrained model and optimizer with one trial's values and puts them in place of the configured ones,
    /// so that every setting the build reads from them is the trial's.
    /// </summary>
    private (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) InstallTrial(
        IFullModel<T, TInput, TOutput> template, IOptimizer<T, TInput, TOutput> optimizerTemplate,
        HyperparameterAssignment assignment, IReadOnlyDictionary<string, object> values)
    {
        var model = CreateTrialModel(template, assignment, values);
        _model = model;
        ApplyConfiguredLossFunction();
        ApplyConfiguredCreditRule();
        return (model, InstallTrialOptimizer(model, optimizerTemplate, assignment, values));
    }

    /// <summary>Gives the installed trial model an optimizer of its own, with the trial's values.</summary>
    private IOptimizer<T, TInput, TOutput> InstallTrialOptimizer(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizerTemplate,
        HyperparameterAssignment assignment, IReadOnlyDictionary<string, object> values)
    {
        var mixedPrecision = _mixedPrecisionConfig is null ? null : ResolveMixedPrecisionConfig(_mixedPrecisionConfig);
        if (mixedPrecision is not null && model is NeuralNetworkBase<T> { IsMixedPrecisionEnabled: false } network)
        {
            network.EnableMixedPrecision(mixedPrecision);
        }

        var optimizer = PrepareTrialOptimizer(CreateTrialOptimizer(model, optimizerTemplate, assignment, values), model);
        if (!ReferenceEquals(optimizer, optimizerTemplate) && optimizer is OptimizerBase<T, TInput, TOutput> own
            && optimizerTemplate is OptimizerBase<T, TInput, TOutput> { DataParallel: { } processes })
        {
            processes.Connect(own);
        }

        // The build trains with the network's own optimizer, which the trial's has to become.
        if (_trainsWithModelOptimizer && model is NeuralNetworkBase<T> trained
            && optimizer is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> trainer
            && !ReferenceEquals(trained.ResolveTrainingOptimizer(), trainer))
        {
            trained.SetBaseTrainOptimizer(trainer);
        }

        // Epochs that are searched replace the length in the model's paper recipe.
        if (assignment.NameOfOptimizerOption(nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.MaxIterations)) is not null)
        {
            _trainingSteps = null;
        }

        if (_optimizer is not null) _optimizer = optimizer;
        return optimizer;
    }

    /// <summary>Gives a new optimizer the settings that the builder holds, and its model.</summary>
    private IOptimizer<T, TInput, TOutput> PrepareTrialOptimizer(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model)
    {
        if (_cacheConfig is not null && optimizer is OptimizerBase<T, TInput, TOutput> cached)
        {
            cached.ApplyCacheConfiguration(_cacheConfig);
        }

        if (optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> gradient)
        {
            gradient.CallerChoseModelLoss = _configuredLossFunction is not null;
            if (_regularization is not null) gradient.SetRegularization(_regularization);
            if (_mixedPrecisionConfig is not null && !gradient.IsMixedPrecisionEnabled)
            {
                gradient.EnableMixedPrecision(ResolveMixedPrecisionConfig(_mixedPrecisionConfig));
            }
        }

        // Also rewinds a learning rate schedule that an earlier trial advanced.
        optimizer.Reset();
        optimizer.SetModel(model);
        return optimizer;
    }

    private IOptimizer<T, TInput, TOutput> CreateTrialOptimizer(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> template,
        HyperparameterAssignment assignment, IReadOnlyDictionary<string, object> values)
    {
        // A network that trains with its own optimizer keeps its copy's own, unless the search changes it: a model with
        // several optimizers steps them all itself.
        // Only a network can be given another optimizer to train itself with.
        if (_trainsWithModelOptimizer && model is IOwnTrainingSetup<T> setup
            && (model is not NeuralNetworkBase<T> || (!assignment.ChangesOptimizer && setup.DeclaresTrainingOptimizer))
            && setup.ResolveTrainingOptimizer() is IOptimizer<T, TInput, TOutput> own)
        {
            assignment.ApplyToOptimizer(own.GetOptions(), values);
            return own;
        }

        // The options are changed before the optimizer is built, because it reads some of them only once.
        IOptimizer<T, TInput, TOutput> draft;
        try
        {
            draft = CopyOptimizer(template, model);
        }
        catch (InvalidOperationException ex)
        {
            // Trials run one after the other, so each can use it in turn.
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] {ModelName(template)} cannot be copied, so all trials use the configured one. {ex.Message}");
            assignment.ApplyToOptimizer(template.GetOptions(), values);
            return template;
        }

        assignment.ApplyToOptimizer(draft.GetOptions(), values);
        return CopyOptimizer(draft, model);
    }

    private static IOptimizer<T, TInput, TOutput> CopyOptimizer(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model)
        => (IOptimizer<T, TInput, TOutput>)CloneEngine.RebuildOptimizer(optimizer, model);

    private IFullModel<T, TInput, TOutput> CreateTrialModel(
        IFullModel<T, TInput, TOutput> template, HyperparameterAssignment assignment,
        IReadOnlyDictionary<string, object> values)
    {
        // A network starts from the weights it was configured with, which only a full copy keeps.
        if (!assignment.ChangesModel)
        {
            return template is NeuralNetworkBase<T>
                ? template.DeepCopy()
                : (IFullModel<T, TInput, TOutput>)CloneEngine.CopyConfiguration(template);
        }

        if (_loraConfiguration is not null)
        {
            throw new NotSupportedException(
                "The search space changes the model's own options, and LoRA adapters are already attached to the model. " +
                "Search optimizer options only, or remove the LoRA configuration.");
        }

        return WithModelOptions(template, assignment, values);
    }

    /// <summary>Rebuilds a model, untrained, with one trial's values in its options.</summary>
    private static IFullModel<T, TInput, TOutput> WithModelOptions(
        IFullModel<T, TInput, TOutput> template, HyperparameterAssignment assignment,
        IReadOnlyDictionary<string, object> values)
    {
        // Built twice: the second time from the changed options, for a model that reads them when it is constructed.
        var draft = (IFullModel<T, TInput, TOutput>)CloneEngine.CopyConfiguration(template);
        var draftOptions = (draft as IConfigurableModel<T>)?.GetOptions()
            ?? throw new InvalidOperationException($"{template.GetType().Name} has no options to change.");
        assignment.ApplyToModel(draftOptions, values);
        var model = (IFullModel<T, TInput, TOutput>)CloneEngine.CopyConfiguration(draft);
        assignment.RequireCarriedOver(
            draftOptions, (model as IConfigurableModel<T>)?.GetOptions(), template.GetType().Name);
        return model;
    }

    private double ScoreTrial(
        (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) trial,
        ICrossValidator<T, TInput, TOutput>? validator, SearchData data, TrialScoring scoring)
    {
        if (validator is null)
        {
            return ScoreOnValidationRows(trial.Model, TrainTrial(trial.Model, trial.Optimizer, data), data, scoring);
        }

        // Every process trains the folds by itself, as it does for the configured cross-validation.
        Disconnect(trial.Optimizer);
        return ScoreFolds(validator, trial.Model, trial.Optimizer, data, scoring);
    }

    private static double ScoreOnValidationRows(
        IFullModel<T, TInput, TOutput> model, OptimizationResult<T, TInput, TOutput> trained, SearchData data,
        TrialScoring scoring)
    {
        var validationX = data.Split.XValidation;
        var validationY = data.Split.YValidation;

        // An optimizer that selected features predicted from its own columns, so its predictions are used as they are.
        var predictions = trained.ValidationResult is { Predictions: { } reported }
                && ConversionsHelper.GetSampleCount<T, TOutput>(reported)
                    == ConversionsHelper.GetSampleCount<T, TOutput>(validationY)
            ? reported
            : NeuralBatchHelper.PredictMaybeBatched(trained.BestSolution ?? model, validationX);
        return scoring.Score(trained.BestSolution ?? model, validationX, validationY, predictions);
    }

    private double ScoreFolds(
        ICrossValidator<T, TInput, TOutput> validator, IFullModel<T, TInput, TOutput> model,
        IOptimizer<T, TInput, TOutput> optimizer, SearchData data, TrialScoring scoring,
        CrossValidators.FoldRuns<T, TInput, TOutput>? foldRuns = null)
    {
        var folds = CrossValidators.CrossValidatorBase<T, TInput, TOutput>.Validate(
            validator, model, data.FoldFeatures, data.FoldTargets, optimizer, FoldPreparation(), data.FoldRowData,
            foldRuns).FoldResults;
        if (folds.Count == 0) throw new InvalidOperationException("The cross-validator returned no folds.");
        return folds.Average(fold =>
        {
            if (fold.Model is not { } foldModel || fold.ValidationIndices is not { Length: > 0 } rows)
            {
                throw new NotSupportedException(
                    $"{validator.GetType().Name} does not report each fold's model and validation rows, which the search " +
                    "needs to score them.");
            }

            var x = SelectRows(data.FoldFeatures, rows);
            var y = SelectRows(data.FoldTargets, rows);
            if (fold.Preparation is { } preparation) x = preparation.Features(x);
            x = CrossValidators.CrossValidatorBase<T, TInput, TOutput>.SelectedColumns(x, fold.SelectedFeatures);
            if (fold.Preparation is not { } prepared)
            {
                return scoring.ScoreInOriginalUnits(foldModel, x, y, NeuralBatchHelper.PredictMaybeBatched(foldModel, x));
            }

            return scoring.ScoreInOriginalUnits(
                foldModel, x, prepared.ScoredTargets(y),
                prepared.ScoredPredictions(NeuralBatchHelper.PredictMaybeBatched(foldModel, x)));
        });
    }

    /// <summary>Trains a trial the way the build trains its final model.</summary>
    private OptimizationResult<T, TInput, TOutput> TrainTrial(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, SearchData data)
    {
        var split = data.Split;
        if (UseDirectTrainingPath(model))
        {
            TrainingRows.Train(model, split.XTrain, split.YTrain, data.RowData);
            return Untested(model);
        }

        if (optimizer.GetOptions() is { } options && model is IHyperparameterAware<T, TInput, TOutput> aware)
        {
            aware.ApplyOptimizerHyperparameters(options);
        }

        if (data.RowData is { } rowData)
        {
            if (rowData.QueryGroups is { } groups && TrainsInGroups(model)
                && model is NeuralNetworkBase<T> grouped
                && split.XTrain is Tensor<T> groupedX && split.YTrain is Tensor<T> groupedY)
            {
                TrainInGroups(
                    grouped, groupedX, groupedY, groups, optimizer, optimizer.GetOptions()?.MaxIterations ?? 100);
            }
            else
            {
                TrainingRows.Train(model, split.XTrain, split.YTrain, rowData);
            }

            return Untested(model);
        }

        if (ShouldUseDirectSupervisedNeuralTraining(model)
            && model is IOwnTrainingSetup<T> network && split.XTrain is Tensor<T> x && split.YTrain is Tensor<T> y)
        {
            TrainTensorNeuralNetworkRows(
                model, network, x, y, optimizer.GetOptions()?.MaxIterations ?? 100, epochBridge: null, optimizer, split,
                _trainingSteps, trial: new TrialLoop(new BestEpoch(), pauses: false));
            return Untested(model);
        }

        // Zero-alloc training scope (#1804): reuse Engine-op scratch across the trial's steps.
        using var arena = AiDotNet.Tensors.Helpers.TensorArena.Create();
        return OptimizeTrial(model, optimizer, split);
    }

    private OptimizationResult<T, TInput, TOutput> OptimizeTrial(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer,
        OptimizationInputData<T, TInput, TOutput> split)
    {
        RequireOptimizerTrainsObjective(optimizer, model, split.XTrain, split.YTrain);
        var trained = optimizer.Optimize(split);
        return trained.BestSolution is not null
            ? trained
            : throw new InvalidOperationException($"{ModelName(optimizer)} returned no trained model for the trial.");
    }

    private static OptimizationResult<T, TInput, TOutput> Untested(IFullModel<T, TInput, TOutput> model)
        => new() { BestSolution = model };

    /// <summary>
    /// Copies a result with every score negated. The search optimizer keeps its own trials as it ranked them.
    /// </summary>
    private static HyperparameterOptimizationResult<T> WithNegatedScores(HyperparameterOptimizationResult<T> result)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var trials = new Dictionary<HyperparameterTrial<T>, HyperparameterTrial<T>>();
        HyperparameterTrial<T> Negated(HyperparameterTrial<T> trial)
        {
            if (!trials.TryGetValue(trial, out var copy)) trials[trial] = copy = trial.WithScores(ops.Negate);
            return copy;
        }

        var best = result.BestTrial is null ? null : Negated(result.BestTrial);
        return new HyperparameterOptimizationResult<T>
        {
            BestTrial = best,
            AllTrials = result.AllTrials.Select(Negated).ToList(),
            BestParameters = result.BestParameters,
            BestObjectiveValue = best is null ? result.BestObjectiveValue : best.ObjectiveValue,
            SearchSpace = result.SearchSpace,
            TotalTrials = result.TotalTrials,
            CompletedTrials = result.CompletedTrials,
            PrunedTrials = result.PrunedTrials,
            FailedTrials = result.FailedTrials,
            TotalTime = result.TotalTime,
            StartTime = result.StartTime,
            EndTime = result.EndTime,
        };
    }

    /// <summary>The measure that ranks a search's trials.</summary>
    private sealed class TrialScoring
    {
        private readonly Func<TOutput, TOutput, double>? _scorer;
        private readonly MetricType _metric;
        private readonly PredictionType _task;
        private readonly Preprocessing.PreprocessingPipeline<T, TOutput, TOutput>? _targetScaling;

        public TrialScoring(
            HyperparameterSearchOptions<T, TInput, TOutput> options, IFullModel<T, TInput, TOutput> model,
            TOutput targets, Preprocessing.PreprocessingPipeline<T, TOutput, TOutput>? targetScaling)
        {
            _targetScaling = targetScaling is { IsFitted: true, SupportsInverseTransform: true } ? targetScaling : null;
            if (options.Scorer is not null && options.Metric is not null)
            {
                throw new InvalidOperationException(
                    $"The hyperparameter search options set both {nameof(options.Scorer)} and {nameof(options.Metric)}. " +
                    "Set one of them.");
            }

            _scorer = options.Scorer;
            _task = TaskOf(model, targetScaling is null ? targets : default);
            _metric = options.Metric
                ?? (_task == PredictionType.Regression ? MetricType.RMSE : MetricType.Accuracy);
            if (_scorer is null && HasNoDirection(_metric))
            {
                throw new NotSupportedException(
                    $"{_metric} has no better direction, so it cannot rank trials. Choose another metric or set " +
                    $"{nameof(options.Scorer)}.");
            }

            HigherIsBetter = _scorer is null ? IsHigherBetter(_metric) : options.ScorerGreaterIsBetter;
        }

        public bool HigherIsBetter { get; }

        public double Score(
            IFullModel<T, TInput, TOutput> model, TInput inputs, TOutput targets, TOutput predictions)
        {
            if (_targetScaling is not null)
            {
                targets = _targetScaling.InverseTransform(targets);
                predictions = _targetScaling.InverseTransform(predictions);
            }

            return ScoreInOriginalUnits(model, inputs, targets, predictions);
        }

        /// <summary>Scores values that the target scaling was already removed from.</summary>
        public double ScoreInOriginalUnits(
            IFullModel<T, TInput, TOutput> model, TInput inputs, TOutput targets, TOutput predictions)
        {
            if (_scorer is not null) return _scorer(targets, predictions);
            return AutoMLModelBase<T, TInput, TOutput>.ScorePredictions(model, inputs, targets, predictions, _task, _metric)
                ?? throw new NotSupportedException(
                    $"{_metric} cannot be computed from the predictions of {model.GetType().Name}. Choose another metric " +
                    $"or set {nameof(HyperparameterSearchOptions<T, TInput, TOutput>.Scorer)}.");
        }

        // The model says what it predicts when it can; whole-number targets alone may be counts or classes. Scaled
        // targets are numeric.
        private static PredictionType TaskOf(IFullModel<T, TInput, TOutput> model, TOutput? targets)
        {
            if (targets is null) return PredictionType.Regression;
            var inferred = PredictionTypeInference.InferFromTargets<T, TOutput>(targets);
            bool classifies = model is IClassifier<T> or Regression.LogisticRegression<T>
                or Regression.MultinomialLogisticRegression<T>;
            if (model is IRegression<T> && !classifies) return PredictionType.Regression;
            if (classifies) return AsClassification(inferred);
            if (model is not NeuralNetworkBase<T> network) return inferred;
            return network.Architecture.TaskType switch
            {
                NeuralNetworkTaskType.BinaryClassification => PredictionType.BinaryClassification,
                NeuralNetworkTaskType.MultiClassClassification or NeuralNetworkTaskType.SequenceClassification
                    or NeuralNetworkTaskType.ImageClassification => AsClassification(inferred),
                NeuralNetworkTaskType.MultiLabelClassification => PredictionType.MultiLabel,
                NeuralNetworkTaskType.Regression or NeuralNetworkTaskType.TimeSeriesForecasting => PredictionType.Regression,
                _ => inferred,
            };
        }

        private static PredictionType AsClassification(PredictionType inferred)
            => inferred == PredictionType.Regression ? PredictionType.MultiClass : inferred;

        private static bool HasNoDirection(MetricType metric)
            => metric is MetricType.MeanBiasError or MetricType.MeanPredictionError or MetricType.MedianPredictionError
                or MetricType.DurbinWatsonStatistic or MetricType.PredictionIntervalCoverage
                or MetricType.Mean or MetricType.Median or MetricType.Mode or MetricType.Variance
                or MetricType.StandardDeviation or MetricType.Range or MetricType.InterquartileRange
                or MetricType.Skewness or MetricType.Kurtosis or MetricType.Min or MetricType.Max or MetricType.N
                or MetricType.FirstQuartile or MetricType.ThirdQuartile or MetricType.MAD;
    }
}
