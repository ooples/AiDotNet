using System.Runtime.CompilerServices;
using AiDotNet.NeuralNetworks;
using AiDotNet.TimeSeries;

namespace AiDotNet;

// A hyperparameter search whose models come from a factory. The build needs a model before the search starts, so the
// first model the factory returns for random values stands in for the configured one until the search has a winner.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const int MaxFactoryProbes = 20;

    private ModelFactorySession? _modelFactorySession;

    /// <summary>What a build knows about its model factory.</summary>
    private sealed class ModelFactorySession
    {
        private readonly Func<HyperparameterValues, IFullModel<T, TInput, TOutput>> _factory;
        private readonly HashSet<string> _read = new(StringComparer.Ordinal);
        private readonly ConditionalWeakTable<object, object> _returned = new();
        private readonly Random _random = RandomHelper.CreateSeededRandom(0);
        private Exception? _firstProbeFailure;
        private int _probes;

        public ModelFactorySession(
            Func<HyperparameterValues, IFullModel<T, TInput, TOutput>> factory, HyperparameterSearchSpace searchSpace,
            IOptimizer<T, TInput, TOutput>? configuredOptimizer)
        {
            _factory = factory;
            SearchSpace = searchSpace;
            ConfiguredOptimizer = configuredOptimizer;
        }

        public HyperparameterSearchSpace SearchSpace { get; }

        /// <summary>The optimizer from <c>ConfigureOptimizer</c>, which every trial copies.</summary>
        public IOptimizer<T, TInput, TOutput>? ConfiguredOptimizer { get; }

        /// <summary>The model that stands in for the configured one until the search has a winner.</summary>
        public IFullModel<T, TInput, TOutput>? Template { get; set; }

        /// <summary>Whether a name is the factory's: it read the name, or the name says so.</summary>
        public bool Owns(string name) => _read.Contains(name)
            || name.StartsWith(HyperparameterValues.FactoryPrefix, StringComparison.Ordinal);

        /// <summary>Calls the factory with one trial's values.</summary>
        public IFullModel<T, TInput, TOutput> Create(IReadOnlyDictionary<string, object> values)
        {
            // The names a search adds itself, such as its training budget, are not the factory's to read.
            var own = values.Where(value => SearchSpace.Parameters.ContainsKey(value.Key))
                .ToDictionary(value => value.Key, value => value.Value, StringComparer.Ordinal);
            var model = _factory(new HyperparameterValues(own, name => _read.Add(name)))
                ?? throw new ModelFactoryContractException("The model factory returned null. Return a new model for every call.");
            if (_returned.TryGetValue(model, out _))
            {
                throw new ModelFactoryContractException(
                    "The model factory returned the same model twice, so a trial would go on from another trial's " +
                    "training. Return a new model for every call.");
            }

            _returned.Add(model, model);
            return model;
        }

        /// <summary>
        /// Calls the factory with random values, or returns <c>null</c> once the probes are used up. Values the factory
        /// rejects count as a probe: a search space may contain combinations that make no model.
        /// </summary>
        public IFullModel<T, TInput, TOutput>? Probe()
        {
            while (_probes < MaxFactoryProbes)
            {
                _probes++;
                var values = SearchSpace.Parameters.ToDictionary(
                    parameter => parameter.Key, parameter => parameter.Value.Sample(_random), StringComparer.Ordinal);
                try
                {
                    return Create(values);
                }
                catch (Exception ex) when (ex is not (ModelFactoryContractException or OperationCanceledException or OutOfMemoryException))
                {
                    _firstProbeFailure ??= ex;
                }
            }

            return null;
        }

        public InvalidOperationException EveryProbeFailed() => new(
            $"The model factory failed for all {MaxFactoryProbes} random settings it was tried with. The first error was: " +
            _firstProbeFailure?.Message, _firstProbeFailure);
    }

    /// <summary>The factory broke its contract, which no other setting would repair.</summary>
    private sealed class ModelFactoryContractException : InvalidOperationException
    {
        public ModelFactoryContractException(string message)
            : base(message)
        {
        }
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildWithModelFactoryAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var session = StartModelFactorySession();
        try
        {
            _modelFactorySession = session;
            session.Template = session.Probe() ?? throw session.EveryProbeFailed();
            if (session.Template is ISelfSupervisedModel)
            {
                throw new NotSupportedException(
                    $"{session.Template.GetType().Name} trains on its own objective, which a hyperparameter search does " +
                    "not support.");
            }

            _model = session.Template;
            return await BuildCoreAsync(cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            ReleaseModelOptimizer();
            _modelFactorySession = null;
            _model = null;
            _optimizer = session.ConfiguredOptimizer;
            _memorySettingsBeforeBuilder = null;
            (session.Template as IDisposable)?.Dispose();
        }
    }

    private ModelFactorySession StartModelFactorySession()
    {
        const string factoryName = nameof(HyperparameterSearchOptions<T, TInput, TOutput>.ModelFactory);
        var factory = _hyperparameterSearchOptions?.ModelFactory
            ?? throw new InvalidOperationException($"{factoryName} is not set.");
        if (_model is not null)
        {
            throw new InvalidOperationException(
                $"Both {nameof(ConfigureModel)} and {factoryName} are set, so it is not clear which model to train. " +
                "Remove one of the two.");
        }

        if (_hyperparameterOptimizer is null || _hyperparameterSearchSpace is not { Parameters.Count: > 0 } searchSpace)
        {
            throw new InvalidOperationException(
                $"{factoryName} needs a search space with at least one name. Pass it to {nameof(ConfigureHyperparameterOptimizer)}.");
        }

        var refused = new List<string>();
        if (_autoMLModel is not null || _autoMLOptions is not null) refused.Add(nameof(ConfigureAutoML));
        if (_selfSupervisedLearningConfig is not null) refused.Add(nameof(ConfigureSelfSupervisedLearning));
        if (_rlOptions?.Environment is not null) refused.Add(nameof(ConfigureReinforcementLearning));
        if (_metaLearner is not null) refused.Add(nameof(ConfigureMetaLearning));
        if (refused.Count > 0)
        {
            throw new NotSupportedException(
                $"{factoryName} cannot be combined with {string.Join(", ", refused)}. Remove one of the two.");
        }

        if (_sampleObjectiveBuild is not null || _dataLoader is not IInputOutputDataLoader<T, TInput, TOutput>)
        {
            throw new NotSupportedException(
                $"{factoryName} needs training inputs and targets in memory: pass them to {nameof(BuildAsync)} or configure " +
                "a data loader that has them.");
        }

        return new ModelFactorySession(factory, searchSpace, _optimizer);
    }

    /// <summary>
    /// Checks, before the first trial, that the factory or an option of a model it builds uses every name.
    /// </summary>
    private void CheckFactoryNames(
        ModelFactorySession session, IFullModel<T, TInput, TOutput> template, IOptimizer<T, TInput, TOutput> optimizer)
    {
        var open = new Dictionary<string, ArgumentException>(StringComparer.Ordinal);
        var used = new HashSet<string>(StringComparer.Ordinal);
        void Match(IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> trainer)
        {
            var unmatched = new Dictionary<string, ArgumentException>(StringComparer.Ordinal);
            _ = new HyperparameterAssignment(
                session.SearchSpace, (model as IConfigurableModel<T>)?.GetOptions(), OptimizerOptionsFor(model, trainer),
                session.Owns, (name, error) => unmatched[name] = error);
            foreach (string name in session.SearchSpace.Parameters.Keys)
            {
                if (!unmatched.TryGetValue(name, out var error)) used.Add(name);
                else if (!open.ContainsKey(name)) open[name] = error;
            }

            foreach (string name in used) open.Remove(name);
        }

        Match(template, optimizer);
        try
        {
            while (open.Count > 0 && session.Probe() is { } probe)
            {
                try
                {
                    UseFactoryModel(session, probe);
                    Match(probe, ResolveBuildOptimizer(probe));
                }
                finally
                {
                    ReleaseModelOptimizer();
                    (probe as IDisposable)?.Dispose();
                }
            }
        }
        finally
        {
            UseFactoryModel(session, template);
        }

        if (open.Count == 0) return;
        var first = open.First();
        throw new ArgumentException(
            $"The model factory did not read '{first.Key}' in {MaxFactoryProbes} tries with random values, and no option " +
            $"has that name. If the factory reads it only in rare cases, name it " +
            $"'{HyperparameterValues.FactoryPrefix}{first.Key}'. {first.Value.Message}", first.Value);
    }

    /// <summary>
    /// Builds one trial's model with the factory and gives it everything the build gives a configured model.
    /// </summary>
    private (IFullModel<T, TInput, TOutput> Model, IOptimizer<T, TInput, TOutput> Optimizer) InstallFactoryTrial(
        ModelFactorySession session, IReadOnlyDictionary<string, object> values, SearchData data)
    {
        var model = session.Create(values);
        if ((model is TimeSeriesModelBase<T>) != (session.Template is TimeSeriesModelBase<T>))
        {
            throw new ModelFactoryContractException(
                "The model factory returns both time series models and other models. The rows are split in time order for " +
                "one and shuffled for the other, so their scores cannot be compared. Search them separately.");
        }

        UseFactoryModel(session, model);
        var optimizer = ResolveBuildOptimizer(model);
        var assignment = new HyperparameterAssignment(
            session.SearchSpace, (model as IConfigurableModel<T>)?.GetOptions(), OptimizerOptionsFor(model, optimizer),
            session.Owns, (_, _) => { });
        if (assignment.ChangesModel)
        {
            model = WithModelOptions(model, assignment, values);
            UseFactoryModel(session, model);
            optimizer = ResolveBuildOptimizer(model);
        }

        // As the build prepares a configured model.
        ApplyGradientCheckpointingFromMemoryConfig();
        ApplyWeightStreamingConfig();
        if (model is NeuralNetworkBase<T> network)
        {
            network.UseOwnCompilationSettings(
                _compilationOptions, _explicitJitCompilationConfig is not null ? _jitCompilationConfig : null);
        }

        ApplyConfiguredLossFunction();
        if (_trainsWithModelOptimizer) ApplyConfiguredLearningRateScheduler();
        ConfigureDocumentTransformers(model);
        ApplyConfiguredCreditRule();
        _trainingSteps = ApplyTrainingLength(
            optimizer.GetOptions(),
            StepsPerEpoch(InputHelper<T, TInput>.GetBatchSize(data.Split.XTrain), ResolveConfiguredDirectBatchSize(32)),
            lengthSetElsewhere: false);

        // The sample is already in memory, so this completes at once.
        ApplyConfiguredLoRAAdaptersAsync(
            () => Task.FromResult(data.WarmupSample()),
            sampleIsModelInput: _preprocessingPipeline is null).ConfigureAwait(false).GetAwaiter().GetResult();
        return (model, InstallTrialOptimizer(model, optimizer, assignment, values));
    }

    /// <summary>Puts a factory's model in place, with the configured optimizer or else the model's own.</summary>
    private void UseFactoryModel(ModelFactorySession session, IFullModel<T, TInput, TOutput> model)
    {
        ReleaseModelOptimizer();
        _optimizer = session.ConfiguredOptimizer;
        _model = model;
        AdoptModelOptimizer();
    }
}
