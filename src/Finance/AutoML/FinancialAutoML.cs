using AiDotNet.Attributes;
using AiDotNet.AutoML;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Finance.AutoML;

/// <summary>
/// AutoML implementation for finance models (forecasting and risk).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// FinancialAutoML searches across a curated set of finance models while preserving
/// the facade pattern. You provide the data and a budget; AutoML selects the model. Forecasting inputs are
/// [samples, time steps, features], risk inputs [samples, features]. Without an architecture in the options the
/// models are sized from the data.
/// </para>
/// <para>
/// <b>For Beginners:</b> This class is a "model picker" for finance tasks.
/// It tries several finance models and chooses the one that scores best on your data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // 64 samples of a window of 8 time steps with 1 feature each
/// var trainInputs = Tensor&lt;float&gt;.CreateRandom(64, 8, 1);
/// var trainTargets = Tensor&lt;float&gt;.CreateRandom(64, 1);
/// var valInputs = Tensor&lt;float&gt;.CreateRandom(16, 8, 1);
/// var valTargets = Tensor&lt;float&gt;.CreateRandom(16, 1);
///
/// var automl = new FinancialAutoML&lt;float&gt;();
/// var bestModel = await automl.SearchAsync(
///     trainInputs, trainTargets,
///     valInputs, valTargets,
///     timeLimit: TimeSpan.FromMinutes(30));
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("AutoML: A Survey of the State-of-the-Art",
    "https://arxiv.org/abs/1908.00709",
    Year = 2021,
    Authors = "Xin He, Kaiyong Zhao, Xiaowen Chu")]
public partial class FinancialAutoML<T> : SupervisedAutoMLModelBase<T, Tensor<T>, Tensor<T>>
{
    private readonly FinancialAutoMLOptions<T> _options;
    private readonly FinancialSearchSpace _financeSearchSpace;
    private readonly FinancialModelFactory<T> _modelFactory;

    // Without an architecture of the caller's, each search takes the shape from its data.
    private readonly bool _architectureGiven;

    /// <summary>
    /// Initializes a new FinancialAutoML instance.
    /// </summary>
    /// <param name="options">AutoML configuration options.</param>
    /// <param name="random">Optional random number generator.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Provide your architecture and choose a budget.
    /// AutoML will take care of model selection.
    /// </para>
    /// </remarks>
    public FinancialAutoML(
        FinancialAutoMLOptions<T>? options = null,
        Random? random = null)
        : base(random)
    {
        _options = options ?? new FinancialAutoMLOptions<T>();
        _architectureGiven = _options.Architecture is not null;
        var architecture = _options.Architecture ?? CreateDefaultArchitecture();

        if (_options.SearchStrategy != AutoMLSearchStrategy.RandomSearch)
        {
            throw new NotSupportedException(
                $"FinancialAutoML currently supports only '{AutoMLSearchStrategy.RandomSearch}'. " +
                $"Received '{_options.SearchStrategy}'.");
        }

        _financeSearchSpace = new FinancialSearchSpace(_options.Domain);
        _modelFactory = new FinancialModelFactory<T>(architecture);

        ApplyBudget(_options.Budget);

        if (_options.CrossValidation is not null)
        {
            CrossValidationOptions = _options.CrossValidation;
        }

        if (_options.OptimizationMetricOverride.HasValue)
        {
            var metric = _options.OptimizationMetricOverride.Value;
            SetOptimizationMetric(metric, maximize: AiModelBuilder<T, Tensor<T>, Tensor<T>>.IsHigherBetter(metric));
        }

        if (_options.CandidateModels is not null && _options.CandidateModels.Count > 0)
        {
            SetCandidateModels(_options.CandidateModels);
        }
        else
        {
            SetCandidateModels(GetDefaultModelsForDomain(_options.Domain));
        }
    }

    private static NeuralNetworkArchitecture<T> CreateDefaultArchitecture() => new(
        inputType: InputType.OneDimensional,
        taskType: NeuralNetworkTaskType.Regression,
        inputSize: 16,
        outputSize: 1);

    // Every trial would fail on such data. Without an architecture the shape of a sample must be readable too.
    private static void RequireOneTargetPerSample(Tensor<T> inputs, Tensor<T> targets, int leastRank)
    {
        if (inputs.Rank < leastRank || inputs.Shape[0] == 0 || targets.Rank < 1 || targets.Shape[0] != inputs.Shape[0])
        {
            throw new ArgumentException(
                $"FinancialAutoML needs one row of inputs and one of targets per sample, got inputs of shape " +
                $"[{string.Join(", ", inputs.Shape.ToArray())}] and targets of shape [{string.Join(", ", targets.Shape.ToArray())}].",
                nameof(inputs));
        }
    }

    /// <summary>
    /// Sizes the candidates for this data: a risk model takes a row of features, a forecaster a window of time steps by
    /// features (a two-dimensional table is one feature per time step). A risk model gives what a row of the targets holds, a
    /// forecaster as many steps as the targets' second axis.
    /// </summary>
    private void TakeShapeFrom(Tensor<T> inputs, Tensor<T> targets)
    {
        int samples = inputs.Shape[0];
        int outputs = Math.Max(1, targets.Length / samples);
        if (_options.Domain == FinancialDomain.Forecasting)
        {
            int steps = inputs.Shape[1];
            int features = Math.Max(1, inputs.Length / samples / Math.Max(1, steps));
            // Targets are [samples, horizon] or [samples, horizon, features], and a forecaster forecasts every feature it reads.
            if (targets.Rank > 3 || (targets.Rank == 3 && targets.Shape[2] != 1 && targets.Shape[2] != features))
            {
                throw new ArgumentException(
                    $"A forecaster of {features} features needs targets of shape [samples, horizon] or [samples, horizon, {features}], " +
                    $"got [{string.Join(", ", targets.Shape.ToArray())}].", nameof(targets));
            }

            var window = new NeuralNetworkArchitecture<T>(
                InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
                inputHeight: steps, inputWidth: features, outputSize: targets.Rank == 3 ? Math.Max(1, targets.Shape[1]) : outputs);
            _modelFactory.UseWindow(window, rowsAreFlat: inputs.Rank == 2);
        }
        else
        {
            _modelFactory.Use(new NeuralNetworkArchitecture<T>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: inputs.Length / samples, outputSize: outputs));
        }
    }

    // A forecaster reads [samples, time steps, features], and takes a table for one window.
    private static Tensor<T> OneFeaturePerStep(Tensor<T> table)
        => table.Rank == 2 ? table.Reshape(new[] { table.Shape[0], table.Shape[1], 1 }) : table;

    /// <summary>
    /// Runs the AutoML search loop.
    /// </summary>
    /// <param name="inputs">Training inputs.</param>
    /// <param name="targets">Training targets.</param>
    /// <param name="validationInputs">Validation inputs.</param>
    /// <param name="validationTargets">Validation targets.</param>
    /// <param name="timeLimit">Time limit for the search.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>The best model found.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> AutoML repeatedly tries candidate models until
    /// it runs out of time or reaches the trial limit.
    /// </para>
    /// <para>
    /// Without an architecture, a forecasting search reads a two-dimensional table as one feature per time step. The
    /// forecaster it returns takes <c>[samples, time steps, 1]</c>.
    /// </para>
    /// <para>An instance runs one search at a time; use one instance per search to run several at once.</para>
    /// </remarks>
    public override async Task<IFullModel<T, Tensor<T>, Tensor<T>>> SearchAsync(
        Tensor<T> inputs,
        Tensor<T> targets,
        Tensor<T> validationInputs,
        Tensor<T> validationTargets,
        TimeSpan timeLimit,
        CancellationToken cancellationToken = default)
    {
        Status = AutoMLStatus.Running;
        TimeLimit = timeLimit;

        try
        {
            EnsureDefaultOptimizationMetric();
            EnsureDefaultCandidateModels();
            RequireOneTargetPerSample(inputs, targets, leastRank: _architectureGiven ? 1 : 2);
            if (!_architectureGiven) TakeShapeFrom(inputs, targets);

            var deadline = BeginSearch(timeLimit);
            bool tableOfWindows = !_architectureGiven && _options.Domain == FinancialDomain.Forecasting && inputs.Rank == 2;
            int trialCount = 0;

            while (DateTime.UtcNow < deadline && trialCount < TrialLimit)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (ShouldStop())
                {
                    break;
                }

                var parameters = await SuggestNextTrialAsync().ConfigureAwait(false);

                if (!parameters.TryGetValue("ModelType", out var modelTypeObj) || modelTypeObj is not Type modelType)
                {
                    throw new InvalidOperationException("AutoML trial parameters must include a ModelType entry.");
                }

                bool asWindows = tableOfWindows && !FinancialModelFactory<T>.ReadsRows(modelType);
                _ = await ExecuteTrialAsync(
                    modelType, parameters,
                    asWindows ? OneFeaturePerStep(inputs) : inputs, targets,
                    asWindows ? OneFeaturePerStep(validationInputs) : validationInputs, validationTargets,
                    cancellationToken).ConfigureAwait(false);
                trialCount++;
            }

            if (BestModel is null)
            {
                throw NoFinishedTrial();
            }

            await TrySelectEnsembleAsBestAsync(inputs, targets, validationInputs, validationTargets, deadline, cancellationToken).ConfigureAwait(false);

            Status = AutoMLStatus.Completed;
            return BestModel;
        }
        catch (OperationCanceledException)
        {
            Status = AutoMLStatus.Cancelled;
            throw;
        }
        catch (Exception)
        {
            Status = AutoMLStatus.Failed;
            throw;
        }
    }

    /// <summary>
    /// Suggests the next trial parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This picks a model type and samples any tunable settings.
    /// </para>
    /// </remarks>
    public override Task<Dictionary<string, object>> SuggestNextTrialAsync()
    {
        var modelType = PickCandidateModelType();
        if (modelType is null)
        {
            throw new InvalidOperationException("No candidate models are configured for FinancialAutoML.");
        }

        Dictionary<string, ParameterRange> merged;
        lock (_lock)
        {
            merged = _financeSearchSpace.GetSearchSpace(modelType)
                .ToDictionary(kvp => kvp.Key, kvp => (ParameterRange)kvp.Value.Clone(), StringComparer.Ordinal);

            foreach (var (key, value) in _searchSpace)
            {
                merged[key] = (ParameterRange)value.Clone();
            }
        }

        var sampled = AutoMLParameterSampler.Sample(Random, merged);
        sampled["ModelType"] = modelType;
        return Task.FromResult(sampled);
    }

    /// <summary>
    /// Creates a finance model for the given trial parameters.
    /// </summary>
    /// <param name="modelType">The model type to create.</param>
    /// <param name="parameters">Trial parameters.</param>
    /// <returns>The created model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> AutoML builds each candidate model here before training it.
    /// </para>
    /// </remarks>
    protected override Task<IFullModel<T, Tensor<T>, Tensor<T>>> CreateModelAsync(
        Type modelType,
        Dictionary<string, object> parameters)
    {
        var model = _modelFactory.Create(modelType, parameters);
        return Task.FromResult(model);
    }

    /// <summary>
    /// Gets the default search space for a model type.
    /// </summary>
    /// <param name="modelType">The model type.</param>
    /// <returns>Search space dictionary.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This tells AutoML which settings it can tune.
    /// </para>
    /// </remarks>
    protected override Dictionary<string, ParameterRange> GetDefaultSearchSpace(Type modelType)
    {
        return _financeSearchSpace.GetSearchSpace(modelType);
    }

    /// <summary>
    /// Applies the AutoML budget to time and trial limits.
    /// </summary>
    /// <param name="budget">The budget options to apply.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The budget controls how long AutoML is allowed to search.
    /// This method translates preset choices into actual time limits and trial counts.
    /// </para>
    /// </remarks>
    private void ApplyBudget(AutoMLBudgetOptions budget)
    {
        var (defaultTime, defaultTrials) = AutoMLBudgetDefaults.Resolve(budget.Preset);
        TimeLimit = budget.TimeLimitOverride ?? defaultTime;
        TrialLimit = budget.TrialLimitOverride ?? defaultTrials;
        BudgetPreset = budget.Preset;
    }

    /// <summary>
    /// Ensures a default optimization metric is selected when none is specified.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> AutoML needs a scoring rule to decide which model is best.
    /// If you do not specify one, this method picks a sensible default for the domain.
    /// </para>
    /// </remarks>
    private void EnsureDefaultOptimizationMetric()
    {
        if (_optimizationMetricExplicitlySet)
        {
            return;
        }

        var metric = _options.Domain == FinancialDomain.Risk
            ? MetricType.MAE
            : MetricType.RMSE;

        SetOptimizationMetric(metric, maximize: AiModelBuilder<T, Tensor<T>, Tensor<T>>.IsHigherBetter(metric));
        _optimizationMetricExplicitlySet = false;
    }

    /// <summary>
    /// Ensures a default candidate model list is available.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> AutoML needs a list of models to try.
    /// If you do not provide one, this method supplies a curated default list.
    /// </para>
    /// </remarks>
    private void EnsureDefaultCandidateModels()
    {
        lock (_lock)
        {
            if (_candidateModels.Count != 0)
            {
                return;
            }

            foreach (var candidate in GetDefaultModelsForDomain(_options.Domain))
            {
                _candidateModels.Add(candidate);
            }
        }
    }

    /// <summary>
    /// Gets the default candidate models for a finance domain.
    /// </summary>
    /// <param name="domain">The finance domain to target.</param>
    /// <returns>List of model types for the domain.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Forecasting models differ from risk models.
    /// This method picks a small, safe starter set based on the task type.
    /// </para>
    /// </remarks>
    private static List<Type> GetDefaultModelsForDomain(FinancialDomain domain)
    {
        return domain switch
        {
            FinancialDomain.Forecasting => new List<Type>
            {
                typeof(Forecasting.Transformers.PatchTST<>),
                typeof(Forecasting.Transformers.ITransformer<>),
                typeof(Forecasting.Neural.DeepAR<>),
                typeof(Forecasting.Neural.NBEATSFinance<>),
                typeof(Forecasting.Transformers.TFT<>)
            },
            FinancialDomain.Risk => new List<Type>
            {
                typeof(Risk.NeuralVaR<>),
                typeof(Risk.TabNet<>),
                typeof(Risk.TabTransformer<>)
            },
            _ => new List<Type>()
        };
    }
}
