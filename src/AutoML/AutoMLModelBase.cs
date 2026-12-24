using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.AutoML
{
    /// <summary>
    /// Base class for AutoML models that automatically search for optimal model configurations
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations</typeparam>
    /// <typeparam name="TInput">The input data type</typeparam>
    /// <typeparam name="TOutput">The output data type</typeparam>
    public abstract partial class AutoMLModelBase<T, TInput, TOutput> : IRecordsUsedSeed, IAutoMLModel<T, TInput, TOutput>, IModelShape
    {
        /// <summary>
        /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
        /// </summary>
        /// <remarks>
        /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
        /// </remarks>
        public int? UsedSeed { get; private protected set; }

        // --- declared state (ModelStateRegistry) ---
        // Identical in every model base because these bases are siblings over the same interfaces rather
        // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

        /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
        private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
        private bool _declaredStateRegistered;

        /// <summary>
        /// Declare state here that the parameter vector does not carry -- a retained training set,
        /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
        /// by the declaration, so they cannot drift.
        /// </summary>
        /// <param name="state">The registry to declare into.</param>
        protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
        {
            AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
            // The selected model, with its concrete type, so a fresh instance can rebuild it on load.
            state.DeclareChild<IFullModel<T, TInput, TOutput>>(
                "AutoMLModelBase.BestModel", () => BestModel, model => BestModel = model, CreateBestModelForRestore);
        }

        /// <summary>
        /// Builds an empty best model of the recorded type so a freshly constructed instance can restore one, or
        /// returns null to construct it by the default convention.
        /// </summary>
        /// <param name="recordedType">The concrete type the saved best model was written as.</param>
        /// <remarks>
        /// Override when the best model needs something only this instance holds, such as a search space.
        /// </remarks>
        protected virtual IFullModel<T, TInput, TOutput>? CreateBestModelForRestore(Type recordedType) => null;
        /// <summary>Generated state declarations for fields declared across this model's hierarchy.</summary>
        /// <param name="state">The registry to declare into.</param>
        /// <remarks>
        /// Emitted by ModelStateGenerator into the partial model, so a model author declares nothing. The
        /// hand-written <c>RegisterState</c> beside it exists only for state the classifier genuinely
        /// cannot place; anything it CAN place belongs here, where it cannot be forgotten.
        /// </remarks>
        protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
        {
            RegisterGeneratedStateCore(state);
        }

        /// <summary>The declared state, registered once and lazily so it runs after the constructor.</summary>
        protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
        {
            get
            {
                if (!_declaredStateRegistered)
                {
                    _declaredStateRegistered = true;
                    RegisterGeneratedState(_declaredState);
                    RegisterState(_declaredState);
                }
                return _declaredState;
            }
        }
        /// <summary>
        /// Standard key used in trial parameter dictionaries to store the model <see cref="Type"/>.
        /// Using this constant avoids typo-related runtime failures across all AutoML strategies.
        /// </summary>
        internal const string ModelTypeKey = "ModelType";

        /// <summary>
        /// Hardware-accelerated engine for vector/tensor operations.
        /// </summary>
        protected static IEngine Engine => AiDotNetEngine.Current;

        protected readonly List<TrialResult> _trialHistory = new();
        protected readonly Dictionary<string, ParameterRange> _searchSpace = new();
        protected readonly List<Type> _candidateModels = new();
        protected readonly List<SearchConstraint> _constraints = new();
        protected readonly object _lock = new();

        protected MetricType _optimizationMetric = MetricType.Accuracy;
        protected bool _maximize = true;
        protected bool _optimizationMetricExplicitlySet;
        protected int? _earlyStoppingPatience;
        protected double _earlyStoppingMinDelta = 0.001;
        protected int _trialsSinceImprovement = 0;

        /// <summary>
        /// Gets the optimization metric used to rank trials.
        /// </summary>
        /// <remarks>
        /// <para>
        /// This is safe to expose and does not reveal proprietary hyperparameter values or model internals.
        /// </para>
        /// <para><b>For Beginners:</b> This is the score AutoML tries to make better (like Accuracy or RMSE).</para>
        /// </remarks>
        public MetricType OptimizationMetric => _optimizationMetric;

        /// <summary>
        /// Gets a value indicating whether higher metric values are better.
        /// </summary>
        /// <remarks>
        /// <para><b>For Beginners:</b> For some metrics higher is better (Accuracy). For error metrics lower is better (RMSE).</para>
        /// </remarks>
        public bool MaximizeOptimizationMetric => _maximize;

        /// <summary>
        /// Gets the model type
        /// </summary>

        /// <summary>
        /// Gets the current optimization status
        /// </summary>
        public AutoMLStatus Status { get; protected set; } = AutoMLStatus.NotStarted;

        /// <summary>
        /// Gets the best model found so far
        /// </summary>
        public IFullModel<T, TInput, TOutput>? BestModel { get; protected set; }

        /// <summary>
        /// Gets the best score achieved
        /// </summary>
        public double BestScore { get; protected set; } = double.NegativeInfinity;

        /// <summary>
        /// Gets or sets the time limit for the AutoML search
        /// </summary>
        public TimeSpan TimeLimit { get; set; } = TimeSpan.FromMinutes(30);

        /// <summary>
        /// Gets or sets the maximum number of trials to run
        /// </summary>
        public int TrialLimit { get; set; } = 100;

        /// <summary>
        /// Searches for the best model configuration
        /// </summary>
        public abstract Task<IFullModel<T, TInput, TOutput>> SearchAsync(
            TInput inputs,
            TOutput targets,
            TInput validationInputs,
            TOutput validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken = default);

        /// <inheritdoc/>
        /// <remarks>This base class cannot pass row data on to a trial, so it throws unless the data is empty.</remarks>
        public virtual Task<IFullModel<T, TInput, TOutput>> SearchWithRowDataAsync(
            TInput inputs,
            TOutput targets,
            TInput validationInputs,
            TOutput validationTargets,
            AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput> rowData,
            TimeSpan timeLimit,
            CancellationToken cancellationToken = default)
        {
            if (rowData is null) throw new ArgumentNullException(nameof(rowData));
            if (!TrainingRows.IsEmpty(rowData))
            {
                throw new NotSupportedException(
                    $"{TrainingWeights.NameOf(this)} cannot use row data such as sample weights. Remove the row data, or " +
                    "use a search over supervised models, such as random search.");
            }

            return SearchAsync(inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken);
        }

        /// <summary>
        /// Sets the search space for hyperparameters
        /// </summary>
        public virtual void SetSearchSpace(Dictionary<string, ParameterRange> searchSpace)
        {
            if (searchSpace is null)
            {
                throw new ArgumentNullException(nameof(searchSpace));
            }

            foreach (var kvp in searchSpace)
            {
                AutoMLParameterSampler.Validate(kvp.Key, kvp.Value);
            }

            lock (_lock)
            {
                _searchSpace.Clear();
                foreach (var kvp in searchSpace)
                {
                    _searchSpace[kvp.Key] = kvp.Value;
                }
            }
        }

        /// <summary>
        /// Sets the models to consider in the search
        /// </summary>
        public virtual void SetCandidateModels(List<Type> modelTypes)
        {
            lock (_lock)
            {
                _candidateModels.Clear();
                _candidateModels.AddRange(modelTypes);
            }
        }

        /// <summary>
        /// Sets the optimization metric
        /// </summary>
        public virtual void SetOptimizationMetric(MetricType metric, bool maximize = true)
        {
            _optimizationMetric = metric;
            _maximize = maximize;
            _optimizationMetricExplicitlySet = true;

            // Reset best score when metric changes
            BestScore = maximize ? double.NegativeInfinity : double.PositiveInfinity;
        }

        /// <summary>
        /// Gets the history of all trials
        /// </summary>
        public virtual List<TrialResult> GetTrialHistory()
        {
            lock (_lock)
            {
                return _trialHistory.Select(t => t.CloneRedacted()).ToList();
            }
        }

        /// <summary>
        /// Gets feature importance from the best model
        /// </summary>
        public virtual async Task<Dictionary<int, double>> GetFeatureImportanceAsync()
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model available. Run search first.");

            // Default implementation returns uniform importance
            return await Task.Run((Func<Dictionary<int, double>>)(() =>
            {
                var importance = new Dictionary<int, double>();
                // This would be overridden by specific implementations
                return importance;
            })).ConfigureAwait(false);
        }

        /// <summary>
        /// Suggests the next hyperparameters to try
        /// </summary>
        public abstract Task<Dictionary<string, object>> SuggestNextTrialAsync();

        /// <summary>
        /// Reports the result of a trial
        /// </summary>
        public virtual async Task ReportTrialResultAsync(Dictionary<string, object> parameters, double score, TimeSpan duration)
        {
            await Task.Run((Action)(() =>
            {
                lock (_lock)
                {
                    var trial = new TrialResult
                    {
                        TrialId = _trialHistory.Count + 1,
                        CandidateModelType = TryExtractCandidateModelType(parameters),
                        Parameters = new Dictionary<string, object>(parameters),
                        Score = score,
                        Duration = duration,
                        Timestamp = DateTime.UtcNow
                    };

                    _trialHistory.Add(trial);

                    // Update best score and model
                    bool isBetter = _maximize ? score > BestScore : score < BestScore;

                    if (isBetter)
                    {
                        BestScore = score;
                        _trialsSinceImprovement = 0;
                    }
                    else
                    {
                        _trialsSinceImprovement++;
                    }
                }
            })).ConfigureAwait(false);
        }

        /// <summary>
        /// Enables early stopping
        /// </summary>
        public virtual void EnableEarlyStopping(int patience, double minDelta = 0.001)
        {
            _earlyStoppingPatience = patience;
            _earlyStoppingMinDelta = minDelta;
            _trialsSinceImprovement = 0;
        }

        /// <summary>
        /// Sets constraints for the search
        /// </summary>
        public virtual void SetConstraints(List<SearchConstraint> constraints)
        {
            lock (_lock)
            {
                _constraints.Clear();
                _constraints.AddRange(constraints);
            }
        }

        /// <summary>
        /// Trains the model (legacy method - use SearchAsync instead)
        /// </summary>
        public virtual void Train(double[][] inputs, double[] outputs)
        {
            // AutoML models are trained through SearchAsync
            throw new NotSupportedException("Use SearchAsync to train AutoML models");
        }

        /// <summary>
        /// Makes predictions using the best model (legacy method)
        /// </summary>
        public virtual double[] Predict(double[][] inputs)
        {
            // This is a legacy method - use the generic Predict method instead
            throw new NotSupportedException("Use the generic Predict method instead");
        }

        /// <summary>
        /// Gets model metadata
        /// </summary>
        public virtual ModelMetadata<T> GetModelMetadata()
        {
            var metadata = new ModelMetadata<T>
            {
                Name = "AutoML",
                Description = $"AutoML with {_candidateModels.Count} candidate models",
                Version = "1.0",
                TrainingDate = DateTimeOffset.UtcNow
            };

            metadata.SetProperty("Type", GetType().Name);
            metadata.SetProperty("Status", Status.ToString());
            metadata.SetProperty("BestScore", BestScore);
            metadata.SetProperty("TrialsCompleted", _trialHistory.Count);
            metadata.SetProperty("OptimizationMetric", _optimizationMetric.ToString());
            metadata.SetProperty("Maximize", _maximize);
            metadata.SetProperty("CandidateModels", _candidateModels.Select(m => m.ToString()).ToList());
            metadata.SetProperty("SearchSpaceSize", _searchSpace.Count);
            metadata.SetProperty("Constraints", _constraints.Count);

            return metadata;
        }

        /// <summary>
        /// Checks if early stopping criteria is met
        /// </summary>
        protected bool ShouldStop()
        {
            if (!_earlyStoppingPatience.HasValue)
                return false;

            return _trialsSinceImprovement >= _earlyStoppingPatience.Value;
        }

        /// <summary>
        /// Validates constraints for a given configuration
        /// </summary>
        protected bool ValidateConstraints(Dictionary<string, object> parameters, IFullModel<T, TInput, TOutput>? model = null)
        {
            // This would be implemented by specific AutoML implementations
            // based on the constraint types and model properties
            return true;
        }

        /// <summary>
        /// Creates a model instance for the given type and parameters
        /// </summary>
        protected abstract Task<IFullModel<T, TInput, TOutput>> CreateModelAsync(Type modelType, Dictionary<string, object> parameters);

        /// <summary>
        /// Fired immediately after each candidate model is instantiated, before
        /// it is trained or evaluated. Subscribers can mutate the candidate to
        /// apply build-time configuration (e.g., weight-streaming overrides,
        /// gradient checkpointing) — the search itself, not just the winner,
        /// then respects the user's intent. Subscribers receive every candidate
        /// (winners and losers); side effects on a candidate that the search
        /// later discards are harmless because the candidate is GC'd.
        /// </summary>
        /// <remarks>
        /// Wired into the candidate-creation path via
        /// <see cref="CreateModelWithHookAsync"/>. Concrete <see cref="AutoMLModelBase{T, TInput, TOutput}"/>
        /// derivatives that build candidates internally MUST route through that
        /// wrapper rather than calling <see cref="CreateModelAsync"/> directly so
        /// subscribers see every candidate. The base class members in this PR
        /// (e.g., <see cref="SupervisedAutoMLModelBase{T, TInput, TOutput}"/>) do
        /// this; external implementations that override search loops should
        /// follow suit.
        /// </remarks>
        public event Action<IFullModel<T, TInput, TOutput>>? OnCandidateCreated;

        /// <summary>
        /// Calls <see cref="CreateModelAsync"/> and then fires
        /// <see cref="OnCandidateCreated"/> for the resulting candidate. Use
        /// this in search loops instead of calling <see cref="CreateModelAsync"/>
        /// directly so subscribers (e.g., <c>AiModelBuilder.BuildAsync</c>'s
        /// weight-streaming applicator) see every candidate before it trains.
        /// </summary>
        protected async Task<IFullModel<T, TInput, TOutput>> CreateModelWithHookAsync(
            Type modelType,
            Dictionary<string, object> parameters)
        {
            var candidate = await CreateModelAsync(modelType, parameters).ConfigureAwait(false);
            OnCandidateCreated?.Invoke(candidate);
            return candidate;
        }

        /// <summary>
        /// Evaluates a model on the validation set
        /// </summary>
        protected virtual async Task<double> EvaluateModelAsync(
            IFullModel<T, TInput, TOutput> model,
            TInput validationInputs,
            TOutput validationTargets)
        {
            return await Task.Run((Func<double>)(() =>
            {
                var evaluationResult = EvaluateModelDirectly(model, validationInputs, validationTargets);
                return ExtractMetricFromEvaluation(evaluationResult);
            })).ConfigureAwait(false);
        }

        /// <summary>
        /// Directly evaluates a model without external evaluator dependency.
        /// </summary>
        private ModelEvaluationData<T, TInput, TOutput> EvaluateModelDirectly(
            IFullModel<T, TInput, TOutput> model,
            TInput inputs,
            TOutput targets)
        {
            // Chunked AutoML eval Predict (#1296): a full validation tensor
            // fed straight into model.Predict was the per-trial sibling of
            // the optimizer-evaluator P0. NeuralBatchHelper dispatches NN
            // models to PredictInBatches; everything else falls through.
            var predictions = NeuralBatchHelper.PredictMaybeBatched(model, inputs);
            return EvaluateInOriginalUnits(model, inputs, targets, predictions);
        }

        /// <summary>
        /// Scores already-computed predictions with the optimization metric, exactly as
        /// <see cref="EvaluateModelAsync"/> scores a model's predictions (no extra Predict call).
        /// </summary>
        private protected double EvaluatePredictions(
            IFullModel<T, TInput, TOutput> model,
            TInput inputs,
            TOutput targets,
            TOutput predictions)
        {
            return ExtractMetricFromEvaluation(EvaluateInOriginalUnits(model, inputs, targets, predictions));
        }

        /// <summary>Scaled targets, found by the object itself, with what restores their units.</summary>
        private readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, ScaledTargets> _scaledTargets = new();

        private sealed class ScaledTargets
        {
            public ScaledTargets(TOutput original, AiDotNet.CrossValidators.PreparedFold<T, TInput, TOutput> scaling)
            {
                Original = original;
                Scaling = scaling;
            }

            public TOutput Original { get; }

            public AiDotNet.CrossValidators.PreparedFold<T, TInput, TOutput> Scaling { get; }
        }

        /// <summary>Has models that are evaluated against scaled targets scored in the original units.</summary>
        /// <param name="scaled">The targets that will be passed on as training or validation targets.</param>
        /// <param name="original">The same targets before scaling.</param>
        /// <param name="scaling">The scaling that was applied to them.</param>
        internal void ScoreInOriginalUnits(
            TOutput scaled, TOutput original, AiDotNet.CrossValidators.PreparedFold<T, TInput, TOutput> scaling)
        {
            if (scaled is not object key) return;
            lock (_scaledTargets)
            {
                _scaledTargets.Remove(key);
                _scaledTargets.Add(key, new ScaledTargets(original, scaling));
            }
        }

        /// <summary>Only numeric targets are scaled, so scaled ones make the task a regression.</summary>
        private protected bool AreScaled(TOutput targets) => targets is object key && _scaledTargets.TryGetValue(key, out _);

        private ModelEvaluationData<T, TInput, TOutput> EvaluateInOriginalUnits(
            IFullModel<T, TInput, TOutput> model, TInput inputs, TOutput targets, TOutput predictions)
        {
            return targets is object key && _scaledTargets.TryGetValue(key, out var scaled)
                ? EvaluatePredictionsDirectly(model, inputs, scaled.Scaling.ScoredTargets(scaled.Original),
                    scaled.Scaling.ScoredPredictions(predictions), PredictionType.Regression)
                : EvaluatePredictionsDirectly(model, inputs, targets, predictions);
        }

        private static ModelEvaluationData<T, TInput, TOutput> EvaluatePredictionsDirectly(
            IFullModel<T, TInput, TOutput> model,
            TInput inputs,
            TOutput targets,
            TOutput predictions,
            PredictionType? task = null)
        {
            var inputSize = InputHelper<T, TInput>.GetInputSize(inputs);
            var predictionType = task ?? PredictionTypeInference.InferFromTargets<T, TOutput>(targets);

            if (!TryGetAlignedVectors(targets, predictions, predictionType, out var actual, out var predicted))
            {
                return new ModelEvaluationData<T, TInput, TOutput>
                {
                    ValidationSet = new DataSetStats<T, TInput, TOutput>
                    {
                        ErrorStats = ErrorStats<T>.Empty(),
                        ActualBasicStats = BasicStats<T>.Empty(),
                        PredictedBasicStats = BasicStats<T>.Empty(),
                        PredictionStats = PredictionStats<T>.Empty(),
                        Predicted = predictions,
                        Features = inputs,
                        Actual = targets,
                        IsDataProvided = true
                    },
                    ModelStats = ModelStats<T, TInput, TOutput>.Empty()
                };
            }

            var validationSet = new DataSetStats<T, TInput, TOutput>
            {
                ErrorStats = new ErrorStats<T>(new ErrorStatsInputs<T>
                {
                    Actual = actual,
                    Predicted = predicted,
                    FeatureCount = inputSize,
                    PredictionType = predictionType
                }),
                ActualBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = actual }),
                PredictedBasicStats = new BasicStats<T>(new BasicStatsInputs<T> { Values = predicted }),
                PredictionStats = new PredictionStats<T>(new PredictionStatsInputs<T>
                {
                    Actual = actual,
                    Predicted = predicted,
                    NumberOfParameters = inputSize,
                    ConfidenceLevel = 0.95,
                    LearningCurveSteps = 10,
                    PredictionType = predictionType
                }),
                Predicted = predictions,
                Features = inputs,
                Actual = targets,
                IsDataProvided = true
            };

            return new ModelEvaluationData<T, TInput, TOutput>
            {
                ValidationSet = validationSet,
                ModelStats = TryCalculateModelStats(model, inputs, targets, predictions)
            };
        }

        private static bool TryGetAlignedVectors(
            TOutput actualOutput,
            TOutput predictedOutput,
            PredictionType predictionType,
            out Vector<T> actual,
            out Vector<T> predicted)
        {
            actual = Vector<T>.Empty();
            predicted = Vector<T>.Empty();

            bool preferMultiClassMatrixPath = predictionType == PredictionType.MultiClass
                && (LooksLikeMultiClassScores(actualOutput) || LooksLikeMultiClassScores(predictedOutput));

            try
            {
                actual = ConversionsHelper.ConvertToVector<T, TOutput>(actualOutput);
                predicted = ConversionsHelper.ConvertToVector<T, TOutput>(predictedOutput);

                if (!preferMultiClassMatrixPath && actual.Length == predicted.Length)
                {
                    return true;
                }
            }
            catch (InvalidOperationException) { }
            catch (ArgumentException) { }
            catch (NotSupportedException) { }

            if (predictionType == PredictionType.MultiClass)
            {
                if (TryGetMultiClassLabelVectors(actualOutput, predictedOutput, ref actual, ref predicted))
                {
                    return true;
                }
            }

            if (TryGetFlattenedMatrixVectors(actualOutput, predictedOutput, out actual, out predicted))
            {
                return true;
            }

            return false;
        }

        private static bool LooksLikeMultiClassScores(TOutput output)
        {
            if (output is Matrix<T> matrix)
            {
                return matrix.Columns > 1;
            }

            if (output is Tensor<T> tensor)
            {
                return tensor.Rank == 2 && tensor.Shape.Length >= 2 && tensor.Shape[1] > 1;
            }

            return false;
        }

        private static bool TryGetMultiClassLabelVectors(
            TOutput actualOutput,
            TOutput predictedOutput,
            ref Vector<T> actual,
            ref Vector<T> predicted)
        {
            try
            {
                var predictedMatrix = ConversionsHelper.ConvertToMatrix<T, TOutput>(predictedOutput);
                if (predictedMatrix.Rows <= 0 || predictedMatrix.Columns <= 0)
                {
                    return false;
                }

                Vector<T> actualLabels = actual.Length > 0 ? actual : ConversionsHelper.ConvertToVector<T, TOutput>(actualOutput);

                if (actualLabels.Length == predictedMatrix.Rows)
                {
                    actual = actualLabels;
                    predicted = ArgMaxToLabelVector(predictedMatrix);
                    return true;
                }
            }
            catch (InvalidOperationException) { }
            catch (ArgumentException) { }
            catch (NotSupportedException) { }

            try
            {
                var actualMatrix = ConversionsHelper.ConvertToMatrix<T, TOutput>(actualOutput);
                var predictedMatrix = ConversionsHelper.ConvertToMatrix<T, TOutput>(predictedOutput);

                if (actualMatrix.Rows != predictedMatrix.Rows || actualMatrix.Columns != predictedMatrix.Columns)
                {
                    return false;
                }

                if (actualMatrix.Rows <= 0 || actualMatrix.Columns <= 0)
                {
                    return false;
                }

                actual = ArgMaxToLabelVector(actualMatrix);
                predicted = ArgMaxToLabelVector(predictedMatrix);
                return actual.Length == predicted.Length;
            }
            catch (InvalidOperationException) { }
            catch (ArgumentException) { }
            catch (NotSupportedException) { }

            return false;
        }

        private static bool TryGetFlattenedMatrixVectors(
            TOutput actualOutput,
            TOutput predictedOutput,
            out Vector<T> actual,
            out Vector<T> predicted)
        {
            actual = Vector<T>.Empty();
            predicted = Vector<T>.Empty();

            try
            {
                var actualMatrix = ConversionsHelper.ConvertToMatrix<T, TOutput>(actualOutput);
                var predictedMatrix = ConversionsHelper.ConvertToMatrix<T, TOutput>(predictedOutput);

                if (actualMatrix.Rows != predictedMatrix.Rows || actualMatrix.Columns != predictedMatrix.Columns)
                {
                    return false;
                }

                if (actualMatrix.Rows <= 0 || actualMatrix.Columns <= 0)
                {
                    return false;
                }

                actual = FlattenToVector(actualMatrix);
                predicted = FlattenToVector(predictedMatrix);
                return actual.Length == predicted.Length;
            }
            catch (InvalidOperationException) { }
            catch (ArgumentException) { }
            catch (NotSupportedException) { }

            return false;
        }

        private static Vector<T> ArgMaxToLabelVector(Matrix<T> scores)
        {
            if (scores.Rows == 0)
            {
                return new Vector<T>(0);
            }

            // Ties go to the lowest class index, like a strict greater-than scan.
            return NAS.NasSamplingHelper.ArgMaxRowsTensor(scores).Cast<T>().ToVector();
        }

        private static Vector<T> FlattenToVector(Matrix<T> matrix)
        {
            // Row-major copy of the matrix storage.
            return Vector<T>.FromSpan(matrix.AsSpan());
        }

        private static ModelStats<T, TInput, TOutput> TryCalculateModelStats(
            IFullModel<T, TInput, TOutput> model,
            TInput xForStatistics,
            TOutput actual,
            TOutput predicted)
        {
            try
            {
                return new ModelStats<T, TInput, TOutput>(new ModelStatsInputs<T, TInput, TOutput>
                {
                    XMatrix = xForStatistics,
                    FeatureCount = InputHelper<T, TInput>.GetInputSize(xForStatistics),
                    Actual = actual,
                    Predicted = predicted,
                    Model = model
                });
            }
            catch (InvalidOperationException) { return ModelStats<T, TInput, TOutput>.Empty(); }
            catch (ArgumentException) { return ModelStats<T, TInput, TOutput>.Empty(); }
            catch (NotSupportedException) { return ModelStats<T, TInput, TOutput>.Empty(); }
            catch (ArithmeticException) { return ModelStats<T, TInput, TOutput>.Empty(); }
            catch (IndexOutOfRangeException) { return ModelStats<T, TInput, TOutput>.Empty(); }
        }

        /// <summary>
        /// Gets the default search space for a model type
        /// </summary>
        protected abstract Dictionary<string, ParameterRange> GetDefaultSearchSpace(Type modelType);

        #region IModel Implementation

        /// <summary>
        /// Trains the AutoML model by searching for the best configuration
        /// </summary>
        public virtual void Train(TInput input, TOutput expectedOutput)
        {
            // AutoML doesn't use traditional training - it searches for the best model
            // This would typically be called internally during the search process
            throw new InvalidOperationException("AutoML models are trained using the SearchAsync method, not the traditional Train method. Please call SearchAsync to initiate the AutoML process.");
        }

        /// <summary>
        /// Makes predictions using the best model found
        /// </summary>
        public virtual TOutput Predict(TInput input)
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found. Run SearchAsync first.");

            return BestModel.Predict(input);
        }


        #endregion

        #region IModelSerializer Implementation

        /// <summary>
        /// Saves the model to a file
        /// </summary>
        /// <inheritdoc/>
        public virtual int[] GetInputShape()
        {
            if (BestModel is IModelShape shapeModel)
            {
                return shapeModel.GetInputShape();
            }

            return Array.Empty<int>();
        }

        /// <inheritdoc/>
        public virtual int[] GetOutputShape()
        {
            if (BestModel is IModelShape shapeModel)
            {
                return shapeModel.GetOutputShape();
            }

            return Array.Empty<int>();
        }

        /// <inheritdoc/>
        public virtual DynamicShapeInfo GetDynamicShapeInfo()
        {
            if (BestModel is IModelShape shapedModel)
            {
                return shapedModel.GetDynamicShapeInfo();
            }

            return DynamicShapeInfo.None;
        }

        /// <inheritdoc />
        public virtual void SaveModel(string filePath)
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model to save.");

            BestModel.SaveModel(filePath);
        }

        /// <summary>
        /// Loads the model from a file
        /// </summary>
        public virtual void LoadModel(string filePath)
        {
            if (BestModel == null)
            {
                throw new InvalidOperationException(
                    "Cannot load model: BestModel is null. " +
                    "Initialize BestModel by running SearchAsync first, or use ModelLoader.Load " +
                    "to load the underlying model type directly from the AIMF file.");
            }

            BestModel.LoadModel(filePath);
        }

        /// <summary>
        /// Serializes the search result: the selected model, with its concrete type, and the search's own state.
        /// </summary>
        /// <remarks>
        /// <para>
        /// The best model travels as a typed child of this model's declared state, so the payload can be loaded into a
        /// freshly constructed instance of the same AutoML type: <see cref="Deserialize"/> rebuilds the selected model
        /// from its recorded type. Earlier versions returned the selected model's own bytes, which a fresh instance had
        /// no model to load into.
        /// </para>
        /// </remarks>
        public virtual byte[] Serialize()
        {
            ModelPersistenceGuard.EnforceBeforeSerialize();
            if (BestModel == null)
                throw new InvalidOperationException("No best model to serialize.");

            return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, Array.Empty<byte>());
        }

        /// <summary>
        /// Restores a search result written by <see cref="Serialize"/>, constructing the selected model when this
        /// instance has none yet.
        /// </summary>
        /// <remarks>
        /// A payload in the earlier format (the selected model's own bytes) is still accepted when this instance
        /// already holds a model of the right type.
        /// </remarks>
        public virtual void Deserialize(byte[] data)
        {
            ModelPersistenceGuard.EnforceBeforeDeserialize();
            if (data is null) throw new ArgumentNullException(nameof(data));

            // Restores the declared state, which includes the selected model, and strips the envelope.
            var legacyPayload = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, data);
            if (legacyPayload.Length == 0)
            {
                if (BestModel == null)
                    throw new InvalidDataException("The AutoML payload does not contain a selected model.");
                return;
            }

            if (BestModel == null)
            {
                throw new InvalidOperationException(
                    "Cannot deserialize model: the payload holds only the selected model's bytes, in the format " +
                    "written before the selected model's type was recorded, and this instance has no model to load " +
                    "them into. Load it with the selected model's type directly, or re-save it with this version.");
            }

            using (ModelPersistenceGuard.InternalOperation())
            {
                BestModel.Deserialize(legacyPayload);
            }
        }

        #endregion

        #region IParameterizable Implementation

        /// <summary>Streams the selected model's parameters without flattening a neural model.</summary>
        public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        {
#if !AIDN_LEGACY_TFM
            if (GetType().GetMethod(nameof(GetParameters), Type.EmptyTypes)?.DeclaringType == typeof(AutoMLModelBase<T, TInput, TOutput>))
            {
                if (BestModel is null) throw new InvalidOperationException("No best model found.");
                return InterfaceGuard.Parameterizable(BestModel).GetParameterChunks();
            }
#endif
            var flat = GetParameters();
            return flat.Length == 0 ? Array.Empty<Tensor<T>>() : new[] { new Tensor<T>(new[] { flat.Length }, flat) };
        }

        /// <summary>Restores through the selected model while retaining derived setter contracts.</summary>
        public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
        {
            if (chunks is null) throw new ArgumentNullException(nameof(chunks));
#if !AIDN_LEGACY_TFM
            if (GetType().GetMethod(nameof(SetParameters), new[] { typeof(Vector<T>) })?.DeclaringType == typeof(AutoMLModelBase<T, TInput, TOutput>)
                && GetType().GetMethod(nameof(GetParameters), Type.EmptyTypes)?.DeclaringType == typeof(AutoMLModelBase<T, TInput, TOutput>))
            {
                if (BestModel is null) throw new InvalidOperationException("No best model found.");
                InterfaceGuard.Parameterizable(BestModel).SetParameterChunks(chunks);
                return;
            }
#endif
            SetParameters(AiDotNet.Models.Parameters.ParameterChunkBuffer.ToVector(chunks));
        }

        /// <summary>
        /// Gets the model parameters
        /// </summary>
        public virtual Vector<T> GetParameters()
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found.");

            return InterfaceGuard.Parameterizable(BestModel).GetParameters();
        }

        /// <summary>
        /// Sets the model parameters
        /// </summary>
        public virtual void SetParameters(Vector<T> parameters)
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found.");

            InterfaceGuard.Parameterizable(BestModel).SetParameters(parameters);
        }

        /// <summary>
        /// Gets the number of parameters
        /// </summary>
        public virtual long ParameterCount => InterfaceGuard.TryParameterizable(BestModel)?.ParameterCount ?? 0;

        /// <inheritdoc/>
        public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

        /// <inheritdoc/>
        public virtual bool SupportsParameterInitialization => ParameterCount > 0;

        /// <summary>
        /// Creates a new instance with the given parameters
        /// </summary>
        public virtual IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters)
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found. Run SearchAsync, Search, or SearchBestModel first.");

            // Create a deep copy and set the new parameters
            var copy = DeepCopy();
            InterfaceGuard.Parameterizable(copy).SetParameters(parameters);
            return copy;
        }

        #endregion

        #region IFeatureAware Implementation

        /// <summary>
        /// Gets the feature names
        /// </summary>
        public virtual string[] FeatureNames { get; set; } = Array.Empty<string>();

        /// <summary>
        /// Gets the feature importance scores
        /// </summary>
        public virtual Dictionary<string, T> GetFeatureImportance()
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found.");

            return BestModel.GetFeatureImportance();
        }

        /// <summary>
        /// Gets the indices of active features
        /// </summary>
        public virtual IEnumerable<int> GetActiveFeatureIndices()
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found.");

            return InterfaceGuard.FeatureAware(BestModel).GetActiveFeatureIndices();
        }

        /// <summary>
        /// Checks if a feature is used
        /// </summary>
        public virtual bool IsFeatureUsed(int featureIndex)
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found.");

            return InterfaceGuard.FeatureAware(BestModel).IsFeatureUsed(featureIndex);
        }

        /// <summary>
        /// Sets the active feature indices
        /// </summary>
        public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
        {
            if (BestModel == null)
                throw new InvalidOperationException("No best model found.");

            InterfaceGuard.FeatureAware(BestModel).SetActiveFeatureIndices(featureIndices);
        }

        #endregion

        #region ICloneable Implementation

        /// <summary>
        /// Creates a memberwise clone of the AutoML model using MemberwiseClone().
        /// This performs a shallow copy where reference types are shared between the original and clone.
        /// </summary>
        /// <returns>A deep copy of the current AutoML model with independent state.</returns>
        public virtual IFullModel<T, TInput, TOutput> Clone()
        {
            return DeepCopy();
        }

        /// <summary>
        /// Creates a deep copy of the AutoML model
        /// </summary>
        public virtual IFullModel<T, TInput, TOutput> DeepCopy()
        {
            // Create a new instance using the factory method to avoid sharing readonly collections
            var copy = CreateInstanceForCopy();

            // Deep copy collections under lock to ensure thread safety
            lock (_lock)
            {
                // Deep copy trial history
                foreach (var t in _trialHistory)
                {
                    copy._trialHistory.Add(t.Clone());
                }

                // Deep copy search space parameters
                // ParameterRange implements ICloneable, so we always call Clone()
                foreach (var kvp in _searchSpace)
                {
                    copy._searchSpace[kvp.Key] = (ParameterRange)kvp.Value.Clone();
                }

                // Copy candidate models (Type references, no deep copy needed)
                foreach (var model in _candidateModels)
                {
                    copy._candidateModels.Add(model);
                }

                // Deep copy constraints
                // SearchConstraint implements ICloneable, so we always call Clone()
                foreach (var constraint in _constraints)
                {
                    copy._constraints.Add((SearchConstraint)constraint.Clone());
                }
            }

            // Deep copy the best model if it exists
            copy.BestModel = BestModel?.DeepCopy();

            // Copy value types and other properties
            copy._optimizationMetric = _optimizationMetric;
            copy._maximize = _maximize;
            copy._earlyStoppingPatience = _earlyStoppingPatience;
            copy._earlyStoppingMinDelta = _earlyStoppingMinDelta;
            copy._trialsSinceImprovement = _trialsSinceImprovement;
            copy.BestScore = BestScore;
            copy.TimeLimit = TimeLimit;
            copy.TrialLimit = TrialLimit;
            copy.Status = Status;
            copy.FeatureNames = (string[])FeatureNames.Clone();

            return copy;
        }

        /// <summary>
        /// Creates a new instance of this model's runtime type for a deep copy to populate.
        /// </summary>
        /// <returns>A fresh instance of the derived class.</returns>
        /// <remarks>
        /// <para>
        /// NO LONGER ABSTRACT, for the reason <c>CreateNewInstance</c> stopped being abstract across the
        /// other model families: an abstract factory hook obliges every subclass to write out "build one
        /// of me", and the recorded constructor already knows how. Fourteen models implemented it here,
        /// each re-listing the arguments its own type happens to take, and each one a place a new
        /// argument can be forgotten.
        /// </para>
        /// <para>
        /// The clone plan replays the constructor the instance was actually built through, so this is the
        /// same code for every model. Deep copy still transfers trial history, search space and the rest
        /// afterwards exactly as before -- this only supplies the empty instance it fills.
        /// </para>
        /// <para>
        /// Still virtual: a model whose construction the plan cannot reproduce can override, and ADN0059
        /// names it when that is the case rather than leaving it to fail at runtime.
        /// </para>
        /// </remarks>
        protected virtual AutoMLModelBase<T, TInput, TOutput> CreateInstanceForCopy()
            => (AutoMLModelBase<T, TInput, TOutput>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);


        #endregion

        /// <summary>
        /// Extracts the appropriate metric value from the evaluation results
        /// </summary>
        protected virtual double ExtractMetricFromEvaluation(ModelEvaluationData<T, TInput, TOutput> evaluationData)
        {
            return ReadMetric(evaluationData, _optimizationMetric)
                ?? (_maximize ? double.NegativeInfinity : double.PositiveInfinity);
        }

        /// <summary>
        /// Scores predictions with a metric, or returns <c>null</c> when it cannot be computed from them.
        /// </summary>
        internal static double? ScorePredictions(
            IFullModel<T, TInput, TOutput> model,
            TInput inputs,
            TOutput targets,
            TOutput predictions,
            PredictionType predictionType,
            MetricType metric)
            => TryGetAlignedVectors(targets, predictions, predictionType, out _, out _)
                ? ReadMetric(EvaluatePredictionsDirectly(model, inputs, targets, predictions, predictionType), metric)
                : null;

        private static double? ReadMetric(ModelEvaluationData<T, TInput, TOutput> evaluationData, MetricType metric)
        {
            var validationStats = evaluationData.ValidationSet;

            var numOps = MathHelper.GetNumericOperations<T>();

            if (evaluationData.ModelStats.HasMetric(metric))
            {
                return numOps.ToDouble(evaluationData.ModelStats.GetMetric(metric));
            }

            if (validationStats.ErrorStats.HasMetric(metric))
            {
                return numOps.ToDouble(validationStats.ErrorStats.GetMetric(metric));
            }

            if (validationStats.PredictionStats.HasMetric(metric))
            {
                return numOps.ToDouble(validationStats.PredictionStats.GetMetric(metric));
            }

            if (validationStats.ActualBasicStats.HasMetric(metric))
            {
                return numOps.ToDouble(validationStats.ActualBasicStats.GetMetric(metric));
            }

            if (validationStats.PredictedBasicStats.HasMetric(metric))
            {
                return numOps.ToDouble(validationStats.PredictedBasicStats.GetMetric(metric));
            }

            return null;
        }

        /// <summary>
        /// Reports a failed trial result without terminating the full AutoML run.
        /// </summary>
        /// <param name="parameters">The parameters used in the trial.</param>
        /// <param name="error">The exception that caused the trial to fail.</param>
        /// <param name="duration">The duration of the failed trial.</param>
        protected virtual async Task ReportTrialFailureAsync(Dictionary<string, object> parameters, Exception error, TimeSpan duration)
        {
            await Task.Run((Action)(() =>
            {
                lock (_lock)
                {
                    var trial = new TrialResult
                    {
                        TrialId = _trialHistory.Count + 1,
                        CandidateModelType = TryExtractCandidateModelType(parameters),
                        Parameters = new Dictionary<string, object>(parameters),
                        Score = _maximize ? double.NegativeInfinity : double.PositiveInfinity,
                        Duration = duration,
                        Timestamp = DateTime.UtcNow,
                        Success = false,
                        ErrorMessage = error.Message
                    };

                    _trialHistory.Add(trial);
                    _trialsSinceImprovement++;
                }
            })).ConfigureAwait(false);
        }

        /// <summary>
        /// Records a candidate that no trial will use. It does not count toward early stopping.
        /// </summary>
        private protected void ReportSkippedCandidate(Type modelType, string reason)
        {
            lock (_lock)
            {
                _trialHistory.Add(new TrialResult
                {
                    TrialId = _trialHistory.Count + 1,
                    CandidateModelType = modelType,
                    Parameters = new Dictionary<string, object> { [ModelTypeKey] = modelType },
                    Score = _maximize ? double.NegativeInfinity : double.PositiveInfinity,
                    Timestamp = DateTime.UtcNow,
                    Success = false,
                    ErrorMessage = reason
                });
            }
        }

        #region IAutoMLModel Additional Interface Members

        private static Type? TryExtractCandidateModelType(IReadOnlyDictionary<string, object> parameters)
        {
            if (parameters is null || !parameters.TryGetValue(ModelTypeKey, out var modelTypeObj) || modelTypeObj is null)
            {
                return null;
            }

            if (modelTypeObj is Type modelType)
            {
                return modelType;
            }

            return null;
        }

        /// <summary>
        /// Configures the search space for hyperparameter optimization
        /// </summary>
        /// <param name="searchSpace">Dictionary defining parameter ranges to search</param>
        public virtual void ConfigureSearchSpace(Dictionary<string, ParameterRange> searchSpace)
        {
            SetSearchSpace(searchSpace);
        }

        /// <summary>
        /// Sets the time limit for the AutoML search process
        /// </summary>
        /// <param name="timeLimit">Maximum time to spend searching for optimal models</param>
        public virtual void SetTimeLimit(TimeSpan timeLimit)
        {
            TimeLimit = timeLimit;
        }

        /// <summary>
        /// Sets the maximum number of trials to execute during search
        /// </summary>
        /// <param name="maxTrials">Maximum number of model configurations to try</param>
        public virtual void SetTrialLimit(int maxTrials)
        {
            TrialLimit = maxTrials;
        }

        /// <summary>
        /// Enables Neural Architecture Search (NAS) for automatic network design
        /// </summary>
        /// <param name="enabled">Whether to enable NAS</param>
        public virtual void EnableNAS(bool enabled = true)
        {
            // Store NAS flag - derived classes can use this during model creation
            lock (_lock)
            {
                if (!_searchSpace.ContainsKey("EnableNAS"))
                {
                    _searchSpace["EnableNAS"] = new ParameterRange
                    {
                        Type = ParameterType.Boolean,
                        MinValue = enabled,
                        MaxValue = enabled
                    };
                }
            }
        }

        /// <summary>
        /// Searches for the best model configuration (synchronous version)
        /// </summary>
        /// <param name="inputs">Training inputs</param>
        /// <param name="targets">Training targets</param>
        /// <param name="validationInputs">Validation inputs</param>
        /// <param name="validationTargets">Validation targets</param>
        /// <returns>Best model found</returns>
        public virtual IFullModel<T, TInput, TOutput> SearchBestModel(
            TInput inputs,
            TOutput targets,
            TInput validationInputs,
            TOutput validationTargets)
        {
            // Synchronous wrapper around SearchAsync
            return SearchAsync(inputs, targets, validationInputs, validationTargets, TimeLimit, CancellationToken.None)
                .GetAwaiter()
                .GetResult();
        }

        /// <summary>
        /// Performs the AutoML search process (synchronous version)
        /// </summary>
        /// <param name="inputs">Training inputs</param>
        /// <param name="targets">Training targets</param>
        /// <param name="validationInputs">Validation inputs</param>
        /// <param name="validationTargets">Validation targets</param>
        public virtual void Search(
            TInput inputs,
            TOutput targets,
            TInput validationInputs,
            TOutput validationTargets)
        {
            // Synchronous search that updates BestModel
            SearchAsync(inputs, targets, validationInputs, validationTargets, TimeLimit, CancellationToken.None)
                .GetAwaiter()
                .GetResult();
        }

        /// <summary>
        /// Gets the results of all trials performed during search
        /// </summary>
        /// <returns>List of trial results with scores and parameters</returns>
        public virtual List<TrialResult> GetResults()
        {
            return GetTrialHistory();
        }

        /// <summary>
        /// Runs the AutoML optimization process (alternative name for Search)
        /// </summary>
        /// <param name="inputs">Training inputs</param>
        /// <param name="targets">Training targets</param>
        /// <param name="validationInputs">Validation inputs</param>
        /// <param name="validationTargets">Validation targets</param>
        public virtual void Run(
            TInput inputs,
            TOutput targets,
            TInput validationInputs,
            TOutput validationTargets)
        {
            Search(inputs, targets, validationInputs, validationTargets);
        }

        /// <summary>
        /// Sets which model types should be considered during the search
        /// </summary>
        /// <param name="modelTypes">List of model types to evaluate</param>
        public virtual void SetModelsToTry(List<Type> modelTypes)
        {
            SetCandidateModels(modelTypes);
        }

        /// <summary>
        /// Gets the default loss function for gradient computation.
        /// </summary>
        /// <remarks>
        /// AutoML delegates to the best model found during search. If no best model exists yet,
        /// returns Mean Squared Error as a sensible default.
        /// </remarks>
        public virtual ILossFunction<T> DefaultLossFunction =>
            BestModel is not null && BestModel != null
                ? BestModel.DefaultLossFunction
                : new MeanSquaredErrorLoss<T>();

        /// <summary>
        /// Computes gradients by delegating to the best model.
        /// </summary>
        public virtual Vector<T> ComputeGradients(TInput input, TOutput target, ILossFunction<T>? lossFunction = null)
        {
            if (BestModel is null || BestModel == null)
                throw new InvalidOperationException(
                    "Cannot compute gradients before AutoML search has found a best model. Call Search() first.");

            return InterfaceGuard.GradientComputable(BestModel).ComputeGradients(input, target, lossFunction);
        }

        /// <summary>
        /// Applies gradients by delegating to the best model.
        /// </summary>
        public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
        {
            if (BestModel is null || BestModel == null)
                throw new InvalidOperationException(
                    "Cannot apply gradients before AutoML search has found a best model. Call Search() first.");

            InterfaceGuard.GradientComputable(BestModel).ApplyGradients(gradients, learningRate);
        }

        #endregion

        /// <summary>
        /// Saves the AutoML model's current state to a stream.
        /// </summary>
        /// <param name="stream">The stream to write the model state to.</param>
        /// <remarks>
        /// <para>
        /// This method serializes the best model found during the AutoML search.
        /// It uses the existing Serialize method and writes the data to the provided stream.
        /// </para>
        /// <para><b>For Beginners:</b> This is like creating a snapshot of your best AutoML model.
        ///
        /// When you call SaveState:
        /// - The best model found during search is written to the stream
        /// - All model parameters and configuration are preserved
        ///
        /// This is particularly useful for:
        /// - Saving the best model after AutoML search
        /// - Checkpointing during long-running searches
        /// - Knowledge distillation from AutoML-optimized models
        /// - Deploying optimized models to production
        ///
        /// You can later use LoadState to restore the model.
        /// </para>
        /// </remarks>
        /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
        /// <exception cref="InvalidOperationException">Thrown when no best model exists.</exception>
        /// <exception cref="IOException">Thrown when there's an error writing to the stream.</exception>
        public virtual void SaveState(Stream stream)
        {
            if (stream == null)
                throw new ArgumentNullException(nameof(stream));

            if (!stream.CanWrite)
                throw new ArgumentException("Stream must be writable.", nameof(stream));

            try
            {
                var data = this.Serialize();
                stream.Write(data, 0, data.Length);
                stream.Flush();
            }
            catch (IOException ex)
            {
                throw new IOException($"Failed to save AutoML model state to stream: {ex.Message}", ex);
            }
            catch (InvalidOperationException)
            {
                // Re-throw InvalidOperationException from Serialize (no best model)
                throw;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Unexpected error while saving AutoML model state: {ex.Message}", ex);
            }
        }

        /// <summary>
        /// Loads the AutoML model's state from a stream.
        /// </summary>
        /// <param name="stream">The stream to read the model state from.</param>
        /// <remarks>
        /// <para>
        /// This method deserializes a best model that was previously saved with SaveState.
        /// It uses the existing Deserialize method after reading data from the stream.
        /// </para>
        /// <para><b>For Beginners:</b> This is like loading a saved snapshot of your best AutoML model.
        ///
        /// When you call LoadState:
        /// - The best model is read from the stream
        /// - All parameters and configuration are restored
        ///
        /// After loading, the model can:
        /// - Make predictions using the restored best model
        /// - Be further optimized if needed
        /// - Be deployed to production
        ///
        /// This is essential for:
        /// - Loading the best model after AutoML search
        /// - Deploying optimized models to production
        /// - Knowledge distillation workflows
        /// </para>
        /// </remarks>
        /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
        /// <exception cref="IOException">Thrown when there's an error reading from the stream.</exception>
        /// <exception cref="InvalidOperationException">Thrown when the stream contains invalid or incompatible data, or when BestModel is not initialized.</exception>
        public virtual void LoadState(Stream stream)
        {
            if (stream == null)
                throw new ArgumentNullException(nameof(stream));

            if (!stream.CanRead)
                throw new ArgumentException("Stream must be readable.", nameof(stream));

            try
            {
                using var ms = new MemoryStream();
                stream.CopyTo(ms);
                var data = ms.ToArray();

                if (data.Length == 0)
                    throw new InvalidOperationException("Stream contains no data.");

                this.Deserialize(data);
            }
            catch (IOException ex)
            {
                throw new IOException($"Failed to read AutoML model state from stream: {ex.Message}", ex);
            }
            catch (InvalidOperationException)
            {
                // Re-throw InvalidOperationException from Deserialize
                throw;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException(
                    $"Failed to deserialize AutoML model state. The stream may contain corrupted or incompatible data: {ex.Message}", ex);
            }
        }

        // --- IDisposable (issue #1136 plan part 3) ---

        private bool _disposed;

        /// <inheritdoc/>
        public void Dispose()
        {
            Dispose(disposing: true);
            System.GC.SuppressFinalize(this);
        }

        /// <summary>Releases resources held by this AutoML model. Override + call base for layer/tensor cleanup.</summary>
        protected virtual void Dispose(bool disposing)
        {
            if (_disposed) return;
            if (disposing)
            {
                // BestModel is owned by this AutoML instance — search produces it, callers
                // do not pass it in. If it's IDisposable, release its tensors/allocators.
                if (BestModel is System.IDisposable disposableBest)
                {
                    disposableBest.Dispose();
                }
                BestModel = null;
            }
            _disposed = true;
        }
    }
}
