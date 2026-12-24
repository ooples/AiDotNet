using AiDotNet.Data;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Inputs;
using AiDotNet.NeuralNetworks;
using AiDotNet.Preprocessing.DataPreparation;

namespace AiDotNet;

// Row data (sample weights, ranking groups, starting scores, label bounds, a given validation set): the rules for
// carrying it from the data loader through the split and preprocessing to the model.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const double TrainShare = 0.7;
    private const double ValidationShare = 0.15;

    /// <summary>
    /// Builds the model against data supplied directly, optionally with sample weights or other per-row training data.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="rowData">
    /// The per-row data, in the row order of <paramref name="features"/>, or null for none.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the build.</param>
    /// <returns>The built result.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="features"/> or <paramref name="labels"/> is <c>null</c>.</exception>
    /// <exception cref="ArgumentException">A setting does not have one entry per row.</exception>
    /// <exception cref="InvalidOperationException">A data loader was already configured.</exception>
    /// <exception cref="NotSupportedException">The model or another configured option cannot use a setting.</exception>
    /// <remarks>
    /// <para>
    /// The settings follow their rows through the split, so weights reach the model with the rows they belong to. A
    /// given validation set takes the place of the 15% of the rows the build would otherwise hold out for validation.
    /// It is given in the units of <paramref name="features"/> and goes through the same fitted preprocessing. Query
    /// groups stay whole: without a configured splitter, the first groups train and the last are held out.
    /// </para>
    /// <para>The row data is not saved with the model.</para>
    /// </remarks>
    public Task<AiModelResult<T, TInput, TOutput>> BuildAsync(
        TInput features, TOutput labels, TrainingRowData<T, TInput, TOutput>? rowData = null,
        CancellationToken cancellationToken = default)
    {
        if (rowData is null) return BuildAsync(features, labels, cancellationToken);
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        ThrowIfStreamingTrainingConfigured("BuildAsync(features, labels, rowData) with in-memory data");
        if (_dataLoader is not null)
        {
            throw new InvalidOperationException(
                "BuildAsync(features, labels, rowData) was called on a builder that already has a data loader " +
                "configured. Supply the data one way only.");
        }

        ConfigureDataLoader(new InMemoryDataLoader<T, TInput, TOutput>(features, labels, rowData));
        return BuildAsync(cancellationToken);
    }

    /// <summary>
    /// Builds the model against data supplied directly, with sample weights or other per-row training data, blocking
    /// until the build completes.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="rowData">The per-row data, in the row order of <paramref name="features"/>.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// See <see cref="BuildAsync(TInput, TOutput, TrainingRowData{T, TInput, TOutput}, CancellationToken)"/> for how
    /// the settings are used.
    /// </remarks>
    public AiModelResult<T, TInput, TOutput> Build(
        TInput features, TOutput labels, TrainingRowData<T, TInput, TOutput> rowData) =>
        BuildAsync(features, labels, rowData ?? throw new ArgumentNullException(nameof(rowData)), CancellationToken.None)
            .GetAwaiter().GetResult();

    /// <summary>The configured loader's row data, or null when there is none.</summary>
    private TrainingRowData<T, TInput, TOutput>? ConfiguredRowData()
    {
        // While the build still has to fit the loader's transform, the validation features are read untransformed too.
        var rowData = UnfittedLoader is { } unfitted
            ? (object?)unfitted.SourceRowData as TrainingRowData<T, TInput, TOutput>
            : (_dataLoader as IInputOutputDataLoader<T, TInput, TOutput>)?.RowData;
        return rowData is not null && !TrainingRows.IsEmpty(rowData) ? rowData : null;
    }

    /// <summary>Rejects row data on a build that never reaches the supervised path.</summary>
    private void ThrowIfRowDataNeverReachesTraining()
    {
        if (ConfiguredRowData() is null) return;
        if (_sampleObjectiveBuild is not null || _rlOptions?.Environment is not null
            || _model is Interfaces.ISelfSupervisedModel)
        {
            throw new NotSupportedException(
                "Row data needs supervised training; this build trains on typed samples, an environment or the " +
                "model's own objective. Remove the row data.");
        }
    }

    /// <summary>Rejects row data that some configured option or the model would lose, before anything is trained.</summary>
    private void ValidateRowData(TrainingRowData<T, TInput, TOutput> rowData, int rows, int features)
    {
        TrainingRows.Validate(rowData, rows);

        var refused = new List<string>();
        if (_federatedLearningOptions is not null) refused.Add(nameof(ConfigureFederatedLearning));
        if (_distributedBackend is not null || _distributedConfiguration is not null) refused.Add("distributed training");
        if (_knowledgeDistillationOptions is not null || _configuredDistillationStrategy is not null)
            refused.Add(nameof(ConfigureKnowledgeDistillation));
        if (_continualLearningEnabled) refused.Add(nameof(ConfigureContinualLearning));
        if (_dataPreparationPipeline is { Count: > 0 })
            refused.Add($"{nameof(ConfigureDataPreparation)}, which adds and removes rows");
        if (ActiveRobustnessConfiguration is { Options.EnableAdversarialTraining: true }) refused.Add("adversarial training");
        if (_imageDataLoader is not null) refused.Add("an image data loader");
        if (refused.Count > 0)
        {
            throw new NotSupportedException(
                $"Row data cannot be combined with {string.Join(", ", refused)}: the settings would not reach every " +
                "fit. Remove one of the two.");
        }

        if (_targetPipeline is not null
            && (rowData.InitialScores is not null || rowData.LabelLowerBounds is not null || rowData.LabelUpperBounds is not null))
        {
            throw new NotSupportedException(
                $"InitialScores and label bounds are in the units of the targets, which {nameof(ConfigureTargetScaling)} " +
                "changes. Remove the target scaling.");
        }

        // A search checks its candidates itself. The model it chooses comes back here before it is trained.
        if (_model is not { } model || _model is IAutoMLModel<T, TInput, TOutput>)
        {
            if (_optimizer is null or IGradientBasedOptimizer<T, TInput, TOutput> or NormalOptimizer<T, TInput, TOutput>) return;
            throw new NotSupportedException(
                "Row data needs a model that trains itself, and the configured optimizer trains the model AutoML chooses. " +
                "Remove the row data or the optimizer.");
        }

        if (TrainsInGroups(model))
        {
            TrainingRows.RequireOnlyGroups(model, rowData);
            return;
        }

        TrainingRows.RequireSupport(model, rowData);
        bool fitsItself = UseDirectTrainingPath(model)
            || (model is IDirectFitModel { FitsInTrain: true }
                && (_optimizer is null or IGradientBasedOptimizer<T, TInput, TOutput>
                    || (_optimizer is NormalOptimizer<T, TInput, TOutput> normal && !normal.SearchesFeatures(features))));
        if (!fitsItself)
        {
            throw new NotSupportedException(
                "Row data needs a model that trains itself; the optimizer trains this one and cannot use it. Remove " +
                "the row data or the optimizer.");
        }
    }

    /// <summary>Whether query groups make the build train this model one group at a time.</summary>
    private bool TrainsInGroups(IFullModel<T, TInput, TOutput> model)
        => model is NeuralNetworkBase<T> && typeof(TInput) == typeof(Tensor<T>) && typeof(TOutput) == typeof(Tensor<T>)
            && !UseDirectTrainingPath(model);

    /// <summary>
    /// The rows that train, validate and test. A given validation set leaves the validation rows empty and adds them
    /// to training.
    /// </summary>
    private (int[] Train, int[] Validation, int[] Test) SplitRows(
        TInput x, TOutput y, TrainingRowData<T, TInput, TOutput> rowData, bool shuffle, int embargo)
    {
        int rows = ConversionsHelper.GetSampleCount<T, TInput>(x);
        bool ownValidation = rowData.ValidationFeatures is null;
        (int[] Train, int[] Validation, int[] Test) split;
        if (_configuredDataSplitter is { } splitter)
        {
            split = SplitRowsWith(splitter, x, y, ownValidation);
        }
        else if (rowData.QueryGroups is { } groups)
        {
            return TrainingRows.SplitGroups(groups, TrainShare, ValidationShare, ownValidation);
        }
        else
        {
            split = DataSplitter.SplitRows(rows, TrainShare, ValidationShare, shuffle, randomSeed: 42, embargo);
        }

        if (!ownValidation)
        {
            split = (split.Train.Concat(split.Validation).ToArray(), Array.Empty<int>(), split.Test);
        }

        if (split.Train.Length == 0) throw new InvalidOperationException("The split left no rows to train on.");
        TrainingRows.RequireWholeGroups(rowData.QueryGroups, split.Train, split.Validation);
        TrainingRows.RequireWholeGroups(rowData.QueryGroups, split.Train, split.Test);
        return split;
    }

    /// <summary>
    /// The configured splitter's rows. Without validation rows of its own, it splits its training rows once more; when
    /// they cannot be split, validation uses the test rows, as it does without row data.
    /// </summary>
    private static (int[] Train, int[] Validation, int[] Test) SplitRowsWith(
        IDataSplitter<T> splitter, TInput x, TOutput y, bool ownValidation)
    {
        WarnIfOnlyTheFirstFoldIsUsed(splitter);
        var (train, validation, test) = SplitOnce(splitter, x, y);
        if (validation is not null || !ownValidation) return (train, validation ?? Array.Empty<int>(), test);
        if (train.Length < 4) return (train, test, test);

        try
        {
            var inner = SplitOnce(splitter, SelectRows(x, train), SelectRows(y, train));
            int[] innerValidation = inner.Validation ?? inner.Test;
            if (inner.Train.Length > 0 && innerValidation.Length > 0)
            {
                return (inner.Train.Select(r => train[r]).ToArray(),
                    innerValidation.Select(r => train[r]).ToArray(), test);
            }
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"Splitter '{splitter.Description}' could not subdivide its training partition for a validation set " +
                $"({ex.Message}); validation will mirror the test partition.");
        }

        return (train, test, test);
    }

    private static (int[] Train, int[]? Validation, int[] Test) SplitOnce(IDataSplitter<T> splitter, TInput x, TOutput y)
    {
        if (x is Matrix<T> matrix)
        {
            var result = splitter.Split(matrix, y as Vector<T>);
            return (result.TrainIndices, result.ValidationIndices, result.TestIndices);
        }

        if (x is Tensor<T> tensor)
        {
            var result = splitter.SplitTensor(tensor, y as Tensor<T>);
            return (result.TrainIndices, result.ValidationIndices, result.TestIndices);
        }

        throw new NotSupportedException($"A data splitter cannot split {typeof(TInput).Name} inputs.");
    }

    /// <summary>The given rows of a matrix, vector or tensor; an empty selection gives an empty result.</summary>
    private static TData SelectRows<TData>(TData data, int[] rows)
    {
        object? selected = data switch
        {
            Matrix<T> matrix => BatchGather.Rows(matrix, rows),
            Vector<T> vector => BatchGather.Elements(vector, rows),
            Tensor<T> tensor => BatchGather.Rows(tensor, rows),
            _ => null,
        };
        return selected is TData typed
            ? typed
            : throw new NotSupportedException($"Row data cannot be used with {typeof(TData).Name} data.");
    }

    /// <summary>Trains a model that fits in its own Train with the row data, and scores it on every split.</summary>
    private OptimizationResult<T, TInput, TOutput> TrainWithRowData(
        IFullModel<T, TInput, TOutput> model, TrainingRowData<T, TInput, TOutput> rowData,
        TInput xTrain, TOutput yTrain, TInput? xValidation, TOutput? yValidation, TInput? xTest, TOutput? yTest,
        EpochProgressBridge? epochBridge)
    {
        TrainingRows.Train(model, xTrain, yTrain, rowData);
        int features = InputHelper<T, TInput>.GetInputSize(xTrain);
        var training = BuildDirectBranchDatasetResult(model, xTrain, yTrain, features)
            ?? new OptimizationResult<T, TInput, TOutput>.DatasetResult { X = xTrain, Y = yTrain, Predictions = model.Predict(xTrain) };

        // The model runs its own training, so the monitor and the callbacks see it as a single epoch.
        epochBridge?.OnEpoch(0, 1, training.ErrorStats.MSE);
        return new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = model,
            Iterations = 1,
            SelectedFeatureIndices = Enumerable.Range(0, features).ToList(),
            TrainingResult = training,
            ValidationResult = Score(xValidation, yValidation),
            TestResult = Score(xTest, yTest),
        };

        OptimizationResult<T, TInput, TOutput>.DatasetResult Score(TInput? x, TOutput? y)
            => x is null || y is null ? training : BuildDirectBranchDatasetResult(model, x, y, features) ?? training;
    }

    /// <summary>
    /// Trains a network once per query group per epoch. Pairwise and listwise ranking losses need this: on pooled rows
    /// they get conflicting targets from different groups and the network collapses to a constant.
    /// </summary>
    /// <param name="memberOptimizer">The optimizer of a deep ensemble's member, which must not share the main one.</param>
    /// <returns>Whether early stopping ended the training before <paramref name="epochs"/>.</returns>
    private bool TrainInGroups(
        NeuralNetworkBase<T> network, Tensor<T> x, Tensor<T> y, int[] queryGroups,
        IOptimizer<T, TInput, TOutput> optimizer, int epochs, int startEpoch = 0,
        IOptimizer<T, TInput, TOutput>? memberOptimizer = null, EpochProgressBridge? epochBridge = null)
    {
        if ((memberOptimizer ?? _optimizer ?? optimizer) is IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> trainingOptimizer)
        {
            InstallTrainingOptimizer(network, trainingOptimizer);
        }

        bool stopsEarly = optimizer.GetOptions()?.UseEarlyStopping == true;
        var ops = MathHelper.GetNumericOperations<T>();
        var groups = TrainingRows.RowsByGroup(queryGroups);
        for (int epoch = startEpoch; epoch < epochs; epoch++)
        {
            T lossSum = ops.Zero;
            foreach (int[] rows in groups)
            {
                var groupX = GatherRows(x, rows);
                var groupY = GatherRows(y, rows);

                // The network predicts [rows, outputs], so rank-1 targets become one column.
                if (groupY.Rank == 1) groupY = groupY.Reshape(new[] { groupY.Shape[0], 1 });
                network.Train(groupX, groupY);
                lossSum = AddLossScalars(lossSum, network.GetLastLoss());
            }

            T epochLoss = ops.Divide(lossSum, ops.FromDouble(groups.Length));
            network.EndTrainingEpoch(epochLoss);
            if (epochBridge is not null && !epochBridge.OnEpoch(epoch, epochs, epochLoss)) return true;

            // The training loss, not the validation rows: this path does not score the held-out groups.
            if (stopsEarly && OptimizerBase<T, TInput, TOutput>.RecordLossAndCheckEarlyStopping(
                    optimizer, epoch, () => epochLoss))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// A multi-fold splitter gives one partition on this path, which is less than was asked for, so the build says so.
    /// </summary>
    private static void WarnIfOnlyTheFirstFoldIsUsed(IDataSplitter<T> splitter)
    {
        if (splitter.NumSplits <= 1) return;
        System.Diagnostics.Trace.TraceWarning(
            $"Splitter '{splitter.Description}' defines {splitter.NumSplits} folds, but the supervised build trains " +
            "once and uses the first split only. Use ConfigureCrossValidation to train across every fold.");
    }
}
