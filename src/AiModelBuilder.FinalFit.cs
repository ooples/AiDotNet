using System.Diagnostics;
using AiDotNet.Data;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.TimeSeries;

namespace AiDotNet;

/// <summary>
/// The final fit of a forecaster, and of any network that asks for it with
/// <see cref="OptimizationAlgorithmOptions{T, TInput, TOutput}.RefitOnAllRows"/>. The first fit learns from the training rows, so that the later rows can tell how many
/// passes are best and how good the model is. The most recent values say the most about the next ones, so the forecaster
/// the build returns is then trained from scratch on all rows, for that number of passes.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const string OnlyTrainingRows = "The model learned from the training rows only: ";

    /// <summary>All rows, prepared as the training rows were, or null when the build has no final fit.</summary>
    private (TInput X, TOutput Y)? RowsForFinalFit(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, TInput allX, TOutput allY, TInput trainedX)
    {
        if (!(optimizer.GetOptions()?.RefitOnAllRows ?? model is TimeSeriesModelBase<T> or ForecastingModelBase<T>)
            || ConversionsHelper.GetSampleCount<T, TInput>(allX) <= ConversionsHelper.GetSampleCount<T, TInput>(trainedX))
        {
            return null;
        }

        string? obstacle =
            _augmentationConfig is { IsEnabled: true } ? "the configured data augmentation belongs to them."
            : _loraConfiguration is not null ? "its adapters were trained on them."
            : _knowledgeDistillationOptions is not null ? "distillation trained it."
            : _configuredModelCompressionStrategy is ModelCompression.PruningCompressionStrategy<T> ? "it was pruned while it trained."
            : null;
        if (obstacle is not null)
        {
            _trainingNotices.Add(OnlyTrainingRows + obstacle);
            return null;
        }

        var (x, y) = ResampleFoldTrainingRows(allX, allY);
        if (_targetPipeline is { IsFitted: true }) y = _targetPipeline.Transform(y);
        if (_preprocessingPipeline is { IsFitted: true }) x = _preprocessingPipeline.Transform(x);
        return (x, y);
    }

    /// <summary>
    /// The series model that takes the first fit: the view of a network, which can start over by itself, or a copy of any
    /// other model, so that the caller's own one is still untrained when all rows come.
    /// </summary>
    private TimeSeriesModelBase<T> ModelForFirstFit(
        TimeSeriesModelBase<T> series, (TInput X, TOutput Y) all, (TInput X, TOutput Y) train, (TInput? X, TOutput? Y) test)
    {
        if (series is ForecasterTimeSeriesView<T> view)
        {
            var (covariates, later) = RowsBeforeTest(all, train, test);
            view.CompareNextFitOn(covariates, later);
            return view;
        }

        // Building the copy must not use up the seeds of layers the model has yet to draw.
        var scope = NeuralNetworks.Layers.LayerInitializationSeedScope.CaptureScope();
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                if (series.DeepCopy() is not TimeSeriesModelBase<T> copy) return series;
                copy.TrainingEpochCallback = series.TrainingEpochCallback;
                return copy;
            }
        }
        catch (Exception ex) when (ex is NotSupportedException or NotImplementedException or InvalidOperationException)
        {
            // Its own Train starts by resetting it, so it can take both fits.
            Trace.TraceInformation($"[AiDotNet] {ModelName(series)} could not be copied before training: {ex.Message}");
            return series;
        }
        finally
        {
            NeuralNetworks.Layers.LayerInitializationSeedScope.RestoreScope(scope);
        }
    }

    /// <summary>
    /// The series without its test rows, on which a fit of the training rows can compare its passes. Nothing when the
    /// training rows are not its beginning and the test rows not its end, as after a split of the caller's own.
    /// </summary>
    /// <remarks>Both the inputs and the values are compared: a shuffled split of a series that repeats a value has the same
    /// values in the same places, but not the same inputs.</remarks>
    internal static (Matrix<T>? X, Vector<T>? Y) RowsBeforeTest(
        (TInput X, TOutput Y) all, (TInput X, TOutput Y) train, (TInput? X, TOutput? Y) heldOut)
    {
        if (all.X is not Matrix<T> x || all.Y is not Vector<T> y || train.Y is not Vector<T> training) return (null, null);
        double[] values = ArimaEstimation.ToDoubles(y);
        double[] first = ArimaEstimation.ToDoubles(training);
        double[] test = heldOut.Y is Vector<T> held ? ArimaEstimation.ToDoubles(held) : Array.Empty<double>();
        int end = values.Length - test.Length;
        if (end <= first.Length || !values.Take(first.Length).SequenceEqual(first) || !values.Skip(end).SequenceEqual(test))
            return (null, null);
        if (x.Rows != y.Length) return (x, y.GetSubVector(0, end));
        if (!AreRowsOf(x, 0, first.Length, train.X) || (test.Length > 0 && !AreRowsOf(x, end, test.Length, heldOut.X)))
            return (null, null);
        return (x.GetSubMatrix(0, 0, end, x.Columns), y.GetSubVector(0, end));
    }

    private static bool AreRowsOf(Matrix<T> all, int start, int count, TInput? part)
        => part is Matrix<T> rows && rows.Rows == count && rows.Columns == all.Columns
            && Tensor<T>.FromMatrix(rows).ToArray().SequenceEqual(
                Tensor<T>.FromMatrix(all.GetSubMatrix(start, 0, count, all.Columns)).ToArray());

    /// <summary>
    /// Trains <paramref name="series"/> from scratch on all rows. When something stops that, the result of the first fit,
    /// which is complete, is returned instead.
    /// </summary>
    /// <param name="series">The caller's model.</param>
    /// <param name="first">The model that took the first fit.</param>
    /// <param name="all">All rows, prepared.</param>
    /// <param name="rowData">What the caller gave beside the rows, for all of them.</param>
    /// <param name="spent">The time the first fit took, which counts towards the model's time limit.</param>
    /// <param name="epochBridge">Reports epochs to the callbacks and the monitor, or null without any.</param>
    /// <param name="cancellationToken">Ends the build.</param>
    /// <returns>The model to return.</returns>
    private TimeSeriesModelBase<T> FitSeriesOnAllRows(
        TimeSeriesModelBase<T> series, TimeSeriesModelBase<T> first, (TInput X, TOutput Y) all,
        TrainingRowData<T, TInput, TOutput>? rowData, TimeSpan spent, EpochProgressBridge? epochBridge,
        CancellationToken cancellationToken)
    {
        var view = series as ForecasterTimeSeriesView<T>;
        var timeLeft = series.TrainingTimeLimit - spent;
        if (first.StoppedFromOutside || cancellationToken.IsCancellationRequested || timeLeft <= TimeSpan.Zero)
        {
            view?.KeepFit();
            return first;
        }

        if (series is not IFullModel<T, TInput, TOutput> trainee) return first;
        ModelStateCopy? firstFit = null;
        // A copy took the first fit, except for a view and for a model that could not be copied.
        if (ReferenceEquals(series, first))
        {
            try
            {
                firstFit = new ModelStateCopy(trainee);
                firstFit.Capture();
            }
            catch (Exception ex) when (ex is NotSupportedException or NotImplementedException or InvalidOperationException)
            {
                _trainingNotices.Add($"{OnlyTrainingRows}its first fit could not be kept ({ex.Message}).");
                view?.KeepFit();
                return first;
            }
        }

        byte[]? firstOptimizer = view is null ? null : AiDotNet.Training.OptimizerStateCopy.Capture(view.TrainingOptimizer);
        int? passes = view?.BestPass;
        if (view is not null && passes is int chosen)
        {
            _returnedEpoch = chosen;
            view.StartOver(chosen);
        }

        epochBridge?.StartFinalFit(passes ?? 0);
        var callback = series.TrainingEpochCallback;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        if (timeLeft is { } rest) limit.CancelAfter(rest);
        try
        {
            if (epochBridge is not null) series.TrainingEpochCallback = Bridged(callback, epochBridge);
            using (BuildCancellation.Enter(limit.Token)) TrainingRows.Train(trainee, all.X, all.Y, rowData);
        }
        finally
        {
            series.TrainingEpochCallback = callback;
        }

        if (!series.StoppedFromOutside) return series;

        firstFit?.Restore();
        if (view is not null) AiDotNet.Training.OptimizerStateCopy.Restore(view.TrainingOptimizer, firstOptimizer);
        return first;
    }

    // Reports a model's own epochs to the build. A callback the caller put on the model keeps its say.
    private static Func<TrainingProgress<T>, bool> Bridged(Func<TrainingProgress<T>, bool>? own, EpochProgressBridge bridge)
        => progress =>
        {
            bool wanted = own is null || own(progress);
            // The model's epoch budget, not the optimizer's unrelated MaxIterations.
            bool keepGoing = bridge.OnEpoch(progress.Epoch, progress.TotalEpochs, progress.Loss);
            if (!wanted) bridge.RecordModelStop(progress.Epoch);
            return keepGoing && wanted;
        };

    /// <summary>A forecasting network as it was before the first fit, and the rows of the final one.</summary>
    private sealed record NetworkFinalFit(ModelStateCopy Untrained, TInput X, TOutput Y);

    /// <summary>
    /// Keeps the state a network starts from, so that it can be trained again on all rows.
    /// Null when the build has no final fit.
    /// </summary>
    private NetworkFinalFit? PrepareNetworkFinalFit(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer, TInput allX, TOutput allY, TInput trainX,
        bool hasRowData)
    {
        if (!(optimizer.GetOptions()?.RefitOnAllRows ?? model is ForecastingModelBase<T>)
            || ConversionsHelper.GetSampleCount<T, TInput>(allX) <= ConversionsHelper.GetSampleCount<T, TInput>(trainX))
        {
            return null;
        }

        string? obstacle =
            model is not NeuralNetworks.NeuralNetworkBase<T> ? $"{ModelName(model)} is no neural network."
            : _imageDataLoader is not null ? "it was trained on the views of one scene."
            : hasRowData ? "weights or other data of single rows were given for them."
            : optimizer is not GradientBasedOptimizerBase<T, TInput, TOutput> { DataParallel: null } ? "its optimizer cannot start over."
            : null;
        if (obstacle is not null)
        {
            _trainingNotices.Add(OnlyTrainingRows + obstacle);
            return null;
        }

        if (RowsForFinalFit(model, optimizer, allX, allY, trainX) is not { } rows) return null;
        try
        {
            // Layers that size themselves on their first input have no weights to keep before one.
            _ = model.Predict(SelectRows(trainX, new[] { 0 }));
            ModelStateCopy.EnsureRestorable(model);
            var untrained = new ModelStateCopy(model);
            untrained.Capture();
            return new NetworkFinalFit(untrained, rows.X, rows.Y);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            _trainingNotices.Add($"{OnlyTrainingRows}its untrained state could not be kept ({ex.Message}).");
            return null;
        }
    }

    /// <summary>
    /// Trains a network again from its starting state on all rows, for the passes the first fit was returned after. When
    /// something stops that, the network goes back to the first fit.
    /// </summary>
    /// <param name="fit">The untrained state and all rows.</param>
    /// <param name="model">The network.</param>
    /// <param name="optimizer">Its optimizer.</param>
    /// <param name="first">The result of the first fit, whose scores stay.</param>
    /// <param name="heldOut">The splits of the first fit.</param>
    /// <param name="stepsItself">Whether the network's own <c>Train</c> takes the steps.</param>
    /// <param name="epochBridge">Reports epochs to the callbacks and the monitor, or null without any.</param>
    /// <param name="cancellationToken">Ends the build.</param>
    private void FitNetworkOnAllRows(
        NetworkFinalFit fit, IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> optimizer,
        OptimizationResult<T, TInput, TOutput> first, OptimizationInputData<T, TInput, TOutput> heldOut, bool stepsItself,
        EpochProgressBridge? epochBridge, CancellationToken cancellationToken)
    {
        if (epochBridge is { EarlyStopTriggered: true } || cancellationToken.IsCancellationRequested
            || _returnedEpoch is not int passes || passes < 1)
        {
            return;
        }

        // The untrained state belongs to the network that was configured, not to a copy the optimizer may return.
        if (!ReferenceEquals(first.BestSolution, model) || optimizer is not GradientBasedOptimizerBase<T, TInput, TOutput> trainer)
        {
            _trainingNotices.Add(OnlyTrainingRows + "its optimizer returned another network than the configured one.");
            return;
        }

        if (trainer.TimeLimitReached)
        {
            _trainingNotices.Add(OnlyTrainingRows + $"{nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.MaxTrainingTime)} was used up.");
            return;
        }

        var firstFit = new ModelStateCopy(model);
        firstFit.Capture();
        byte[]? firstOptimizer = AiDotNet.Training.OptimizerStateCopy.Capture(trainer);
        fit.Untrained.Restore();
        trainer.Reset();
        epochBridge?.StartFinalFit(passes);

        var options = trainer.GetOptions();
        var (epochs, stopsEarly, picksBest) = (options.ConfiguredMaxIterations, options.UseEarlyStopping, options.RestoreBestModel);
        bool completed = false;
        try
        {
            trainer.ContinuesTimeLimit = true;
            (options.MaxIterations, options.UseEarlyStopping, options.RestoreBestModel) = (passes, false, false);
            if (stepsItself && model is IOwnTrainingSetup<T> network && fit.X is Tensor<T> x && fit.Y is Tensor<T> y)
            {
                TrainTensorNeuralNetworkRows(model, network, x, y, passes, epochBridge, optimizer, finalFit: true);
            }
            else
            {
                trainer.SetModel(model);
                if (epochBridge is not null) trainer.SetEpochProgressCallback(epochBridge.OnEpoch);
                using var arena = AiDotNet.Tensors.Helpers.TensorArena.Create();
                var second = trainer.Optimize(new OptimizationInputData<T, TInput, TOutput>
                {
                    XTrain = fit.X, YTrain = fit.Y,
                    XValidation = heldOut.XValidation, YValidation = heldOut.YValidation,
                    XTest = heldOut.XTest, YTest = heldOut.YTest,
                });
                if (second.BestSolution is { } trained) first.BestSolution = trained;
            }

            completed = epochBridge is not { EarlyStopTriggered: true } && !cancellationToken.IsCancellationRequested
                && !trainer.StoppedByTimeLimit;
        }
        finally
        {
            trainer.ContinuesTimeLimit = false;
            if (!stepsItself && epochBridge is not null) trainer.SetEpochProgressCallback(null);
            (options.ConfiguredMaxIterations, options.UseEarlyStopping, options.RestoreBestModel) = (epochs, stopsEarly, picksBest);
        }

        if (completed) return;

        if (trainer.StoppedByTimeLimit)
            _trainingNotices.Add(OnlyTrainingRows + $"{nameof(options.MaxTrainingTime)} ended the training on all rows.");
        firstFit.Restore();
        first.BestSolution = model;
        // A checkpoint pairs the network with the optimizer that trained it.
        AiDotNet.Training.OptimizerStateCopy.Restore(trainer, firstOptimizer);
    }
}
