using AiDotNet.Augmentation;
using AiDotNet.CrossValidators;
using AiDotNet.Data.Transforms;
using AiDotNet.Preprocessing.DataPreparation;

namespace AiDotNet;

// Cross-validation gets untransformed rows and repeats on every fold what the build does to its own training rows: the
// data loader's transform, data preparation, target scaling, preprocessing and augmentation, learned from that fold's
// training rows alone.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>>? FoldPreparation()
    {
        int privileged = _knowledgeDistillationOptions?.PrivilegedFeatureCount ?? 0;
        bool configured = UnfittedLoader is not null || privileged > 0 || _preprocessingPipeline is not null
            || _targetPipeline is not null || _dataPreparationPipeline is { Count: > 0 } || ResolveAugmenter() is not null;
        return configured ? (x, y) => PrepareFold(x, y, privileged) : null;
    }

    // AutoML trains its trials without augmentation, so their folds go without it too.
    private AiDotNet.AutoML.UntransformedRows<T, TInput, TOutput>? AutoMLFoldRows(
        TInput x, TOutput y, TrainingRowData<T, TInput, TOutput>? rowData)
    {
        bool resamples = _dataPreparationPipeline is { Count: > 0 };
        if (UnfittedLoader is null && _preprocessingPipeline is null && _targetPipeline is null && !resamples) return null;
        return new AiDotNet.AutoML.UntransformedRows<T, TInput, TOutput>(
            x, y, !resamples, (rows, targets) => PrepareFold(rows, targets, privilegedColumns: 0, forAutoML: true), rowData);
    }

    /// <summary>
    /// Scales the search's targets with what its training rows show, and has the search score in the original units.
    /// </summary>
    private (TOutput Training, TOutput Validation) ScaleSearchTargets(TInput x, TOutput training, TOutput validation)
    {
        if (_targetPipeline is null) return (training, validation);
        var scaling = _targetPipeline.CopyToFit();
        var scaledTraining = scaling.FitTransform(training);
        var scaledValidation = scaling.Transform(validation);
        if (_autoMLModel is AiDotNet.AutoML.AutoMLModelBase<T, TInput, TOutput> search)
        {
            var units = new PreparedFold<T, TInput, TOutput>(x, scaledTraining, targets: scaling);
            search.ScoreInOriginalUnits(scaledTraining, training, units);
            search.ScoreInOriginalUnits(scaledValidation, validation, units);
        }

        return (scaledTraining, scaledValidation);
    }

    private PreparedFold<T, TInput, TOutput> PrepareFold(TInput x, TOutput y, int privilegedColumns, bool forAutoML = false)
    {
        var loaderTransform = UnfittedLoader?.UnfittedTransform is { } unfitted && x is Tensor<T> samples
            ? LoaderTransform<T>.Fit(unfitted, samples)
            : null;

        TInput BeforeThePipeline(TInput rows)
        {
            if (loaderTransform is not null && rows is Tensor<T> { Length: > 0 } tensor)
            {
                rows = (TInput)(object)LoaderTransform<T>.ApplyToRows(loaderTransform.Transform, tensor);
            }

            return privilegedColumns > 0
                ? SplitPrivilegedColumns(rows, privilegedColumns, keepPrivileged: false).Observable
                : rows;
        }

        (x, y) = ResampleFoldTrainingRows(BeforeThePipeline(x), y);
        var targets = _targetPipeline?.CopyToFit();
        if (targets is not null) y = targets.FitTransform(y);
        var pipeline = _preprocessingPipeline?.CopyToFit();
        if (pipeline is not null) x = pipeline.FitTransform(x);

        return new PreparedFold<T, TInput, TOutput>(
            forAutoML ? x : AugmentTrainingRows(x), y,
            rows => pipeline is null ? BeforeThePipeline(rows) : pipeline.Transform(BeforeThePipeline(rows)),
            targets);
    }

    // Never hand a fold an operation fitted by the original build or by a previous fold.
    private (TInput X, TOutput Y) ResampleFoldTrainingRows(TInput x, TOutput y)
    {
        if (_dataPreparationPipeline is not { Count: > 0 } configured) return (x, y);
        var copies = new List<object?>();
        try
        {
            var preparation = new DataPreparationPipeline<T>();
            foreach (var (name, operation) in configured.Operations)
            {
                if (operation is OutlierRemovalOperation<T> outliers)
                {
                    var copy = outliers.CopyForFold();
                    copies.Add(copy.Detector);
                    preparation.Add(name, copy);
                }
                else
                {
                    var copy = (IRowOperation<T>)Models.CloneEngine.CopyConfiguration(operation);
                    copies.Add(copy);
                    preparation.Add(name, copy);
                }
            }

            return ResampleTrainingRows(x, y, preparation);
        }
        finally
        {
            Helpers.DisposeOnceGuard.DisposeAll(copies, nameof(AiModelBuilder<T, TInput, TOutput>));
        }
    }

    /// <summary>Runs the configured data preparation, which can add and remove rows.</summary>
    private (TInput X, TOutput Y) ResampleTrainingRows(TInput x, TOutput y, DataPreparationPipeline<T>? preparation = null)
    {
        preparation ??= _dataPreparationPipeline;
        if (preparation is not { Count: > 0 }) return (x, y);
        if (x is Matrix<T> matrix && y is Vector<T> vector)
        {
            var (rows, targets) = preparation.FitResample(matrix, vector);
            return ((TInput)(object)rows, (TOutput)(object)targets);
        }

        if (x is Tensor<T> tensor && y is Tensor<T> targetTensor)
        {
            var (rows, targets) = preparation.FitResampleTensor(tensor, targetTensor);
            return ((TInput)(object)rows, (TOutput)(object)targets);
        }

        return (x, y);
    }

    /// <summary>The configured augmenter: a custom one, else the one its modality settings describe.</summary>
    private object? ResolveAugmenter()
        => _augmentationConfig is { IsEnabled: true } settings
            ? settings.CustomAugmenter ?? ResolveModalityAugmenter(settings)
            : null;

    /// <summary>
    /// Applies the configured augmentation once, before the optimizer runs. Per-batch or per-epoch augmentation would need
    /// hooks into the optimizer's batch loop.
    /// </summary>
    private TInput AugmentTrainingRows(TInput rows)
    {
        if (ResolveAugmenter() is not { } customAug || _augmentationConfig is null) return rows;

        // Split the cast check + the TInput cast into two separate
        // branches so the diagnostic can distinguish "augmenter type
        // mismatch" from "preprocessed input is not the expected
        // TInput at this point" (review #1368 C4TP1: a correctly-
        // typed augmenter with a TInput-changing preprocessor was
        // misleadingly blamed on the augmenter under the prior
        // combined-conditional).
        if (customAug is not AiDotNet.Augmentation.IAugmentation<T, TInput> typedAug)
        {
            throw new InvalidOperationException(
                $"ConfigureAugmentation: CustomAugmenter of type {customAug.GetType().Name} is not " +
                $"IAugmentation<{typeof(T).Name}, {typeof(TInput).Name}>. " +
                "The augmenter's TData generic argument must match the AiModelBuilder's TInput. " +
                "Use AugmentationConfig.SetCustomAugmenter<TNum, TData>(...) or the strongly-typed " +
                "AugmentationConfig<T, TInput>.Augmenter property for a compile-time-checked " +
                "setter that catches this at the call site.");
        }
        // A pipeline step can return null; saying so here beats a null reference inside the augmenter.
        if (rows is null)
        {
            throw new InvalidOperationException(
                "ConfigureAugmentation: the preprocessing pipeline output is null. " +
                "ConfigurePreprocessing transformers must not return null for non-empty input. " +
                "Check the configured pipeline's FitTransform implementation.");
        }

        var augContext = new AiDotNet.Augmentation.AugmentationContext<T>(
            isTraining: true,
            seed: _augmentationConfig.Seed);
        // typedAug is IAugmentation<T, TInput>, so Apply returns
        // TInput directly — no runtime cast needed (review #1368 C88R8:
        // prior `augmented is TInput` was trivially true for reference
        // types and a compile-time-known true for value types).
        TInput augmented = typedAug.Apply(rows, augContext);
        // Emit the two ConfigureAugmentation constraint warnings
        // ONCE per process (not per Build) so multi-Build / CI
        // pipelines that exercise ConfigureAugmentation many times
        // don't get the same two lines in every trace (review
        // #1368 C4TPM). The flags are static so they're shared
        // across all AiModelBuilder<T, TInput, TOutput> instances —
        // the contract is process-wide informational.
        if (System.Threading.Interlocked.Exchange(ref AugmentationWarningLatch.OfflineEmitted, 1) == 0)
        {
            System.Diagnostics.Trace.TraceInformation(
                "ConfigureAugmentation: applied a single offline pass to the training set before the optimizer runs. " +
                "Per-epoch / per-batch stochastic augmentation is not yet wired into the optimizer batch loop; " +
                "non-deterministic augmenters (random crop, noise, masking) will produce one fixed augmented " +
                "copy reused every epoch. (This message logs once per process.)");
        }
        if (System.Threading.Interlocked.Exchange(ref AugmentationWarningLatch.XOnlyEmitted, 1) == 0)
        {
            System.Diagnostics.Trace.TraceInformation(
                "ConfigureAugmentation: only transforms training X, not labels y. The configured augmenter " +
                "must be 1:1 row-preserving on inputs (no row reorder / drop / N->M expansion). " +
                "Non-1:1 augmenters will silently desynchronise X and y. (This message logs once per process.)");
        }

        return augmented;
    }
}
