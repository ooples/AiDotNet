using AiDotNet.CrossValidators;
using AiDotNet.Preprocessing.DataPreparation;

namespace AiDotNet;

// Cross-validation gets unprepared rows and repeats on every fold what the build does to its own training rows: data
// preparation, target scaling and preprocessing, learned from that fold's training rows alone.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private Func<TInput, TOutput, PreparedFold<T, TInput, TOutput>>? FoldPreparation()
    {
        int privileged = _knowledgeDistillationOptions?.PrivilegedFeatureCount ?? 0;
        bool configured = privileged > 0 || _preprocessingPipeline is not null || _targetPipeline is not null
            || _dataPreparationPipeline is { Count: > 0 };
        return configured ? (x, y) => PrepareFold(x, y, privileged) : null;
    }

    // A score without it would belong to another setup than the configured one.
    private void RefuseAugmentation()
    {
        if (_augmentationConfig is { IsEnabled: true } augmentation
            && (augmentation.CustomAugmenter ?? ResolveModalityAugmenter(augmentation)) is not null)
        {
            throw new NotSupportedException(
                $"Cross-validation does not apply the augmentation of {nameof(ConfigureAugmentation)} to its folds, so its " +
                "scores would not describe the configured training. Remove one of the two.");
        }
    }

    private PreparedFold<T, TInput, TOutput> PrepareFold(TInput x, TOutput y, int privilegedColumns)
    {
        TInput Observable(TInput rows) => privilegedColumns > 0
            ? SplitPrivilegedColumns(rows, privilegedColumns, keepPrivileged: false).Observable
            : rows;

        (x, y) = ResampleFoldTrainingRows(Observable(x), y);
        var targets = _targetPipeline?.CopyToFit();
        if (targets is not null) y = targets.FitTransform(y);
        var pipeline = _preprocessingPipeline?.CopyToFit();
        if (pipeline is not null) x = pipeline.FitTransform(x);
        return new PreparedFold<T, TInput, TOutput>(
            x, y, rows => pipeline is null ? Observable(rows) : pipeline.Transform(Observable(rows)), targets);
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
}
