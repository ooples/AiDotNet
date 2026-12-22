using AiDotNet.Data.Loaders;
using AiDotNet.Data.Transforms;

namespace AiDotNet;

// What the data loader does to its features: a fixed scaling of pixel values, and a transform the user gave it. When the
// transform still has to learn its statistics, the build reads the rows untransformed and fits it on the training rows,
// right after the split. Otherwise the loader's own transformed rows are used. Either way each row is transformed once.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    // What this build learned; null unless the build fits the transform itself.
    private LoaderTransform<T>? _learnedLoaderTransform;

    private IPreparedInputs<T>? UnfittedLoader => _dataLoader is IPreparedInputs<T> { UnfittedTransform: not null } loader
        ? loader
        : null;

    /// <summary>The loader's features, untransformed when the build still has to fit the loader's transform.</summary>
    private TInput BuildFeatures(IInputOutputDataLoader<T, TInput, TOutput> loader)
    {
        _learnedLoaderTransform = null;
        return UnfittedLoader?.SourceFeatures is TInput features ? features : loader.Features;
    }

    /// <summary>
    /// Fits the loader's transform on the training rows and returns them transformed. Does nothing when the loader has
    /// transformed its rows already.
    /// </summary>
    private TInput FitLoaderTransform(TInput trainingRows)
    {
        if (UnfittedLoader?.UnfittedTransform is not { } transform || trainingRows is not Tensor<T> rows) return trainingRows;
        _learnedLoaderTransform = LoaderTransform<T>.Fit(transform, rows);
        return ApplyLearnedLoaderTransform(trainingRows);
    }

    /// <summary>Applies what <see cref="FitLoaderTransform"/> learned, when it did.</summary>
    private TInput ApplyLearnedLoaderTransform(TInput rows)
        => _learnedLoaderTransform is { } transform && rows is Tensor<T> samples && samples.Length > 0
            ? (TInput)(object)LoaderTransform<T>.ApplyToRows(transform.Transform, samples)
            : rows;

    /// <summary>Tells a result what the loader did to its training rows.</summary>
    private void RememberLoaderTransform(AiModelResult<T, TInput, TOutput> result)
    {
        if (_dataLoader is not IPreparedInputs<T> loader) return;
        var transform = _learnedLoaderTransform ?? loader.AppliedTransform;
        result.RememberLoaderInputs(
            transform is null ? loader.EarlierTransform : transform.After(loader.EarlierTransform), loader.Scaling,
            loader.NewInputs);
    }
}
