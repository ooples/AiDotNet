using AiDotNet.Data.Transforms;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Validation;

namespace AiDotNet.Data.Loaders;

/// <summary>
/// Wraps a data loader and applies a composable transform pipeline to feature data during batch extraction.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// This wrapper applies an <see cref="ITransform{TInput, TOutput}"/> to every sample's feature
/// data, in batches as well as in <see cref="Features"/> and in the validation features of the row data. The underlying
/// loader's data remains unmodified, so no sample is transformed twice.
/// </para>
/// <para>
/// A transform that still has to learn its statistics (<see cref="IFittableTransform{TInput, TOutput}"/>) learns them
/// from training rows only. <c>AiModelBuilder</c> fits it on the rows it trains on, and <see cref="Split"/> on its
/// training part, for all three parts. A loader that is read without a split uses all its rows. Statistics given to a
/// transform's constructor are used as they are.
/// </para>
/// <para>
/// A model built from this loader remembers the transform and applies it to the inputs of <c>Predict</c>, also after
/// saving and loading; see <see cref="TransformNewInputs"/>. It comes before the steps of <c>ConfigurePreprocessing</c>.
/// </para>
/// <para>
/// <c>AiModelBuilder.BuildAsync</c> does not accept this loader, because the built model would not apply the transform to
/// new rows. Use <c>ConfigurePreprocessing</c> on the builder, which applies to training rows and to new rows alike.
/// </para>
/// <para><b>For Beginners:</b> Use this to add normalization, scaling, or other preprocessing
/// to any existing data loader without modifying the original loader:
/// <code>
/// var loader = DataLoaders.FromArrays(features, labels);
/// var transform = new NormalizeTransform&lt;float&gt;(mean, std);
/// var transformed = new TransformedDataLoader&lt;float&gt;(loader, transform);
/// await transformed.LoadAsync();
/// foreach (var (feat, lbl) in transformed.GetBatches(batchSize: 32))
/// {
///     // feat has been normalized
/// }
/// </code>
/// </para>
/// </remarks>
public class TransformedDataLoader<T> :
    DataLoaderBase<T>,
    IInputOutputDataLoader<T, Tensor<T>, Tensor<T>>,
    IPreparedInputs<T>
{
    private readonly InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>> _inner;
    private readonly ITransform<T[], T[]> _transform;

    // The transform with its statistics, once they are known.
    private LoaderTransform<T>? _fitted;

    // The transformed copy of everything the source holds, kept while the source holds the same tensor.
    private (Tensor<T> Source, Tensor<T> Result)? _transformedFeatures;
    private (TrainingRowData<T, Tensor<T>, Tensor<T>> Source, Tensor<T> Features, TrainingRowData<T, Tensor<T>, Tensor<T>> Result)? _transformedRowData;

    /// <inheritdoc/>
    public override string Name => $"Transformed({_inner.Name})";

    /// <inheritdoc/>
    public override string Description => $"Transform wrapper over {_inner.Description}";

    /// <inheritdoc/>
    public override int TotalCount => _inner.TotalCount;

    /// <inheritdoc/>
    public Tensor<T> Features
    {
        get
        {
            var source = _inner.Features;
            if (_transformedFeatures is { } kept && ReferenceEquals(kept.Source, source)) return kept.Result;
            var result = Transformed(source);
            _transformedFeatures = (source, result);
            return result;
        }
    }

    /// <inheritdoc/>
    public Tensor<T> Labels => _inner.Labels;

    /// <inheritdoc/>
    /// <remarks>Its validation features go through the transform, like <see cref="Features"/>.</remarks>
    TrainingRowData<T, Tensor<T>, Tensor<T>>? IInputOutputDataLoader<T, Tensor<T>, Tensor<T>>.RowData
    {
        get
        {
            if (_inner.RowData is not { ValidationFeatures: { } features } source) return _inner.RowData;
            if (_transformedRowData is { } kept && ReferenceEquals(kept.Source, source)
                && ReferenceEquals(kept.Features, features))
            {
                return kept.Result;
            }

            var result = new TrainingRowData<T, Tensor<T>, Tensor<T>>
            {
                SampleWeights = source.SampleWeights,
                InitialScores = source.InitialScores,
                QueryGroups = source.QueryGroups,
                LabelLowerBounds = source.LabelLowerBounds,
                LabelUpperBounds = source.LabelUpperBounds,
                ValidationFeatures = Transformed(features),
                ValidationLabels = source.ValidationLabels,
                ValidationRowData = source.ValidationRowData,
            };
            _transformedRowData = (source, features, result);
            return result;
        }
    }

    /// <inheritdoc/>
    public int FeatureCount => _inner.FeatureCount;

    /// <inheritdoc/>
    public int OutputDimension => _inner.OutputDimension;

    /// <inheritdoc/>
    public bool HasNext => _inner.HasNext;

    /// <inheritdoc/>
    public bool IsShuffled => _inner.IsShuffled;

    /// <summary>
    /// Creates a transformed data loader wrapping the given inner loader.
    /// </summary>
    /// <param name="inner">The data loader to wrap.</param>
    /// <param name="transform">The transform to apply to feature data.</param>
    public TransformedDataLoader(
        InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>> inner,
        ITransform<T[], T[]> transform)
    {
        Guard.NotNull(inner);
        _inner = inner;
        Guard.NotNull(transform);
        _transform = transform;
    }

    /// <inheritdoc/>
    public (Tensor<T> Features, Tensor<T> Labels) GetNextBatch()
    {
        var (features, labels) = _inner.GetNextBatch();
        CurrentIndex = _inner.CurrentIndex;
        CurrentBatchIndex = _inner.CurrentBatchIndex;
        return (Transformed(features), labels);
    }

    /// <inheritdoc/>
    public bool TryGetNextBatch(out (Tensor<T> Features, Tensor<T> Labels) batch)
    {
        if (_inner.TryGetNextBatch(out var innerBatch))
        {
            CurrentIndex = _inner.CurrentIndex;
            CurrentBatchIndex = _inner.CurrentBatchIndex;
            batch = (Transformed(innerBatch.Features), innerBatch.Labels);
            return true;
        }

        batch = default;
        return false;
    }

    /// <inheritdoc/>
    public void Shuffle(int? seed = null)
    {
        _inner.Shuffle(seed);
    }

    /// <inheritdoc/>
    public void Unshuffle()
    {
        _inner.Unshuffle();
    }

    /// <inheritdoc/>
    public (IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Train,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Validation,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Test) Split(
        double trainRatio = 0.7,
        double validationRatio = 0.15,
        int? seed = null)
    {
        // Split the inner loader, then wrap each part with the same transform
        var (train, val, test) = _inner.Split(trainRatio, validationRatio, seed);

        if (train is not InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>> trainBase ||
            val is not InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>> valBase ||
            test is not InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>> testBase)
        {
            throw new InvalidOperationException(
                "Inner loader's Split returned types that cannot be wrapped with TransformedDataLoader. " +
                "Expected InputOutputDataLoaderBase instances.");
        }

        // Statistics that are still to be learned come from the training part, for all three parts.
        var fitted = LoaderTransform<T>.Fit(_transform, trainBase.Features).Transform;
        TransformedDataLoader<T> Part(InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>> part)
            => new(part, fitted) { TransformNewInputs = TransformNewInputs };
        return (Part(trainBase), Part(valBase), Part(testBase));
    }

    /// <inheritdoc/>
    public IEnumerable<(Tensor<T> Features, Tensor<T> Labels)> GetBatches(
        int? batchSize = null,
        bool shuffle = true,
        bool dropLast = false,
        int? seed = null)
    {
        foreach (var (features, labels) in _inner.GetBatches(batchSize, shuffle, dropLast, seed))
        {
            yield return (Transformed(features), labels);
        }
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<(Tensor<T> Features, Tensor<T> Labels)> GetBatchesAsync(
        int? batchSize = null,
        bool shuffle = true,
        bool dropLast = false,
        int? seed = null,
        int prefetchCount = 2,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var (features, labels) in _inner.GetBatchesAsync(
            batchSize, shuffle, dropLast, seed, prefetchCount, cancellationToken).ConfigureAwait(false))
        {
            yield return (Transformed(features), labels);
        }
    }

    /// <inheritdoc/>
    protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        return _inner.LoadAsync(cancellationToken);
    }

    /// <inheritdoc/>
    protected override void UnloadDataCore()
    {
        _inner.Unload();
        _fitted = null;
        _transformedFeatures = null;
        _transformedRowData = null;
    }

    /// <summary>
    /// Whether a model built from this loader also transforms the inputs it is given later. Default <c>Automatic</c>.
    /// </summary>
    /// <remarks>
    /// <c>Automatic</c> and <c>On</c> both apply the transform; set it to <c>Off</c> when new inputs arrive transformed
    /// already. When the source loader scales pixel values, that scaling follows this setting too, before the transform.
    /// It can be changed on the result, also after loading. It does not affect <c>ConfigurePreprocessing</c>.
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Set to <c>On</c> over a source loader whose scaling cannot be repeated on new inputs.
    /// </exception>
    public NewInputTransformation TransformNewInputs
    {
        get => _transformNewInputs;
        set
        {
            _inner.InputScaling?.Require(value);
            _transformNewInputs = value;
        }
    }

    private NewInputTransformation _transformNewInputs;

    /// <summary>
    /// Whether a build has to learn the statistics on its training rows. Reading this loader's features, which learns
    /// from all of them, does not change that.
    /// </summary>
    internal bool NeedsFit => LoaderTransform<T>.NeedsFit(_transform);

    NewInputTransformation IPreparedInputs<T>.NewInputs => TransformNewInputs;

    InputScaling? IPreparedInputs<T>.Scaling => _inner.InputScaling?.With(_inner.PixelValueLimits);

    LoaderTransform<T>? IPreparedInputs<T>.EarlierTransform => _inner.AppliedTransform;

    ITransform<T[], T[]>? IPreparedInputs<T>.UnfittedTransform => NeedsFit ? _transform : null;

    Tensor<T>? IPreparedInputs<T>.SourceFeatures => _inner.Features;

    TrainingRowData<T, Tensor<T>, Tensor<T>>? IPreparedInputs<T>.SourceRowData => _inner.RowData;

    LoaderTransform<T>? IPreparedInputs<T>.AppliedTransform => Fitted;

    /// <summary>The transform with its statistics, learned from all rows of this loader when nothing gave them.</summary>
    internal LoaderTransform<T> Fitted => _fitted ??= LoaderTransform<T>.Fit(_transform, _inner.Features);

    private Tensor<T> Transformed(Tensor<T> samples) => LoaderTransform<T>.ApplyToRows(Fitted.Transform, samples);
}
