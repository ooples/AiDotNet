using AiDotNet.Data.Transforms.Numeric;

namespace AiDotNet.Data.Transforms;

/// <summary>A data loader's transform as a build result keeps it: ready to apply to new inputs.</summary>
internal sealed class LoaderTransform<T>
{
    private readonly int[] _sampleShape;

    public LoaderTransform(ITransform<T[], T[]> transform, int[] sampleShape)
    {
        Transform = transform;
        _sampleShape = sampleShape;
    }

    public ITransform<T[], T[]> Transform { get; }

    public static bool NeedsFit(ITransform<T[], T[]> transform)
        => transform is IFittableTransform<T[], T[]> { IsFitted: false };

    /// <summary>Fits the transform on these rows when it still has to learn something.</summary>
    public static LoaderTransform<T> Fit(ITransform<T[], T[]> transform, Tensor<T> trainingRows)
    {
        if (transform is IFittableTransform<T[], T[]> { IsFitted: false } unfitted)
        {
            var rows = new T[trainingRows.Shape[0]][];
            int width = rows.Length == 0 ? 0 : trainingRows.Length / rows.Length;
            var values = trainingRows.Contiguous().AsSpan();
            for (int i = 0; i < rows.Length; i++) rows[i] = values.Slice(i * width, width).ToArray();
            transform = unfitted.Fit(rows);
        }

        return new LoaderTransform<T>(transform, trainingRows.Shape.ToArray().Skip(1).ToArray());
    }

    /// <summary>Transforms each sample. A tensor with exactly the shape of one sample is taken as that sample.</summary>
    public Tensor<T> Apply(Tensor<T> input)
    {
        var shape = input.Shape.ToArray();
        if (_sampleShape.Length == 0 || !shape.SequenceEqual(_sampleShape)) return ApplyToRows(Transform, input);
        var single = ApplyToRows(Transform, input.Reshape(new[] { 1 }.Concat(shape).ToArray()));
        return single.Reshape(shape);
    }

    /// <summary>
    /// Transforms each sample. The first axis counts samples, also for a rank 1 tensor, whose samples are single numbers.
    /// </summary>
    public static Tensor<T> ApplyToRows(ITransform<T[], T[]> transform, Tensor<T> tensor)
    {
        int rows = tensor.Shape[0];
        int width = rows == 0 ? 0 : tensor.Length / rows;
        var source = tensor.Contiguous().AsSpan();
        var result = new T[source.Length];
        for (int i = 0; i < rows; i++)
        {
            var transformed = transform.Apply(source.Slice(i * width, width).ToArray());
            if (transformed.Length != width)
            {
                throw new InvalidOperationException(
                    $"Transform returned {transformed.Length} elements, expected {width}. " +
                    "Transform must preserve sample element count.");
            }

            transformed.CopyTo(result, i * width);
        }

        return new Tensor<T>(result, tensor.Shape.ToArray());
    }

    /// <summary>The names of the parts that cannot be written to a file.</summary>
    public IReadOnlyList<string> UnsavableParts()
        => Steps(Transform).Where(step => step is not (ISavedByStatistics<T> or IdentityTransform<T[]>))
            .Select(step => step.GetType().Name).Distinct().ToList();

    public SavedLoaderTransform<T> Save() => new()
    {
        SampleShape = _sampleShape,
        Steps = Steps(Transform).OfType<ISavedByStatistics<T>>().Select(step => step.Save()).ToList(),
    };

    /// <summary>
    /// Rebuilds a saved transform. The file only names one of the kinds below; it never names a type to create.
    /// </summary>
    public static LoaderTransform<T> Load(SavedLoaderTransform<T> saved)
    {
        var steps = saved.Steps.Select(step => Load(step)).ToArray();
        return new LoaderTransform<T>(steps.Length == 1 ? steps[0] : new Compose<T[]>(steps), saved.SampleShape);
    }

    private static ITransform<T[], T[]> Load(SavedTransformStep<T> step)
    {
        T[] first = step.First.ToArray();
        T[] second = step.Second.ToArray();
        return step.Kind switch
        {
            TransformStepKind.StandardScale => new StandardScaleTransform<T>(first, second),
            TransformStepKind.Normalize => new NormalizeTransform<T>(first, second),
            TransformStepKind.MinMaxScale => new MinMaxScaleTransform<T>(first, second, step.TargetMin, step.TargetMax),
            _ => throw new InvalidOperationException($"The file holds an unknown kind of transform ({step.Kind})."),
        };
    }

    private static IEnumerable<ITransform<T[], T[]>> Steps(ITransform<T[], T[]> transform)
        => transform is Compose<T[]> compose ? compose.Steps.SelectMany(step => Steps(step)) : new[] { transform };
}

/// <summary>A library transform that two vectors of statistics describe completely.</summary>
internal interface ISavedByStatistics<T>
{
    SavedTransformStep<T> Save();
}

internal enum TransformStepKind
{
    StandardScale = 1,
    MinMaxScale = 2,
    Normalize = 3,
}

/// <summary>A loader transform in a saved result.</summary>
internal sealed class SavedLoaderTransform<T>
{
    public int[] SampleShape { get; set; } = Array.Empty<int>();

    public List<SavedTransformStep<T>> Steps { get; set; } = new();
}

internal sealed class SavedTransformStep<T>
{
    public TransformStepKind Kind { get; set; }

    public Vector<T> First { get; set; } = new(0);

    public Vector<T> Second { get; set; } = new(0);

    public double TargetMin { get; set; }

    public double TargetMax { get; set; }
}
