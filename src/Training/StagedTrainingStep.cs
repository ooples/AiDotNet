namespace AiDotNet.Training;

/// <summary>
/// One training step whose host-side structure (a point cloud's voxels, neighbourhoods and draws) was computed before the
/// step and padded to a bucket's shapes. While it is alive the model's training forward uses that structure.
/// </summary>
internal abstract class StagedTrainingStep<T> : IDisposable
{
    protected StagedTrainingStep(Tensor<T> input, Tensor<T> expected)
    {
        Input = input;
        Expected = expected;
    }

    /// <summary>The step's input at the bucket's shape.</summary>
    internal Tensor<T> Input { get; }

    /// <summary>The step's target at the shape of the padded prediction. The loss ignores its padded rows.</summary>
    internal Tensor<T> Expected { get; }

    /// <summary>
    /// Makes the forward return the real rows only, with the same structure and draws, for the eager step that follows a
    /// declined compiled one and reads the caller's own target.
    /// </summary>
    internal abstract void UseRealShape();

    /// <summary>Puts a disposed step back into use with <see cref="UseRealShape"/>, until it is disposed again.</summary>
    internal abstract StagedTrainingStep<T> ResumeWithRealShape();

    /// <summary>A copy of the model's padded <paramref name="output"/> that holds the real rows only.</summary>
    internal abstract Tensor<T> RemovePadding(Tensor<T> output);

    /// <summary>The gradient of <paramref name="output"/> given that of <see cref="RemovePadding"/>'s copy: zero at every
    /// padded row.</summary>
    internal abstract Tensor<T> PadGradient(Tensor<T> gradient, Tensor<T> output);

    /// <inheritdoc />
    public abstract void Dispose();
}
