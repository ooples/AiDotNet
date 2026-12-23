using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// The objective of audio super-resolution (Kuleshov et al. 2017): the root of the mean squared error of each clip, averaged over the clips.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Every clip counts by how far off it is, so one bad clip does not drown out the others.</para>
/// </remarks>
internal sealed class ClipDistanceLoss<T> : LossFunctionBase<T>
{
    // Of the authors' code; keeps the root's slope finite at a perfect match.
    private const double Epsilon = 1e-6;

    /// <inheritdoc />
    /// <remarks>The vectors are one clip.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        return ComputeTapeLoss(new Tensor<T>(new[] { 1, predicted.Length }, predicted), new Tensor<T>(new[] { 1, actual.Length }, actual))[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        int clips = predicted.Rank > 1 ? predicted.Shape[0] : 1;
        var difference = Engine.Reshape(Engine.TensorSubtract(predicted, target), new[] { clips, predicted.Length / clips });
        var errors = Engine.ReduceMean(Engine.TensorMultiply(difference, difference), new[] { 1 }, keepDims: false);
        return Engine.ReduceMean(Engine.TensorSqrt(Engine.TensorAddScalar(errors, NumOps.FromDouble(Epsilon))), new[] { 0 }, keepDims: false);
    }
}
