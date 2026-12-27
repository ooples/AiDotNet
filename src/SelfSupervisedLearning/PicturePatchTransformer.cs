using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Preprocessing;
using Newtonsoft.Json;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Cuts pictures [batch, channels, height, width], or one picture [channels, height, width], into the patches
/// [batch, patches, values] a masked autoencoder's encoder was trained on, with their positions added. It is saved with the model, so the model
/// takes pictures.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
internal sealed class PicturePatchTransformer<T> : TransformerBase<T, Tensor<T>, Tensor<T>>
{
    [JsonProperty]
    private readonly int _patchSize;

    public PicturePatchTransformer(int patchSize)
    {
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize), "The patch size must be positive.");
        _patchSize = patchSize;
        // Nothing is learned from the data.
        IsFitted = true;
    }

    /// <inheritdoc/>
    public override bool SupportsInverseTransform => false;

    /// <inheritdoc/>
    protected override void FitCore(Tensor<T> data)
    {
    }

    /// <inheritdoc/>
    protected override Tensor<T> TransformCore(Tensor<T> data)
    {
        var pictures = data.Rank == 3 ? data.Contiguous().Reshape(1, data.Shape[0], data.Shape[1], data.Shape[2]) : data;
        if (pictures.Rank != 4)
        {
            throw new ArgumentException(
                $"Expected pictures [batch, channels, height, width]; got a tensor with {data.Rank} dimensions.", nameof(data));
        }

        return MAE<T>.PatchesWithPositions(pictures, _patchSize);
    }
}
