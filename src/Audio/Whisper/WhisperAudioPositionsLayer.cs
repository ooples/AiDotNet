using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Whisper;

/// <summary>
/// Adds the Whisper encoder's fixed sinusoidal positions to <c>[batch, frames, width]</c>. openai-whisper registers them as
/// a buffer: they are saved with the model, take no gradient and are not updated by training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Other)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = false, HasTrainingMode = false, TestInputShape = "1, 3, 4", TestConstructorArgs = "5, 4")]
[ElementWiseShape(Note = "Adds a position to every frame; the shape is carried through.")]
[AutoParameters]
internal sealed partial class WhisperAudioPositionsLayer<T> : LayerBase<T>
{
    private readonly int _frames;
    private readonly int _width;

    [Buffer]
    private readonly Tensor<T> _positions;

    public WhisperAudioPositionsLayer([LayerState] int frames, [LayerState] int width)
        : base(new[] { frames, width }, new[] { frames, width })
    {
        if (frames <= 0) throw new ArgumentOutOfRangeException(nameof(frames));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        _frames = frames;
        _width = width;
        _positions = new Tensor<T>(new[] { frames, width });
    }

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] > _frames || input.Shape[2] != _width)
            throw new ArgumentException($"Expected [batch, up to {_frames} frames, {_width}], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int frames = input.Shape[1];
        var positions = Engine.Reshape(_positions, new[] { 1, _frames, _width });
        if (frames != _frames) positions = Engine.TensorSlice(positions, new[] { 0, 0, 0 }, new[] { 1, frames, _width });
        return Engine.TensorAdd(input, positions);
    }

    internal void Load(TorchTensorSource source, string name)
    {
        source.CopyTo(name, new[] { _frames, _width }, _positions);
        Engine.InvalidatePersistentTensor(_positions);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Frames"] = _frames.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Width"] = _width.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
