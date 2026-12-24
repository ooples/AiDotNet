using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The visual branch of mPLUG-Owl2's modality-adaptive LLaMA. Text uses the ordinary
/// block's weights. Query, output, rotary positions and the MLP stay shared.
/// </summary>
internal sealed record LlamaVisualBranch<T>(BiasFreeLinearLayer<T> InputNorm, BiasFreeLinearLayer<T> Key,
    BiasFreeLinearLayer<T> Value, BiasFreeLinearLayer<T> PostNorm);

/// <summary>
/// A routing plan for the current prompt only. Pack text and image rows separately,
/// then restore their original order before attention. Token metadata is on the host,
/// while gather, learned projections and their gradients stay on the active engine.
/// </summary>
internal sealed class LlamaModality<T>
{
    private readonly IEngine _engine;
    private readonly Tensor<int> _text;
    private readonly Tensor<int> _images;
    private readonly Tensor<int> _order;
    private readonly int _batch;
    private readonly int _length;

    internal IReadOnlyList<LlamaVisualBranch<T>> Visual { get; }

    internal LlamaModality(IEngine engine, IReadOnlyList<LlamaVisualBranch<T>> visual, bool[,] isImage)
    {
        Visual = visual;
        _engine = engine;
        _batch = isImage.GetLength(0);
        _length = isImage.GetLength(1);
        var text = new List<int>();
        var images = new List<int>();
        int index = 0;
        foreach (bool image in isImage) (image ? images : text).Add(index++);
        var order = new int[index];
        for (int i = 0; i < text.Count; i++) order[text[i]] = i;
        for (int i = 0; i < images.Count; i++) order[images[i]] = i + text.Count;
        _text = new Tensor<int>(text.ToArray(), new[] { text.Count });
        _images = new Tensor<int>(images.ToArray(), new[] { images.Count });
        _order = new Tensor<int>(order, new[] { order.Length });
    }

    internal Tensor<T> Apply(Tensor<T> states, BiasFreeLinearLayer<T> textLayer,
        BiasFreeLinearLayer<T> imageLayer, Func<BiasFreeLinearLayer<T>, Tensor<T>, Tensor<T>>? normalize = null)
    {
        if (states.Rank != 3 || states.Shape[0] != _batch || states.Shape[1] != _length)
            throw new ArgumentException("The modality flags must match the current batch and sequence.", nameof(states));
        var rows = _engine.Reshape(states, new[] { _order.Length, states.Shape[2] });
        Tensor<T> Transform(BiasFreeLinearLayer<T> layer, Tensor<T> input) =>
            normalize is null ? layer.Forward(input) : normalize(layer, input);

        Tensor<T> result;
        if (_text.Length == 0) result = Transform(imageLayer, rows);
        else if (_images.Length == 0) result = Transform(textLayer, rows);
        else
        {
            var text = Transform(textLayer, _engine.TensorIndexSelect(rows, _text, 0));
            var images = Transform(imageLayer, _engine.TensorIndexSelect(rows, _images, 0));
            result = _engine.TensorIndexSelect(_engine.TensorConcatenate(new[] { text, images }, 0), _order, 0);
        }
        return _engine.Reshape(result, new[] { _batch, _length, result.Shape[1] });
    }
}
