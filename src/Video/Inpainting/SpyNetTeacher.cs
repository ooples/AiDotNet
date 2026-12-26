using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Enhancement;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// A pretrained SPyNet that a flow loss compares with. It never trains and never predicts, so it is held apart from the
/// model's parameters.
/// </summary>
internal sealed class SpyNetTeacher<T>
{
    private readonly List<ILayer<T>> _layers = new();
    private readonly SpyNetFlowBlock<T> _network;

    internal SpyNetTeacher()
    {
        _network = new SpyNetFlowBlock<T>(_layers);
        // The convolutions size themselves on their first input.
        var probe = new Tensor<T>(new[] { 1, 3, 32, 32 });
        Flow(probe, probe);
    }

    // Weight and bias of level 0's five convolutions, then level 1's, and so on.
    private IReadOnlyList<Tensor<T>> Tensors => TapeTrainingStep<T>.CollectParameters(_layers);

    /// <summary>All weights in order, for saving.</summary>
    internal Vector<T> State
    {
        get => new(Tensors.SelectMany(tensor => tensor.ToArray()).ToArray());
        set
        {
            if (value.Length != Tensors.Sum(tensor => tensor.Length))
                throw new ArgumentException($"SPyNet has {Tensors.Sum(tensor => tensor.Length)} weights, not {value.Length}.", nameof(value));
            int offset = 0;
            foreach (var tensor in Tensors)
            {
                value.AsSpan().Slice(offset, tensor.Length).CopyTo(tensor.AsWritableSpan());
                offset += tensor.Length;
            }
        }
    }

    /// <summary>Copies mmediting's SPyNet checkpoint in ("basic_module.L.basic_module.K.conv.weight" and ".bias").</summary>
    internal void Load(TorchTensorSource source)
    {
        var tensors = Tensors;
        for (int i = 0; i < tensors.Count / 2; i++)
        {
            string name = $"basic_module.{i / 5}.basic_module.{i % 5}.conv.";
            source.CopyTo(name + "weight", tensors[2 * i].Shape.ToArray(), tensors[2 * i]);
            source.CopyTo(name + "bias", tensors[2 * i + 1].Shape.ToArray(), tensors[2 * i + 1]);
        }
    }

    /// <summary>Flow from the first to the second frames, both [N, 3, H, W] in [0, 1].</summary>
    internal Tensor<T> Flow(Tensor<T> first, Tensor<T> second)
    {
        using var noGrad = new NoGradScope<T>();
        return _network.Flow(AiDotNetEngine.Current, _layers, first, second);
    }
}
