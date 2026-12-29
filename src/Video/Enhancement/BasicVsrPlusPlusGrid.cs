using AiDotNet.ActivationFunctions;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// Low-resolution BasicVSR++ feature grid from Chan et al., CVPR 2022. The indices
/// point into the model's canonical layer list, including after cloning or loading.
/// </summary>
internal sealed class BasicVsrPlusPlusGrid<T>
{
    private readonly SpyNetFlowBlock<T> _flow;
    private readonly ResidualTrunkBlock<T> _spatial;
    private readonly Alignment[] _align;
    private readonly ResidualTrunkBlock<T>[] _trunks;
    private readonly ResidualTrunkBlock<T> _reconstruction;
    private readonly X4ReconstructionBlock<T> _head;
    internal int LayerCount { get; }

    internal BasicVsrPlusPlusGrid(List<ILayer<T>> layers, int channels, int blocks, int pairs)
    {
        _flow = new SpyNetFlowBlock<T>(layers);
        _spatial = new ResidualTrunkBlock<T>(layers, channels, 5);
        _align = new Alignment[checked(2 * pairs)];
        _trunks = new ResidualTrunkBlock<T>[_align.Length];
        for (int i = 0; i < _trunks.Length; i++)
        {
            _align[i] = new Alignment(layers, channels);
            _trunks[i] = new ResidualTrunkBlock<T>(layers, channels, blocks);
        }
        _reconstruction = new ResidualTrunkBlock<T>(layers, channels, 5);
        _head = new X4ReconstructionBlock<T>(layers, channels);
        LayerCount = layers.Count;
    }

    internal Tensor<T> Forward(IEngine engine, IReadOnlyList<ILayer<T>> layers, Tensor<T> frames,
        bool suppressFirstOrder,
        Action<int, Tensor<T>>? observeBackward, Dictionary<string, Tensor<T>>? activations)
    {
        int count = frames.Shape[0];
        if (count == 0) throw new ArgumentException("BasicVSR++ needs at least one frame.", nameof(frames));
        var spatial = new Tensor<T>[count];
        for (int t = 0; t < count; t++)
        {
            spatial[t] = _spatial.Forward(engine, layers, engine.TensorNarrow(frames, 0, t, 1));
            if (activations is not null)
                activations[$"FeatExtract_Frame{t}"] = engine.TensorSqueeze(spatial[t], 0).Clone();
        }

        // SPyNet estimates both directions in one pass over adjacent frame pairs.
        Tensor<T>? flows = null;
        if (count > 1)
        {
            var earlier = engine.TensorNarrow(frames, 0, 0, count - 1);
            var later = engine.TensorNarrow(frames, 0, 1, count - 1);
            flows = _flow.Flow(engine, layers,
                engine.TensorConcatenate(new[] { earlier, later }, 0),
                engine.TensorConcatenate(new[] { later, earlier }, 0));
            if (activations is not null)
                activations["Flow_Forward_0"] = engine.TensorSliceAxis(flows, 0, 0).Clone();
        }

        Tensor<T> Warp(Tensor<T> source, Tensor<T> flow)
            => BasicVsrBlocks.FlowWarp(engine, source, flow, GridSamplePadding.Zeros);
        var completed = new Tensor<T>[_trunks.Length][];
        for (int branch = 0; branch < _trunks.Length; branch++)
        {
            var propagated = new Tensor<T>[count];
            bool backward = branch % 2 == 0;
            int step = backward ? 1 : -1;
            Tensor<T> Flow(int from)
                => engine.TensorNarrow(flows ?? throw new InvalidOperationException("Missing inter-frame flow."),
                    0, backward ? from : count - 1 + from - 1, 1);

            for (int k = 0; k < count; k++)
            {
                int t = backward ? count - 1 - k : k;
                var aligned = engine.TensorZerosLike(spatial[t]);
                if (k > 0)
                {
                    var previous = suppressFirstOrder ? aligned : propagated[t + step];
                    var firstFlow = Flow(t);
                    var first = Warp(previous, firstFlow);
                    var earlier = k > 1 ? propagated[t + 2 * step] : aligned;
                    // Compose displacements on the destination grid before the second warp.
                    var secondFlow = k > 1
                        ? engine.TensorAdd(firstFlow, Warp(Flow(t + step), firstFlow))
                        : engine.TensorZerosLike(firstFlow);
                    var second = k > 1 ? Warp(earlier, secondFlow) : aligned;
                    var condition = engine.TensorConcatenate([first, spatial[t], second], 1);
                    if (backward && observeBackward is not null)
                        observeBackward(t, engine.TensorSqueeze(condition, 0));
                    var sources = engine.TensorConcatenate(new[] { previous, earlier }, 1);
                    aligned = _align[branch].Forward(engine, layers, sources, condition, firstFlow, secondFlow);
                }

                // Each trunk has (2 + branch) * channels inputs and a residual
                // connection from the aligned features of the preceding timestep.
                var inputs = new Tensor<T>[branch + 2];
                inputs[0] = spatial[t];
                for (int j = 0; j < branch; j++) inputs[j + 1] = completed[j][t];
                inputs[branch + 1] = aligned;
                var delta = _trunks[branch].Forward(engine, layers, engine.TensorConcatenate(inputs, 1));
                propagated[t] = engine.TensorAdd(aligned, delta);
            }
            completed[branch] = propagated;
        }

        var result = new Tensor<T>[count];
        for (int t = 0; t < count; t++)
        {
            var inputs = new Tensor<T>[completed.Length + 1];
            inputs[0] = spatial[t];
            for (int j = 0; j < completed.Length; j++) inputs[j + 1] = completed[j][t];
            var feature = _reconstruction.Forward(engine, layers, engine.TensorConcatenate(inputs, 1));
            result[t] = _head.Forward(engine, layers, feature, engine.TensorNarrow(frames, 0, t, 1));
            if (activations is not null)
            {
                activations[$"Propagated_Frame{t}"] = engine.TensorSqueeze(feature, 0).Clone();
                activations[$"Output_Frame{t}"] = engine.TensorSqueeze(result[t], 0).Clone();
            }
        }
        return count == 1 ? result[0] : engine.TensorConcatenate(result, 0);
    }

    /// <summary>
    /// SecondOrderDeformableAlignment from the authors' basicvsr_pp.py.
    /// Warp both sources to guide the offset predictor. The deformable kernel
    /// samples their original features using flow plus a bounded residual.
    /// </summary>
    private sealed class Alignment
    {
        private readonly int _first;
        private readonly int _main;
        private readonly int _groups;
        private readonly Tensor<int> _residualIndex;
        private readonly Tensor<int> _flowIndex;

        internal Alignment(List<ILayer<T>> layers, int channels)
        {
            // The official width uses 16 groups, eight for each source. For a
            // narrower custom width choose the largest divisor up to eight per source.
            int perSource = Math.Min(8, channels);
            while (channels % perSource != 0) perSource--;
            _groups = 2 * perSource;
            _first = layers.Count;
            for (int i = 0; i < 3; i++)
                layers.Add(BasicVsrBlocks.Conv(channels, 3, new LeakyReLUActivation<T>(0.1)));
            layers.Add(BasicVsrBlocks.Conv<T>(27 * _groups, 3, null, new ZeroInitializationStrategy<T>()));

            _main = layers.Count;
            var kernel = new ConvolutionalLayer<T>(channels, 3, 1, 1, null,
                new UniformInitializationStrategy<T>(1.0 / Math.Sqrt(2 * channels * 9.0)), null, 1, Enums.BiasMode.Always);
            // The deformable call reads this layer's trainable weights directly.
            kernel.ResolveFromShape([1, 2 * channels, 4, 4]);
            layers.Add(kernel);

            // mmcv stores adjacent dy, dx per tap. The tensor engine groups the nine
            // dy planes followed by nine dx planes. SPyNet supplies (dx, dy).
            int[] residual = new int[_groups * 18], flow = new int[_groups * 18];
            for (int g = 0; g < _groups; g++)
                for (int axis = 0; axis < 2; axis++)
                    for (int tap = 0; tap < 9; tap++)
                    {
                        int dst = g * 18 + 9 * axis + tap;
                        residual[dst] = g * 18 + 2 * tap + axis;
                        flow[dst] = (g < perSource ? 0 : 2) + 1 - axis;
                    }
            _residualIndex = new Tensor<int>(residual, [residual.Length]);
            _flowIndex = new Tensor<int>(flow, [flow.Length]);
        }

        internal Tensor<T> Forward(IEngine engine, IReadOnlyList<ILayer<T>> layers, Tensor<T> source,
            Tensor<T> condition, Tensor<T> firstFlow, Tensor<T> secondFlow)
        {
            var guide = engine.TensorConcatenate(new[] { condition, firstFlow, secondFlow }, 1);
            for (int i = _first; i < _main; i++)
                guide = BasicVsrBlocks.Run(layers, i, guide);
            int k = 9 * _groups;
            var raw = engine.TensorNarrow(guide, 1, 0, 2 * k);
            var residual = engine.TensorMultiplyScalar(engine.Tanh(raw), MathHelper.GetNumericOperations<T>().FromDouble(10));
            var flow = engine.TensorConcatenate(new[] { firstFlow, secondFlow }, 1);
            var offset = engine.TensorAdd(engine.TensorIndexSelect(residual, _residualIndex, 1),
                engine.TensorIndexSelect(flow, _flowIndex, 1));
            var mask = engine.Sigmoid(engine.TensorNarrow(guide, 1, 2 * k, k));
            var holder = (ConvolutionalLayer<T>)layers[_main];
            var sampled = engine.DeformableConv2DGrouped(source, holder.KernelsForFolding, offset, mask,
                [1, 1], [1, 1], [1, 1], 1, _groups);
            var bias = holder.BiasesForFolding;
            return bias is null ? sampled : engine.TensorAdd(sampled, engine.Reshape(bias, [1, bias.Length, 1, 1]));
        }
    }
}
