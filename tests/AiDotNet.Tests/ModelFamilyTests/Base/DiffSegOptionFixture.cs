using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Gives the option probe's DiffSeg the kind of U-Net the method is defined on. DiffSeg is training-free: it reads the
/// self-attention of Stable Diffusion's PRETRAINED U-Net, and its options (the anchor grid, the KL merge thresholds, the
/// k-means refinement and the timestep) act on that attention. A freshly built U-Net is degenerate input for them in two
/// ways, so every option looked insensitive although the model reads each one:
/// <list type="bullet">
/// <item>Its self-attention is nearly uniform (small random query/key projections), so every pair of tokens lies within
/// every threshold of each other: all anchors merge into one segment, whose weights are the uniform row with or without
/// refinement, for any anchor count or threshold.</item>
/// <item>Each residual block's second convolution starts at zero (LDM's zero_module), so the time embedding never reaches
/// the attention and the timestep cannot act.</item>
/// </list>
/// The fixture replaces those two untrained properties with trained-like ones, identically (seeded) for the control and
/// every perturbed build: the zero-initialized residual-block parameters draw small seeded values, and the
/// self-attention projections are sharpened so the attention maps separate tokens as a trained U-Net's do.
/// </summary>
internal static class DiffSegOptionFixture
{
    // Each self-attention projection is scaled by this factor, so the attention logits scale by its square.
    private const double AttentionSharpening = 2.0;

    // The half-width of the uniform draw for zero-initialized residual-block parameters (PyTorch's default bound for
    // a 3x3 convolution over 32-64 channels is 0.04-0.06).
    private const double ResidualBound = 0.05;

    internal static void Prepare<T>(DiffSeg<T> model)
    {
        if (!model.UseNativeMode) return;
        var network = model.Network;
        var ops = MathHelper.GetNumericOperations<T>();
        // One forward sizes the lazily shaped projections, so their parameters exist before they are rewritten.
        int size = network.Configuration.ImageSize;
        network.AttentionMaps(new Tensor<T>(new[] { 1, 3, size, size }));

        var random = RandomHelper.CreateSeededRandom(OptionSensitivityHarness.FixedSeed);
        var resnets = network.Down.SelectMany(block => block.Resnets)
            .Concat(new[] { network.MidResnet1, network.MidResnet2 })
            .Concat(network.Up.SelectMany(block => block.Resnets));
        foreach (var resnet in resnets)
            Rewrite(resnet, value => ops.ToDouble(value) == 0
                ? ops.FromDouble((2 * random.NextDouble() - 1) * ResidualBound)
                : value);

        var transformers = network.Down.SelectMany(block => block.Attentions)
            .Concat(new[] { network.MidAttention })
            .Concat(network.Up.SelectMany(block => block.Attentions));
        foreach (var transformer in transformers)
        {
            // attn1 of each transformer block (self before cross), the attention DiffSeg reads.
            var attentions = transformer.GetSubLayers().OfType<DiffusionAttentionLayer<T>>().ToList();
            for (int i = 0; i < attentions.Count; i += 2)
                Rewrite(attentions[i], value => ops.Multiply(value, ops.FromDouble(AttentionSharpening)));
        }
    }

    private static void Rewrite<T>(LayerBase<T> layer, System.Func<T, T> map)
    {
        var parameters = layer.GetParameters();
        var values = new List<T>(parameters.Length);
        for (int i = 0; i < parameters.Length; i++) values.Add(map(parameters[i]));
        layer.SetParameters(new Vector<T>(values.ToArray()));
    }
}
