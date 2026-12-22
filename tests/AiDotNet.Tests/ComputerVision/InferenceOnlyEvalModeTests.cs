using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// A model that cannot be trained (SupportsTraining false) still runs inference in eval mode, as
/// PyTorch's <c>model.eval()</c> walks every module: no layer is left in training mode, so a prediction
/// does not depend on the rest of the batch (issue #3029). DiffCut's network (the SDXL VAE and the
/// SSD-1B U-Net encoder) normalizes with GroupNorm, which has no running statistics.
/// </summary>
public class InferenceOnlyEvalModeTests
{
    private static DiffCutSegmentation<double> Model()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageSegmentation,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 3);
        return new DiffCutSegmentation<double>(arch, options: new DiffCutSegmentationOptions
        {
            NumClasses = 3,
            ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 },
            AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16,
        });
    }

    private static Tensor<double> Image(int batch, int seed)
    {
        var x = new Tensor<double>(new[] { batch, 3, 32, 32 });
        var rng = new Random(seed);
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2.0 - 1.0;
        return x;
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task DiffCut_Predict_RunsEveryLayerInEvalMode_AndIsBatchIndependent()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Model();
        var pair = Image(2, 11);
        var both = model.Predict(pair);

        // Eval mode: no layer is left in training mode.
        Assert.NotEmpty(model.Layers);
        Assert.All(model.Layers.OfType<LayerBase<double>>(), layer => Assert.False(layer.InTrainingMode));

        // Eval mode: the first image's prediction does not depend on the second image.
        var first = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < first.Length; i++) first[i] = pair[i];
        var alone = model.Predict(first);
        int per = alone.Length;
        for (int i = 0; i < per; i++)
            Assert.True(Math.Abs(alone[i] - both[i]) < 1e-10, $"logit {i}: {alone[i]} alone vs {both[i]} in batch");
    }
}
