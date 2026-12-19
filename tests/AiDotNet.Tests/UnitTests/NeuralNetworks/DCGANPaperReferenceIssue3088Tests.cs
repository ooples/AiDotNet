using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3088: DCGAN trains with its documented GAN Adam (lr 2e-4, beta1 0.5; Radford et al. 2016, Sec. 4), and its
/// generator projection is followed by batch norm and ReLU like every other non-output generator layer
/// (pytorch/examples dcgan: ConvTranspose2d(nz, ngf * 8, 4, 1, 0), BatchNorm2d, ReLU).
/// </summary>
public class DCGANPaperReferenceIssue3088Tests
{
    private static DCGAN<double> Create()
        => new(8, 1, 16, 16, new DCGANOptions { LatentSize = 8, GeneratorChannels = 2, DiscriminatorChannels = 2 });

    private static Tensor<double> Wave(int[] shape, double phase, double amplitude)
    {
        int n = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(shape, new Vector<double>(
            Enumerable.Range(0, n).Select(i => amplitude * Math.Sin(phase + (0.7548776662466927 * i))).ToArray()));
    }

    private static double MaxStep(ILayer<double> layer, double[] before)
    {
        var after = layer.GetParameters().ToArray();
        double max = 0;
        for (int i = 0; i < before.Length; i++)
            max = Math.Max(max, Math.Abs(after[i] - before[i]));
        return max;
    }

    [Fact]
    public void TrainStep_StepsWithTheDocumentedGanAdam()
    {
        var gan = Create();
        var real = Wave(new[] { 4, 1, 16, 16 }, 0.3, 0.9);
        var z = Wave(new[] { 4, 8 }, 0.1, 1.0);
        gan.GenerateImages(z);
        gan.DiscriminateImages(real);
        var generatorFirst = gan.Generator.Layers[0];
        var discriminatorFirst = gan.Discriminator.Layers[0];
        var generatorBefore = generatorFirst.GetParameters().ToArray();
        var discriminatorBefore = discriminatorFirst.GetParameters().ToArray();

        gan.TrainStep(real, z);

        // Adam's first step moves each weight by lr * g / (|g| + eps), at most lr: 2e-4, not AMSGrad Adam's 1e-3.
        double generatorStep = MaxStep(generatorFirst, generatorBefore);
        double discriminatorStep = MaxStep(discriminatorFirst, discriminatorBefore);
        Assert.InRange(generatorStep, 1e-4, 2.0000001e-4);
        Assert.InRange(discriminatorStep, 1e-4, 2.0000001e-4);
    }

    [Fact]
    public void Generator_ProjectionIsFollowedByBatchNormAndReLU()
    {
        var gan = Create();
        var layers = gan.Generator.Layers;

        Assert.IsType<DenseLayer<double>>(layers[0]);
        Assert.IsType<ReshapeLayer<double>>(layers[1]);
        Assert.IsType<BatchNormalizationLayer<double>>(layers[2]);
        var relu = Assert.IsType<ActivationLayer<double>>(layers[3]);
        Assert.Equal(new[] { 0.0, 0.0, 1.5 }, relu.Forward(new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { -2.0, 0.0, 1.5 }))).ToArray());
        Assert.IsType<DeconvolutionalLayer<double>>(layers[4]);
    }
}
