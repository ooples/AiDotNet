using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Audio.Codecs;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies cooperative <see cref="BuildCancellation.ThrowIfRequested"/> checks in iterative
/// ComputerVision and Audio training/initialization loops.
/// </summary>
public class CvAudioBuildCancellationTests
{
    [Fact]
    public void Concerto_Pretrain_StopsWhenBuildIsCancelled()
    {
        const int width = 9;
        var arch = new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression,
            NetworkComplexity.Deep,
            0, 0, 0, width, 0);

        var options = new ConcertoOptions
        {
            PretrainingEpochs = 1000,
        };

        var model = new Concerto<double>(arch, options: options);
        var input = new Tensor<double>(new[] { 16, width });
        var sample = new ConcertoPretrainingSample<double>
        {
            Input = input,
            PointCoordinates = new Tensor<double>(new[] { 16, 3 }),
            Views = Array.Empty<ConcertoPairedView<double>>(),
        };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            model.Pretrain(new List<ConcertoPretrainingSample<double>> { sample }));
    }

    [Fact]
    public void ResidualVectorQuantizer_KMeansInit_StopsWhenBuildIsCancelled()
    {
        var layer = new ResidualVectorQuantizerLayer<double>(
            dim: 4,
            quantizers: 2,
            bins: 4,
            kmeansIterations: 1000);
        layer.SetTrainingMode(true);

        var input = new Tensor<double>(new[] { 1, 4, 8 });
        var rng = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = (rng.NextDouble() * 2.0) - 1.0;
        }

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() => layer.Forward(input));
    }

    [Fact]
    public void ResidualVectorQuantizer_KMeansInit_SucceedsWhenNotCancelled()
    {
        var layer = new ResidualVectorQuantizerLayer<double>(
            dim: 4,
            quantizers: 2,
            bins: 4,
            kmeansIterations: 2);
        layer.SetTrainingMode(true);

        var input = new Tensor<double>(new[] { 1, 4, 8 });
        var rng = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = (rng.NextDouble() * 2.0) - 1.0;
        }

        var output = layer.Forward(input);
        Assert.Equal(input.Shape.ToArray(), output.Shape.ToArray());
    }
}
