using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Audio.Classification;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Review findings on the frame-level sound event detectors (#2846): a window that never advances, the CRNN factory's
/// layers supplied as the architecture's own, and custom layers that are not the CRNN graph.
/// </summary>
public class SoundEventDetectorReviewTests
{
    private static readonly string[] Labels = { "Speech", "Music", "Dog", "Siren" };

    private static NeuralNetworkArchitecture<double> Architecture(List<ILayer<double>>? layers = null) =>
        new(InputType.TwoDimensional, NeuralNetworkTaskType.MultiLabelClassification,
            inputHeight: 32, inputWidth: 16, outputSize: Labels.Length, layers: layers);

    private static CRNNEventDetectorOptions CrnnOptions(int mels = 16) => new()
    {
        NumMels = mels, CNNChannels = new[] { 4, 8 }, RNNHiddenSize = 8, NumRNNLayers = 1,
        DetectionWindowSize = 0.5, CustomLabels = Labels, Seed = 5,
    };

    private static Tensor<double> Spectrogram(int frames, int mels)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3);
        var x = new Tensor<double>(new[] { frames, mels });
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() - 0.5;
        return x;
    }

    [Fact]
    public void AudioEventDetector_RejectsAnOverlapThatLeavesAZeroSampleHop()
    {
        AudioEventDetectorOptions Options(double overlap) => new()
        {
            SampleRate = 16000, WindowSize = 0.96, WindowOverlap = overlap, NumMels = 16, PatchFrames = 32,
            BaseChannels = 4, StageDepths = new[] { 1, 1, 1, 1 }, CustomLabels = Labels,
        };

        // 15360 samples x (1 - 0.99999) rounds down to a zero hop, so the stream would repeat one window forever.
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new AudioEventDetector<double>(Architecture(), Options(0.99999)));
        using var oneSampleHop = new AudioEventDetector<double>(Architecture(), Options(0.9999));
    }

    [Fact]
    public void CrnnFactoryLayers_SuppliedAsTheArchitecturesLayers_RunTheCrnnGraph()
    {
        var layers = LayerHelper<double>.CreateDefaultCRNNEventDetectorLayers(
            cnnChannels: new[] { 4, 8 }, rnnHiddenSize: 8, numRNNLayers: 1, numClasses: Labels.Length,
            numMels: 16, dropoutRate: 0.2).ToList();
        using var model = new CRNNEventDetector<double>(Architecture(layers), CrnnOptions());

        var probabilities = model.Predict(Spectrogram(32, 16));

        // Frame-level output: the frequency pooling, the frame stacking and the paired reverse GRU all ran.
        Assert.Equal(new[] { 32, Labels.Length }, probabilities.Shape.ToArray());
        Assert.All(probabilities.ToArray(), p => Assert.InRange(p, 0.0, 1.0));
        var clip = model.GetEventProbabilities(new Tensor<double>(new[] { 16000 }));
        Assert.Equal(Labels.Length, clip.Shape[clip.Shape.Length - 1]);
    }

    [Fact]
    public void Crnn_PoolingGeometry_BindsOnlyTheCrnnGraph()
    {
        // Three default blocks pool 4 bins by 2 three times: the CRNN graph has no bins left...
        var defaults = new CRNNEventDetectorOptions { NumMels = 4, CustomLabels = Labels };
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CRNNEventDetector<double>(Architecture(), defaults));

        // ...but a custom stack that is not the CRNN graph never pools, so the same options are valid for it.
        var custom = new List<ILayer<double>> { new FullyConnectedLayer<double>(Labels.Length, (IActivationFunction<double>?)null) };
        using var model = new CRNNEventDetector<double>(Architecture(custom),
            new CRNNEventDetectorOptions { NumMels = 4, CustomLabels = Labels });
    }

    [Fact]
    public void Crnn_FinalStateGru_KeepsTheSequentialRoute()
    {
        // Conv/BN/activation, a GRU that returns only its last state, and a head: not the frame-level CRNN graph.
        var layers = new List<ILayer<double>>
        {
            new ConvolutionalLayer<double>(4, kernelSize: 3, stride: 1, padding: 1, activationFunction: new IdentityActivation<double>()),
            new BatchNormalizationLayer<double>(numFeatures: 4),
            new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
            new GRULayer<double>(8, returnSequences: false, new TanhActivation<double>(), new SigmoidActivation<double>()),
            new FullyConnectedLayer<double>(Labels.Length, (IActivationFunction<double>?)null),
        };
        var options = CrnnOptions();
        options.Bidirectional = false;
        using var model = new CRNNEventDetector<double>(Architecture(layers), options);

        var field = typeof(CRNNEventDetector<double>).GetField("_sequentialLayers",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        Assert.True((bool)field.GetValue(model)!);
    }
}
