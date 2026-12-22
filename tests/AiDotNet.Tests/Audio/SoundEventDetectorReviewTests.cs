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
        NumMels = mels, CNNChannels = new[] { 4, 8 }, PoolSizes = new[] { 2 }, RNNHiddenSize = 8, NumRNNLayers = 1,
        Bidirectional = true, SampleRate = 16000, FMax = 8000, DetectionWindowSize = 0.5, CustomLabels = Labels, Seed = 5,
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
        // Three default blocks pool 4 bins by 5, 4 and 2: the CRNN graph has no bins left...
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

    [Fact]
    public void WindowScores_TrailingSingletonAxis_KeepsTheRowMajorClassOrder()
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        // An ONNX graph's window-level output [1, classes, 1]: the trailing 1 is not the class axis.
        var windowLevel = new Tensor<double>(new[] { 0.119, 0.881 }, new[] { 1, 2, 1 });
        Assert.Equal(new[] { 0.119, 0.881 }, AudioEventDetectionOps.WindowScores(engine, windowLevel, 2));

        // Class-last frame-level output [frames, classes]: each class's largest frame probability.
        var frameLevel = new Tensor<double>(new[] { 0.1, 0.7, 0.6, 0.2, 0.3, 0.4 }, new[] { 3, 2 });
        Assert.Equal(new[] { 0.6, 0.7 }, AudioEventDetectionOps.WindowScores(engine, frameLevel, 2));
    }

    private static (int Frames, int Mels) WindowGeometry(int sampleRate, int fftSize, int hop, int mels, int fMax, int samples)
    {
        var mel = new AiDotNet.Diffusion.Audio.MelSpectrogram<double>(sampleRate: sampleRate, nMels: mels, nFft: fftSize,
            hopLength: hop, fMin: 0, fMax: fMax, logMel: true);
        var spec = mel.Forward(new Tensor<double>(new[] { samples }));
        return (spec.Length / mels, mels);
    }

    private static NeuralNetworkArchitecture<double> FlatWindowArchitecture(int inputSize) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.MultiLabelClassification, inputSize: inputSize,
            outputSize: Labels.Length);

    [Fact]
    public void AudioSep_DefaultLayersSizedForTheFlatWindow_StillDetect()
    {
        var (frames, mels) = WindowGeometry(16000, 512, 160, 16, 8000, 1600);
        Assert.True(frames > 1);
        var options = new AudioSepOptions
        {
            SampleRate = 16000, FftSize = 512, HopLength = 160, NumMels = 16, FMax = 8000,
            CLAPEmbeddingDim = 8, SeparationDim = 8, NumSeparationLayers = 1, NumHeads = 2, EncoderChannels = new[] { 8 },
            DetectionWindowSize = 0.1, CustomLabels = Labels, DropoutRate = 0.0,
        };
        using var model = new AudioSep<double>(FlatWindowArchitecture(frames * mels), options);

        // A first Predict on a flattened mel window sizes the default stack's input width to frames x bins.
        model.Predict(new Tensor<double>(new[] { frames * mels }));

        var scores = model.GetEventProbabilities(new Tensor<double>(new[] { 1600 }));
        // 1600 samples in 1600-sample windows at half overlap: the full window and the 800-sample tail.
        Assert.Equal(new[] { 2, Labels.Length }, scores.Shape.ToArray());
        Assert.NotNull(model.Detect(new Tensor<double>(new[] { 1600 })));
    }

    [Fact]
    public void Fdysed_DefaultLayersSizedForTheFlatWindow_StillDetect()
    {
        var (frames, mels) = WindowGeometry(16000, 512, 160, 16, 8000, 1600);
        Assert.True(frames > 1);
        var options = new FDYSEDOptions
        {
            SampleRate = 16000, FftSize = 512, HopLength = 160, NumMels = 16, FMax = 8000,
            CNNChannels = new[] { 8 }, NumFrequencyGroups = 2, NumTimePoolings = 1, RNNHiddenSize = 4, NumRNNLayers = 1,
            DetectionWindowSize = 0.1, CustomLabels = Labels, DropoutRate = 0.0,
        };
        using var model = new FDYSED<double>(FlatWindowArchitecture(frames * mels), options);

        model.Predict(new Tensor<double>(new[] { frames * mels }));

        var scores = model.GetEventProbabilities(new Tensor<double>(new[] { 1600 }));
        // 1600 samples in 1600-sample windows at half overlap: the full window and the 800-sample tail.
        Assert.Equal(new[] { 2, Labels.Length }, scores.Shape.ToArray());
        Assert.NotNull(model.Detect(new Tensor<double>(new[] { 1600 })));
    }

    [Fact]
    public void Crnn_StridedConvolution_KeepsTheSequentialRoute()
    {
        // A stride-2 convolution halves the frames, so this stack cannot give one prediction per input frame.
        var layers = new List<ILayer<double>>
        {
            new ConvolutionalLayer<double>(4, kernelSize: 3, stride: 2, padding: 1, activationFunction: new IdentityActivation<double>()),
            new BatchNormalizationLayer<double>(numFeatures: 4),
            new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
            new GRULayer<double>(8, returnSequences: true, new TanhActivation<double>(), new SigmoidActivation<double>()),
            new FullyConnectedLayer<double>(Labels.Length, (IActivationFunction<double>?)null),
        };
        var options = CrnnOptions();
        options.Bidirectional = false;
        using var model = new CRNNEventDetector<double>(Architecture(layers), options);

        var field = typeof(CRNNEventDetector<double>).GetField("_sequentialLayers",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        Assert.True((bool)field.GetValue(model)!);
    }

    [Fact]
    public void Crnn_OptionsMutatedAfterConstruction_KeepTheInstalledGraph()
    {
        var options = CrnnOptions();
        options.Bidirectional = false;
        using var model = new CRNNEventDetector<double>(Architecture(), options);
        var before = model.Predict(Spectrogram(32, 16)).ToArray();

        // The same options object now claims a backward GRU the installed graph never had, and coarser pooling.
        options.Bidirectional = true;
        options.PoolSizes = new[] { 4 };

        var probabilities = model.Predict(Spectrogram(32, 16));
        Assert.Equal(new[] { 32, Labels.Length }, probabilities.Shape.ToArray());
        Assert.Equal(before, probabilities.ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Crnn_RejectsADetectionWindowNoSampleCountCanHold(bool finite)
    {
        var options = CrnnOptions();
        // 2^31 samples is one more than an int holds.
        options.DetectionWindowSize = finite ? 2147483648.0 / options.SampleRate : double.PositiveInfinity;
        Assert.Throws<ArgumentOutOfRangeException>(() => new CRNNEventDetector<double>(Architecture(), options));
    }

    [Fact]
    public void Crnn_FailedShapeWarmUp_RunsAgainOnTheNextCall()
    {
        using var model = new CRNNEventDetector<double>(Architecture(), CrnnOptions());
        var flags = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
        var warmed = typeof(CRNNEventDetector<double>).GetField("_shapesWarmed", flags)!;
        var pool = typeof(CRNNEventDetector<double>).GetField("_graphPoolSizes", flags)!;
        warmed.SetValue(model, false); // a model whose lazy shapes have not been sized yet
        model.SetTrainingMode(true);
        warmed.SetValue(model, false);

        // Pooling the 16 bins by 1000 leaves none, so this warm-up pass throws inside Logits.
        var installedPool = (int[])pool.GetValue(model)!;
        pool.SetValue(model, new[] { 1000 });
        var failure = Record.Exception(() => model.ResolveLazyLayerShapesFromOwnArchitecture());
        Assert.IsType<InvalidOperationException>(failure);
        Assert.False((bool)warmed.GetValue(model)!, "a failed warm-up was recorded as done, so it never runs again");
        Assert.True(model.IsTrainingMode);

        pool.SetValue(model, installedPool);
        model.ResolveLazyLayerShapesFromOwnArchitecture();
        Assert.True((bool)warmed.GetValue(model)!);
        Assert.True(model.IsTrainingMode);
    }

    [Fact]
    public void Crnn_RejectsANonFiniteLearningRate()
    {
        var options = CrnnOptions();
        options.LearningRate = double.PositiveInfinity;
        Assert.Throws<ArgumentOutOfRangeException>(() => new CRNNEventDetector<double>(Architecture(), options));
    }

    [Theory]
    [InlineData(double.PositiveInfinity)]
    [InlineData(2147483648.0 / 16000.0)]
    public void AudioEventDetector_RejectsAWindowNoSampleCountCanHold(double seconds)
    {
        var options = new AudioEventDetectorOptions
        {
            SampleRate = 16000, WindowSize = seconds, NumMels = 16, PatchFrames = 32,
            BaseChannels = 4, StageDepths = new[] { 1, 1, 1, 1 }, CustomLabels = Labels,
        };
        Assert.Throws<ArgumentOutOfRangeException>(() => new AudioEventDetector<double>(Architecture(), options));
    }
}
