using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SelfSupervisedLearning;

/// <summary>
/// Compares whole training runs with the values that tools/reference-data/self_supervised_reference.py recorded from the
/// official code and the papers: the loss and learning rate of every step, and the weights of learner and teacher.
/// </summary>
internal static class SelfSupervisedReference
{
    private const double Tolerance = 1e-8;
    private static readonly Lazy<JsonElement> Cases = new(Load);

    private static JsonElement Load()
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", "self_supervised_reference.json");
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
            foreach (string path in new[] { Path.Combine(folder.FullName, relative), Path.Combine(folder.FullName, "tests", "AiDotNet.Tests", relative) })
                if (File.Exists(path)) return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty("cases");
        throw new FileNotFoundException(relative);
    }

    internal static void TrainOnFeatureVectors(string name)
    {
        var reference = Cases.Value.GetProperty(name);
        var encoder = Encoder();
        var config = new SelfSupervisedLearningConfig<double>
        {
            Seed = 3,
            // One epoch wherever the published recipe warms up at all.
            WarmupEpochs = name is "SimSiam" or "MoCo" or "MoCoV2" ? 0 : 1,
            LearningRate = reference.GetProperty("learningRate").GetDouble(),
            ProjectorHiddenDimension = name is "BarlowTwins" or "BYOL" or "MoCoV3" ? 12 : null,
            ProjectorOutputDimension = 8,
            MoCo = new MoCoConfig { QueueSize = 12, Momentum = 0.9 },
            BYOL = new BYOLConfig { BaseMomentum = 0.9, PredictorHiddenDimension = 12 },
            SimSiam = new SimSiamConfig { PredictorHiddenDimension = 4 },
        };
        SelfSupervisedLearningMethodBase<double> method = name switch
        {
            "SimCLR" => new SimCLR<double>(encoder, 8, config),
            "BarlowTwins" => new BarlowTwins<double>(encoder, 8, config),
            "SimSiam" => new SimSiam<double>(encoder, 8, config),
            "BYOL" => new BYOL<double>(encoder, 8, config),
            "MoCo" => new MoCo<double>(encoder, 8, config),
            "MoCoV2" => new MoCoV2<double>(encoder, 8, config),
            _ => new MoCoV3<double>(encoder, 8, config),
        };
        Write(method.TrainedTensors, reference.GetProperty("start"));
        if (method is TeacherStudentSSL<double> pair)
            Write(TeacherTensors(pair), reference.GetProperty("start"));
        if (method is MoCo<double> contrast) contrast.MemoryBank.Enqueue(Read(reference.GetProperty("queue")));

        Run(method, reference, (step, end) =>
        {
            if (!end) return;
            Compare(method.TrainedTensors, step.GetProperty("parameters"), $"{name} weights");
            if (method is TeacherStudentSSL<double> trained)
                Compare(TeacherTensors(trained), step.GetProperty("teacher"), $"{name} teacher");
        });
        Compare(method.Encode(Read(reference.GetProperty("probe"))), reference.GetProperty("encoded"), $"{name} encoding");
    }

    internal static void TrainDistillation(string name)
    {
        var reference = Cases.Value.GetProperty(name);
        var encoder = Transformer(PatchPositionEncoding.Learned);
        var config = new SelfSupervisedLearningConfig<double>
        {
            Seed = 3,
            LearningRate = 1,
            WarmupEpochs = 1,
            GradientClipNorm = 0.5,
            ProjectorHiddenDimension = 12,
            ProjectorOutputDimension = 10,
            DINO = new DINOConfig
            {
                BaseMomentum = 0.9, BottleneckDimension = 6, TeacherTemperatureStart = 0.04, TeacherTemperatureEnd = 0.07,
                TeacherTemperatureWarmupEpochs = 3,
            },
        };
        DINO<double> method = name == "DINO" ? new DINO<double>(encoder, 8, config) : new iBOT<double>(encoder, config);
        var teacher = (SelfSupervisedVisionTransformer<double>)method.TeacherNetwork;
        int headTensors = reference.GetProperty("head").GetArrayLength();
        var studentHead = method.TrainedTensors.Skip(method.TrainedTensors.Count - (name == "iBOT" ? 1 : 0) - headTensors).Take(headTensors).ToList();
        Write(Named(encoder), reference.GetProperty("start"));
        Write(Named(teacher), reference.GetProperty("start"));
        Write(studentHead, reference.GetProperty("head"));
        Write(method.TeacherHead.GetTrainableTensors(), reference.GetProperty("head"), prefixOnly: true);

        Run(method, reference, (step, end) =>
        {
            if (!end) return;
            Compare(Named(encoder), step.GetProperty("parameters"), $"{name} student");
            Compare(Named(teacher), step.GetProperty("teacher"), $"{name} teacher");
            Compare(studentHead, step.GetProperty("head"), $"{name} head");
            Compare(method.TeacherHead.GetTrainableTensors(), step.GetProperty("teacherHead"), $"{name} teacher's head");
            if (step.TryGetProperty("maskToken", out var token)) Compare(method.TrainedTensors[^1], token, "mask token");
        });
    }

    internal static void TrainMaskedAutoencoder(string name, bool normalize)
    {
        var reference = Cases.Value.GetProperty(name);
        var encoder = Transformer(PatchPositionEncoding.SineCosine);
        var method = new MAE<double>(encoder, new SelfSupervisedLearningConfig<double>
        {
            Seed = 3,
            LearningRate = 1,
            WarmupEpochs = 1,
            MAE = new MAEConfig { DecoderEmbedDimension = 8, DecoderDepth = 1, DecoderNumHeads = 2, NormalizeTarget = normalize },
        });
        Write(Named(encoder), reference.GetProperty("start"));
        Write(Named(method.Decoder), reference.GetProperty("decoder"));

        Run(method, reference, (step, end) =>
        {
            if (!end) return;
            Compare(Named(encoder), step.GetProperty("parameters"), $"{name} encoder");
            Compare(Named(method.Decoder), step.GetProperty("decoder"), $"{name} decoder");
        });
    }

    internal static void EncodeImages()
    {
        var reference = Cases.Value.GetProperty("VisionTransformer");
        foreach (var features in new[] { VisionTransformerFeatures.ClassToken, VisionTransformerFeatures.AllTokens, VisionTransformerFeatures.MeanOfPatches })
        {
            var encoder = Transformer(PatchPositionEncoding.Learned, features);
            Write(Named(encoder), reference.GetProperty("start"));
            foreach (var entry in reference.GetProperty("images").EnumerateArray())
                Compare(encoder.Predict(Read(entry.GetProperty("images"))), entry.GetProperty(features switch
                {
                    VisionTransformerFeatures.AllTokens => "tokens",
                    VisionTransformerFeatures.MeanOfPatches => "mean",
                    _ => "classes",
                }), features.ToString());
        }
    }

    internal static void ProjectOnPrototypes()
    {
        foreach (var reference in Cases.Value.GetProperty("PrototypeHead").EnumerateArray())
        {
            var head = new PrototypeHead<double>(8, 10, hiddenDimension: 12, bottleneckDimension: 6, useBatchNorm: reference.GetProperty("normalized").GetBoolean());
            Write(head.GetTrainableTensors(), reference.GetProperty("start"));
            var rows = Read(reference.GetProperty("rows"));
            using var tape = new GradientTape<double>();
            var output = head.Project(rows);
            Compare(output, reference.GetProperty("output"), "Output");
            var engine = AiDotNetEngine.Current;
            var weighted = engine.TensorMultiply(output, Read(reference.GetProperty("slope")));
            var loss = engine.ReduceSum(weighted, new[] { 0, 1 }, keepDims: false);
            Compare(tape.ComputeGradients(loss, new[] { rows })[rows], reference.GetProperty("gradient"), "Gradient");
        }
    }

    internal static void CompareAugmentations()
    {
        var reference = Cases.Value.GetProperty("Augmentation");
        var image = Read(reference.GetProperty("image"));
        int[] crop = reference.GetProperty("crop").EnumerateArray().Select(value => value.GetInt32()).ToArray();
        foreach (var resized in reference.GetProperty("resized").EnumerateObject())
        {
            var interpolation = resized.Name.StartsWith("bicubic", StringComparison.Ordinal) ? CropInterpolation.Bicubic : CropInterpolation.Bilinear;
            int size = Shape(resized.Value)[2];
            Compare(SelfSupervisedLearningAugmentationPolicies<double>.Separable(image,
                SelfSupervisedLearningAugmentationPolicies<double>.ResizeWeights(24, crop[0], crop[2], size, interpolation),
                SelfSupervisedLearningAugmentationPolicies<double>.ResizeWeights(30, crop[1], crop[3], size, interpolation)), resized.Value, resized.Name);
        }

        Compare(SelfSupervisedLearningAugmentationPolicies<double>.Blur(image, 1.3), reference.GetProperty("blur"), "blur");
        Compare(SelfSupervisedLearningAugmentationPolicies<double>.AdjustBrightness(image, 1.6), reference.GetProperty("brightness"), "brightness");
        Compare(SelfSupervisedLearningAugmentationPolicies<double>.AdjustContrast(image, 1.7), reference.GetProperty("contrast"), "contrast");
        Compare(SelfSupervisedLearningAugmentationPolicies<double>.AdjustSaturation(image, 0.4), reference.GetProperty("saturation"), "saturation");
        Compare(SelfSupervisedLearningAugmentationPolicies<double>.AdjustHue(image, 0.17), reference.GetProperty("hue"), "hue");
        Compare(SelfSupervisedLearningAugmentationPolicies<double>.AdjustHue(image, -0.4), reference.GetProperty("hueBack"), "hue backwards");
        Compare(SelfSupervisedLearningAugmentationPolicies<double>.Solarize(image, 0.5), reference.GetProperty("solarize"), "solarize");
    }

    private static void Run(SelfSupervisedLearningMethodBase<double> method, JsonElement reference, Action<JsonElement, bool> check)
    {
        var steps = reference.GetProperty("steps").EnumerateArray().ToList();
        method.PlanTraining(reference.GetProperty("epochs").GetInt32(), Read(steps[0].GetProperty("view1")).Shape[0], stepsPerEpoch: 2);
        for (int i = 0; i < steps.Count; i++)
        {
            var step = steps[i];
            int epoch = step.GetProperty("epoch").GetInt32();
            if (i == 0 || steps[i - 1].GetProperty("epoch").GetInt32() != epoch) method.OnEpochStart(epoch);
            var view = Read(step.GetProperty("view1"));
            var result = method.TrainStep(view, new SelfSupervisedLearningAugmentationContext<double>
            {
                PrecomputedView = step.TryGetProperty("view2", out var second) ? Read(second) : view,
                LocalViews = step.TryGetProperty("local", out var local) ? local.EnumerateArray().Select(Read).ToList() : null,
                HiddenPatches = step.TryGetProperty("hidden", out var hidden)
                    ? hidden.EnumerateArray().Select(image => image.EnumerateArray().Select(patch => patch.GetInt32()).ToArray()).ToList()
                    : null,
            });
            Close(step.GetProperty("loss").GetDouble(), result.Loss, $"loss of step {i}");
            Close(step.GetProperty("learningRate").GetDouble(), result.CurrentLearningRate ?? double.NaN, $"learning rate of step {i}");
            check(step, step.TryGetProperty("parameters", out _));
        }
    }

    internal static NeuralNetwork<double> Encoder()
    {
        var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 5, outputSize: 8,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(10, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>()),
            }));
        network.Predict(new Tensor<double>(new[] { 1, 5 }));
        return network;
    }

    internal static SelfSupervisedVisionTransformer<double> Transformer(PatchPositionEncoding positions,
        VisionTransformerFeatures features = VisionTransformerFeatures.ClassToken) => new(new SelfSupervisedVisionTransformerOptions
    {
        ImageHeight = 8, ImageWidth = 8, Channels = 2, PatchSize = 2, EmbeddingDimension = 8, Depth = 2, Heads = 2, PositionEncoding = positions,
        Features = features, Seed = 5,
    });

    private static List<Tensor<double>> TeacherTensors(TeacherStudentSSL<double> method)
        => ((NeuralNetworkBase<double>)method.TeacherNetwork).CollectModelTrainableTensors().Concat(method.TeacherHead.GetTrainableTensors()).ToList();

    private static Dictionary<string, Tensor<double>> Named(SelfSupervisedVisionTransformer<double> encoder)
    {
        var named = new Dictionary<string, Tensor<double>>
        {
            ["class"] = encoder.ClassToken,
            ["patch.weight"] = encoder.PatchProjection.GetWeights(),
            ["patch.bias"] = encoder.PatchProjection.GetBiases(),
            ["norm.weight"] = encoder.FinalNormalization.GetGammaTensor(),
            ["norm.bias"] = encoder.FinalNormalization.GetBetaTensor(),
        };
        if (encoder.LearnedPositions is { } positions) named["positions"] = positions;
        AddBlocks(named, encoder.Blocks);
        return named;
    }

    private static Dictionary<string, Tensor<double>> Named(MAEDecoder<double> decoder)
    {
        var named = new Dictionary<string, Tensor<double>>
        {
            ["mask"] = decoder.MaskToken,
            ["narrow.weight"] = decoder.Narrowing.GetWeights(),
            ["narrow.bias"] = decoder.Narrowing.GetBiases(),
            ["norm.weight"] = decoder.FinalNormalization.GetGammaTensor(),
            ["norm.bias"] = decoder.FinalNormalization.GetBetaTensor(),
            ["predict.weight"] = decoder.Prediction.GetWeights(),
            ["predict.bias"] = decoder.Prediction.GetBiases(),
        };
        AddBlocks(named, decoder.Blocks);
        return named;
    }

    private static void AddBlocks(Dictionary<string, Tensor<double>> named, IEnumerable<PreNormTransformerBlockLayer<double>> blocks)
    {
        string[] linear = { "qkv", "out", "fc1", "fc2" }, norms = { "norm1", "norm2" };
        int index = 0;
        foreach (var block in blocks)
        {
            for (int i = 0; i < linear.Length; i++)
            {
                named[$"{index}.{linear[i]}.weight"] = block.Linear[i].GetWeights();
                named[$"{index}.{linear[i]}.bias"] = block.Linear[i].GetBiases();
            }

            for (int i = 0; i < norms.Length; i++)
            {
                named[$"{index}.{norms[i]}.weight"] = block.Norms[i].GetGammaTensor();
                named[$"{index}.{norms[i]}.bias"] = block.Norms[i].GetBetaTensor();
            }

            index++;
        }
    }

    private static double[] Values(JsonElement stored) => stored.GetProperty("values").EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static int[] Shape(JsonElement stored) => stored.GetProperty("shape").EnumerateArray().Select(size => size.GetInt32()).ToArray();

    private static Tensor<double> Read(JsonElement stored) => new(Values(stored), Shape(stored));

    private static void Write(Tensor<double> tensor, JsonElement stored)
    {
        Assert.Equal(Shape(stored), tensor.Shape.ToArray());
        Values(stored).AsSpan().CopyTo(tensor.AsWritableSpan());
    }

    private static void Write(IReadOnlyList<Tensor<double>> tensors, JsonElement stored, bool prefixOnly = false)
    {
        if (!prefixOnly) Assert.Equal(stored.GetArrayLength(), tensors.Count);
        for (int i = 0; i < tensors.Count && i < stored.GetArrayLength(); i++) Write(tensors[i], stored[i]);
    }

    private static void Write(Dictionary<string, Tensor<double>> tensors, JsonElement stored)
    {
        Assert.Equal(stored.EnumerateObject().Select(entry => entry.Name).OrderBy(name => name), tensors.Keys.OrderBy(name => name));
        foreach (var entry in stored.EnumerateObject()) Write(tensors[entry.Name], entry.Value);
    }

    private static void Compare(IReadOnlyList<Tensor<double>> tensors, JsonElement stored, string what)
    {
        Assert.Equal(stored.GetArrayLength(), tensors.Count);
        for (int i = 0; i < tensors.Count; i++) Compare(tensors[i], stored[i], $"{what}, tensor {i}");
    }

    private static void Compare(Dictionary<string, Tensor<double>> tensors, JsonElement stored, string what)
    {
        foreach (var entry in stored.EnumerateObject()) Compare(tensors[entry.Name], entry.Value, $"{what}, {entry.Name}");
    }

    private static void Compare(Tensor<double> tensor, JsonElement stored, string what)
    {
        Assert.Equal(Shape(stored), tensor.Shape.ToArray());
        double[] expected = Values(stored), actual = tensor.ToArray();
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], $"{what}[{i}]");
    }

    private static void Close(double expected, double actual, string what)
        => Assert.True(Math.Abs(expected - actual) <= Tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {actual:R} instead of {expected:R}");
}
