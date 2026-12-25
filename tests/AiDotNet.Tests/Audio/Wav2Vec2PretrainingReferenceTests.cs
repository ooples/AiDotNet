using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// wav2vec 2.0 pre-training against transformers' Wav2Vec2ForPreTraining
/// (tools/reference-data/wav2vec2_pretraining_reference.py): the contrastive and diversity losses for a fixed mask and
/// fixed distractors, and their sum after one SGD step.
/// </summary>
public class Wav2Vec2PretrainingReferenceTests
{
    private static Wav2Vec2Model<double> Create(Wav2Vec2PretrainingOptions? pretraining) => new(
        new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(inputFeatures: 1, outputSize: 16), new Wav2Vec2ModelOptions
        {
            HiddenDim = 16, NumTransformerLayers = 2, NumHeads = 2, FfDim = 32, PositionalConvGroups = 4, FeatureEncoderDim = 8,
            ActivationDropout = 0, LayerDrop = 0, MaskTimeProbability = 0, MaskFeatureProbability = 0, Pretraining = pretraining,
        });

    private static Wav2Vec2PretrainingOptions Small() => new()
    {
        QuantizationCodebookSize = 8, CodevectorDim = 8, ProjectedCodevectorDim = 8, NumNegatives = 4, Dropout = 0, LayerDrop = 0,
    };

    private static Tensor<double> Waveform(int length)
    {
        var waveform = new Tensor<double>(new[] { length });
        for (int i = 0; i < length; i++) waveform[i] = Math.Sin(i * 0.13) + (0.4 * Math.Sin(i * i * 1e-4));
        return waveform;
    }

    private static TValue Required<TValue>(TValue? value) where TValue : class
        => value ?? throw new System.InvalidOperationException("The value under test is missing.");

    [Fact(Timeout = 120000)]
    public async Task Pretraining_ReadsNoTargetAndMovesEveryPart()
    {
        await Task.Yield();
        using var model = Create(Small());
        using var again = Create(Small());
        var waveform = Waveform(16000);
        var before = model.Layers.Select(layer => layer.GetParameters().ToArray()).ToArray();
        for (int i = 0; i < 2; i++)
        {
            model.Train(waveform, waveform);
            again.Train(waveform, Waveform(3));
        }

        Assert.Equal(model.GetParameters().ToArray(), again.GetParameters().ToArray());
        Assert.True(model.LastPretrainingLosses.Contrastive > 0);
        Assert.True(model.LastPretrainingLosses.Diversity > 0);
        for (int i = 0; i < before.Length; i++)
            if (before[i].Length > 0) Assert.NotEqual(before[i], model.Layers[i].GetParameters().ToArray());
        Assert.Equal(new[] { 49, 16 }, model.Predict(waveform).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => model.Transcribe(waveform));
    }

    [Fact(Timeout = 120000)]
    public async Task Pretraining_SurvivesSaveLoadAndCopy()
    {
        await Task.Yield();
        using var model = Create(Small());
        var waveform = Waveform(3200);
        model.Train(waveform, waveform);
        var expected = model.Predict(waveform).ToArray();

        using var restored = Create(Small());
        restored.Deserialize(model.Serialize());
        using var copy = Assert.IsType<Wav2Vec2Model<double>>(model.DeepCopy());

        Assert.Equal(expected, restored.Predict(waveform).ToArray());
        Assert.Equal(expected, copy.Predict(waveform).ToArray());
        var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model;
        Assert.Equal(objective.EvaluateTrainingObjective(waveform, waveform),
            ((AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)copy).EvaluateTrainingObjective(waveform, waveform));
    }

    [Fact(Timeout = 120000)]
    public async Task Features_AreTheEncodersLayers()
    {
        await Task.Yield();
        using var model = Create(null);
        var waveform = Waveform(3200);
        var first = model.ExtractLayerFeatures(waveform, 0).ToArray();
        var last = model.ExtractLayerFeatures(waveform).ToArray();

        Assert.Equal(16, model.EmbeddingDimension);
        Assert.Equal(2, model.NumLayers);
        Assert.Equal(new[] { 9, 16 }, model.ExtractEmbeddings(waveform).Shape.ToArray());
        Assert.Equal(last, model.ExtractEmbeddings(waveform).ToArray());
        Assert.NotEqual(first, last);
        Assert.Equal(new[] { 9, 32 }, model.Predict(waveform).Shape.ToArray());
        var mean = model.ExtractWeightedFeatures(waveform).ToArray();
        var weighted = model.ExtractWeightedFeatures(waveform, new[] { 0.25, 0.75 }).ToArray();
        for (int i = 0; i < mean.Length; i++)
        {
            Assert.Equal((first[i] + last[i]) / 2, mean[i], 12);
            Assert.Equal((0.25 * first[i]) + (0.75 * last[i]), weighted[i], 12);
        }
        var singleton = new Tensor<double>(waveform.ToArray(), new[] { 1, 3200 });
        var embeddings = model.ExtractEmbeddings(singleton);
        var layer = model.ExtractLayerFeatures(singleton, 0);
        var combined = model.ExtractWeightedFeatures(singleton);
        Assert.Equal(new[] { 1, 9, 16 }, embeddings.Shape.ToArray());
        Assert.Equal(new[] { 1, 9, 16 }, layer.Shape.ToArray());
        Assert.Equal(new[] { 1, 9, 16 }, combined.Shape.ToArray());
        Assert.Equal(last, embeddings.ToArray());
        Assert.Equal(first, layer.ToArray());
        Assert.Equal(mean, combined.ToArray());

        Assert.Throws<ArgumentOutOfRangeException>(() => model.ExtractLayerFeatures(waveform, 2));
        Assert.Throws<ArgumentException>(() => model.ExtractWeightedFeatures(waveform, new[] { 1.0 }));
    }

    /// <summary>Every setting changes what a pre-training step does (or the weights it starts from).</summary>
    [Theory(Timeout = 240000)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.NumQuantizationGroups), 4)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.QuantizationCodebookSize), 12)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.CodevectorDim), 12)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.ProjectedCodevectorDim), 6)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.NumNegatives), 7)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.ContrastiveTemperature), 0.5)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.DiversityWeight), 2.0)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.FeaturePenaltyWeight), 40.0)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.FeatureGradientScale), 0.9)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.MaskProbability), 0.03)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.MaskLength), 4)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.LearningRate), 3e-3)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.Dropout), 0.3)]
    [InlineData(nameof(Wav2Vec2PretrainingOptions.LayerDrop), 0.9)]
    public async Task Pretraining_SettingsChangeTheObjective(string setting, object value)
    {
        await Task.Yield();
        var changed = Small();
        Required(typeof(Wav2Vec2PretrainingOptions).GetProperty(setting)).SetValue(changed, value);
        using var usual = Create(Small());
        using var other = Create(changed);
        var waveform = Waveform(16000);
        for (int i = 0; i < 2; i++)
        {
            usual.Train(waveform, waveform);
            other.Train(waveform, waveform);
        }

        Assert.NotEqual(usual.Predict(waveform).ToArray(), other.Predict(waveform).ToArray());
    }

    [Fact]
    public void Pretraining_RefusesSettingsThatCannotWork()
    {
        Assert.Throws<ArgumentException>(() => Create(new Wav2Vec2PretrainingOptions { CodevectorDim = 7 }));
        Assert.Throws<ArgumentException>(() => Create(new Wav2Vec2PretrainingOptions { MaskLength = 0 }));
        Assert.Throws<ArgumentException>(() => Create(new Wav2Vec2PretrainingOptions { LayerDrop = 1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Wav2Vec2PretrainingOptions { LearningRate = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new Wav2Vec2ModelOptions { LearningRate = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new Wav2Vec2PretrainingOptions { ContrastiveTemperature = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new Wav2Vec2PretrainingOptions { FeatureGradientScale = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new Wav2Vec2PretrainingOptions { DiversityWeight = -1 }.Validate());
        Assert.Throws<ArgumentException>(() => new Wav2Vec2PretrainingOptions { FeaturePenaltyWeight = double.PositiveInfinity }.Validate());
        new Wav2Vec2PretrainingOptions { FeatureGradientScale = 0, DiversityWeight = 0, FeaturePenaltyWeight = 0 }.Validate();
    }

    [Fact]
    public void Pretraining_CopyPreservesSettingsAndSeed()
    {
        var source = Small();
        source.Seed = 77;
        var copy = new Wav2Vec2PretrainingOptions(source);
        foreach (var property in typeof(Wav2Vec2PretrainingOptions).GetProperties())
            Assert.Equal(property.GetValue(source), property.GetValue(copy));
        copy.Seed = 42;
        Assert.Equal(77, source.Seed);
        Assert.Throws<ArgumentNullException>(() => new Wav2Vec2PretrainingOptions(null!));
    }

    [Fact]
    public void ZeroMaskProbability_HasNoMaskedTargetsInTrainingOrEvaluation()
    {
        using var model = Create(new Wav2Vec2PretrainingOptions
        {
            QuantizationCodebookSize = 8, CodevectorDim = 8, ProjectedCodevectorDim = 8, NumNegatives = 2,
            MaskProbability = 0, Dropout = 0, LayerDrop = 0,
        });
        var waveform = new Tensor<double>(new[] { 1600 });
        for (int i = 0; i < waveform.Length; i++) waveform[i] = Math.Sin(i * 0.13);
        var parameters = model.GetParameters().ToArray();
        var objective = (AiDotNet.Interfaces.ITrainingObjectiveProvider<double>)model;
        Assert.Equal(0.0, objective.EvaluateTrainingObjective(waveform, waveform));
        model.Train(waveform, waveform);
        Assert.Equal(0.0, model.LastPretrainingLosses.Contrastive);
        Assert.Equal(0.0, model.LastPretrainingLosses.Diversity);
        Assert.Equal(0.0, objective.EvaluateTrainingObjective(waveform, waveform));
        Assert.Equal(parameters, model.GetParameters().ToArray());
    }

    private static JsonElement Fixture()
    {
        const string name = "wav2vec2_pretraining_reference.json";
        string relative = Path.Combine("Audio", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    [Fact(Timeout = 120000)]
    public async Task ContrastiveAndDiversityLosses_AndOneSgdStep_MatchTheReference()
    {
        await Task.Yield();
        var f = Fixture();
        var layers = new List<LayerBase<double>>();
        var net = new Wav2Vec2Network<double>(AiDotNetEngine.Current, layers, new Wav2Vec2Configuration
        {
            ConvDims = new[] { 8, 8, 8 }, ConvKernels = new[] { 10, 3, 2 }, ConvStrides = new[] { 5, 2, 2 }, HiddenSize = 16, Layers = 2,
            Heads = 2, IntermediateSize = 32, PositionalConvKernel = 8, PositionalConvGroups = 4,
        });
        var pretraining = new Wav2Vec2Pretraining<double>(AiDotNetEngine.Current, layers, new Wav2Vec2PretrainingConfiguration
        {
            Groups = 2, EntriesPerGroup = 8, CodevectorDim = 8, ProjectedDim = 6, Negatives = 4,
        }, featureDim: 8, hiddenSize: 16);
        var state = f.GetProperty("state");
        double[] Read(string name, int[] shape)
        {
            var v = Values(state.GetProperty(name));
            Assert.Equal(shape.Aggregate(1, (a, b) => a * b), v.Length);
            return v;
        }
        net.LoadTorchWeights((name, shape) => Read($"wav2vec2.{name}", shape));
        pretraining.LoadTorchWeights(Read);

        int frames = f.GetProperty("frames").GetInt32();
        var maskRows = f.GetProperty("mask").EnumerateArray().Select(r => r.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray();
        var mask = new bool[2, frames];
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < frames; t++) mask[b, t] = maskRows[b][t] == 1;
        var negativeRows = f.GetProperty("negatives").EnumerateArray()
            .Select(b => b.EnumerateArray().Select(t => t.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray()).ToArray();
        var negatives = new int[2, frames, 4];
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < frames; t++)
                for (int j = 0; j < 4; j++) negatives[b, t, j] = negativeRows[b][t][j];
        var audio = new Tensor<double>(new[] { 2, 400 }, new Vector<double>(Values(f.GetProperty("audio"))));

        var engine = AiDotNetEngine.Current;
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Wav2Vec2Pretraining<double>.Losses losses;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var output = net.Forward(audio, training: false, new Random(0), mask: mask);
            losses = pretraining.Loss(output, negatives, training: false, new Random(0));
            // The reference's loss: contrastive + 0.1 · diversity (fairseq's feature penalty is not part of it).
            var referenceLoss = engine.TensorAdd(losses.Contrastive, engine.TensorMultiplyScalar(losses.Diversity, 0.1));
            grads = tape.ComputeGradients(referenceLoss, sources: parameters);
        }
        Assert.True(Math.Abs(f.GetProperty("contrastive").GetDouble() - losses.Contrastive[0]) < 1e-9,
            $"contrastive {f.GetProperty("contrastive").GetDouble()} vs {losses.Contrastive[0]}");
        Assert.True(Math.Abs(f.GetProperty("diversity").GetDouble() - losses.Diversity[0]) < 1e-9,
            $"diversity {f.GetProperty("diversity").GetDouble()} vs {losses.Diversity[0]}");
        foreach (var p in parameters)
        {
            if (!grads.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.1 * g[i];
            engine.InvalidatePersistentTensor(p);
        }
        var after = pretraining.Loss(net.Forward(audio, training: false, new Random(0), mask: mask), negatives, training: false, new Random(0));
        double afterLoss = after.Contrastive[0] + 0.1 * after.Diversity[0];
        Assert.True(Math.Abs(f.GetProperty("loss_after_sgd").GetDouble() - afterLoss) < 1e-8,
            $"after SGD {f.GetProperty("loss_after_sgd").GetDouble()} vs {afterLoss}");
    }
}
