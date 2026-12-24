using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>The multimodal diffusion transformer against diffusers' SD3Transformer2DModel.</summary>
[Collection("FoundationScaleSerial")]
public class MMDiTNoisePredictorPaperTests
{
    internal static MMDiTOptions Small(string name) => new()
    {
        InputChannels = 4,
        OutputChannels = name == "sd35_large" ? 3 : null,
        PatchSize = 2,
        NumLayers = 2,
        NumHeads = 2,
        HeadDimension = 4,
        ContextDimension = 6,
        PooledTextDimension = 5,
        SampleSize = 8,
        PositionTableSize = 7,
        UseQueryKeyNormalization = name != "sd3_medium",
        DualAttentionLayers = name == "sd35_medium" ? new[] { 0 } : Array.Empty<int>(),
    };

    private static MMDiTNoisePredictor<double> Load(string name, PretrainedSource source) =>
        new(new MMDiTOptions(Small(name)) { Pretrained = source });

    private static Tensor<double> Text(DiffusionTransformerReference reference)
    {
        var text = reference.Input("text");
        PooledText<double>.Attach(text, reference.Input("pooled"));
        return text;
    }

    [Theory]
    [InlineData("sd3_medium", false)]
    [InlineData("sd35_medium", false)]
    [InlineData("sd35_large", false)]
    [InlineData("sd35_medium", true)]
    public void MatchesDiffusers_ForwardLossGradientsAndOneStep(string name, bool checkpointing)
    {
        using var reference = new DiffusionTransformerReference(name);
        var text = Text(reference);
        reference.CheckAgainst(
            source =>
            {
                var model = Load(name, source);
                model.ActivationCheckpointingEnabled = checkpointing;
                return model;
            },
            model => model.PredictNoiseWithEmbedding(
                reference.Input("sample"), model.GetTimestepEmbedding(reference.Input("timesteps")), text));
    }

    [Theory]
    [InlineData("sd3_medium")]
    [InlineData("sd35_medium")]
    [InlineData("sd35_large")]
    public void PredictNoise_MatchesDiffusers_WithAttachedAndWithPassedPooledText(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        var sample = reference.Input("sample");
        DiffusionTransformerReference.Same(reference.OutputAt300, model.PredictNoise(sample, 300, Text(reference)), "attached");
        DiffusionTransformerReference.Same(
            reference.OutputAt300, model.PredictNoise(sample, 300, reference.Input("text"), reference.Input("pooled")), "passed");
    }

    /// <summary>The output layer starts at zero; random weights there show what reaches it.</summary>
    private static MMDiTNoisePredictor<double> WithRandomOutputLayer(MMDiTNoisePredictor<double> model)
    {
        var field = typeof(MMDiTNoisePredictor<double>).GetField(
            "_outputProj", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        var layer = Assert.IsType<DenseLayer<double>>(field?.GetValue(model));
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var values = new double[(int)layer.ParameterCount];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextDouble() - 0.5;
        layer.SetParameters(new Vector<double>(values));
        return model;
    }

    [Fact]
    public void AFreshNetwork_PredictsZero_AndItsBlocksAreTheIdentity()
    {
        // With every modulation at zero neither the timestep nor the text can reach the image tokens.
        using var model = new MMDiTNoisePredictor<double>(Small("sd35_medium"), seed: 1);
        using var reference = new DiffusionTransformerReference("sd35_medium");
        var sample = reference.Input("sample");
        Assert.All(model.PredictNoise(sample, 10, reference.Input("text"), reference.Input("pooled")).ToArray(), value => Assert.Equal(0.0, value));
        WithRandomOutputLayer(model);
        var first = model.PredictNoise(sample, 10, reference.Input("text"), reference.Input("pooled")).ToArray();
        Assert.Equal(first, model.PredictNoise(sample, 900).ToArray());
        Assert.Contains(first, value => value != 0);
    }

    [Fact]
    public void PooledText_IsRequiredWithText_AndCheckedForItsWidth()
    {
        using var model = new MMDiTNoisePredictor<double>(Small("sd3_medium"));
        var sample = new Tensor<double>(new[] { 1, 4, 8, 8 });
        var text = new Tensor<double>(new[] { 1, 3, 6 });
        Assert.Contains("pooled text", Assert.Throws<ArgumentException>(() => model.PredictNoise(sample, 1, text)).Message);
        Assert.Throws<ArgumentException>(() => model.PredictNoise(sample, 1, text, new Tensor<double>(new[] { 1, 4 })));
        Assert.Equal(sample.Length, model.PredictNoise(sample, 1).Length);

        using var without = new MMDiTNoisePredictor<double>(new MMDiTOptions(Small("sd3_medium")) { PooledTextDimension = 0 });
        Assert.Equal(sample.Length, without.PredictNoise(sample, 1, text).Length);
        Assert.Throws<ArgumentException>(() => without.PredictNoise(sample, 1, text, new Tensor<double>(new[] { 1, 5 })));
    }

    [Theory]
    [InlineData("sd3_medium")]
    [InlineData("sd35_medium")]
    [InlineData("sd35_large")]
    public void ABatchWithATimestepPerImage_EqualsEachImageAlone(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        reference.CheckEachImageAlone(model);
    }

    [Theory]
    [InlineData("sd3_medium")]
    [InlineData("sd35_medium")]
    public void SaveLoadAndClone_KeepThePrediction(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = Load(name, reference.Checkpoint());
        var sample = reference.Input("sample");
        var text = Text(reference);

        using var restored = new MMDiTNoisePredictor<double>(Small(name));
        restored.Deserialize(model.Serialize());
        DiffusionTransformerReference.Same(reference.OutputAt300, restored.PredictNoise(sample, 300, text), "restored");

        var clone = (MMDiTNoisePredictor<double>)model.Clone();
        DiffusionTransformerReference.Same(reference.OutputAt300, clone.PredictNoise(sample, 300, text), "clone");
        var second = (MMDiTNoisePredictor<double>)clone.Clone();
        DiffusionTransformerReference.Same(reference.OutputAt300, second.PredictNoise(sample, 300, text), "clone of the clone");
    }

    [Fact]
    public void ASaveOfTheOldNetwork_IsRefusedWithTheReason()
    {
        using var model = new MMDiTNoisePredictor<double>(Small("sd3_medium"));
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            // The header older versions wrote: version, channels in and out, width, and four widths of time embedding.
            foreach (int value in new[] { 1, 4, 4, 8, 32 }) writer.Write(value);
        }
        stream.Position = 0;
        var error = Assert.Throws<InvalidOperationException>(() => model.LoadState(stream));
        Assert.Contains("before its network was corrected", error.Message);
        Assert.Contains(nameof(MMDiTOptions.Pretrained), error.Message);
    }

    [Theory]
    [InlineData("transformer_blocks.0.attn.to_q.weight")]
    [InlineData("time_text_embed.text_embedder.linear_1.bias")]
    public void ACheckpointWithoutATensor_IsRefused(string missing)
    {
        using var reference = new DiffusionTransformerReference("sd3_medium");
        var error = Assert.Throws<InvalidDataException>(() =>
            Load("sd3_medium", reference.Checkpoint(rename: name => name == missing ? null : name)));
        Assert.Contains(missing, error.Message);
    }

    [Fact]
    public void ACheckpointOfAnotherNetwork_IsRefused()
    {
        // Query and key norms and a second attention that Stable Diffusion 3 has no place for.
        using var reference = new DiffusionTransformerReference("sd35_medium");
        Assert.Throws<InvalidDataException>(() => Load("sd3_medium", reference.Checkpoint()));
    }

    [Fact]
    public void ACheckpointWithOtherPositions_IsRefused()
    {
        using var reference = new DiffusionTransformerReference("sd3_medium");
        var error = Assert.Throws<InvalidDataException>(() => Load("sd3_medium", reference.Checkpoint(change: (name, values) =>
        {
            if (name == "pos_embed.pos_embed") values[values.Length - 1] += 0.1;
        })));
        Assert.Contains("positions", error.Message);
    }

    [Fact]
    public void AnImageLargerThanThePositionTable_IsRefused()
    {
        using var model = new MMDiTNoisePredictor<double>(Small("sd3_medium"));
        var error = Assert.Throws<ArgumentException>(() => model.PredictNoise(new Tensor<double>(new[] { 1, 4, 16, 8 }), 1));
        Assert.Contains(nameof(MMDiTOptions.PositionTableSize), error.Message);
    }

    [Fact]
    public void Options_RejectNetworksThatCannotExist()
    {
        void Refused(Action<MMDiTOptions> change)
        {
            var options = Small("sd3_medium");
            change(options);
            Assert.ThrowsAny<ArgumentException>(options.Validate);
        }

        Small("sd3_medium").Validate();
        new MMDiTOptions().Validate();
        Refused(o => o.InputChannels = 0);
        Refused(o => o.OutputChannels = -1);
        Refused(o => o.PatchSize = 0);
        Refused(o => o.NumLayers = 0);
        Refused(o => o.NumHeads = 0);
        Refused(o => o.HeadDimension = 3);
        Refused(o => o.ContextDimension = 0);
        Refused(o => o.PooledTextDimension = -1);
        Refused(o => o.SampleSize = 7);
        Refused(o => o.PositionTableSize = 0);
        Refused(o => o.MlpRatio = double.NaN);
        Refused(o => o.DualAttentionLayers = new[] { 2 });
        
    }

    [Fact]
    public void ACallersBlocks_AreCountedAndNotDisposed()
    {
        const int width = 8;
        DenseLayer<double> Dense(int outputs) => new(outputs);
        var block = new MMDiTNoisePredictor<double>.MMDiTBlock
        {
            ImageAdaLN = Dense(6 * width), ImageQProj = Dense(width), ImageKProj = Dense(width), ImageVProj = Dense(width),
            ImageOutProj = Dense(width), ImageMLP1 = Dense(16), ImageMLP2 = Dense(width),
            TextAdaLN = Dense(6 * width), TextQProj = Dense(width), TextKProj = Dense(width), TextVProj = Dense(width),
            TextOutProj = Dense(width), TextMLP1 = Dense(16), TextMLP2 = Dense(width),
        };
        var sample = new Tensor<double>(new[] { 1, 4, 8, 8 });
        MMDiTNoisePredictor<double> Create(List<MMDiTNoisePredictor<double>.MMDiTBlock>? blocks) =>
            new(inputChannels: 4, hiddenSize: width, numHeads: 2, numJointLayers: 1, contextDim: 6, mlpRatio: 2, customJointBlocks: blocks, seed: 1);

        using var usual = Create(null);
        usual.PredictNoise(sample, 1);
        var own = Create(new List<MMDiTNoisePredictor<double>.MMDiTBlock> { block });
        var expected = WithRandomOutputLayer(own).PredictNoise(sample, 1).ToArray();
        Assert.Contains(expected, value => value != 0);
        // This block also updates its text: four more modulation parts, the output projection and the MLP.
        Assert.Equal(usual.ParameterCount + 5 * (width * width + width) + (width * 16 + 16) + (16 * width + width), own.ParameterCount);

        // A copy has blocks of its own, with this structure, and so has a copy of the copy.
        var copy = (MMDiTNoisePredictor<double>)own.Clone();
        var second = (MMDiTNoisePredictor<double>)copy.Clone();
        Assert.Equal(expected, second.PredictNoise(sample, 1).ToArray());
        copy.SetParameters(new Vector<double>(new double[copy.ParameterCount]));
        Assert.Equal(expected, own.PredictNoise(sample, 1).ToArray());
        second.Dispose();
        copy.Dispose();
        own.Dispose();
        using var again = Create(new List<MMDiTNoisePredictor<double>.MMDiTBlock> { block });
        Assert.Equal(expected, WithRandomOutputLayer(again).PredictNoise(sample, 1).ToArray());
    }

    // The total of the published safetensors header of v2ray/stable-diffusion-3-medium-diffusers without the position table,
    // which is computed here.
    [Fact]
    public void Defaults_HaveThePublishedParameterCount()
    {
        Assert.Equal(2_028_328_000L, new MMDiTNoisePredictor<float>(new MMDiTOptions()).ParameterCount);
        Assert.Equal(2_028_328_000L, new MMDiTNoisePredictor<float>().ParameterCount);
    }
}

/// <summary>Stable Diffusion 3.5's published sizes.</summary>
[Collection("FoundationScaleSerial")]
public class MMDiTXNoisePredictorPaperTests
{
    // The totals of the published safetensors headers of adamo1139/stable-diffusion-3.5-medium-ungated and
    // -large-ungated, without the position table. Large Turbo has Large's network.
    [Theory]
    [InlineData(MMDiTXVariant.Medium, 2_243_171_520L)]
    [InlineData(MMDiTXVariant.Large, 8_056_627_520L)]
    [InlineData(MMDiTXVariant.LargeTurbo, 8_056_627_520L)]
    public void Variants_HaveThePublishedParameterCounts(MMDiTXVariant variant, long expected) =>
        Assert.Equal(expected, new MMDiTXNoisePredictor<float>(variant).ParameterCount);

    [Theory]
    [InlineData("sd35_medium")]
    [InlineData("sd35_large")]
    public void OptionsConstructor_BuildsTheNetworkAndItsClone(string name)
    {
        using var reference = new DiffusionTransformerReference(name);
        using var model = new MMDiTXNoisePredictor<double>(
            new MMDiTOptions(MMDiTNoisePredictorPaperTests.Small(name)) { Pretrained = reference.Checkpoint() });
        Tensor<double> Predict(MMDiTNoisePredictor<double> network) =>
            network.PredictNoise(reference.Input("sample"), 300, reference.Input("text"), reference.Input("pooled"));
        DiffusionTransformerReference.Same(reference.OutputAt300, Predict(model), "loaded");
        DiffusionTransformerReference.Same(reference.OutputAt300, Predict(Assert.IsType<MMDiTXNoisePredictor<double>>(model.Clone())), "clone");
    }
}

/// <summary>Stable Diffusion 3's and 3.5's models: which transformer they build, and training one through the builder.</summary>
public abstract class StableDiffusion3FamilyPaperTests
{
    private protected static MMDiTOptions Tiny() => new(MMDiTNoisePredictorPaperTests.Small("sd35_medium"))
    {
        InputChannels = 16,
        ContextDimension = 4096,
        PooledTextDimension = 2048,
    };

    private protected static StandardVAE<float> Vae() => new(
        inputChannels: 3, latentChannels: 16, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 1);

    private protected abstract LatentDiffusionModelBase<float> Create(StableDiffusion3Options<float> options);

    private protected static MMDiTNoisePredictor<float> Transformer(LatentDiffusionModelBase<float> model) =>
        Assert.IsAssignableFrom<MMDiTNoisePredictor<float>>(model.NoisePredictor);

    [Fact]
    public void TheOptionsTransformer_IsBuilt_AndTheSharedSizesApplyOnTop()
    {
        var plain = Transformer(Create(new StableDiffusion3Options<float> { Transformer = Tiny() }));
        Assert.Equal(new MMDiTNoisePredictor<float>(Tiny()).ParameterCount, plain.ParameterCount);

        var options = new StableDiffusion3Options<float> { Transformer = Tiny() };
        options.NoisePredictor.NumLayers = 3;
        var deeper = Transformer(Create(options));
        Assert.Equal((3, plain.HiddenSize), (deeper.NumJointLayers, deeper.HiddenSize));
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_TrainsPredictsSavesAndLoads()
    {
        await Task.Yield();
        LatentDiffusionModelBase<float> New() => Create(new StableDiffusion3Options<float> { Transformer = Tiny(), Seed = 1, TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent });
        var model = New();
        var latents = new Tensor<float>(Enumerable.Range(0, 2 * 16 * 8 * 8).Select(i => (float)Math.Sin(0.37 * i)).ToArray(), new[] { 2, 16, 8, 8 });
        var before = Transformer(model).GetParameters().ToArray();
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 2, BatchSize = 2, UseEarlyStopping = false, InitialLearningRate = 1e-3,
            });
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(latents, latents))
            .BuildAsync();
        Assert.NotEqual(before, Transformer(model).GetParameters().ToArray());

        var expected = result.Predict(latents).ToArray();
        Assert.All(expected, value => Assert.False(float.IsNaN(value) || float.IsInfinity(value)));
        string path = Path.Combine(Path.GetTempPath(), "aidn_sd3_" + Guid.NewGuid().ToString("N") + ".bin");
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<float, Tensor<float>, Tensor<float>>.LoadModel(path, _ => New());
            Assert.Equal(expected, loaded.Predict(latents).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}

[Collection("FoundationScaleSerial")]
public class StableDiffusion3ModelPaperTests : StableDiffusion3FamilyPaperTests
{
    private protected override LatentDiffusionModelBase<float> Create(StableDiffusion3Options<float> options) =>
        new StableDiffusion3Model<float>(options: options, vae: Vae(), seed: 1);

    [Fact]
    public void Default_BuildsThePublishedTransformer() =>
        Assert.Equal(2_028_328_000L, Transformer(new StableDiffusion3Model<float>(vae: Vae())).ParameterCount);
}

[Collection("FoundationScaleSerial")]
public class StableDiffusion35ModelPaperTests : StableDiffusion3FamilyPaperTests
{
    private protected override LatentDiffusionModelBase<float> Create(StableDiffusion3Options<float> options) =>
        new StableDiffusion35Model<float>(options: options, vae: Vae(), seed: 1);

    [Theory]
    [InlineData(MMDiTXVariant.Medium, 2_243_171_520L)]
    [InlineData(MMDiTXVariant.Large, 8_056_627_520L)]
    [InlineData(MMDiTXVariant.LargeTurbo, 8_056_627_520L)]
    public void Variants_BuildThePublishedTransformer(MMDiTXVariant variant, long expected) =>
        Assert.Equal(expected, Transformer(new StableDiffusion35Model<float>(vae: Vae(), variant: variant)).ParameterCount);
}
