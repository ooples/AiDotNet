using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Conditioning;

/// <summary>Loading, copying, training and the options of the text conditioners that load published weights.</summary>
public class TextConditionerCheckpointTests
{
    private static TextConditioningBase<double> Create(string name, PretrainedSource? source, Action<TextConditionerOptions>? edit = null)
    {
        TextConditionerOptions options = name switch
        {
            "clip_quick" or "clip_gelu" => new CLIPTextConditionerOptions { Pretrained = source },
            "siglip" => new SigLIPTextConditionerOptions { Pretrained = source },
            "siglip2" => new SigLIP2TextConditionerOptions { Pretrained = source },
            "distilled" => new DistilledT5TextConditionerOptions { Pretrained = source, NumLayers = 2 },
            "qwen2_text" => new Qwen2TextConditionerOptions { Pretrained = source },
            "gemma_text" => new GemmaTextConditionerOptions { Pretrained = source },
            "chatglm3_text" => new ChatGLM3TextConditionerOptions { Pretrained = source },
            _ => new T5TextConditionerOptions { Pretrained = source },
        };
        edit?.Invoke(options);
        var tokenizer = TextEncoderReference.Tokenizer();
        return options switch
        {
            CLIPTextConditionerOptions o => new CLIPTextConditioner<double>(tokenizer, options: o),
            SigLIPTextConditionerOptions o => new SigLIPTextConditioner<double>(tokenizer, options: o),
            SigLIP2TextConditionerOptions o => new SigLIP2TextConditioner<double>(tokenizer, options: o),
            DistilledT5TextConditionerOptions o => new DistilledT5TextConditioner<double>(tokenizer, options: o),
            Qwen2TextConditionerOptions o => new Qwen2TextConditioner<double>(tokenizer, options: o),
            GemmaTextConditionerOptions o => new GemmaTextConditioner<double>(tokenizer, options: o),
            ChatGLM3TextConditionerOptions o => new ChatGLM3TextConditioner<double>(tokenizer, options: o),
            T5TextConditionerOptions o => new T5TextConditioner<double>(tokenizer, options: o),
            _ => throw new ArgumentException(name),
        };
    }

    private static string Fixture(string name) => name switch { "siglip2" => "siglip", "distilled" => "t5_v11", _ => name };

    private static string DirectoryOf(PretrainedSource source) => source.Locator;

    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("siglip")]
    [InlineData("siglip2")]
    [InlineData("t5_v11")]
    public async Task EncoderDepthMustConsumeEveryPublishedBlock(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(Fixture(name));
        var checkpoint = reference.Checkpoint();
        using var full = Create(name, checkpoint);
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), full.EncodeText(reference.Ids), "full");
        var error = Assert.Throws<InvalidDataException>(() => Create(name, checkpoint, o => o.NumLayers = 1));
        Assert.Contains(".1.", error.Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("siglip")]
    [InlineData("siglip2")]
    public async Task BareTextWeightsCanBeLoadedThroughAShardIndex(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(Fixture(name));
        string Bare(string key) => key.StartsWith("text_model.", StringComparison.Ordinal)
            ? key.Substring("text_model.".Length) : key;
        var source = reference.Checkpoint(rename: Bare);
        string directory = DirectoryOf(source);
        const string shard = "shard.safetensors";
        File.Move(Path.Combine(directory, "model.safetensors"), Path.Combine(directory, shard));
        var map = new JObject();
        foreach (var key in TextEncoderReference.Required<JObject>(reference.Case, "state").Properties())
            map[Bare(key.Name)] = shard;
        File.WriteAllText(Path.Combine(directory, "model.safetensors.index.json"), new JObject { ["weight_map"] = map }.ToString());
        using var model = Create(name, source);
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), model.EncodeText(reference.Ids), "unprefixed");
    }

    [Theory(Timeout = 120000)]
    [InlineData("CLIPModel")]
    [InlineData("CLIPTextModelWithProjection")]
    public async Task ProjectedClipNeedsItsPublishedProjection(string architecture)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("clip_gelu");
        var source = reference.Checkpoint(rename: name => name == "text_projection.weight" ? null : name,
            config: c => c["architectures"] = new JArray(architecture));
        var error = Assert.Throws<InvalidDataException>(() => Create("clip_gelu", source));
        Assert.Contains("text_projection.weight", error.Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Siglip2AcceptsNaFlexTextConfigurations(bool whole)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("siglip");
        var source = reference.Checkpoint(config: config =>
        {
            config["model_type"] = "siglip2_text_model";
            if (!whole) return;
            var text = config.DeepClone();
            config.RemoveAll();
            config["model_type"] = "siglip2";
            config["text_config"] = text;
        });
        using var model = Create("siglip2", source);
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), model.EncodeText(reference.Ids), "NaFlex");
    }

    [Fact(Timeout = 120000)]
    public async Task DistilledT5OnlySkipsUnselectedTeacherBlocksAndTiedAliases()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("t5_v11");
        var options = new DistilledT5TextConditionerOptions
        {
            Pretrained = reference.Checkpoint(), TeacherLayers = new[] { 0, 1 }, NumLayers = 2,
        };
        var copy = TextEncoderCheckpoint.Prepare(options);
        options.TeacherLayers[1] = 0;
        copy.Validate();
        Assert.Equal(new[] { 0, 1 }, copy.TeacherLayers);
        foreach (string unexpected in new[] { "encoder.block.0.extra", "encoder.block.9.extra", "encoder.extra" })
        {
            var source = reference.Checkpoint(rename: name => name == "encoder.embed_tokens.weight" ? unexpected : name);
            var error = Assert.Throws<InvalidDataException>(() => Create("distilled", source, o => o.NumLayers = 1));
            Assert.Contains(unexpected, error.Message);
        }
    }

    [Fact]
    public void HalfAttentionKeepsFullyMaskedQueriesFiniteEvenWithLargeNegativeScores()
    {
        var engine = new CpuEngine();
        var padding = TextEncoderMath<Half>.PaddingBias(new Tensor<Half>(new[] { 1, 2 }), 1, 2);
        Assert.NotNull(padding);
        var bias = engine.TensorAdd(padding, TextEncoderMath<Half>.CausalBias(2));
        Assert.All(bias.Cast<double>().ToArray(), x => Assert.InRange(x, -65504.0, 0.0));
        Tensor<Half> Pair(double a, double b) => new Tensor<double>(new[] { a, b }, new[] { 2, 1 }).Cast<Half>();
        var output = TextEncoderMath<Half>.Attend(engine, Pair(-60000, -60000), Pair(1, 1), Pair(1, 3),
            1, 2, 1, 1, 1.0, bias, 0.0, new Random(7));
        Assert.Equal(new[] { 1.0, 2.0 }, output.Cast<double>().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task LeftPaddingInHalfStaysFiniteThroughTwoClipBlocks()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("clip_quick");
        using var model = new CLIPTextConditioner<Half>(TextEncoderReference.Tokenizer(),
            options: new CLIPTextConditionerOptions { Pretrained = reference.Checkpoint() });
        var mask = reference.Mask.Cast<Half>();
        mask[0, 0] = default;
        var result = model.EncodeText(reference.Ids.Cast<Half>(), mask);
        Assert.All(result.Cast<double>().ToArray(), x => Assert.InRange(x, -65504.0, 65504.0));
    }

    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("siglip")]
    [InlineData("siglip2")]
    [InlineData("t5_v11")]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    [InlineData("distilled")]
    public async Task MissingWeightsConfigOrTensor_Throws_InsteadOfRandomWeights(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(Fixture(name));

        var noWeights = reference.Checkpoint();
        File.Delete(Path.Combine(DirectoryOf(noWeights), "model.safetensors"));
        Assert.Throws<FileNotFoundException>(() => Create(name, noWeights));

        var noConfig = reference.Checkpoint();
        File.Delete(Path.Combine(DirectoryOf(noConfig), "config.json"));
        Assert.Throws<FileNotFoundException>(() => Create(name, noConfig));

        // The last block's feed-forward output is missing.
        var noTensor = reference.Checkpoint(rename: n => n.EndsWith("layers.1.mlp.fc2.weight", StringComparison.Ordinal)
            || n.EndsWith("block.1.layer.1.DenseReluDense.wo.weight", StringComparison.Ordinal)
            || n.EndsWith("layers.1.mlp.down_proj.weight", StringComparison.Ordinal)
            || n.EndsWith("layers.1.mlp.dense_4h_to_h.weight", StringComparison.Ordinal) ? null : n);
        Assert.ThrowsAny<Exception>(() => Create(name, noTensor));

        Assert.Throws<NotSupportedException>(() => Create(name, reference.Checkpoint(config: c => c["model_type"] = "bert")));
        Assert.Throws<NotSupportedException>(() => Create(name, PretrainedSource.Gguf("model.gguf")));
    }

    [Fact(Timeout = 120000)]
    public async Task NoTokenizerAndNoCheckpoint_Throws()
    {
        await Task.Yield();
        // The message names both ways out.
        foreach (var create in new Action[]
        {
            () => new CLIPTextConditioner<double>(), () => new T5TextConditioner<double>(), () => new SigLIPTextConditioner<double>(),
            () => new Qwen2TextConditioner<double>(), () => new GemmaTextConditioner<double>(), () => new ChatGLM3TextConditioner<double>(),
        })
        {
            var error = Assert.Throws<ArgumentNullException>(create);
            Assert.Contains("tokenizer", error.Message);
            Assert.Contains("Pretrained", error.Message);
        }
        // The checkpoint directory has no tokenizer files.
        using var reference = new TextEncoderReference("t5_v11");
        Assert.Throws<FileNotFoundException>(() =>
            new T5TextConditioner<double>(options: new T5TextConditionerOptions { Pretrained = reference.Checkpoint() }));
    }

    [Fact(Timeout = 120000)]
    public async Task TorchPickle_LoadsTheSameWeightsAsSafetensors()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("t5_v10");
        var source = reference.Checkpoint();
        File.Delete(Path.Combine(DirectoryOf(source), "model.safetensors"));
        File.Copy(TextEncoderReference.FixturePath("text_conditioner_t5_v10.bin"), Path.Combine(DirectoryOf(source), "pytorch_model.bin"));
        // The file holds float32 values, so the outputs agree to that precision.
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"),
            Create("t5_v10", source).EncodeText(reference.Ids), "output", 1e-5);
    }

    [Theory(Timeout = 300000)]
    [InlineData("clip_gelu")]
    [InlineData("siglip")]
    [InlineData("siglip2")]
    [InlineData("t5_v11")]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    [InlineData("distilled")]
    public async Task CloneAndSerialize_KeepWeightsAndSizes_WithoutTheCheckpoint(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(Fixture(name));
        var source = reference.Checkpoint();
        var model = Create(name, source);
        var expected = model.EncodeText(reference.Ids);
        var expectedPooled = model.GetPooledEmbedding(expected).ToArray();
        var bytes = model.Serialize();
        var other = Create(name, source);
        other.SetParameters(new Vector<double>(other.GetParameters().Length));
        other.Deserialize(bytes);
        var restored = other.EncodeText(reference.Ids);
        Assert.Equal(expected.ToArray(), restored.ToArray());
        Assert.Equal(expectedPooled, other.GetPooledEmbedding(restored).ToArray());

        // A copy takes its weights from the original; the published files may be gone by then.
        Directory.Delete(DirectoryOf(source), recursive: true);
        var clone = (TextConditioningBase<double>)model.Clone();
        var encoded = clone.EncodeText(reference.Ids);
        Assert.Equal(expected.ToArray(), encoded.ToArray());
        Assert.Equal(expectedPooled, clone.GetPooledEmbedding(encoded).ToArray());
    }

    [Theory(Timeout = 300000)]
    [InlineData("clip_gelu")]
    [InlineData("siglip")]
    [InlineData("t5_v11")]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    public async Task Builder_TrainsPredictsSavesAndLoads(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        var source = reference.Checkpoint();
        var model = Create(name, source);
        var before = model.GetParameters().ToArray();
        int batch = reference.Ids.Shape[0], length = reference.Ids.Shape[1];
        var target = new Tensor<double>(new[] { batch, length, model.EmbeddingDimension },
            new Vector<double>(TextEncoderReference.Values(reference.Case, "target")));
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                MaxIterations = 3, BatchSize = batch, UseEarlyStopping = false, InitialLearningRate = 1e-3,
            });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(reference.Ids, target))
            .BuildAsync();
        Assert.NotEqual(before, model.GetParameters().ToArray());

        var expected = result.Predict(reference.Ids).ToArray();
        string path = Path.Combine(DirectoryOf(source), "result.bin");
        result.SaveModel(path);
        var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => Create(name, source));
        Assert.Equal(expected, loaded.Predict(reference.Ids).ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("siglip")]
    [InlineData("t5_v11")]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    public async Task EpsilonAndDepthOverrides_ChangeALoadedEncoder(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        var source = reference.Checkpoint();
        var plain = Create(name, source).EncodeText(reference.Ids).ToArray();
        void Differs(Action<TextConditionerOptions> edit) =>
            Assert.NotEqual(plain, Create(name, source, edit).EncodeText(reference.Ids).ToArray());

        if (name is "clip_quick" or "siglip" or "t5_v11")
        {
            // Keep the published two-layer configuration but export only the first block. The override
            // must consume that exact checkpoint. A two-block file with an unread block is rejected above.
            var firstBlock = reference.Checkpoint(rename: key =>
                key.StartsWith("text_model.encoder.layers.1.", StringComparison.Ordinal)
                || key.StartsWith("encoder.layers.1.", StringComparison.Ordinal)
                || key.StartsWith("encoder.block.1.", StringComparison.Ordinal) ? null : key);
            using var shallow = Create(name, firstBlock, o => o.NumLayers = 1);
            Assert.NotEqual(plain, shallow.EncodeText(reference.Ids).ToArray());
        }
        Differs(o =>
        {
            if (o is CLIPTextConditionerOptions clip) clip.LayerNormEpsilon = 0.1;
            if (o is SigLIPTextConditionerOptions siglip) siglip.LayerNormEpsilon = 0.1;
            if (o is T5TextConditionerOptions t5) t5.LayerNormEpsilon = 0.1;
            if (o is Qwen2TextConditionerOptions qwen) qwen.LayerNormEpsilon = 0.1;
            if (o is GemmaTextConditionerOptions gemma) gemma.LayerNormEpsilon = 0.1;
            if (o is ChatGLM3TextConditionerOptions glm) glm.LayerNormEpsilon = 0.1;
        });
        if (name == "t5_v11") Differs(o => ((T5TextConditionerOptions)o).RelativeAttentionMaxDistance = 9);
        if (name == "qwen2_text") Differs(o => ((Qwen2TextConditionerOptions)o).RopeTheta = 100);
        if (name == "gemma_text") Differs(o => ((GemmaTextConditionerOptions)o).RopeTheta = 100);
        if (name == "chatglm3_text") Differs(o => ((ChatGLM3TextConditionerOptions)o).RopeTheta = 100);
        // A width the stored tensors do not have.
        Assert.ThrowsAny<Exception>(() => Create(name, source, o => o.HiddenSize = 24));
    }

    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("siglip")]
    [InlineData("t5_v11")]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    public async Task Dropout_ActsOnlyWhileTraining(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        var model = Create(name, reference.Checkpoint(), o =>
        {
            if (o is CLIPTextConditionerOptions clip) clip.AttentionDropout = 0.5;
            if (o is SigLIPTextConditionerOptions siglip) siglip.AttentionDropout = 0.5;
            if (o is T5TextConditionerOptions t5) t5.DropoutRate = 0.5;
            if (o is Qwen2TextConditionerOptions qwen) qwen.AttentionDropout = 0.5;
            if (o is GemmaTextConditionerOptions gemma) gemma.AttentionDropout = 0.5;
            if (o is ChatGLM3TextConditionerOptions glm) glm.AttentionDropout = 0.5;
        });
        model.SetTrainingMode(true);
        double[] training;
        using (new GradientTape<double>()) training = model.EncodeText(reference.Ids).ToArray();
        Assert.NotEqual(TextEncoderReference.Values(reference.Case, "output"), training);
        model.SetTrainingMode(false);
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), model.EncodeText(reference.Ids), "output");
    }

    [Fact(Timeout = 120000)]
    public async Task SizeOptions_SetTheirSizes()
    {
        await Task.Yield();
        var clip = new CLIPTextConditioner<double>(TextEncoderReference.Tokenizer(), options: new CLIPTextConditionerOptions
        {
            HiddenSize = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 10, ProjectionSize = 3, VocabularySize = 20, MaxSequenceLength = 6,
        });
        Assert.Equal(6, clip.MaxSequenceLength);
        Assert.Equal((20 + 6) * 8 + 4 * 72 + (8 * 10 + 10) + (10 * 8 + 8) + 4 * 8 + 2 * 8 + 8 * 3, clip.ParameterCount);
        Assert.Equal(new[] { 1, 3 }, clip.GetPooledEmbedding(clip.EncodeText(clip.Tokenize("a cat"))).Shape.ToArray());

        var siglip = new SigLIP2TextConditioner<double>(TextEncoderReference.Tokenizer(), options: new SigLIP2TextConditionerOptions
        {
            HiddenSize = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 10, ProjectionSize = 3, VocabularySize = 20, MaxSequenceLength = 6,
        });
        Assert.Equal((20 + 6) * 8 + 4 * 72 + (8 * 10 + 10) + (10 * 8 + 8) + 4 * 8 + 2 * 8 + 8 * 3 + 3, siglip.ParameterCount);

        var t5 = new T5TextConditioner<double>(TextEncoderReference.Tokenizer(), options: new T5TextConditionerOptions
        {
            HiddenSize = 8, NumLayers = 1, NumHeads = 3, KeyValueSize = 5, FeedForwardSize = 10, VocabularySize = 20,
            MaxSequenceLength = 7, RelativeAttentionBuckets = 8,
        });
        Assert.Equal(20 * 8 + 8 * 3 + 4 * 8 * 15 + 3 * 8 * 10 + 3 * 8, t5.ParameterCount);
        Assert.Equal(new[] { 1, 7, 8 }, t5.EncodeText(t5.Tokenize("a cat")).Shape.ToArray());

        Assert.Throws<ArgumentException>(() => new T5TextConditioner<double>(TextEncoderReference.Tokenizer(),
            options: new T5TextConditionerOptions { VocabularySize = 8 }));

        var gemma = new GemmaTextConditioner<double>(TextEncoderReference.Tokenizer(), options: new GemmaTextConditionerOptions
        {
            HiddenSize = 8, NumLayers = 1, NumHeads = 4, NumKvHeads = 2, HeadSize = 6, IntermediateSize = 10, VocabularySize = 20, MaxSequenceLength = 7,
        });
        Assert.Equal(20 * 8 + 2 * 8 * 24 + 2 * 8 * 12 + 3 * 8 * 10 + 3 * 8, gemma.ParameterCount);
        Assert.Equal(new[] { 1, 7, 8 }, gemma.EncodeText(gemma.Tokenize("a cat")).Shape.ToArray());
        // The published 2 key/value heads do not divide 3 heads.
        Assert.Throws<ArgumentException>(() => new Qwen2TextConditioner<double>(TextEncoderReference.Tokenizer(),
            options: new Qwen2TextConditionerOptions { HiddenSize = 12, NumHeads = 3 }));
    }

    /// <summary>The settings only the three decoder encoders have, by name.</summary>
    private static void Set(TextConditionerOptions options, string setting, double value)
    {
        var property = options.GetType().GetProperty(setting) ?? throw new ArgumentException(setting);
        property.SetValue(options, property.PropertyType == typeof(int?) ? (object)(int)value : value);
    }

    [Theory(Timeout = 120000)]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    public async Task DecoderSizeThatContradictsTheCheckpoint_Throws(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        var source = reference.Checkpoint();
        var stored = name switch
        {
            "gemma_text" => new[] { 12, 2, 2, 1, 8, 20, 16 },
            "chatglm3_text" => new[] { 12, 2, 3, 1, 8, 20, 16 },
            _ => new[] { 12, 2, 3, 1, 4, 20, 16 },
        };
        var sizes = new[] { "HiddenSize", "NumLayers", "NumHeads", "NumKvHeads", "HeadSize", "IntermediateSize", "VocabularySize" };
        for (int i = 0; i < sizes.Length; i++)
        {
            string size = sizes[i];
            int right = stored[i], wrong = 2 * right;
            var error = Assert.Throws<ArgumentException>(() => Create(name, source, o => Set(o, size, wrong)));
            Assert.Contains($"{size} is {wrong}", error.Message);
            Assert.Contains($"published with {right}", error.Message);
        }

        var length = Assert.Throws<ArgumentException>(() => Create(name, source, o => Set(o, "MaxSequenceLength", 33)));
        Assert.Contains("context is 32", length.Message);

        // The checkpoint's own values are accepted, and change nothing.
        using var same = Create(name, source, o =>
        {
            for (int i = 0; i < sizes.Length; i++)
                if (sizes[i] != "HeadSize") Set(o, sizes[i], stored[i]);
        });
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), same.EncodeText(reference.Ids), "output");
        Assert.Equal(32, same.MaxSequenceLength);
        using var shorter = Create(name, source, o => Set(o, "MaxSequenceLength", 5));
        Assert.Equal(new[] { 1, 5 }, shorter.Tokenize("a cat").Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task HeadsOrVariantThatContradictTheCheckpoint_Throw()
    {
        await Task.Yield();
        // Another number of heads leaves every stored shape as it is, so only the configuration shows it.
        using var clip = new TextEncoderReference("clip_quick");
        int heads = (int)TextEncoderReference.Required<JValue>(TextEncoderReference.Required<JObject>(clip.Case, "config"), "num_attention_heads");
        var error = Assert.Throws<ArgumentException>(() => Create("clip_quick", clip.Checkpoint(), o => o.NumHeads = 1));
        Assert.Contains($"published with {heads}", error.Message);

        using var qwen = new TextEncoderReference("qwen2_text");
        error = Assert.Throws<ArgumentException>(() => Create("qwen2_text", qwen.Checkpoint(),
            o => ((Qwen2TextConditionerOptions)o).Variant = AiDotNet.Enums.Qwen2Variant.SevenB));
        Assert.Contains("SevenB", error.Message);
        using var gemma = new TextEncoderReference("gemma_text");
        error = Assert.Throws<ArgumentException>(() => Create("gemma_text", gemma.Checkpoint(),
            o => ((GemmaTextConditionerOptions)o).Variant = AiDotNet.Enums.GemmaVariant.SevenB));
        Assert.Contains("SevenB", error.Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData("qwen2_text")]
    [InlineData("gemma_text")]
    [InlineData("chatglm3_text")]
    public async Task EverySizeOfANewDecoder_IsUsed(string name)
    {
        await Task.Yield();
        // An untrained encoder of width h, k key/value heads of n and so on. Qwen2 and ChatGLM3 have query, key and value biases.
        long Count(int hidden, int layers, int heads, int keyHeads, int head, int feedForward, int vocabulary)
        {
            int query = heads * head, key = keyHeads * head;
            long bias = name == "gemma_text" ? 0 : query + 2 * key;
            return (long)vocabulary * hidden + hidden
                + layers * (2L * hidden * query + 2L * hidden * key + bias + 3L * hidden * feedForward + 2 * hidden);
        }

        void Check(int hidden, int layers, int heads, int keyHeads, int head, int feedForward, int vocabulary)
        {
            using var model = Create(name, null, o =>
            {
                Set(o, "HiddenSize", hidden); Set(o, "NumLayers", layers); Set(o, "NumHeads", heads); Set(o, "NumKvHeads", keyHeads);
                Set(o, "HeadSize", head); Set(o, "IntermediateSize", feedForward); Set(o, "VocabularySize", vocabulary);
                Set(o, "MaxSequenceLength", 6);
            });
            var output = model.EncodeText(model.Tokenize("a cat"));
            Assert.Equal(new[] { 1, 6, hidden }, output.Shape.ToArray());
            Assert.Equal(Count(hidden, layers, heads, keyHeads, head, feedForward, vocabulary), model.ParameterCount);
        }

        Check(8, 1, 2, 1, 4, 10, 20);
        Check(12, 1, 2, 1, 4, 10, 20);
        Check(8, 2, 2, 1, 4, 10, 20);
        Check(8, 1, 4, 1, 4, 10, 20);
        Check(8, 1, 2, 2, 4, 10, 20);
        Check(8, 1, 2, 1, 8, 10, 20);
        Check(8, 1, 2, 1, 4, 14, 20);
        Check(8, 1, 2, 1, 4, 10, 24);
    }

    [Fact(Timeout = 120000)]
    public async Task AttentionMask_IsRefusedWhereItCannotBeHonoured()
    {
        await Task.Yield();
        // A custom layer list takes no mask.
        var layers = new List<AiDotNet.Interfaces.ILayer<double>> { new AiDotNet.NeuralNetworks.Layers.EmbeddingLayer<double>(16, 8) };
        var model = new Qwen2TextConditioner<double>(TextEncoderReference.Tokenizer(),
            new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(AiDotNet.Enums.InputType.TwoDimensional,
                AiDotNet.Enums.NeuralNetworkTaskType.Custom, inputSize: 1, layers: layers),
            new Qwen2TextConditionerOptions { HiddenSize = 8, NumHeads = 2, NumKvHeads = 1 });
        var ids = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 5.0, 6.0, 0.0 }));
        var all = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 1.0, 1.0, 1.0 }));
        var padded = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 1.0, 1.0, 0.0 }));
        Assert.Equal(model.EncodeText(ids).ToArray(), model.EncodeText(ids, all).ToArray());
        Assert.Throws<NotSupportedException>(() => model.EncodeText(ids, padded));
        Assert.Throws<ArgumentException>(() => model.EncodeText(ids, new Tensor<double>(new[] { 1, 2 })));
    }
}
