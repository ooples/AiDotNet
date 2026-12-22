using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Conditioning;

/// <summary>Stable Diffusion 3's combined text conditioning against diffusers' StableDiffusion3Pipeline.encode_prompt.</summary>
public class TripleTextConditionerPaperTests
{
    private const int ClipLength = 9, T5Length = 10, Width = 28;

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task JointSequenceAndPooledText_MatchTheReference(bool withT5)
    {
        await Task.Yield();
        using var clipL = new TextEncoderReference("clip_quick");
        using var clipG = new TextEncoderReference("clip_gelu");
        using var t5 = new TextEncoderReference("t5_wide");
        var tokenizer = TextEncoderReference.Tokenizer();
        CLIPTextConditioner<double> Clip(TextEncoderReference reference) =>
            new(tokenizer, options: new CLIPTextConditionerOptions { Pretrained = reference.Checkpoint() });
        var model = withT5
            ? new TripleTextConditioner<double>(Clip(clipL), Clip(clipG), new T5TextConditioner<double>(tokenizer,
                options: new T5TextConditionerOptions { Pretrained = t5.Checkpoint(), MaxSequenceLength = T5Length }))
            : new TripleTextConditioner<double>(Clip(clipL), Clip(clipG), Width, T5Length);

        var expected = TextEncoderReference.Combination("sd3");
        var ids = new[] { ("clip_l", ClipLength), ("clip_g", ClipLength), ("t5", T5Length) }.Take(withT5 ? 3 : 2)
            .Select(part => (Values: TextEncoderReference.Values(expected, part.Item1), Length: part.Item2)).ToArray();
        var rows = Enumerable.Range(0, 2).SelectMany(b => ids.SelectMany(part => part.Values.Skip(b * part.Length).Take(part.Length))).ToArray();
        var sequence = model.EncodeText(new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(
            new[] { 2, rows.Length / 2 }, new AiDotNet.Tensors.LinearAlgebra.Vector<double>(rows)));

        string suffix = withT5 ? string.Empty : "_without_t5";
        Assert.Equal(new[] { 2, ClipLength + T5Length, Width }, sequence.Shape.ToArray());
        TextEncoderReference.Same(TextEncoderReference.Values(expected, "sequence" + suffix), sequence, "sequence");
        TextEncoderReference.Same(TextEncoderReference.Values(expected, "pooled" + suffix), model.GetPooledEmbedding(sequence), "pooled");
        Assert.Throws<ArgumentException>(() => model.GetPooledEmbedding(sequence.Clone()));

        // The prompt route a diffusion model takes gives the same tensors as encoding with all encoders at once.
        var (prompt, pooled) = model.EncodeTriple("a cat");
        Assert.Equal(prompt.ToArray(), model.EncodeText(model.Tokenize("a cat")).ToArray());
        Assert.Equal(pooled.ToArray(), model.GetCombinedPooledEmbedding("a cat").ToArray());
        Assert.Equal(model.EncodeTriple(string.Empty).SequenceEmbeddings.ToArray(), model.GetUnconditionalEmbedding(1).ToArray());
    }
}

/// <summary>CLIP's text encoder against Hugging Face's CLIPTextModelWithProjection.</summary>
public class CLIPTextConditionerPaperTests
{
    private static CLIPTextConditioner<double> Create(PretrainedSource source) =>
        new(TextEncoderReference.Tokenizer(), options: new CLIPTextConditionerOptions { Pretrained = source });

    [Theory(Timeout = 300000)]
    [InlineData("clip_quick")]
    [InlineData("clip_gelu")]
    public async Task OutputsAndOneTrainingStep_MatchTheReference(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        reference.CheckAgainst(Create);
    }

    [Fact(Timeout = 120000)]
    public async Task Pooling_WithTokenIds_FindsTheEndOfText()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("clip_gelu");
        var model = Create(reference.Checkpoint());
        // A copy has no recorded end-of-text positions, so the ids must supply them.
        var copy = model.EncodeText(reference.Ids).Clone();
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "pooled"), model.GetPooledEmbedding(copy, reference.Ids), "pooled");
        Assert.Throws<ArgumentException>(() => model.GetPooledEmbedding(copy, new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 2, 3 })));
    }

    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("clip_gelu")]
    public async Task SdxlEncoding_IsTheSecondToLastHiddenState_AndPoolsTheLast(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        var model = Create(reference.Checkpoint());
        var (sequence, encoded) = SdxlTextEncoding<double>.Encode(model, reference.Ids);
        // diffusers' SDXL and SD3 pipelines read hidden_states[-2]; the two-block fixture stores three states.
        var states = TextEncoderReference.Required<Newtonsoft.Json.Linq.JArray>(reference.Case, "hidden_states");
        TextEncoderReference.Same(states[states.Count - 2].Select(v => (double)v).ToArray(), sequence, "hidden_states[-2]");
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "pooled"), model.GetPooledEmbedding(encoded), "pooled");
    }

    [Fact(Timeout = 120000)]
    public async Task CheckpointWithoutProjection_PoolsTheHiddenState()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("clip_gelu");
        // Hugging Face's CLIPTextModel, the text encoder of Stable Diffusion 1.x.
        var model = Create(reference.Checkpoint(rename: n => n == "text_projection.weight" ? null : n));
        var encoded = model.EncodeText(reference.Ids);
        var pooled = model.GetPooledEmbedding(encoded);
        Assert.Equal(new[] { 2, 12 }, pooled.Shape.ToArray());
        // The end-of-text token (15) first occurs at position 3 in the first row and 5 in the second.
        for (int i = 0; i < 12; i++)
        {
            Assert.Equal(encoded[0, 3, i], pooled[0, i]);
            Assert.Equal(encoded[1, 5, i], pooled[1, i]);
        }
        var clone = (CLIPTextConditioner<double>)model.Clone();
        Assert.Equal(pooled.ToArray(), clone.GetPooledEmbedding(clone.EncodeText(reference.Ids)).ToArray());
    }

    [Theory(Timeout = 120000)]
    // The parameter counts of transformers' CLIPTextModelWithProjection at the published configurations.
    [InlineData(CLIPVariant.ViTL14, 768, 12, 768)]
    [InlineData(CLIPVariant.ViTH14, 1024, 24, 1024)]
    [InlineData(CLIPVariant.StableDiffusionX4Upscaler, 1024, 23, 512)]
    [InlineData(CLIPVariant.ViTBigG14, 1280, 32, 1280)]
    public async Task Variants_HaveThePublishedSizes(CLIPVariant variant, long h, long layers, long projection)
    {
        await Task.Yield();
        var model = new CLIPTextConditioner<float>(TextEncoderReference.Tokenizer(), options: new CLIPTextConditionerOptions { Variant = variant });
        long block = 4 * (h * h + h) + (h * 4 * h + 4 * h) + (4 * h * h + h) + 4 * h;
        Assert.Equal((49408 + 77) * h + layers * block + 2 * h + h * projection, model.ParameterCount);
        Assert.Equal(77, model.MaxSequenceLength);
    }
}

/// <summary>SigLIP's text encoder against Hugging Face's SiglipTextModel.</summary>
public class SigLIPTextConditionerPaperTests
{
    [Fact(Timeout = 300000)]
    public async Task OutputsAndOneTrainingStep_MatchTheReference()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("siglip");
        reference.CheckAgainst(source => new SigLIPTextConditioner<double>(
            TextEncoderReference.Tokenizer(), options: new SigLIPTextConditionerOptions { Pretrained = source }));
    }

    [Theory(Timeout = 120000)]
    [InlineData(SigLIPVariant.Base, 768, 3072, 12)]
    [InlineData(SigLIPVariant.Large, 1024, 4096, 24)]
    [InlineData(SigLIPVariant.So400M, 1152, 4304, 27)]
    public async Task Variants_HaveThePublishedSizes(SigLIPVariant variant, long h, long f, long layers)
    {
        await Task.Yield();
        var model = new SigLIPTextConditioner<float>(TextEncoderReference.Tokenizer(), options: new SigLIPTextConditionerOptions { Variant = variant });
        long block = 4 * (h * h + h) + (h * f + f) + (f * h + h) + 4 * h;
        Assert.Equal((32000 + 64) * h + layers * block + 2 * h + h * h + h, model.ParameterCount);
    }
}

/// <summary>SigLIP 2's text encoder: SigLIP's, with a 256000-token vocabulary.</summary>
public class SigLIP2TextConditionerPaperTests
{
    [Fact(Timeout = 300000)]
    public async Task OutputsAndOneTrainingStep_MatchTheReference()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("siglip");
        reference.CheckAgainst(source => new SigLIP2TextConditioner<double>(
            TextEncoderReference.Tokenizer(), options: new SigLIP2TextConditionerOptions { Pretrained = source }));
    }

    [Theory(Timeout = 120000)]
    [InlineData(SigLIP2Variant.Base, 768, 3072, 12)]
    [InlineData(SigLIP2Variant.Large, 1024, 4096, 24)]
    [InlineData(SigLIP2Variant.So400M, 1152, 4304, 27)]
    public async Task Variants_HaveThePublishedSizes(SigLIP2Variant variant, long h, long f, long layers)
    {
        await Task.Yield();
        var model = new SigLIP2TextConditioner<float>(TextEncoderReference.Tokenizer(), options: new SigLIP2TextConditionerOptions { Variant = variant });
        long block = 4 * (h * h + h) + (h * f + f) + (f * h + h) + 4 * h;
        Assert.Equal((256000 + 64) * h + layers * block + 2 * h + h * h + h, model.ParameterCount);
    }
}

/// <summary>T5's encoder against Hugging Face's T5EncoderModel.</summary>
public class T5TextConditionerPaperTests
{
    [Theory(Timeout = 300000)]
    [InlineData("t5_v11")]
    [InlineData("t5_v10")]
    public async Task OutputsAndOneTrainingStep_MatchTheReference(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        reference.CheckAgainst(source => new T5TextConditioner<double>(
            TextEncoderReference.Tokenizer(), options: new T5TextConditionerOptions { Pretrained = source }));
    }

    [Theory(Timeout = 120000)]
    // google/t5-v1_1-*.
    [InlineData(T5Variant.Small, 512, 1024, 8, 6)]
    [InlineData(T5Variant.Base, 768, 2048, 12, 12)]
    [InlineData(T5Variant.Large, 1024, 2816, 24, 16)]
    [InlineData(T5Variant.XL, 2048, 5120, 24, 32)]
    [InlineData(T5Variant.XXL, 4096, 10240, 24, 64)]
    public async Task Variants_HaveThePublishedSizes(T5Variant variant, long h, long f, long layers, long heads)
    {
        await Task.Yield();
        var model = new T5TextConditioner<float>(TextEncoderReference.Tokenizer(), options: new T5TextConditionerOptions { Variant = variant });
        long block = 4 * h * heads * 64 + 3 * h * f + 2 * h;
        Assert.Equal(32128 * h + 32 * heads + layers * block + h, model.ParameterCount);
    }
}

/// <summary>The distilled T5: T5's encoder at half its depth, started from chosen teacher layers.</summary>
public class DistilledT5TextConditionerPaperTests
{
    private static DistilledT5TextConditioner<double> Create(PretrainedSource source, int layers, int[]? teacherLayers = null) =>
        new(TextEncoderReference.Tokenizer(), options: new DistilledT5TextConditionerOptions
        {
            Pretrained = source, NumLayers = layers, TeacherLayers = teacherLayers,
        });

    [Fact(Timeout = 300000)]
    public async Task AtTheCheckpointsDepth_MatchesTheReference()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("t5_v11");
        reference.CheckAgainst(source => Create(source, 2));
    }

    [Fact(Timeout = 120000)]
    public async Task DeeperCheckpoint_StartsTheStudentFromTheChosenTeacherLayer()
    {
        await Task.Yield();
        using var reference = new TextEncoderReference("t5_v11");
        var teacher = reference.Checkpoint();
        // One-layer checkpoints holding the teacher's block 0 or 1; every block reads block 0's position table.
        double[] OnlyBlock(int block)
        {
            var source = reference.Checkpoint(config: c => c["num_layers"] = 1, rename: n =>
                n.StartsWith($"encoder.block.{block}.", StringComparison.Ordinal) ? n.Replace($"block.{block}.", "block.0.")
                : n.Contains("relative_attention_bias") ? n
                : n.StartsWith("encoder.block.", StringComparison.Ordinal) ? null : n);
            return Create(source, 1).EncodeText(reference.Ids).ToArray();
        }
        Assert.Equal(OnlyBlock(0), Create(teacher, 1).EncodeText(reference.Ids).ToArray());
        Assert.Equal(OnlyBlock(1), Create(teacher, 1, new[] { 1 }).EncodeText(reference.Ids).ToArray());

        Assert.Throws<System.IO.InvalidDataException>(() => Create(teacher, 3));
        Assert.Throws<ArgumentException>(() => Create(teacher, 1, new[] { 2 }));
        Assert.Throws<ArgumentException>(() => Create(teacher, 2, new[] { 1 }));
        Assert.Throws<ArgumentException>(() => Create(teacher, 2, new[] { 1, 0 }));
        Assert.Throws<ArgumentException>(() => Create(teacher, 1, new[] { -1 }));
    }

    [Fact]
    public void DefaultTeacherLayers_AreDistilBertsChoice() =>
        Assert.Equal(new[] { 0, 2, 4, 7, 9, 11 },
            DistilledT5TextConditioner<double>.TeacherBlocks(new DistilledT5TextConditionerOptions(), 12, 6));

    [Theory(Timeout = 120000)]
    [InlineData(DistilledT5Variant.Small, 512, 1024, 4, 6)]
    [InlineData(DistilledT5Variant.Base, 768, 2048, 6, 12)]
    [InlineData(DistilledT5Variant.Large, 1024, 2816, 12, 16)]
    public async Task Variants_HaveHalfTheLayersOfT5(DistilledT5Variant variant, long h, long f, long layers, long heads)
    {
        await Task.Yield();
        var model = new DistilledT5TextConditioner<float>(TextEncoderReference.Tokenizer(),
            options: new DistilledT5TextConditionerOptions { Variant = variant });
        long block = 4 * h * heads * 64 + 3 * h * f + 2 * h;
        Assert.Equal(32128 * h + 32 * heads + layers * block + h, model.ParameterCount);
    }
}
